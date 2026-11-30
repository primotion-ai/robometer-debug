"""Metadata-only success filtering and deterministic, prebatched ICL sampling."""
import hashlib
from pathlib import Path

import numpy as np
from datasets import Dataset
from torch.utils.data import Dataset as TorchDataset

from robometer.data.dataset_category import DATASET_MAP
from .targets import collect_batch, select_frames


def validation_member(dataset_key, trajectory_id, fraction, seed):
    key = f'{seed}:{dataset_key}:{trajectory_id}'.encode()
    value = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'big') / 2**64
    return value < fraction


class TrajectoryStore:
    def __init__(self, cfg):
        self.root = Path(cfg.root)
        names = []
        for key in cfg.datasets:
            names.extend(DATASET_MAP[key]['train'] if key in DATASET_MAP else [key])
        names = list(dict.fromkeys(names))
        excluded = set(cfg.exclude_datasets)
        unknown = excluded - set(names)
        if unknown:
            raise ValueError(f'Excluded dataset keys are not in the requested pool: {sorted(unknown)}')
        self.datasets = {}
        self.indices = {'train': {}, 'validation': {}}
        self.summary = []
        for name in names:
            if name in excluded:
                continue
            path = self.root / name / 'processed_dataset'
            ds = Dataset.load_from_disk(str(path))
            columns = [k for k in ('id', 'task', 'data_source', 'quality_label', 'partial_success',
                                   'num_frames', 'frames_shape', 'frames') if k in ds.column_names]
            ds = ds.select_columns(columns)
            train, validation = [], []
            counts = dict(total=len(ds), non_success=0, short=0, excluded_source=0, partial_conflict=0)
            row_offset = 0
            for batch in ds.iter(batch_size=8192):
                n = len(batch['quality_label'])
                partial_scores = batch.get('partial_success')
                identifiers = batch.get('id')
                for j in range(n):
                    if batch['quality_label'][j] != 'successful':
                        counts['non_success'] += 1
                        continue
                    # A conflicting partial score must not reintroduce partial failures.
                    partial = partial_scores[j] if partial_scores is not None else None
                    if partial is not None and not np.isclose(partial, 1.0):
                        counts['partial_conflict'] += 1
                        continue
                    source = batch['data_source'][j]
                    if source in cfg.exclude_sources:
                        counts['excluded_source'] += 1
                        continue
                    frame_count = (batch['frames_shape'][j][0] if 'frames_shape' in batch
                                   else batch['num_frames'][j])
                    if frame_count < cfg.min_keyframes + 1:
                        counts['short'] += 1
                        continue
                    row_id = row_offset + j
                    identifier = (identifiers[j] if identifiers is not None else None) or str(row_id)
                    dest = validation if validation_member(name, identifier, cfg.validation_fraction,
                                                           cfg.split_seed) else train
                    dest.append(row_id)
                row_offset += n
            counts.update(dataset=name, train_eligible=len(train), validation_eligible=len(validation))
            cap = cfg.max_trajectories_per_source
            if cap is not None:
                train, validation = train[:int(cap)], validation[:int(cap)]
            counts.update(train_selected=len(train), validation_selected=len(validation))
            self.summary.append(counts)
            for split, indices in [('train', train), ('validation', validation)]:
                if indices:
                    self.indices[split][name] = indices
            if train or validation:
                self.datasets[name] = ds
        if not self.indices['train']:
            raise ValueError('No eligible training trajectories found')

    def save_summary(self, output):
        import json
        Path(output).write_text(json.dumps(self.summary, indent=2) + '\n')


class ICLBatchDataset(TorchDataset):
    """One item is one complete GPU batch, so candidate refills stay per batch."""

    def __init__(self, store, cfg, batch_size, length, seed, split='train', offset=0):
        self.store, self.cfg = store, cfg
        self.batch_size, self.length, self.seed = batch_size, length, seed
        self.split, self.offset = split, offset
        self.sources = sorted(store.indices[split])
        if not self.sources:
            raise ValueError(f'No {split} trajectories; use more data or a larger validation_fraction')
        self.weights = None
        if not cfg.source_balanced:
            sizes = np.asarray([len(store.indices[split][s]) for s in self.sources], dtype=np.float64)
            self.weights = sizes / sizes.sum()

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.offset + index]))

        if self.cfg.get('backend', 'temporal') == 'astra':
            return self._astra_batch(rng)

        def draw():
            source = self.sources[int(rng.choice(len(self.sources), p=self.weights))]
            pool = self.store.indices[self.split][source]
            row = self.store.datasets[source][int(pool[int(rng.integers(len(pool)))])]
            count = row['frames_shape'][0] if 'frames_shape' in row else row['num_frames']
            selected = select_frames(count, self.cfg.min_keyframes, self.cfg.max_keyframes, rng)
            if selected is None:
                return None
            return {'trajectory': row, 'selection': selected, 'dataset_key': source}

        samples, attempts = collect_batch(draw, self.batch_size, self.cfg.max_candidate_rounds)
        return {'samples': samples, 'candidate_attempts': attempts}

    def _build_cot_payload(self, row, query_row, keys, query, low, high, rng, cot_cfg):
        is_train = self.split == 'train'
        if is_train and cot_cfg.instruction_augment and hasattr(self.store, 'get_instructions'):
            bank = self.store.get_instructions(query_row)
            if len(bank) == 1:
                bank = self.store.get_instructions(row)
            task_text = bank[int(rng.integers(len(bank)))]
        else:
            task_text = row['task']

        # Training-time RTC: avoid t=0 leakage; 40% no prior, 60% 1-2 frames from [max(0, t-5)..t-1].
        recent_indices = ()
        recent_progress = ()
        if query > 0 and rng.random() < float(cot_cfg.rtc_prior_prob):
            win_start = max(0, query - int(cot_cfg.rtc_window))
            candidates = list(range(win_start, query))
            max_r = min(int(cot_cfg.rtc_max_frames), len(candidates))
            r_count = 1 if max_r == 1 else int(rng.integers(1, max_r + 1))
            chosen = sorted(int(x) for x in rng.choice(candidates, r_count, replace=False))
            recent_indices = tuple(chosen)
            span = high - low
            r_prog = []
            for ridx in recent_indices:
                rp = float(np.clip((query_row['progress'][ridx] - low) / span, 0.0, 1.0))
                if is_train and float(cot_cfg.rtc_noise_std) > 0 and rng.random() < float(cot_cfg.rtc_noise_prob):
                    rp = float(np.clip(rp + rng.normal(0.0, float(cot_cfg.rtc_noise_std)), 0.0, 1.0))
                r_prog.append(rp)
            recent_progress = tuple(r_prog)

        thinking_mode = bool(rng.random() >= float(cot_cfg.fast_mode_prob))
        drop_memory_pool = bool(is_train and rng.random() < float(cot_cfg.memory_dropout_prob))

        ref_cot = self.store.get_cot_frames(row['id'])
        query_cot = ref_cot if query_row['id'] == row['id'] else self.store.get_cot_frames(query_row['id'])

        ref_drop_prob = float(cot_cfg.get('ref_desc_drop_prob', 0.5))
        ref_descriptions = tuple(
            None if rng.random() < ref_drop_prob else ((ref_cot[k][0] or '').strip() or None)
            for k in keys
        )
        q_obs, _q_exp, mem_in, mem_op, mem_drop, add_reason, rem_reason = query_cot[query]
        mem_in = list(mem_in)
        mem_drop = list(mem_drop)
        mem_op = int(mem_op)

        max_memory = int(cot_cfg.max_memory)
        if len(mem_in) > max_memory:
            raise ValueError(f'Input memory length {len(mem_in)} exceeds max_memory={max_memory} for {query_row["id"]}')

        # 10% full memory-pool dropout during training with consistent target adjustment.
        if drop_memory_pool and mem_in:
            mem_in = []
            mem_drop = []
            if mem_op == 2:  # replace -> add
                mem_op = 1
                rem_reason = ''
            elif mem_op == 3:  # remove_only -> keep
                mem_op = 0
                add_reason = ''
                rem_reason = ''

        return dict(
            task=task_text,
            ref_descriptions=ref_descriptions,
            query_description=q_obs,
            memory_indices=tuple(mem_in),
            memory_op=mem_op,
            memory_drop_slots=tuple(mem_drop),
            add_reason=add_reason,
            rem_reason=rem_reason,
            recent_indices=recent_indices,
            recent_progress=recent_progress,
            thinking_mode=thinking_mode,
        )

    def _astra_batch(self, rng):
        from collections import Counter
        from .targets import ProgressSelection, collect_progress_batch, progress_soft_target, select_progress_keys
        stats = Counter()
        cot_cfg = self.cfg.get('cot')
        cot_enabled = bool(cot_cfg and cot_cfg.enabled and getattr(self.store, 'cot_cache_path', None))

        def draw():
            source = self.sources[int(rng.choice(len(self.sources), p=self.weights))]
            pool = self.store.indices[self.split][source]
            row = self.store.datasets[source][int(pool[int(rng.integers(len(pool)))])]
            keys = select_progress_keys(row['progress'], self.cfg.min_keyframes, self.cfg.max_keyframes,
                                        rng, self.cfg.plateau_policy, self.cfg.plateau_threshold)
            if keys is None:
                stats['invalid_icl'] += 1
                return None
            low, high = row['progress'][keys[0]], row['progress'][keys[-1]]
            # Same split and task; failure/unknown trajectories are valid query sources.
            task_pool = self.store.task_rows[self.split][(source, row['group_id'])]
            for _ in range(self.cfg.current_max_rounds):
                stats['query_rounds'] += 1
                eligible = []
                for _ in range(self.cfg.current_candidates_per_round):
                    query_row = self.store.datasets[source][task_pool[int(rng.integers(len(task_pool)))]]
                    query = int(rng.integers(query_row['num_frames']))
                    progress = query_row['progress'][query]
                    if low <= progress <= high:
                        eligible.append((query_row, query, progress))
                if eligible:
                    query_row, query, progress = eligible[int(rng.integers(len(eligible)))]
                    anchors = tuple((row['progress'][k] - low) / (high - low) for k in keys)
                    target_progress = (progress - low) / (high - low)
                    selection = ProgressSelection(keys, query, progress_soft_target(anchors, target_progress),
                                                  anchors, target_progress)
                    stats['paired_candidates'] += 1
                    sample = dict(trajectory=row, query_trajectory=query_row, selection=selection, dataset_key=source)
                    if cot_enabled:
                        sample['cot'] = self._build_cot_payload(row, query_row, keys, query, low, high, rng, cot_cfg)
                    return sample
            stats['query_exhausted'] += 1
            return None

        samples, attempts = collect_progress_batch(draw, self.batch_size, self.cfg.max_candidate_rounds)
        # First four counters describe all drawn candidates; final two describe
        # only the B samples retained for training (extra valid candidates drop).
        stats['candidate_attempts'] = attempts
        stats['span_sum'] = sum(s['trajectory']['progress'][s['selection'].keyframes[-1]] -
                                s['trajectory']['progress'][s['selection'].keyframes[0]] for s in samples)
        stats['retained_samples'] = len(samples)
        return dict(samples=samples, candidate_attempts=attempts, sampling_stats=dict(stats))
