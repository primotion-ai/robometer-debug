"""Read-only Progress Studio V2 ingestion, instruction banks, and compact CoT cache.

Only the consistent on-disk SQLite backup is read, never the live website DB.
No website modules are imported and no dataset files are written.
"""
import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

from .data import validation_member

try:
    import orjson as _orjson
except ImportError:
    _orjson = None


SCHEMA = 'icl_astra_membership_v2'
LEGACY_SCHEMA = 'icl_astra_membership_v1'
VALID_OUTCOMES = ('success', 'suboptimal', 'failure', 'unknown')
COT_CACHE_VERSION = 'v2_compact_2'


def _loads(raw):
    if _orjson is not None:
        return _orjson.loads(raw)
    return json.loads(raw)


def _dumps_bytes(obj):
    if _orjson is not None:
        return _orjson.dumps(obj)
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def remap_path(value, cfg):
    if not value:
        raise ValueError('Missing media/label path in Astra metadata')
    path = str(value)
    for item in cfg.path_maps:
        old = str(item.old).rstrip('/')
        if path == old or path.startswith(old + '/'):
            path = str(item.new).rstrip('/') + path[len(old):]
            break
    result = Path(path)
    if not result.is_absolute():
        raise ValueError(f'Expected an absolute source path: {path}')
    return str(result)


def pending(review):
    return isinstance(review, dict) and review.get('status', 'pending') == 'pending'


def exclusion_reason(body, decision, group, hidden):
    if hidden:
        return 'hidden_task'
    if group.get('annotation_enabled') is False:
        return 'disabled_task'
    if decision.get('status') not in ('included', 'unreviewed', 'excluded'):
        raise ValueError(f'Unknown selection status: {decision.get("status")}')
    if decision['status'] != 'included':
        return 'not_included'
    # A resolved return can still await a replacement result (human relabel).
    if decision.get('human_review') is not None:
        return 'human_' + decision['human_review'].get('status', 'hold')
    if pending(decision.get('return_review')) or pending(group.get('return_review')):
        return 'pending_return'
    if body.get('media_missing') or body.get('source_changed'):
        return 'invalid_media'
    return None


def _extract_label_payload(row, include_cot=False):
    if row['num_frames'] < 1:
        raise ValueError(f'Invalid frame count for {row["id"]}')
    path = Path(row['label_path'])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row['label_sha256']:
        raise ValueError(f'Astra label changed: {path}')
    value = _loads(data)
    if value.get('trajectory_id') != row['id']:
        raise ValueError(f'Label trajectory identity mismatch: {path}')
    frames = value.get('frame_labels', [])
    if len(frames) != row['num_frames'] or [f.get('frame_index') for f in frames] != list(range(row['num_frames'])):
        raise ValueError(f'Incomplete or unordered frame labels: {path}')
    progress = [f.get('progress') for f in frames]
    if not all(isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and 0 <= p <= 1
               for p in progress):
        raise ValueError(f'Missing/invalid Astra progress: {path}')
    outcome = value.get('terminal_outcome', {}).get('label')
    if outcome not in VALID_OUTCOMES or outcome != row['outcome']:
        raise ValueError(f'Missing/inconsistent Astra terminal outcome: {path} ({outcome} vs {row["outcome"]})')
    ref_sha = value.get('reference_sha256')
    if not include_cot:
        return tuple(progress), ref_sha, None, len(data)

    id_to_idx = {}
    for f in frames:
        fid = f.get('frame_id')
        if fid is not None:
            id_to_idx[fid] = int(f['frame_index'])

    compact_frames = []
    for f in frames:
        obs = (f.get('observed_description') or '').strip()
        exp = (f.get('task_explanation') or '').strip()
        step = f.get('v4_step') or {}
        mem_in_items = step.get('inputs', {}).get('memory', {}).get('images', [])
        mem_in_ids = [m['frame_id'] if isinstance(m, dict) else m for m in mem_in_items]
        mem_in_indices = []
        for fid in mem_in_ids:
            if fid not in id_to_idx:
                raise ValueError(f'Unknown memory frame_id {fid} in {path}')
            mem_in_indices.append(id_to_idx[fid])
        mem_upd = step.get('targets', {}).get('memory_update', {}).get('images', {})
        adds = mem_upd.get('add', []) or []
        rems = mem_upd.get('remove', []) or []
        if adds and rems:
            mem_op = 2  # replace
        elif adds:
            mem_op = 1  # add
        elif rems:
            mem_op = 3  # remove_only
        else:
            mem_op = 0  # keep
        drop_slots = []
        for r in rems:
            rid = r['frame_id'] if isinstance(r, dict) else r
            if rid not in mem_in_ids:
                raise ValueError(f'Remove frame_id {rid} absent from input memory {mem_in_ids} in {path}')
            slot = mem_in_ids.index(rid)
            if slot not in drop_slots:
                drop_slots.append(slot)
        drop_slots.sort()
        add_reason = ' '.join(
            (a.get('reason') or '').strip() for a in adds if isinstance(a, dict) and (a.get('reason') or '').strip()
        )
        rem_reason = ' '.join(
            (r.get('reason') or '').strip() for r in rems if isinstance(r, dict) and (r.get('reason') or '').strip()
        )
        compact_frames.append([obs, exp, mem_in_indices, mem_op, drop_slots, add_reason, rem_reason])
    blob = zlib.compress(_dumps_bytes(compact_frames), level=1)
    return tuple(progress), ref_sha, blob, len(data)


def read_label(row):
    progress, ref_sha, _, _ = _extract_label_payload(row, include_cot=False)
    return progress, ref_sha


def _worker_parse_label(args):
    row, include_cot = args
    progress, ref_sha, blob, file_size = _extract_label_payload(row, include_cot=include_cot)
    return row['id'], row['label_path'], file_size, row['label_sha256'], row['outcome'], ref_sha, list(progress), blob


def _read_instruction_bank(ref_path):
    p = Path(ref_path)
    if not p.is_file():
        return ref_path, None
    data = _loads(p.read_bytes())
    task = data.get('task') or {}
    ann = data.get('annotation') or task.get('annotation') or {}
    original = (task.get('instruction') or '').strip()
    bank = []
    if original:
        bank.append(original)
    variants = ann.get('instruction_variants') or {}
    for kind in ('paraphrases', 'detailed', 'simplified'):
        for text in variants.get(kind) or ():
            text = (text or '').strip()
            if text and text not in bank:
                bank.append(text)
    return ref_path, bank if bank else None


def selection_config(cfg):
    return {key: OmegaConf.to_container(cfg[key], resolve=True) if OmegaConf.is_config(cfg[key]) else cfg[key]
            for key in ('dataset_mix', 'exclude_sources', 'validation_fraction', 'split_seed',
                        'max_trajectories_per_source')}


def _ensure_cot_cache_table(conn):
    conn.execute('''
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS trajectories(
            tid TEXT PRIMARY KEY,
            label_path TEXT NOT NULL,
            file_size INTEGER NOT NULL,
            label_sha256 TEXT NOT NULL,
            outcome TEXT NOT NULL,
            reference_sha256 TEXT,
            progress_json TEXT NOT NULL,
            frames_blob BLOB NOT NULL
        );
    ''')


def _populate_and_validate_labels(rows, cot_enabled, cache_path=None):
    """Validate every selected final.json and populate compact CoT SQLite cache in parallel."""
    cached = {}
    if cot_enabled and cache_path is not None:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(cache_path)) as conn:
            _ensure_cot_cache_table(conn)
            for tid, lpath, fsize, sha, outcome, ref_sha, prog_json in conn.execute(
                'SELECT tid, label_path, file_size, label_sha256, outcome, reference_sha256, progress_json FROM trajectories'
            ):
                cached[tid] = (lpath, fsize, sha, outcome, ref_sha, prog_json)

    to_parse = []
    progress_by_tid = {}
    ref_sha_by_tid = {}
    for row in rows:
        hit = cached.get(row['id'])
        lpath = row['label_path']
        if (hit is not None and hit[0] == lpath and hit[2] == row['label_sha256']
                and hit[3] == row['outcome'] and os.path.isfile(lpath) and os.path.getsize(lpath) == hit[1]):
            progress_by_tid[row['id']] = json.loads(hit[5])
            ref_sha_by_tid[row['id']] = hit[4]
        else:
            to_parse.append((row, cot_enabled))

    if to_parse:
        workers = min(48, max(1, os.cpu_count() or 8), len(to_parse))
        if workers > 1 and len(to_parse) >= 16:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                parsed = list(ex.map(_worker_parse_label, to_parse, chunksize=max(1, len(to_parse) // (workers * 4))))
        else:
            parsed = [_worker_parse_label(item) for item in to_parse]

        if cot_enabled and cache_path is not None:
            with sqlite3.connect(str(cache_path)) as conn:
                _ensure_cot_cache_table(conn)
                conn.execute('INSERT OR REPLACE INTO meta VALUES(?,?)', ('version', COT_CACHE_VERSION))
                conn.executemany(
                    'INSERT OR REPLACE INTO trajectories(tid, label_path, file_size, label_sha256, outcome, reference_sha256, progress_json, frames_blob) '
                    'VALUES(?,?,?,?,?,?,?,?)',
                    [(tid, lpath, fsize, sha, outcome, ref_sha, json.dumps(prog, separators=(',', ':')), sqlite3.Binary(blob))
                     for tid, lpath, fsize, sha, outcome, ref_sha, prog, blob in parsed],
                )
                conn.commit()
        for tid, _lpath, _fsize, _sha, _outcome, ref_sha, prog, _blob in parsed:
            progress_by_tid[tid] = prog
            ref_sha_by_tid[tid] = ref_sha

    for row in rows:
        row['progress'] = progress_by_tid[row['id']]
        row['reference_sha256'] = ref_sha_by_tid[row['id']]


def freeze_manifest(cfg, destination):
    """Capture one backup generation; publish only after every selected label validates."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Refusing to replace a training manifest: {destination}')
    backup = Path(cfg.status_backup or (Path(cfg.labels_root) / '_platform/backups/latest.sqlite3'))
    if not backup.is_file():
        raise ValueError(f'Missing current-result/status backup: {backup}. Export it before training.')
    enabled = [key for key, active in cfg.dataset_mix.items() if active]
    cot_cfg = cfg.get('cot')
    cot_enabled = bool(cot_cfg and cot_cfg.enabled)
    rows, summaries, revisions = [], [], {}
    seen = set()
    # The producer atomically replaces latest.sqlite3; copying its open inode
    # gives one standalone backup, independent of subsequent annotation work.
    with tempfile.TemporaryDirectory(prefix='icl-astra-') as temp:
        snapshot = Path(temp) / 'snapshot.sqlite3'
        with backup.open('rb') as src, snapshot.open('wb') as dst:
            shutil.copyfileobj(src, dst)
        backup_sha = file_sha(snapshot)
        with sqlite3.connect(snapshot.as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
            conn.row_factory = sqlite3.Row
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            required = {'datasets', 'records', 'groups', 'results', 'workspace_hidden_groups'}
            if not required <= tables:
                raise ValueError(f'Incomplete status backup; missing tables: {sorted(required - tables)}')
            batch_created = {}
            has_batches = 'batches' in tables
            if has_batches:
                for r in conn.execute('SELECT id, body FROM batches'):
                    bd = _loads(r['body'])
                    batch_created[r['id']] = str(bd.get('created_at') or '')
            for ds in enabled:
                meta = conn.execute('SELECT revision FROM datasets WHERE id=?', (ds,)).fetchone()
                if meta is None:
                    raise ValueError(f'Configured dataset absent from status backup: {ds}')
                revisions[ds] = meta['revision']
                groups = {r['id']: _loads(r['body']) for r in conn.execute('SELECT id,body FROM groups WHERE ds=?', (ds,))}
                hidden = {r[0] for r in conn.execute('SELECT gid FROM workspace_hidden_groups WHERE ds=?', (ds,))}
                results = {}
                for r in conn.execute('SELECT tid,batch,body FROM results WHERE ds=?', (ds,)):
                    tid = r['tid']
                    batch = r['batch']
                    if tid in results:
                        if not has_batches:
                            raise ValueError(f'Ambiguous current result for {ds}/{tid}; export an explicit current result')
                        prev_batch = results[tid][0]
                        if (batch_created.get(batch, ''), batch) <= (batch_created.get(prev_batch, ''), prev_batch):
                            continue
                    results[tid] = (batch, _loads(r['body']))
                counts = Counter()
                for r in conn.execute('SELECT id,body,decision FROM records WHERE ds=? ORDER BY id', (ds,)):
                    counts['total'] += 1
                    tid = r['id']; body = _loads(r['body']); decision = _loads(r['decision'])
                    gid = decision.get('group_id')
                    if gid not in groups:
                        raise ValueError(f'Missing task group for {ds}/{tid}')
                    reason = exclusion_reason(body, decision, groups[gid], gid in hidden)
                    if reason:
                        counts[reason] += 1
                        continue
                    if tid not in results:
                        counts['no_completed_result'] += 1
                        continue
                    if body.get('source') in cfg.exclude_sources:
                        counts['excluded_source'] += 1
                        continue
                    batch, result = results[tid]
                    if not result.get('final_sha256') or not result.get('terminal'):
                        raise ValueError(f'Incomplete result metadata for {ds}/{tid}')
                    if tid in seen:
                        raise ValueError(f'Duplicate trajectory ID across enabled datasets: {tid}')
                    seen.add(tid)
                    if not body.get('_npz'):
                        raise ValueError(f'No NPZ media mapping for {ds}/{tid}; export the original media path')
                    media = remap_path(body['_npz'], cfg)
                    if not Path(media).is_file():
                        raise FileNotFoundError(f'Missing original media: {media}')
                    task = decision.get('instruction')
                    if not isinstance(task, str) or not task.strip():
                        raise ValueError(f'Missing task instruction for {ds}/{tid}')
                    ref_raw = result.get('reference')
                    ref_path = remap_path(ref_raw, cfg) if ref_raw else None
                    row = dict(
                        id=tid,
                        dataset_id=ds,
                        group_id=gid,
                        task=task,
                        subset_id=decision.get('subset_id'),
                        frames=media,
                        num_frames=int(body['num_frames']),
                        outcome=result['terminal'],
                        label_path=remap_path(result['final'], cfg),
                        label_sha256=result['final_sha256'],
                        reference_path=ref_path,
                        batch_id=batch,
                        source=body.get('source'),
                        split='validation' if validation_member(ds, tid, cfg.validation_fraction, cfg.split_seed) else 'train',
                    )
                    rows.append(row)
                    counts['valid_labels'] += 1
                summaries.append(dict(dataset=ds, **counts))

    # A cap is a deterministic metadata-only debug option, applied per split.
    cap = cfg.max_trajectories_per_source
    if cap is not None:
        counts = Counter(); limited = []
        for row in rows:
            key = (row['dataset_id'], row['split'])
            if counts[key] < cap:
                limited.append(row); counts[key] += 1
        rows = limited
    if not rows:
        raise ValueError('No valid completed Astra trajectories in the selected datasets')

    cache_path = None
    if cot_enabled:
        cache_dir = Path(cot_cfg.cache_dir)
        if not cache_dir.is_absolute():
            cache_dir = Path.cwd() / cache_dir
        cache_path = str(cache_dir / f'v2_cot_{backup_sha[:16]}_{COT_CACHE_VERSION}.sqlite3')

    _populate_and_validate_labels(rows, cot_enabled=cot_enabled, cache_path=cache_path)

    instruction_banks = {}
    if cot_enabled and cot_cfg.instruction_augment:
        unique_refs = sorted({row['reference_path'] for row in rows if row.get('reference_path')})
        if unique_refs:
            with ThreadPoolExecutor(max_workers=min(32, len(unique_refs))) as ex:
                for rp, bank in ex.map(_read_instruction_bank, unique_refs):
                    if bank:
                        instruction_banks[rp] = bank

    value = dict(
        schema=SCHEMA,
        created_at=datetime.now(timezone.utc).isoformat(),
        status_backup=str(backup),
        status_backup_sha256=backup_sha,
        cot_cache_path=cache_path,
        dataset_revisions=revisions,
        selection_config=selection_config(cfg),
        summary=summaries,
        instruction_banks=instruction_banks,
        records=rows,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: neither resume nor another rank can silently replace it.
    with destination.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return value


class AstraTrajectoryStore:
    def __init__(self, cfg, manifest):
        from .targets import has_valid_icl
        value = _loads(Path(manifest).read_bytes())
        if value.get('schema') not in (SCHEMA, LEGACY_SCHEMA) or value['selection_config'] != selection_config(cfg):
            raise ValueError('Training membership manifest schema/selection configuration mismatch')
        self.manifest_sha256 = file_sha(manifest)
        self.summary = value['summary']
        self.cot_cache_path = value.get('cot_cache_path')
        self.instruction_banks = value.get('instruction_banks') or {}
        self.datasets = defaultdict(list)
        self.indices = {'train': defaultdict(list), 'validation': defaultdict(list)}
        self.task_rows = {'train': defaultdict(list), 'validation': defaultdict(list)}
        self.sampling_summary = Counter()
        self._conn = None
        self._pid = None
        self._frame_cache = {}
        seen = set()
        for item in value['records']:
            row = dict(item)
            if row['id'] in seen:
                raise ValueError(f'Duplicate ID in membership manifest: {row["id"]}')
            seen.add(row['id'])
            if not cfg.dataset_mix.get(row['dataset_id'], False) or row['split'] not in self.indices:
                raise ValueError('Invalid dataset/split in membership manifest')
            if 'progress' in row and row['progress'] is not None:
                row['progress'] = tuple(float(p) for p in row['progress'])
            else:
                row['progress'], _ = read_label(row)
            if not Path(row['frames']).is_file():
                raise FileNotFoundError(row['frames'])
            ds, split = row['dataset_id'], row['split']
            index = len(self.datasets[ds]); self.datasets[ds].append(row)
            self.task_rows[split][(ds, row['group_id'])].append(index)
            self.sampling_summary[f'{split}_current_trajectories'] += 1
            if row['outcome'] in ('success', 'suboptimal') and has_valid_icl(
                    row['progress'], cfg.min_keyframes, cfg.plateau_policy, cfg.plateau_threshold):
                self.indices[split][ds].append(index)
                self.sampling_summary[f'{split}_icl_trajectories'] += 1
        # defaultdicts are converted for stable multiprocessing serialization.
        self.datasets = dict(self.datasets)
        self.indices = {s: dict(v) for s, v in self.indices.items()}
        self.task_rows = {s: dict(v) for s, v in self.task_rows.items()}
        for split in self.indices:
            usable_tasks = {(ds, self.datasets[ds][i]['group_id']) for ds, indices in self.indices[split].items() for i in indices}
            self.sampling_summary[f'{split}_tasks_without_icl'] = len(set(self.task_rows[split]) - usable_tasks)
            self.sampling_summary[f'{split}_usable_current_trajectories'] = sum(
                len(pool) for task, pool in self.task_rows[split].items() if task in usable_tasks)
        if not self.indices['train']:
            raise ValueError('No successful/suboptimal Astra training trajectory can supply a valid ICL')

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_conn'] = None
        state['_pid'] = None
        state['_frame_cache'] = {}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._conn = None
        self._pid = None
        self._frame_cache = {}

    def _get_conn(self):
        pid = os.getpid()
        if self._conn is None or self._pid != pid:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
            if not self.cot_cache_path or not Path(self.cot_cache_path).is_file():
                raise FileNotFoundError(f'Missing V2 CoT SQLite cache: {self.cot_cache_path}')
            uri = Path(self.cot_cache_path).as_uri() + '?mode=ro&immutable=1'
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self._pid = pid
            self._frame_cache = {}
        return self._conn

    def get_cot_frames(self, tid):
        """Return list of [obs, exp, mem_in, mem_op, drop_slots, add_reason, rem_reason] per frame."""
        cached = self._frame_cache.get(tid)
        if cached is not None:
            return cached
        row = self._get_conn().execute('SELECT frames_blob FROM trajectories WHERE tid=?', (tid,)).fetchone()
        if row is None:
            raise KeyError(f'Trajectory {tid} missing from V2 CoT cache {self.cot_cache_path}')
        frames = _loads(zlib.decompress(row[0]))
        if len(self._frame_cache) >= 1024:
            self._frame_cache.clear()
        self._frame_cache[tid] = frames
        return frames

    def get_instructions(self, row):
        ref_path = row.get('reference_path')
        if ref_path and ref_path in self.instruction_banks:
            return self.instruction_banks[ref_path]
        return [row['task']]

    def save_summary(self, output):
        Path(output).write_text(json.dumps(dict(datasets=self.summary, sampling=self.sampling_summary,
                                                manifest_sha256=self.manifest_sha256,
                                                instruction_banks_count=len(self.instruction_banks)),
                                           ensure_ascii=False, indent=2) + '\n')


def prepare_manifest(cfg, output, resume=None):
    """Run on global rank zero; other ranks read this exact published file."""
    target = Path(output) / 'training_manifest.json'
    source = Path(resume) / 'training_manifest.json' if resume else (Path(cfg.manifest) if cfg.manifest else None)
    if source is not None:
        if not source.is_file():
            raise ValueError(f'Missing frozen membership manifest: {source}; cannot rescan on resume')
        if target.exists():
            if file_sha(target) != file_sha(source):
                raise ValueError('Run and checkpoint membership manifests differ')
        elif source.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    elif target.exists():
        raise FileExistsError(f'Existing manifest requires explicit reuse: {target}')
    else:
        freeze_manifest(cfg, target)
    if resume:
        state = json.loads((Path(resume) / 'icl_state.json').read_text())
        if state.get('manifest_sha256') != file_sha(target):
            raise ValueError('Checkpoint membership manifest checksum mismatch')
    return target


def main():
    import argparse
    from .config import SUPPORTED_MODELS, load_config
    parser = argparse.ArgumentParser(description='Freeze Astra membership without loading images or models')
    parser.add_argument('--model', choices=list(SUPPORTED_MODELS), required=True)
    parser.add_argument('--output', required=True, help='New manifest path (never overwrites)')
    args, overrides = parser.parse_known_args()
    cfg = load_config(args.model, overrides)
    freeze_manifest(cfg.data, args.output)
    store = AstraTrajectoryStore(cfg.data, args.output)
    print(json.dumps(dict(manifest=args.output, sha256=store.manifest_sha256,
                          cot_cache=store.cot_cache_path,
                          instruction_banks=len(store.instruction_banks),
                          datasets=store.summary, sampling=store.sampling_summary), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
