"""Build a reproducible Robometer cache from official RoboFAC QA and videos.

Default: read-only plan. --apply builds in a sibling staging directory, validates
every asset, then publishes the new directory without replacing an existing set.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import tempfile
import uuid

import av
from datasets import Dataset, Features, Value, load_from_disk
import numpy as np
import torch
from PIL import Image

from dataset_process.merge_libero import make_indices


MODELS = {
    'video': ('facebook/dinov2-base', 'f9e44c814b77203eaa57a6bdbbd535f21ede1415'),
    'text': ('sentence-transformers/all-MiniLM-L12-v2', 'a50ef00143b4d5391434df20ae11632588ac25be'),
}
SPATIAL_RESIZE = {'from': [1024, 1024], 'to': [512, 512], 'filter': 'BOX'}
REAL_FAMILIES = {
    'so100_insert_cylinder_error': 'InsertCylinder',
    'so100_pick_cube_in_box_error': 'PickCubeInBox',
    'so100_pull_cube_by_tool_error': 'PullCubeByTool',
    'so100_pull_cube_error': 'PullCube',
    'so100_push_cube_error': 'PushCube',
    'so100_stack_cube_error': 'StackCube',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def task_identity(domain, family, instruction):
    key = json.dumps([domain, family, instruction], ensure_ascii=False)
    return 'robofac_task_' + hashlib.sha256(key.encode()).hexdigest()[:20]


def inventory(root):
    videos = sorted(p for d in ('realworld_data', 'simulation_data') for p in (root / d).rglob('*.mp4'))
    by_name = defaultdict(list)
    for p in videos:
        by_name[p.name].append(p)

    def resolve(value, domain):
        direct = root / domain / value
        if direct.is_file():
            return direct
        if value.startswith('dataset_success_cleaned/'):
            mapped = root / domain / 'success_data' / value.removeprefix('dataset_success_cleaned/')
            if mapped.is_file():
                return mapped
        candidates = by_name[Path(value).name]
        if len(candidates) == 1 and candidates[0].relative_to(root).parts[0] == domain:
            return candidates[0]
        raise ValueError(f'Cannot unambiguously resolve {domain}/{value}')

    labels, instructions, evidence = defaultdict(set), defaultdict(set), defaultdict(list)
    files = sorted((root / 'test_qa_realworld').glob('*.json')) + sorted((root / 'test_qa_sim').glob('*.json'))
    for f in files:
        domain = 'realworld_data' if f.parent.name == 'test_qa_realworld' else 'simulation_data'
        for key, row in json.loads(f.read_text()).items():
            p = resolve(row['video'], domain)
            for kind in ('Failure detection', 'Task identification'):
                for answer in row.get('annos', {}).get(kind, []):
                    if answer['from'] != 'assistant':
                        continue
                    value = answer['value'].strip()
                    (labels if kind == 'Failure detection' else instructions)[p].add(value)
                    evidence[p].append(dict(file=str(f.relative_to(root)), record_id=key, kind=kind, value=value))
    f = root / 'training_qa.json'
    files.append(f)
    for i, row in enumerate(json.loads(f.read_text())):
        p = resolve(row['video'], 'simulation_data')
        question = row['conversations'][0]['value'].lower()
        answer = row['conversations'][-1]['value'].strip()
        kind = None
        if answer in ('Yes.', 'No.'):
            if not ('success' in question or 'completed' in question):
                raise ValueError(f'Unexpected binary QA question: {question}')
            labels[p].add(answer)
            kind = 'Failure detection'
        elif any(s in question for s in ('what task', 'what is the robot doing', 'identify the task',
                                         'identify what task', 'describe the task')):
            instructions[p].add(answer)
            kind = 'Task identification'
        if kind:
            evidence[p].append(dict(file=f.name, row_index=i, record_id=row['id'], kind=kind, value=answer))
    records = []
    for p in videos:
        if len(labels[p]) != 1 or not labels[p] <= {'Yes.', 'No.'} or len(instructions[p]) != 1:
            raise ValueError(f'Missing/conflicting QA: {p}: {labels[p]}, {instructions[p]}')
        parts = p.relative_to(root).parts
        domain = 'realworld' if parts[0] == 'realworld_data' else 'simulation'
        variant = parts[2] if parts[1] == 'success_data' else parts[1]
        family = REAL_FAMILIES[variant] if domain == 'realworld' else variant.split('-')[0]
        family = {'Rotation': 'SpinStack', 'Rotation2': 'SpinPullStack'}.get(family, family)
        instruction = next(iter(instructions[p]))
        records.append(dict(source_video=str(p.relative_to(root)), domain=domain, task_family=family,
                            source_variant=variant, instruction=instruction,
                            task_id=task_identity(domain, family, instruction),
                            success=next(iter(labels[p])) == 'Yes.',
                            camera='above' if 'observation.images.above' in parts else
                                   'rightfront' if 'observation.images.rightfront' in parts else 'simulation',
                            source_episode_id=p.stem, qa_evidence=evidence[p]))
    return records, {str(f.relative_to(root)): sha(f) for f in files}


def select(records, seed):
    groups = defaultdict(list)
    for r in records:
        if r['task_family'] == 'ToolsTask' or (r['domain'] == 'realworld' and r['camera'] != 'above'):
            continue
        groups[r['task_id']].append(r)
    selected, tasks = [], []
    for tid, group in sorted(groups.items()):
        exemplar = group[0]
        pools = {s: sorted((r for r in group if r['success'] == s), key=lambda r: r['source_video']) for s in (True, False)}
        real = exemplar['domain'] == 'realworld'
        eligible = len(pools[True]) >= 5 and len(pools[False]) >= 15 if real else len(pools[True]) > 2 and len(pools[False]) > 4
        if real and not eligible:
            raise ValueError(f'Real-world task lacks required quota: {tid}')
        task = {k: exemplar[k] for k in ('task_id', 'domain', 'task_family', 'instruction')}
        task.update(available_success=len(pools[True]), available_failure=len(pools[False]), eligible=eligible,
                    selected_success=(5 if real else 2) if eligible else 0,
                    selected_failure=(15 if real else 3) if eligible else 0)
        tasks.append(task)
        if not eligible:
            continue
        rng = random.Random(f'{seed}:{tid}')
        for success, n in ((True, 5 if real else 2), (False, 15 if real else 3)):
            for source in sorted(rng.sample(pools[success], n), key=lambda r: r['source_video']):
                r = dict(source)
                r['id'] = str(uuid.uuid5(uuid.NAMESPACE_URL, 'MINT-SJTU/RoboFAC-dataset/' + r['source_video']))
                selected.append(r)
    return selected, tasks


def resize_frames(frames):
    if list(frames.shape[1:3]) != SPATIAL_RESIZE['from']:
        return frames
    size = tuple(SPATIAL_RESIZE['to'])
    return np.stack([np.asarray(Image.fromarray(frame).resize(size, Image.Resampling.BOX)) for frame in frames])


def extract(source_root, stage, record):
    path = source_root / record['source_video']
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        total = stream.frames
        if total < 32:
            raise ValueError(f'Video has fewer than 32 frames or unknown length: {path}')
        indices = np.rint(np.linspace(0, total - 1, 32)).astype(np.int64)
        chosen = set(indices.tolist())
        frames, times, decoded = [], [], 0
        for i, frame in enumerate(container.decode(stream)):
            decoded += 1
            if i in chosen:
                frames.append(frame.to_ndarray(format='rgb24'))
                times.append(frame.time)
        if decoded != total or len(frames) != 32:
            raise ValueError(f'Video header/decode mismatch: {path}: {total}/{decoded}/{len(frames)}')
        frames = resize_frames(np.stack(frames))
    out = stage / 'frames' / f"trajectory_{record['id']}.npz"
    np.savez_compressed(out, frames=frames, shape=frames.shape, num_frames=32)
    return dict(record, source_video_sha256=sha(path), source_num_frames=total,
                sampled_frame_indices=indices.tolist(), sampled_timestamps_seconds=times,
                frames_shape=list(frames.shape), frames_sha256=sha(out))


def embed(stage, selected, device):
    from transformers import AutoImageProcessor, AutoModel
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(8)
    vid, rev = MODELS['video']
    processor = AutoImageProcessor.from_pretrained(vid, revision=rev, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(vid, revision=rev, local_files_only=True).eval().to(device)
    text_id, text_rev = MODELS['text']
    sentence = SentenceTransformer(text_id, revision=text_rev, local_files_only=True, device=device)
    texts = sorted({r['instruction'] for r in selected})
    vectors = sentence.encode(texts, convert_to_tensor=True, batch_size=32, show_progress_bar=False).float().cpu()
    text_vectors = dict(zip(texts, vectors))
    rows = []
    for i, record in enumerate(selected):
        uid = record['id']
        with np.load(stage / 'frames' / f'trajectory_{uid}.npz', allow_pickle=False) as z:
            frames = z['frames']
        with torch.inference_mode():
            inputs = processor(images=list(frames), return_tensors='pt').to(device)
            with torch.autocast('cuda', enabled=device.startswith('cuda')):
                video = model(**inputs).pooler_output.float().cpu()
        text = text_vectors[record['instruction']].clone()
        filename = f'trajectory_{i:06d}_{uid}_embeddings.pt'
        torch.save(dict(video_embeddings=video, text_embedding=text, video_shape=video.shape, text_shape=text.shape), stage / 'embeddings' / filename)
        record['embeddings_sha256'] = sha(stage / 'embeddings' / filename)
        rows.append(dict(id=uid, task=record['instruction'], lang_vector=text.tolist(), data_source='RoboFAC',
                         frames=f'./processed_datasets/RoboFAC/frames/trajectory_{uid}.npz', is_robot=True,
                         quality_label='successful' if record['success'] else 'failure', partial_success=None,
                         frames_path=str(Path(record['source_root']) / record['source_video']),
                         frames_shape=record['frames_shape'], num_frames=32, frames_processed=True,
                         embeddings_path=f'./processed_datasets/RoboFAC/embeddings/{filename}',
                         video_embedding_shape=list(video.shape), text_embedding_shape=list(text.shape),
                         task_id=record['task_id'], domain=record['domain'], task_family=record['task_family']))
        if (i + 1) % 20 == 0 or i + 1 == len(selected):
            print(f'Embeddings {i + 1}/{len(selected)}', flush=True)
    return rows


def validate(folder, expected_rows, selected):
    rows = load_from_disk(str(folder / 'processed_dataset')).to_list()
    if rows != expected_rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Saved Arrow mismatch or duplicate IDs')
    if json.loads((folder / 'index_mappings.json').read_text()) != make_indices(rows):
        raise ValueError('Saved indices do not match rows')
    by_task = defaultdict(list)
    for i, row in enumerate(rows):
        by_task[row['task_id']].append(i)
    if json.loads((folder / 'task_id_indices.json').read_text()) != dict(by_task):
        raise ValueError('Task ID indices do not match rows')
    for indices in by_task.values():
        group = [rows[i] for i in indices]
        expected = {'successful': 5, 'failure': 15} if group[0]['domain'] == 'realworld' else {'successful': 2, 'failure': 3}
        if Counter(r['quality_label'] for r in group) != expected:
            raise ValueError('Per-task quota mismatch')
    for row, rec in zip(rows, selected):
        with np.load(folder / 'frames' / Path(row['frames']).name, allow_pickle=False) as z:
            a = z['frames']
            if a.dtype != np.uint8 or list(a.shape) != row['frames_shape'] or a.shape[0] != 32 or a.shape[-1] != 3:
                raise ValueError('Frame shape/type mismatch')
            if z['shape'].tolist() != list(a.shape) or z['num_frames'].item() != 32:
                raise ValueError('NPZ metadata mismatch')
        emb = torch.load(folder / 'embeddings' / Path(row['embeddings_path']).name, weights_only=True, map_location='cpu')
        if list(emb['video_embeddings'].shape) != [32, 768] or list(emb['text_embedding'].shape) != [384]:
            raise ValueError('Embedding shape mismatch')
        if list(emb['video_shape']) != row['video_embedding_shape'] or list(emb['text_shape']) != row['text_embedding_shape']:
            raise ValueError('Embedding metadata mismatch')
        if not torch.isfinite(emb['video_embeddings']).all() or not torch.isfinite(emb['text_embedding']).all():
            raise ValueError('Nonfinite embeddings')
        if not np.array_equal(np.array(row['lang_vector'], dtype=np.float32), emb['text_embedding'].numpy()):
            raise ValueError('Text vector mismatch')
        for field, directory, digest in [('frames', 'frames', 'frames_sha256'), ('embeddings_path', 'embeddings', 'embeddings_sha256')]:
            if sha(folder / directory / Path(row[field]).name) != rec[digest]:
                raise ValueError('Asset checksum mismatch')
        if sha(Path(rec['source_root']) / rec['source_video']) != rec['source_video_sha256']:
            raise ValueError('Source video changed during conversion')


def convert(args):
    root, output = args.source.resolve(), args.output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Refusing to replace {output}')
    records, qa_hashes = inventory(root)
    selected, tasks = select(records, args.seed)
    summary = dict(total_trajectories=len(selected), successful=sum(r['success'] for r in selected),
                   failure=sum(not r['success'] for r in selected), tasks=sum(t['eligible'] for t in tasks),
                   realworld=sum(r['domain'] == 'realworld' for r in selected),
                   simulation=sum(r['domain'] == 'simulation' for r in selected))
    print(json.dumps(summary), flush=True)
    if summary != dict(total_trajectories=340, successful=118, failure=222, tasks=50, realworld=120, simulation=220):
        raise ValueError('Source inventory differs from the approved 340-trajectory plan')
    if len({r['source_video'] for r in selected}) != 340:
        raise ValueError('Duplicate selected source video')
    if not args.apply:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.RoboFAC-build-', dir=output.parent))
    print(f'Staging: {stage}', flush=True)
    for sub in ('frames', 'embeddings'):
        (stage / sub).mkdir()
    config = dict(seed=args.seed, frame_count=32, frame_sampling='rint(linspace(0,N-1,32)); inclusive endpoints',
                  spatial_resize=SPATIAL_RESIZE, color='RGB', realworld_camera='above',
                  realworld_quota=dict(success=5, failure=15), simulation_quota=dict(success=2, failure=3),
                  simulation_eligibility='success > 2 and failure > 4', excluded_family='ToolsTask',
                  grouping='domain + canonical family + exact official QA instruction',
                  label_source='official QA Failure detection; Yes.=successful, No.=failure',
                  encoders={k: dict(model_id=v[0], revision=v[1]) for k, v in MODELS.items()})
    write(stage / 'selection_config.json', config)
    write(stage / 'tasks.json', tasks)
    write(stage / 'source_qa_checksums.json', qa_hashes)
    shutil.copy2(__file__, stage / 'conversion_script.py')
    try:
        extracted = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, rec in enumerate(pool.map(lambda r: extract(root, stage, r), selected)):
                rec['source_root'] = str(root)
                extracted.append(rec)
                if (i + 1) % 20 == 0 or i + 1 == len(selected):
                    print(f'Extracted {i + 1}/{len(selected)}', flush=True)
        rows = embed(stage, extracted, args.device)
        template = load_from_disk(str(args.schema_template / 'processed_dataset')).features
        features = Features({**template, **{k: Value('string') for k in ('task_id', 'domain', 'task_family')}})
        Dataset.from_list(rows, features=features).save_to_disk(str(stage / 'processed_dataset'))
        write(stage / 'index_mappings.json', make_indices(rows))
        task_indices = defaultdict(list)
        for i, r in enumerate(rows):
            task_indices[r['task_id']].append(i)
        write(stage / 'task_id_indices.json', dict(task_indices))
        config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        write(stage / 'dataset_info.json', dict(dataset_path='MINT-SJTU/RoboFAC-dataset', subset='RoboFAC',
              cache_timestamp=datetime.now(timezone.utc).isoformat(), config_hash=config_hash,
              source_root=str(root), source_revision=json.loads((root / '.download/COMPLETE.json').read_text())['revision'],
              selection_config='selection_config.json', trajectory_manifest='trajectory_manifest.json', **summary))
        write(stage / 'trajectory_manifest.json', extracted)
        (stage / 'README.md').write_text(
            '# RoboFAC Robometer cache\n\n'
            '340 trajectories: real-world 6 tasks x (5 successful + 15 failure), '
            'simulation 44 tasks x (2 successful + 3 failure). Real-world uses above only.\n\n'
            'Official QA supplies binary outcome and original task instruction. Every source video '
            'is decoded into 32 uniformly spaced RGB frames including both endpoints. '
            '1024×1024 frames are resized to 512×512 with the BOX filter. '
            'Source MP4 files are retained in the original RoboFAC dataset.\n\n'
            'Use task_id / task_id_indices.json to distinguish real-world and simulation tasks with '
            'identical instructions. The standard index_mappings.json retains the existing Robometer '
            'instruction-based index convention. tasks.json includes both eligible and excluded tasks.\n\n'
            'selection_config.json pins the seed, sampling rules and encoder revisions. '
            'trajectory_manifest.json records original paths, QA evidence, frame indices, timestamps '
            'and checksums. lang_vector is the same MiniLM vector as text_embedding. '
            'All NPZ and embedding files are actual files; no symlinks.\n')
        validate(stage, rows, extracted)
        # Do not publish if any source metadata changed during the conversion.
        if any(sha(root / p) != digest for p, digest in qa_hashes.items()):
            raise ValueError('Source QA changed during conversion')
        write(stage / 'validation.json', dict(status='passed', checked_trajectories=340, checked_frames=10880,
              unique_task_ids=50, unique_instruction_strings=len({r['task'] for r in rows}),
              validated=['Arrow round trip', 'NPZ schema', 'all asset checksums', 'embedding shape and finiteness',
                         'standard indices', 'unique IDs', 'quotas', 'source QA stability']))
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
        print(f'COMPLETE: {output}', flush=True)
    except BaseException as exc:
        write(stage / 'FAILED.json', dict(error=repr(exc)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('/mnt/dataset/RoboFAC-dataset'))
    parser.add_argument('--output', type=Path, default=Path('/mnt/dataset/robometer-1m/RoboFAC'))
    parser.add_argument('--schema-template', type=Path, default=Path('/mnt/dataset/robometer-1m/aliangdw_usc_franka_policy_ranking_usc_franka_policy_ranking'))
    parser.add_argument('--seed', type=int, default=20261106)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--apply', action='store_true')
    convert(parser.parse_args())
