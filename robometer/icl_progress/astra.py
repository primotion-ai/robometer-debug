"""Read-only Progress Studio ingestion and immutable training membership manifests.

Only the consistent on-disk SQLite backup is read, never the live website DB.
No website modules are imported and no dataset files are written.
"""
import hashlib
import json
import math
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from omegaconf import OmegaConf

from .data import validation_member


SCHEMA = 'icl_astra_membership_v1'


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


def read_label(row):
    if row['num_frames'] < 1:
        raise ValueError(f'Invalid frame count for {row["id"]}')
    path = Path(row['label_path'])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row['label_sha256']:
        raise ValueError(f'Astra label changed: {path}')
    value = json.loads(data)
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
    if outcome not in ('success', 'suboptimal', 'failure') or outcome != row['outcome']:
        raise ValueError(f'Missing/inconsistent Astra terminal outcome: {path}')
    return tuple(progress), value.get('reference_sha256')


def selection_config(cfg):
    return {key: OmegaConf.to_container(cfg[key], resolve=True) if OmegaConf.is_config(cfg[key]) else cfg[key]
            for key in ('dataset_mix', 'exclude_sources', 'validation_fraction', 'split_seed',
                        'max_trajectories_per_source')}


def freeze_manifest(cfg, destination):
    """Capture one backup generation; publish only after every selected label validates."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f'Refusing to replace a training manifest: {destination}')
    backup = Path(cfg.status_backup or (Path(cfg.labels_root) / '_platform/backups/latest.sqlite3'))
    if not backup.is_file():
        raise ValueError(f'Missing current-result/status backup: {backup}. Export it before training.')
    enabled = [key for key, active in cfg.dataset_mix.items() if active]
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
            for ds in enabled:
                meta = conn.execute('SELECT revision FROM datasets WHERE id=?', (ds,)).fetchone()
                if meta is None:
                    raise ValueError(f'Configured dataset absent from status backup: {ds}')
                revisions[ds] = meta['revision']
                groups = {r['id']: json.loads(r['body']) for r in conn.execute('SELECT id,body FROM groups WHERE ds=?', (ds,))}
                hidden = {r[0] for r in conn.execute('SELECT gid FROM workspace_hidden_groups WHERE ds=?', (ds,))}
                results = {}
                for r in conn.execute('SELECT tid,batch,body FROM results WHERE ds=?', (ds,)):
                    if r['tid'] in results:
                        raise ValueError(f'Ambiguous current result for {ds}/{r["tid"]}; export an explicit current result')
                    results[r['tid']] = (r['batch'], json.loads(r['body']))
                counts = Counter()
                for r in conn.execute('SELECT id,body,decision FROM records WHERE ds=? ORDER BY id', (ds,)):
                    counts['total'] += 1
                    tid = r['id']; body = json.loads(r['body']); decision = json.loads(r['decision'])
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
                    row = dict(id=tid, dataset_id=ds, group_id=gid, task=task,
                               subset_id=decision.get('subset_id'), frames=media,
                               num_frames=int(body['num_frames']), outcome=result['terminal'],
                               label_path=remap_path(result['final'], cfg), label_sha256=result['final_sha256'],
                               batch_id=batch, source=body.get('source'),
                               split='validation' if validation_member(ds, tid, cfg.validation_fraction, cfg.split_seed) else 'train')
                    _, ref_sha = read_label(row)
                    row['reference_sha256'] = ref_sha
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
    value = dict(schema=SCHEMA, created_at=datetime.now(timezone.utc).isoformat(),
                 status_backup=str(backup), status_backup_sha256=backup_sha,
                 dataset_revisions=revisions, selection_config=selection_config(cfg), summary=summaries, records=rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation: neither resume nor another rank can silently replace it.
    with destination.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')
    return value


class AstraTrajectoryStore:
    def __init__(self, cfg, manifest):
        from .targets import has_valid_icl
        value = json.loads(Path(manifest).read_text())
        if value.get('schema') != SCHEMA or value['selection_config'] != selection_config(cfg):
            raise ValueError('Training membership manifest schema/selection configuration mismatch')
        self.manifest_sha256 = file_sha(manifest)
        self.summary = value['summary']
        self.datasets = defaultdict(list)
        self.indices = {'train': defaultdict(list), 'validation': defaultdict(list)}
        self.task_rows = {'train': defaultdict(list), 'validation': defaultdict(list)}
        self.sampling_summary = Counter()
        seen = set()
        for item in value['records']:
            row = dict(item)
            if row['id'] in seen:
                raise ValueError(f'Duplicate ID in membership manifest: {row["id"]}')
            seen.add(row['id'])
            if not cfg.dataset_mix.get(row['dataset_id'], False) or row['split'] not in self.indices:
                raise ValueError('Invalid dataset/split in membership manifest')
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

    def save_summary(self, output):
        Path(output).write_text(json.dumps(dict(datasets=self.summary, sampling=self.sampling_summary,
                                               manifest_sha256=self.manifest_sha256), ensure_ascii=False, indent=2) + '\n')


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
    from .config import load_config
    parser = argparse.ArgumentParser(description='Freeze Astra membership without loading images or models')
    parser.add_argument('--model', choices=['4b', '27b', '27b_lora'], required=True)
    parser.add_argument('--output', required=True, help='New manifest path (never overwrites)')
    args, overrides = parser.parse_known_args()
    cfg = load_config(args.model, overrides)
    freeze_manifest(cfg.data, args.output)
    store = AstraTrajectoryStore(cfg.data, args.output)
    print(json.dumps(dict(manifest=args.output, sha256=store.manifest_sha256,
                          datasets=store.summary, sampling=store.sampling_summary), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
