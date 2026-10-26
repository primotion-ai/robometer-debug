#!/usr/bin/env python3
"""Merge cached LIBERO trajectories by exact instruction, retaining tasks with success.

Creates one Robometer-compatible cache per retained task.
Only metadata is rewritten. Frames/embeddings are symlinked by default or copied
with --asset-mode copy. Input caches and quality labels are never modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from datasets import Dataset, Features, Value, disable_progress_bars

SUITES = ('10', '90', 'goal', 'object', 'spatial')
SUCCESS = {'successful', 'optimal'}
NEGATIVE = {'failure', 'failed', 'suboptimal'}


def source_keys(suites):
    for suite in suites:
        yield f'abraranwar_libero_rfm_libero256_{suite}', suite
        yield f'ykorkmaz_libero_failure_rfm_libero_{suite}_failure', suite


def task_key(task):
    return 'libero_task_' + hashlib.sha256(task.encode()).hexdigest()[:16]


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        if not isinstance(row['task'], str) or not row['task'].strip():
            raise ValueError('Empty or invalid task instruction')
        if row['quality_label'] not in SUCCESS | NEGATIVE:
            raise ValueError(f"Unsupported quality label: {row['quality_label']!r}")
        groups[row['task']].append(row)
    kept, excluded = {}, {}
    for task in sorted(groups):
        dest = kept if any(r['quality_label'] in SUCCESS for r in groups[task]) else excluded
        dest[task] = groups[task]
    return kept, excluded


def make_indices(rows):
    idx = {k: {} for k in ('optimal_by_task', 'suboptimal_by_task', 'quality_indices',
                           'task_indices', 'source_indices', 'partial_success_indices')}
    idx.update(robot_trajectories=[], human_trajectories=[])
    for i, row in enumerate(rows):
        task, quality = row['task'], row['quality_label']
        idx['robot_trajectories' if row['is_robot'] else 'human_trajectories'].append(i)
        for key, value in [('quality_indices', quality), ('task_indices', task),
                           ('source_indices', row['data_source'])]:
            idx[key].setdefault(value, []).append(i)
        idx['optimal_by_task'].setdefault(task, [])
        idx['suboptimal_by_task'].setdefault(task, [])
        idx['optimal_by_task' if quality in SUCCESS else 'suboptimal_by_task'][task].append(i)
        partial = row.get('partial_success')
        if partial is not None and quality == 'failure':
            idx['partial_success_indices'].setdefault(str(partial), []).append(i)
    return idx


def asset_path(root, source, value, kind):
    if not value:
        if kind == 'frames':
            raise ValueError(f'Missing frames for {source}')
        return None
    # Archives retain their creator's old paths. Resolve within the source cache first.
    path = root / source / kind / Path(value).name
    if not path.is_file():
        original = Path(value)
        if original.is_absolute() and original.is_file():
            path = original
        else:
            raise FileNotFoundError(f'Missing {kind} asset: {path} (stored: {value})')
    return path.resolve()


def counts(rows):
    c = Counter(r['quality_label'] for r in rows)
    return dict(total=len(rows), successful=sum(c[q] for q in SUCCESS),
                failure=c['failure'] + c['failed'], suboptimal=c['suboptimal'])


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_cache(folder, rows, features, sources, timestamp, *,
                dataset_path='local/libero_all', grouping='exact task string across selected suites'):
    folder.mkdir(parents=True, exist_ok=True)
    # Include nullable columns absent from some source subsets.
    columns = {name: [row.get(name) for row in rows] for name in features}
    Dataset.from_dict(columns, features=features).save_to_disk(str(folder / 'processed_dataset'))
    json_write(folder / 'index_mappings.json', make_indices(rows))
    json_write(folder / 'dataset_info.json', dict(
        dataset_path=dataset_path, subset=folder.name,
        total_trajectories=len(rows), cache_timestamp=timestamp,
        config_hash=hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
        grouping=grouping, source_datasets=sources))
    reloaded = Dataset.load_from_disk(str(folder / 'processed_dataset'))
    assert len(reloaded) == len(rows)
    assert list(reloaded['id']) == [r['id'] for r in rows]
    assert list(reloaded['quality_label']) == [r['quality_label'] for r in rows]


def convert(input_root, output_root, suites=SUITES, asset_mode='symlink', dry_run=False):
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f'Output already exists; choose a new directory: {output_root}')
    if asset_mode not in ('symlink', 'copy'):
        raise ValueError('asset_mode must be symlink or copy')
    if not suites or len(set(suites)) != len(suites) or set(suites) - set(SUITES):
        raise ValueError(f'Select unique suites from {SUITES}')
    sources, rows, schema = [], [], {}
    for source, suite in source_keys(suites):
        directory = input_root / source
        if directory == output_root or directory in output_root.parents:
            raise ValueError('Output must not be inside an input cache')
        ds = Dataset.load_from_disk(str(directory / 'processed_dataset'))
        for name, feature in ds.features.items():
            if name not in schema or schema[name] == Value('null'):
                schema[name] = feature
            elif feature != Value('null') and schema[name] != feature:
                raise ValueError(f'Incompatible schema for {name}: {schema[name]} vs {feature}')
        source_rows = ds.to_list()
        sources.append(dict(key=source, suite=suite, tasks=len(set(ds['task'])), **counts(source_rows)))
        for i, row in enumerate(source_rows):
            row.update(source_dataset_key=source, source_suite=suite, source_row_index=i)
            rows.append(row)
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate trajectory IDs across inputs; refusing to silently deduplicate')
    kept, excluded = group_rows(rows)
    if not kept:
        raise ValueError('No tasks with successful trajectories remain')
    keys = [task_key(task) for task in kept]
    if len(set(keys)) != len(keys):
        raise ValueError('Task key hash collision')
    features = Features({**schema, 'source_dataset_key': Value('string'),
                         'source_suite': Value('string'), 'source_row_index': Value('int64')})
    tasks = [dict(subset=task_key(t), task=t, suites=sorted({r['source_suite'] for r in rr}),
                  **counts(rr)) for t, rr in kept.items()]
    dropped = [dict(task=t, reason='no successful trajectory', **counts(rr))
               for t, rr in excluded.items()]
    summary = dict(input_root=str(input_root), output_root=str(output_root), asset_mode=asset_mode,
                   source_subsets=sources,
                   input_counts=counts(rows), input_tasks=len(kept) + len(excluded),
                   retained_counts=counts([r for rr in kept.values() for r in rr]),
                   retained_tasks=len(kept), excluded_tasks=dropped,
                   task_subsets=tasks, grouping='exact task string; cross-suite names are merged',
                   split_policy='No train/test split is assigned; outputs are per-task caches only.')
    # Preflight every retained asset before creating any output.
    assets = {}
    for rr in kept.values():
        for row in rr:
            assets[row['id']] = (
                asset_path(input_root, row['source_dataset_key'], row['frames'], 'frames'),
                asset_path(input_root, row['source_dataset_key'], row.get('embeddings_path'), 'embeddings'))
    if dry_run:
        return summary
    output_root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.libero-build-', dir=output_root.parent))
    timestamp = datetime.now(timezone.utc).isoformat()
    combined = []
    try:
        for task, source_rows in kept.items():
            key = task_key(task)
            exported = []
            for original in source_rows:
                row = dict(original)
                for column, kind, asset in zip(('frames', 'embeddings_path'), ('frames', 'embeddings'), assets[row['id']]):
                    if asset is None:
                        continue
                    relative = Path(key) / kind / (row['id'] + asset.suffix)
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if asset_mode == 'symlink':
                        target.symlink_to(asset)
                    else:
                        shutil.copy2(asset, target)
                    row[column] = str(relative)
                exported.append(row)
            write_cache(stage / key, exported, features,
                        sorted({r['source_dataset_key'] for r in exported}), timestamp)
            combined.extend(exported)
        json_write(stage / 'manifest.json', summary)
        with (stage / 'tasks.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(tasks[0]))
            writer.writeheader()
            writer.writerows({**r, 'suites': ','.join(r['suites'])} for r in tasks)
        json_write(stage / 'excluded_tasks.json', dropped)
        # Same path resolution used by Robometer when the output root is configured.
        for row in combined:
            for column in ('frames', 'embeddings_path'):
                if row.get(column) and not (stage / row[column]).is_file():
                    raise FileNotFoundError(f'Invalid output asset: {row[column]}')
        assert len(combined) == summary['retained_counts']['total']
        assert all(make_indices(combined)['optimal_by_task'].values())
        if output_root.exists():
            raise FileExistsError(f'Output appeared during conversion: {output_root}')
        stage.rename(output_root)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('/mnt/dataset/robometer-1m'))
    parser.add_argument('--output-root', type=Path, required=True, help='New output directory under the dataset storage root')
    parser.add_argument('--suites', nargs='+', choices=SUITES, default=list(SUITES))
    parser.add_argument('--asset-mode', choices=('symlink', 'copy'), default='symlink')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    disable_progress_bars()
    summary = convert(args.input_root, args.output_root, args.suites, args.asset_mode, args.dry_run)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('task_subsets', 'source_subsets')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
