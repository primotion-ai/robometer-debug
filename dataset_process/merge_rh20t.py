#!/usr/bin/env python3
"""Merge RH20T human/robot into one standard cache, indexed by task.

Keeps every trajectory and its labels; does not pair individual demonstrations.
Requires identical task sets on both sides. Assets are copied by default for portable datasets.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from datasets import Dataset, Features, Value, disable_progress_bars

if __package__:
    from .merge_libero import asset_path, counts, json_write, write_cache, SUCCESS, NEGATIVE
else:
    from merge_libero import asset_path, counts, json_write, write_cache, SUCCESS, NEGATIVE

SOURCES = {side: f'anqil_rh20t_subset_rfm_rh20t_{side}' for side in ('human', 'robot')}


def task_key(task):
    return 'rh20t_task_' + hashlib.sha256(task.encode()).hexdigest()[:16]


def task_counts(rows):
    human = sum(not r['is_robot'] for r in rows)
    return dict(human=human, robot=len(rows)-human, **counts(rows))


def write_trajectory_sources(folder, rows):
    """Write provenance in the unfiltered processed_dataset row order."""
    records = []
    task_sources = {}
    for i, row in enumerate(rows):
        group = row['source_group']
        if group not in SOURCES or row['is_robot'] is not (group == 'robot'):
            raise ValueError(f"Inconsistent source group for trajectory {row['id']}")
        if row['source_dataset_key'] != SOURCES[group]:
            raise ValueError(f"Inconsistent source dataset for trajectory {row['id']}")
        task_sources.setdefault(row['task'], dict(human=[], robot=[]))[group].append(i)
        records.append(dict(row_index=i, id=row['id'], task=row['task'], source_group=group,
                            source_dataset_key=row['source_dataset_key'],
                            source_row_index=row['source_row_index']))
    json_write(Path(folder)/'trajectory_sources.json', records)
    json_write(Path(folder)/'task_source_indices.json', task_sources)


def convert(input_root, output_root, asset_mode='copy', dry_run=False):
    root, output = Path(input_root).resolve(), Path(output_root).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists; choose a new directory: {output}')
    if asset_mode not in ('symlink', 'copy'):
        raise ValueError('asset_mode must be symlink or copy')
    groups, task_sets, sources = defaultdict(list), {}, []
    schema, ids, assets = None, set(), {}
    for side, source in SOURCES.items():
        directory = root/source
        if directory == output or directory in output.parents:
            raise ValueError('Output must not be inside an input cache')
        ds = Dataset.load_from_disk(str(directory/'processed_dataset'))
        if schema is None:
            schema = ds.features
        elif schema != ds.features:
            raise ValueError('Human and robot schemas differ; inspect before merging')
        rows = ds.to_list()
        task_sets[side] = set()
        for i, row in enumerate(rows):
            task, identifier = row['task'], row['id']
            if not isinstance(task, str) or not task.strip():
                raise ValueError('Empty or invalid task instruction')
            if not identifier or Path(identifier).name != identifier or identifier in ('.', '..'):
                raise ValueError(f'Invalid trajectory ID: {identifier!r}')
            if identifier in ids:
                raise ValueError(f'Duplicate trajectory ID: {identifier}')
            ids.add(identifier)
            if row['is_robot'] is not (side == 'robot'):
                raise ValueError(f'is_robot contradicts source group: {identifier}')
            if row['quality_label'] not in SUCCESS | NEGATIVE:
                raise ValueError(f"Unsupported quality label: {row['quality_label']!r}")
            task_sets[side].add(task)
            row.update(source_dataset_key=source, source_group=side, source_row_index=i)
            groups[task].append(row)
            assets[identifier] = (
                asset_path(root, source, row['frames'], 'frames'),
                asset_path(root, source, row.get('embeddings_path'), 'embeddings'))
        sources.append(dict(key=source, group=side, tasks=len(task_sets[side]), **task_counts(rows)))
    if not groups or task_sets['human'] != task_sets['robot']:
        raise ValueError('Task sets must be nonempty and match exactly: ' + json.dumps({
            'human_only': sorted(task_sets['human']-task_sets['robot']),
            'robot_only': sorted(task_sets['robot']-task_sets['human'])}, ensure_ascii=False))
    tasks = [dict(task_key=task_key(t), task=t, **task_counts(groups[t])) for t in sorted(groups)]
    if len({t['task_key'] for t in tasks}) != len(tasks):
        raise ValueError('Task key hash collision')
    all_rows = [row for t in sorted(groups) for row in groups[t]]
    summary = dict(collection='rh20t_all', input_root=str(root), output_root=str(output),
                   asset_mode=asset_mode, source_subsets=sources,
                   input_counts=task_counts(all_rows), retained_counts=task_counts(all_rows),
                   retained_tasks=len(tasks), excluded_tasks=[], tasks=tasks,
                   cache_format='single_dataset', asset_path_base='output_root.parent',
                   grouping='exact task string; human and robot pooled without trajectory pairing',
                   split_policy='No train/test split assigned; tasks grouped by task_indices in one cache.')
    if dry_run:
        return summary
    features = Features({**schema, 'source_dataset_key': Value('string'),
                         'source_group': Value('string'), 'source_row_index': Value('int64')})
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.rh20t-build-', dir=output.parent))
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        exported = []
        for original in all_rows:
            row = dict(original)
            for field, folder, asset in zip(('frames', 'embeddings_path'), ('frames', 'embeddings'), assets[row['id']]):
                if asset is None:
                    continue
                relative = Path(folder)/(row['id']+asset.suffix)
                target = stage/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if asset_mode == 'symlink':
                    target.symlink_to(asset)
                else:
                    shutil.copy2(asset, target)
                if not target.is_file():
                    raise FileNotFoundError(target)
                # Like other caches, asset references start at the shared cache root.
                row[field] = str(Path(output.name)/relative)
            exported.append(row)
        write_cache(stage, exported, features, list(SOURCES.values()), timestamp,
                    dataset_path='local/rh20t_all', grouping=summary['grouping'])
        info = json.loads((stage/'dataset_info.json').read_text())
        info['subset'] = output.name
        json_write(stage/'dataset_info.json', info)
        write_trajectory_sources(stage, exported)
        json_write(stage/'manifest.json', summary)
        with (stage/'tasks.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(tasks[0]))
            writer.writeheader()
            writer.writerows(tasks)
        if output.exists():
            raise FileExistsError(f'Output appeared during conversion: {output}')
        stage.rename(output)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('/mnt/dataset/robometer-1m'))
    parser.add_argument('--output-root', type=Path, default=Path('/mnt/dataset/robometer-1m/rh20t_all'))
    parser.add_argument('--asset-mode', choices=('symlink', 'copy'), default='copy')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    disable_progress_bars()
    summary = convert(args.input_root, args.output_root, args.asset_mode, args.dry_run)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('tasks','source_subsets')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
