"""Append half-length OOD trajectories selected by frozen Astra success labels.

Default is a read-only plan. --apply stages and validates all six caches first,
backs up replaced metadata, and keeps original trajectory rows/assets unchanged.
Website annotations and frozen evaluation fixtures are never written.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch
from datasets import Dataset, disable_progress_bars, load_from_disk

from dataset_process.merge_libero import make_indices
from eval_astra_bench.core import load_benchmark, read_jsonl


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def hashes(paths):
    paths = sorted(set(paths))
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(map(str, paths), pool.map(sha, paths)))


def asset(folder, row, field, kind):
    path = folder / kind / Path(row[field]).name
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def half_values(parent, frames, embedding, subset, new_index):
    if frames.shape[0] != 32 or list(frames.shape) != parent['frames_shape'] or parent['num_frames'] != 32:
        raise ValueError('Parent must have 32 frames matching its metadata')
    if parent['id'].endswith('-half'):
        raise ValueError('Cannot augment an already derived trajectory')
    if set(embedding) != {'video_embeddings', 'text_embedding', 'video_shape', 'text_shape'}:
        raise ValueError('Unexpected embedding schema')
    if list(embedding['video_embeddings'].shape) != parent['video_embedding_shape'] or embedding['video_embeddings'].shape[0] != 32:
        raise ValueError('Embedding does not align with parent frames')
    child = dict(parent)
    uid = parent['id'] + '-half'
    child.update(id=uid, quality_label='suboptimal', partial_success=None,
                 frames=f'./processed_datasets/{subset}/frames/trajectory_{uid}.npz',
                 frames_path=None, frames_shape=[16, *frames.shape[1:]],
                 num_frames=16, frames_processed=True,
                 embeddings_path=f'./processed_datasets/{subset}/embeddings/trajectory_{new_index:06d}_{uid}_embeddings.pt',
                 video_embedding_shape=[16, *embedding['video_embeddings'].shape[1:]])
    for key in ('preference_group_id', 'preference_rank'):
        if key in child:
            child[key] = None
    result = dict(embedding)
    # Clone so torch.save does not retain the complete parent's backing storage.
    result['video_embeddings'] = embedding['video_embeddings'][:16].clone()
    result['text_embedding'] = embedding['text_embedding'].clone()
    result['video_shape'] = result['video_embeddings'].shape
    result['text_shape'] = result['text_embedding'].shape
    return child, frames[:16].copy(), result


def plan(root, benchmark):
    info, inputs = load_benchmark(benchmark)
    gold = {r['trajectory_id']: r for r in read_jsonl(benchmark / 'targets.jsonl')}
    selected = {r['trajectory_id']: r for r in inputs
                if gold[r['trajectory_id']]['terminal_outcome'] == 'success'}
    if any('towel' in r['instruction'].lower() for r in selected.values()):
        raise ValueError('Selected benchmark unexpectedly contains towel tasks')
    groups, found = {}, set()
    sources = {r['source'] for r in selected.values()}
    for folder in sorted(root.iterdir()):
        meta = folder / 'dataset_info.json'
        if not meta.is_file() or read(meta).get('subset') not in sources:
            continue
        ds = load_from_disk(str(folder / 'processed_dataset'))
        rows = ds.to_list()
        chosen = [(i, r) for i, r in enumerate(rows) if r['id'] in selected]
        if not chosen:
            continue
        if read(meta)['total_trajectories'] != len(rows):
            raise ValueError(f'Stale count: {folder}')
        if len({r['id'] for r in rows}) != len(rows):
            raise ValueError(f'Duplicate IDs: {folder}')
        if folder.is_symlink() or (folder / 'processed_dataset').is_symlink():
            raise ValueError('Refuse to replace linked metadata')
        existing = {r['id'] for r in rows}
        for i, row in chosen:
            uid = row['id']
            if uid in found or uid + '-half' in existing:
                raise ValueError(f'Duplicate parent or child: {uid}')
            if row['task'] != selected[uid]['instruction'] or row['data_source'] != selected[uid]['source']:
                raise ValueError(f'Parent task/source mismatch: {uid}')
            found.add(uid)
            asset(folder, row, 'frames', 'frames')
            asset(folder, row, 'embeddings_path', 'embeddings')
        if (folder / 'augmentation_half.json').exists():
            raise FileExistsError(folder / 'augmentation_half.json')
        groups[folder.name] = dict(folder=folder, dataset=ds, rows=rows, chosen=chosen)
    if found != set(selected):
        raise ValueError(f'Missing selected parents: {sorted(set(selected)-found)}')
    summary = dict(benchmark_id=info['benchmark_id'],input_root=str(root),selection='Astra terminal_outcome == success within frozen benchmark',
                   added=len(selected),subsets=[dict(subset=k,before=len(v['rows']),added=len(v['chosen']),after=len(v['rows'])+len(v['chosen'])) for k,v in groups.items()])
    return summary, groups, selected, gold


def validate_cache(folder, original_rows, new_rows, lineage, source_folder):
    ds = load_from_disk(str(folder / 'processed_dataset'))
    rows = ds.to_list()
    if rows != original_rows + new_rows or read(folder / 'dataset_info.json')['total_trajectories'] != len(rows):
        raise ValueError('Saved Arrow rows/count differ from intended append')
    if read(folder / 'index_mappings.json') != make_indices(rows):
        raise ValueError('Indices do not match Arrow rows')
    for row, rec in zip(new_rows, lineage):
        parent = original_rows[rec['parent_row_index']]
        with np.load(asset(source_folder,parent,'frames','frames'),allow_pickle=False) as p, np.load(asset(folder,row,'frames','frames'),allow_pickle=False) as c:
            if not (np.array_equal(c['frames'],p['frames'][:16]) and c['num_frames'].item()==16 and c['shape'].tolist()==list(c['frames'].shape)):
                raise ValueError('Child NPZ does not equal the exact prefix')
        p = torch.load(asset(source_folder,parent,'embeddings_path','embeddings'),map_location='cpu',weights_only=True)
        c = torch.load(asset(folder,row,'embeddings_path','embeddings'),map_location='cpu',weights_only=True)
        if not (torch.equal(c['video_embeddings'],p['video_embeddings'][:16]) and torch.equal(c['text_embedding'],p['text_embedding']) and list(c['video_shape'])==row['video_embedding_shape'] and list(c['text_shape'])==row['text_embedding_shape']):
            raise ValueError('Child embedding does not equal the exact prefix')
        if sha(asset(folder,row,'frames','frames')) != rec['child_npz_sha256'] or sha(asset(folder,row,'embeddings_path','embeddings')) != rec['child_embedding_sha256']:
            raise ValueError('Child asset hash mismatch')


def apply(root, benchmark, backup_root):
    summary, groups, selected, gold = plan(root,benchmark)
    if summary['added'] != 259 or len(groups) != 6:
        raise ValueError('Expected the approved 259 parents across six subsets')
    backup_root.mkdir(parents=True,exist_ok=True)
    lock = (backup_root / 'augmentation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    work = backup_root / stamp
    work.mkdir()
    shutil.copy2(__file__,work / 'augment_ood_half.py')
    original_files = []
    for v in groups.values():
        folder = v['folder']
        original_files.extend(p for p in (folder/'processed_dataset').rglob('*') if p.is_file())
        original_files.extend([folder/'dataset_info.json',folder/'index_mappings.json'])
        for row in v['rows']:
            original_files.extend([asset(folder,row,'frames','frames'),asset(folder,row,'embeddings_path','embeddings')])
    original_hashes = hashes(original_files)
    fixture_hashes = hashes([benchmark/n for n in ['benchmark.json','inputs.jsonl','targets.jsonl','pairs.jsonl']])
    write(work/'original_checksums.json',original_hashes)
    write(work/'plan.json',summary)
    journal = dict(status='staging',work=str(work),**summary)
    write(work/'status.json',journal)
    staged = {}
    for name,v in groups.items():
        folder = v['folder'];out=work/'staged'/name;backup=work/'original'/name
        backup.mkdir(parents=True)
        shutil.copytree(folder/'processed_dataset',backup/'processed_dataset')
        for filename in ['dataset_info.json','index_mappings.json']:
            shutil.copy2(folder/filename,backup/filename)
        out.mkdir(parents=True);(out/'frames').mkdir();(out/'embeddings').mkdir()
        children=[];lineage=[]
        for parent_index,parent in v['chosen']:
            parent_npz=asset(folder,parent,'frames','frames');parent_emb=asset(folder,parent,'embeddings_path','embeddings')
            with np.load(parent_npz,allow_pickle=False) as z:
                if z['num_frames'].item()!=32 or z['shape'].tolist()!=list(z['frames'].shape):
                    raise ValueError('Parent NPZ metadata mismatch')
                frames=z['frames']
            emb=torch.load(parent_emb,map_location='cpu',weights_only=True)
            idx=len(v['rows'])+len(children)
            child,frames,emb=half_values(parent,frames,emb,name,idx)
            npz=out/'frames'/Path(child['frames']).name;ep=out/'embeddings'/Path(child['embeddings_path']).name
            if (folder/'frames'/npz.name).exists() or (folder/'embeddings'/ep.name).exists():
                raise FileExistsError(child['id'])
            np.savez_compressed(npz,frames=frames,shape=np.asarray(frames.shape),num_frames=16)
            torch.save(emb,ep)
            children.append(child)
            lineage.append(dict(parent_id=parent['id'],child_id=child['id'],parent_row_index=parent_index,child_row_index=idx,
                                task_id=selected[parent['id']]['task_id'],instruction=parent['task'],source_quality=parent['quality_label'],
                                astra_outcome='success',astra_label_sha256=gold[parent['id']]['label_sha256'],quality_label='suboptimal',quality_basis='user-defined temporal truncation',
                                parent_num_frames=32,num_frames=16,parent_frame_indices=list(range(16)),parent_frames_path=parent.get('frames_path'),
                                parent_npz_sha256=original_hashes[str(parent_npz)],parent_embedding_sha256=original_hashes[str(parent_emb)],
                                child_npz_sha256=sha(npz),child_embedding_sha256=sha(ep)))
        combined=v['rows']+children
        Dataset.from_list(combined,features=v['dataset'].features).save_to_disk(str(out/'processed_dataset'))
        metadata=read(folder/'dataset_info.json')
        metadata.update(total_trajectories=len(combined),augmentation_half=dict(added=len(children),created_at=stamp,manifest='augmentation_half.json',benchmark_id=summary['benchmark_id']))
        write(out/'dataset_info.json',metadata);write(out/'index_mappings.json',make_indices(combined))
        write(out/'augmentation_half.json',dict(benchmark_id=summary['benchmark_id'],created_at=stamp,backup=str(backup),records=lineage))
        validate_cache(out,v['rows'],children,lineage,folder)
        staged[name]=(out,children,lineage)
        print(f'Staged and verified {name}: +{len(children)}',flush=True)
    if hashes(original_files)!=original_hashes or hashes(map(Path,fixture_hashes))!=fixture_hashes:
        raise ValueError('Original inputs changed while staging; nothing published')
    for path,digest in original_hashes.items():
        path=Path(path)
        if path.parent.name in ('frames','embeddings'):
            continue
        if sha(work/'original'/path.relative_to(root))!=digest:
            raise ValueError('Metadata backup mismatch')
    assets_published=[];touched=[]
    journal['status']='publishing';write(work/'status.json',journal)
    try:
        for name,v in groups.items():
            folder=v['folder'];out,children,lineage=staged[name];touched.append(name)
            for kind in ('frames','embeddings'):
                for p in sorted((out/kind).iterdir()):
                    dest=folder/kind/p.name
                    if dest.exists():raise FileExistsError(dest)
                    p.rename(dest);assets_published.append(dest)
            old=work/'replaced'/name/'processed_dataset';old.parent.mkdir(parents=True)
            (folder/'processed_dataset').rename(old)
            (out/'processed_dataset').rename(folder/'processed_dataset')
            for filename in ('index_mappings.json','dataset_info.json','augmentation_half.json'):
                (out/filename).replace(folder/filename)
            validate_cache(folder,v['rows'],children,lineage,folder)
            journal['published_subsets']=list(touched);write(work/'status.json',journal)
        unchanged=[Path(p) for p in original_hashes if Path(p).parent.name in ('frames','embeddings')]
        if hashes(unchanged)!={str(p):original_hashes[str(p)] for p in unchanged}:
            raise ValueError('An original asset changed')
        if hashes(map(Path,fixture_hashes))!=fixture_hashes:
            raise ValueError('Frozen benchmark changed')
    except Exception as error:
        # Keep failed new metadata/assets for diagnosis, restore original metadata.
        for name in touched:
            folder=groups[name]['folder'];backup=work/'original'/name;failed=work/'failed'/name
            failed.mkdir(parents=True,exist_ok=True)
            if (folder/'processed_dataset').exists():
                (folder/'processed_dataset').rename(failed/'processed_dataset')
            shutil.copytree(backup/'processed_dataset',folder/'processed_dataset')
            for filename in ('index_mappings.json','dataset_info.json'):
                shutil.copy2(backup/filename,folder/filename)
            if (folder/'augmentation_half.json').exists():
                (folder/'augmentation_half.json').rename(failed/'augmentation_half.json')
        for p in assets_published:
            dest=work/'failed'/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);p.rename(dest)
        journal.update(status='rolled_back',error=repr(error));write(work/'status.json',journal)
        raise
    journal.update(status='complete',original_assets_unchanged=True,original_rows_unchanged=True,fixture_unchanged=True,
                   before_total=sum(len(v['rows']) for v in groups.values()),after_total=sum(len(v['rows'])+len(v['chosen']) for v in groups.values()))
    write(work/'status.json',journal);write(work/'COMPLETE.json',journal)
    return journal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/mnt/dataset/robometer-1m'))
    p.add_argument('--benchmark',type=Path,default=Path('eval_astra_bench/fixtures/ood_web_r6_v1'))
    p.add_argument('--backup-root',type=Path,default=Path('/mnt/dataset/.robometer-ood-half-backups'))
    p.add_argument('--apply',action='store_true')
    a=p.parse_args();disable_progress_bars()
    result=apply(a.root.resolve(),a.benchmark.resolve(),a.backup_root.resolve()) if a.apply else plan(a.root.resolve(),a.benchmark.resolve())[0]
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
