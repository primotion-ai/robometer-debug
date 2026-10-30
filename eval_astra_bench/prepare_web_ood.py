"""Freeze Progress Studio OOD labels and A keyframes; retain audited pair endpoints.

Reads a local atomic SQLite backup only. Never imports/starts the website store.
Media stays at its source path, with all bytes verified against registered hashes.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3

from .core import (SCHEMA, digest, file_hash, load_benchmark, read_jsonl, relation,
                   unique_by_id, validate_progress, write_json, write_jsonl)


def exclusion_reason(decision, has_result):
    if 'towel' in decision.get('instruction', '').lower():
        return 'excluded_towel_all_sources'
    if decision.get('status') != 'included':
        return 'not_included'
    if decision.get('human_review'):
        return 'human_review_hold'
    if decision.get('return_review', {}).get('status', 'resolved') == 'pending':
        return 'pending_return'
    if not has_result:
        return 'no_completed_result'
    return None


def web_reference(reference, records, targets):
    uid = reference['reference_trajectory_id']
    if uid not in targets or targets[uid]['terminal_outcome'] not in ('success', 'successful', 'suboptimal'):
        raise ValueError(f'Web ICL reference is not an eligible successful/suboptimal trajectory: {uid}')
    mapping = sorted(reference['mapping'], key=lambda x:x['frame_index'])
    indices = [x['frame_index'] for x in mapping]
    progress = [x['progress'] for x in mapping]
    validate_progress(progress, len(indices))
    if not 2 <= len(indices) <= 11 or len(set(indices)) != len(indices):
        raise ValueError('Invalid reference frame count/indices')
    if indices[0] < 0 or indices[-1] >= records[uid]['num_frames']:
        raise ValueError('Reference index outside trajectory')
    if progress[0] != 0 or progress[-1] != 1 or any(a > b for a,b in zip(progress,progress[1:])):
        raise ValueError('Web reference must already span [0,1] monotonically; no silent rescaling')
    for i,p in zip(indices,progress):
        if abs(targets[uid]['progress'][i]-p) > 1e-8:
            raise ValueError(f'A/B reference progress mismatch: {uid}, frame {i}')
    return dict(trajectory_id=uid, frame_indices=indices, progress=progress,
                image_paths=[records[uid]['image_paths'][i] for i in indices],
                explicit_progress=True, selection_basis='website_A_reference_mapping.progress',
                reference_sha256=reference['reference_sha256'])


def retain_pairs(original_pairs, inputs, targets, threshold):
    rows, gold = unique_by_id(inputs), unique_by_id(targets)
    pairs=[]
    for original in original_pairs:
        a,b=original['a'],original['b']
        if a[0] not in rows or b[0] not in rows:
            continue
        left,right=rows[a[0]],rows[b[0]]
        if left['reference_group'] != right['reference_group'] or left['reference_key'] != right['reference_key']:
            raise ValueError(f'Pair crosses webpage task/scale: {original["pair_id"]}')
        if original['mode'] == 'cross' and a[0] == b[0]:
            raise ValueError('Cross pair uses the same trajectory')
        if original['mode'] == 'within' and a[0] != b[0]:
            raise ValueError('Within pair uses different trajectories')
        refs={left['icl_reference']['trajectory_id'],right['icl_reference']['trajectory_id']}
        pairs.append(dict(original, instruction=left['instruction'], task_id=left['task_id'],
                          gold_relation=relation(gold[a[0]]['progress'][a[1]],gold[b[0]]['progress'][b[1]],threshold),
                          involves_icl_reference=a[0] in refs or b[0] in refs,
                          involves_known_conflict=False))
    unique_by_id(pairs,'pair_id')
    return pairs


def prepare(labels_root, backup, pair_template, output, data_output):
    labels_root, backup, output, data_output = [Path(p).resolve() for p in (labels_root,backup,output,data_output)]
    for path in (output,data_output):
        if path.exists():
            raise FileExistsError(f'Use a fresh frozen output: {path}')
    old_info, old_rows=load_benchmark(pair_template)
    # immutable avoids creating SQLite sidecars. The website replaces this backup
    # atomically; this open connection keeps one consistent inode/snapshot.
    with sqlite3.connect(backup.as_uri()+'?mode=ro&immutable=1',uri=True) as c:
        revision,meta=c.execute("SELECT revision,body FROM datasets WHERE id='ood'").fetchone()
        meta=json.loads(meta)
        records={uid:dict(json.loads(body),decision=json.loads(decision)) for uid,body,decision in
                 c.execute("SELECT id,body,decision FROM records WHERE ds='ood' ORDER BY id")}
        results={}
        for tid,batch,body in c.execute("SELECT tid,batch,body FROM results WHERE ds='ood'"):
            if tid in results:raise ValueError(f'Ambiguous current result: {tid}')
            results[tid]=dict(json.loads(body),batch=batch)
        groups={uid:json.loads(body) for uid,body in c.execute("SELECT id,body FROM groups WHERE ds='ood'")}
    # Verify this backup agrees with the dataset's latest mirrored decisions.
    mirrored=json.loads((labels_root/'ood/dataset.json').read_text())
    if mirrored['revision'] != revision:raise ValueError('OOD backup and dataset revisions differ')
    mirror_records={r['id']:r for p in (labels_root/'ood/subsets').glob('*/trajectories/index.jsonl') for r in read_jsonl(p)}
    if set(mirror_records)!=set(records) or any(mirror_records[k]['decision']!=v['decision'] for k,v in records.items()):
        raise ValueError('OOD backup and mirrored trajectory decisions differ')

    def source_path(path):
        prefix='/root/nas/dataset/robometer-1m-astralabel/'
        return labels_root/path[len(prefix):] if path.startswith(prefix) else Path(path)

    excluded=[]; selected={}; targets=[]; refs={}; file_copies={}; image_checks={}
    for uid,record in records.items():
        decision=record['decision'];reason=exclusion_reason(decision,uid in results)
        group=decision['group_id']
        if not reason and groups[group].get('return_review',{}).get('status')=='pending':reason='pending_group_return'
        if reason:
            excluded.append(dict(trajectory_id=uid,reason=reason));continue
        result=results[uid];final=source_path(result['final']);label=json.loads(final.read_text())
        if file_hash(final)!=result['final_sha256'] or label['trajectory_id']!=uid:
            raise ValueError(f'Final label identity/hash mismatch: {uid}')
        if record['num_frames']!=32 or [f['frame_index'] for f in label['frame_labels']]!=list(range(32)):
            raise ValueError(f'Expected 32 ordered frames: {uid}')
        progress=[f['progress'] for f in label['frame_labels']];validate_progress(progress)
        images=[str(source_path(p)) for p in record['_frames']];hashes=record['_frame_sha256']
        if len(images)!=32 or len(hashes)!=32:raise ValueError(f'Incomplete registered media: {uid}')
        for path,sha in zip(images,hashes):
            if path in image_checks and image_checks[path]!=sha:raise ValueError('Conflicting media checksum')
            image_checks[path]=sha
        selected[uid]=dict(trajectory_id=uid, instruction=decision['instruction'], source=record.get('source','ood'),
                           task_id='ood:'+group, reference_group=group,group_name=group,
                           reference_key=label['reference_sha256'], num_frames=32,image_paths=images)
        targets.append(dict(trajectory_id=uid,progress=progress,label_sha256=result['final_sha256'],
                            terminal_outcome=label['terminal_outcome']['label'],prompt_version=label['prompt_version'],
                            source_quality_label=decision.get('quality'),human_model_conflict=False))
        reference_path=source_path(result['reference']);reference=json.loads(reference_path.read_text())
        if reference['reference_sha256']!=label['reference_sha256'] or reference['response']['task_spec']['original_instruction']!=decision['instruction']:
            raise ValueError(f'Reference identity/task mismatch: {uid}')
        if group in refs and refs[group]!=reference:raise ValueError('Multiple current scales in one task group')
        refs[group]=reference
        file_copies[f'labels/{uid}.json']=final
        file_copies[f'references/{group}.json']=reference_path
    if set(selected)!=set(unique_by_id(old_rows)):
        raise ValueError('Trajectory coverage differs from pair template; explicitly regenerate pairs for a changed scope')
    gold=unique_by_id(targets); references={g:web_reference(ref,selected,gold) for g,ref in refs.items()}
    for group,reference in references.items():
        if selected[reference['trajectory_id']]['reference_group']!=group:raise ValueError('Reference belongs to another task')
    inputs=[dict(row,icl_reference=references[row['reference_group']]) for row in selected.values()]
    pairs=retain_pairs(read_jsonl(Path(pair_template)/'pairs.jsonl'),inputs,targets,old_info['tie_threshold'])
    def verify(item):
        path,expected=item
        if file_hash(path)!=expected:raise ValueError(f'Media checksum mismatch: {path}')
    with ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(verify,image_checks.items()))
    print(f'Verified {len(inputs)} labels, {len(refs)} references and {len(image_checks)} image hashes',flush=True)
    output.mkdir(parents=True);data_output.mkdir(parents=True)
    for name,path in file_copies.items():
        dest=data_output/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
        if file_hash(dest)!=file_hash(path):raise ValueError('Source changed during snapshot')
    (data_output/'manifests').mkdir()
    manifest=[dict(row,label_path=f'labels/{row["trajectory_id"]}.json',label_sha256=gold[row['trajectory_id']]['label_sha256']) for row in inputs]
    write_jsonl(data_output/'manifests/trajectories.jsonl',manifest)
    checks={**image_checks,**{name:file_hash(data_output/name) for name in file_copies}}
    (data_output/'checksums.sha256').write_text(''.join(f'{sha}  {p}\n' for p,sha in sorted(checks.items())))
    snapshot=dict(dataset_id='ood',revision=revision,metadata=meta,backup_path=str(backup),
                  captured_at=datetime.now(timezone.utc).isoformat(),decisions={k:v['decision'] for k,v in records.items()},
                  groups=groups,results=results,media_verified=len(image_checks))
    write_json(data_output/'website_snapshot.json',snapshot)
    for name,values in [('inputs',inputs),('targets',targets),('pairs',pairs)]:write_jsonl(output/f'{name}.jsonl',values)
    info=dict(schema_version=SCHEMA,source_release='progress-studio-ood-r6',source_manifest_sha256=file_hash(data_output/'manifests/trajectories.jsonl'),
              source_checksums_sha256=file_hash(data_output/'checksums.sha256'),source_snapshot_sha256=file_hash(data_output/'website_snapshot.json'),
              original_benchmark_id=old_info['benchmark_id'],seed=old_info['seed'],tie_threshold=old_info['tie_threshold'],tie_rule=old_info['tie_rule'],
              pair_scope='website_dataset_and_group_id',pair_sampling='retain_pair_ids_and_endpoints; verify same website task and scale; replace all gold relations',
              reference_frames='per_task: icl_reference.frame_indices',reference_progress='per_task: icl_reference.progress',
              reference_policy='website A reference trajectory and mapping.progress; variable K; references included in scoring',
              excluded=excluded,counts=dict(trajectories=len(inputs),frames=32*len(inputs),tasks=len(refs),icl_references=len(references),
                  reference_scales=len(refs),pairs=len(pairs),modes=dict(Counter(p['mode'] for p in pairs)),
                  gold_relations=dict(Counter(p['gold_relation'] for p in pairs)),reference_frame_counts=dict(Counter(len(r['frame_indices']) for r in references.values()))),
              files={name:file_hash(output/name) for name in ('inputs.jsonl','targets.jsonl','pairs.jsonl')})
    info['benchmark_id']=digest(info);info['data_root']=str(data_output);write_json(output/'benchmark.json',info)
    load_benchmark(output)
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels-root',type=Path,required=True);p.add_argument('--backup',type=Path)
    p.add_argument('--pair-template',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data-output',type=Path,required=True)
    a=p.parse_args();info=prepare(a.labels_root,a.backup or a.labels_root/'_platform/backups/latest.sqlite3',a.pair_template,a.output,a.data_output)
    print(json.dumps(dict(benchmark_id=info['benchmark_id'],counts=info['counts']),indent=2))


if __name__=='__main__':main()
