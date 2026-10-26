#!/usr/bin/env python3
"""Compare two saved label sets and four ICL predictions; no model calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_figure.plot_icl_drawer_progress import read_data, write_json
from eval_figure.run_icl_banana_checkpoints import TASK, REFERENCE, KEYFRAMES, ANCHORS, CHECKPOINTS

PEER_ROOT = Path('/mnt_slow/wangchunfeng/project/keqing_dev/dataset/robometer-1m-ood-label/ood-r177-equal-keyframes-v1')
COLORS = ['#2563eb', '#0891b2', '#d97706', '#9333ea', '#16a34a', '#dc2626']
QUALITY = {'successful': 'Success', 'suboptimal': 'Suboptimal', 'failure': 'Failure'}
QUALITY_ZH = {'successful': '成功', 'suboptimal': '次优', 'failure': '失败'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def checked_curve(records, field='progress'):
    rows = sorted(records, key=lambda r: int(r['frame_index']))
    if [int(r['frame_index']) for r in rows] != list(range(32)):
        raise ValueError('Expected exactly one value for every frame 0..31')
    values = [float(r[field]) for r in rows]
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError('Invalid progress value')
    return values


def save_figure(fig, out, name):
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(out/f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--peer-root', type=Path, default=PEER_ROOT)
    parser.add_argument('--astra-csv', type=Path, default=ROOT/'astra_label/outputs/banana_red_plate_official_0_20_31/all_labels.csv')
    parser.add_argument('--model-root', type=Path, default=ROOT/'eval_figure/output/icl_banana_selected_checkpoints')
    parser.add_argument('--dataset-root', type=Path, default=Path('/mnt_slow/dataset/robometer-1m'))
    parser.add_argument('--output', type=Path, default=ROOT/'eval_figure/output/banana_six_source_comparison')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows, arrays = read_data(args.dataset_root, TASK, REFERENCE)
    rows = sorted(rows, key=lambda r: (r['id'] != REFERENCE, r['quality_label'], r['id']))
    ids = [r['id'] for r in rows]
    quality = {r['id']: r['quality_label'] for r in rows}
    color = dict(zip(ids, COLORS))
    hashes = {uid: hashlib.sha256(a.tobytes()).hexdigest() for uid,a in arrays.items()}
    source_files = [args.astra_csv]
    astra_rows = list(csv.DictReader(args.astra_csv.open()))
    assert {r['trajectory_id'] for r in astra_rows} == set(ids)
    astra = {uid: checked_curve([r for r in astra_rows if r['trajectory_id'] == uid]) for uid in ids}
    for row in rows:
        label_path = args.astra_csv.parent/row['id']/'labels.json'
        label = read_json(label_path);source_files.append(label_path)
        assert label['instruction'] == TASK and label['target']['id'] == row['id']
        assert label['reference']['id'] == REFERENCE
        assert [(a['frame_index'],a['progress']) for a in label['rubric']['anchors']] == list(zip(KEYFRAMES,ANCHORS))
        assert label['target']['frames_sha256'] == hashes[row['id']]
        assert checked_curve(label['labels']) == astra[row['id']]
    print('Astra: 6 IDs, 192 frame labels, reference protocol and frame pixels verified', flush=True)

    manifest_path = args.peer_root/'manifests/trajectories.jsonl'
    source_files.append(manifest_path)
    manifest = [json.loads(s) for s in manifest_path.read_text().splitlines()]
    selected = [r for r in manifest if r['trajectory_id'] in ids]
    assert len(selected) == 6 and {r['trajectory_id'] for r in selected} == set(ids)
    by_id = {r['trajectory_id']: r for r in selected}
    refs = {r['reference_input_path'] for r in selected}
    assert len(refs) == 1, 'Expected one shared reference; inspect before plotting'
    ref_path = args.peer_root/next(iter(refs))
    ref = read_json(ref_path)
    assert ref['reference_trajectory_id'] == REFERENCE
    key_path = ref_path.parent/'keyframes.json'
    key_data = read_json(key_path)
    mapping = key_data['mapping']
    peer_keys = [r['frame_index'] for r in mapping]
    peer_anchors = [r['progress'] for r in mapping]
    assert peer_keys == sorted(set(peer_keys))
    assert np.allclose(peer_anchors, np.linspace(0,1,len(mapping)))
    source_files.extend([ref_path, key_path])
    peer = {};peer_q = {};peer_outcome = {}
    image_jobs = []
    for uid in ids:
        r = by_id[uid]
        assert r['instruction'] == TASK and r['num_frames'] == 32
        path = args.peer_root/r['label_path'];source_files.append(path)
        assert sha(path) == r['label_sha256']
        label = read_json(path)
        assert label['reference_sha256'] == r['reference_sha256']
        peer[uid] = checked_curve(label['frame_labels'])
        peer_q[uid] = checked_curve(label['frame_labels'], 'base_progress')
        assert np.allclose(np.interp(peer_q[uid], [a['base_progress'] for a in mapping], peer_anchors), peer[uid], atol=1e-12)
        peer_outcome[uid] = label['terminal_outcome']['label']
        assert len(r['image_paths']) == len(r['image_sha256']) == 32
        image_jobs.extend((uid,i,path,digest) for i,(path,digest) in enumerate(zip(r['image_paths'],r['image_sha256'])))
    thumbnails = {uid: np.stack([np.asarray(Image.fromarray(f).resize((64,48))).astype(np.float32) for f in arrays[uid]]) for uid in ids}
    def check_image(job):
        uid,i,relative,digest = job
        path = args.peer_root/relative
        assert sha(path) == digest, str(path)
        with Image.open(path) as im:
            rgb = im.convert('RGB')
            a = np.asarray(rgb).astype(np.float32)
            b = arrays[uid][i].astype(np.float32)
            assert a.shape == b.shape, f'Different image dimensions: {uid}/{i}'
            error = float(np.abs(a-b).mean())
            distances = np.abs(thumbnails[uid]-np.asarray(rgb.resize((64,48))).astype(np.float32)).mean(axis=(1,2,3))
            if error > 10 or distances[i] > distances.min()+1:
                raise ValueError(f'Image correspondence needs review: {uid}/{i}, MAE={error}, nearest={distances.argmin()}')
            return dict(trajectory_id=uid,frame_index=i,pixel_mae=error,pixels_identical=bool(np.array_equal(a,b)),
                        nearest_original_frame=int(distances.argmin()),thumbnail_mae=float(distances[i]),
                        nearest_thumbnail_mae=float(distances.min()))
    with ThreadPoolExecutor(max_workers=12) as pool:
        image_checks = list(pool.map(check_image,image_jobs))
    source_metadata_path=args.peer_root/'metadata/source_labels.jsonl'
    source_files.append(source_metadata_path)
    source_metadata={r['trajectory_id']:r for r in map(json.loads,source_metadata_path.read_text().splitlines())}
    assert all(source_metadata[uid]['original_quality_label']==quality[uid] for uid in ids)
    print(f'Peer: 192 PNG checksums and image correspondence checked; pixel MAE range {min(x["pixel_mae"] for x in image_checks):.3f}..{max(x["pixel_mae"] for x in image_checks):.3f}; shared keys {peer_keys}',flush=True)
    write_json(args.output/'peer_image_comparison.json',image_checks)

    sources = [('Astra labels (gpt-6-astra)', astra, KEYFRAMES,
                'Shared reference: [0, 20, 31] = [0%, 50%, 100%]'),
               ('Colleague labels (gpt-6.1-sol)', peer, peer_keys,
                'Shared reference: [0, 8, 20, 23, 28, 30, 31]; equal-spaced P')]
    for model,step,_ in CHECKPOINTS:
        path=args.model_root/f'icl_{model}_step{step}'/'predictions.json'
        r=read_json(path);source_files.append(path)
        assert r['task']==TASK and r['frame_sha256']==hashes
        assert r['reference_id']==REFERENCE and r['reference_frame_indices']==KEYFRAMES and r['anchor_progress']==ANCHORS
        assert len(r['trajectories'])==6 and {t['id'] for t in r['trajectories']}==set(ids)
        curves={}
        for t in r['trajectories']:
            assert t['quality_label']==quality[t['id']] and t['frame_indices']==list(range(32))
            assert len(t['progress'])==32
            curves[t['id']]=checked_curve([dict(frame_index=i,progress=v) for i,v in zip(t['frame_indices'],t['progress'])])
        sources.append((f'ICL {model.upper()} / step {step}',curves,KEYFRAMES,'3 fixed references + one current frame; probability-weighted progress'))

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42})
    fig,axes=plt.subplots(3,2,figsize=(18,15),sharex=True,sharey=True)
    for ax,(title,curves,keys,note) in zip(axes.flat,sources):
        for uid in ids:
            ax.plot(range(32),curves[uid],color=color[uid],linewidth=2.2 if uid==REFERENCE else 1.8,
                    marker='o',markersize=2.8,linestyle='--' if uid==REFERENCE else '-')
        ax.scatter(keys,[curves[REFERENCE][i] for i in keys],marker='D',s=65,
                   facecolors='#facc15',edgecolors=color[REFERENCE],linewidths=1.4,zorder=5)
        for k in keys:
            ax.axvline(k,color=color[REFERENCE],alpha=.12,linewidth=.8,linestyle=':')
        ax.set_title(title+'\n'+note,fontsize=12,pad=10)
        ax.set(xlim=(-.6,31.6),ylim=(-.025,1.025))
        ax.set_xticks([0,4,8,12,16,20,24,28,31])
        ax.set_yticks([0,.25,.5,.75,1]);ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(labelbottom=True,labelleft=True)
        ax.grid(alpha=.2)
    handles=[Line2D([0],[0],color=color[uid],linestyle='--' if uid==REFERENCE else '-',linewidth=2.5,
             label=f"{QUALITY[quality[uid]]}{' [shared reference]' if uid==REFERENCE else ''}  |  {uid}") for uid in ids]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.043),ncol=2,fontsize=10,frameon=False,columnspacing=2)
    fig.suptitle('Put the banana on the red plate — six sources, identical trajectories',fontsize=20,y=.985)
    fig.supxlabel('Stored frame index (zero-based)',y=.151)
    fig.supylabel('Progress (each source retains its own scale)',x=.016)
    fig.text(.5,.024,'Legend outcomes are original dataset labels. Yellow diamonds: reference keyframe positions on each plotted curve.',ha='center',fontsize=10)
    fig.text(.5,.009,'Colleague labels use a different 7-anchor scale; Astra and ICL use 3 anchors. Raw values; no smoothing or rescaling.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.07,right=.985,top=.925,bottom=.19,hspace=.36,wspace=.12)
    save_figure(fig,args.output,'comparison_6panel')

    # Explicitly show the actual reference images, not event/evidence frames from target trajectories.
    fig=plt.figure(figsize=(17,11))
    grid=fig.add_gridspec(3,4,left=.04,right=.98,top=.87,bottom=.08,hspace=.48,wspace=.12)
    for n,(k,p) in enumerate(zip(KEYFRAMES,ANCHORS)):
        ax=fig.add_subplot(grid[0,n]);ax.imshow(arrays[REFERENCE][k]);ax.axis('off')
        ax.set_title(f'Frame {k} | anchor {p:.0%}',fontsize=12)
    ax=fig.add_subplot(grid[0,3]);ax.axis('off')
    ax.text(0,.7,'Astra + four ICL checkpoints\n3 shared reference images\n\nFrame 20 means 50%',fontsize=13,va='top')
    for n,a in enumerate(mapping):
        ax=fig.add_subplot(grid[1+n//4,n%4]);ax.imshow(Image.open(args.peer_root/by_id[REFERENCE]['image_paths'][a['frame_index']]));ax.axis('off')
        ax.set_title(f"Frame {a['frame_index']} | P = {a['progress']:.1%}\nBase state score q = {a['base_progress']:.2f}",fontsize=11)
    ax=fig.add_subplot(grid[2,3]);ax.axis('off')
    ax.text(0,.85,'Colleague label set\n7 shared reference images\n\nFrame 20 means 33.3%\nFrame 23 means 50%\n\nSame reference for all 6\nquery trajectories.',fontsize=13,va='top')
    fig.suptitle('Reference keyframes and their assigned progress',fontsize=20,y=.985)
    fig.text(.5,.94,f'Shared successful reference: {REFERENCE}',ha='center',fontsize=12,color=color[REFERENCE])
    fig.text(.5,.035,'Top row: Astra + ICL (3 anchors). Lower two rows: colleague labels (7 anchors). All indices are zero-based.',ha='center',fontsize=11)
    save_figure(fig,args.output,'reference_keyframes_comparison')

    with (args.output/'all_curves.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['source','trajectory_id','dataset_quality_label','frame_index','progress'])
        for title,curves,_,_ in sources:
            for uid in ids:
                w.writerows([title,uid,quality[uid],i,p] for i,p in enumerate(curves[uid]))
    with (args.output/'keyframe_usage.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['trajectory_id','dataset_quality_label','reference_id','astra_and_icl_keyframes','colleague_keyframes'])
        w.writerows([uid,quality[uid],REFERENCE,json.dumps(KEYFRAMES),json.dumps(peer_keys)] for uid in ids)
    with (args.output/'trajectory_colors.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['trajectory_id','dataset_quality_label','dataset_quality_zh','color'])
        w.writerows([uid,quality[uid],QUALITY_ZH[quality[uid]],color[uid]] for uid in ids)
    write_json(args.output/'validation.json',dict(sources=6,trajectories_per_source=6,frames_per_trajectory=32,total_values=1152,
        same_trajectory_ids=True,original_quality_labels_verified=True,peer_image_checksums_verified=True,peer_image_correspondence_checked=True,
        peer_image_pixels_match_original=all(x['pixels_identical'] for x in image_checks),
        peer_image_pixel_mae_range=[min(x['pixel_mae'] for x in image_checks),max(x['pixel_mae'] for x in image_checks)],
        astra_frame_pixel_hashes_verified=True,model_frame_hashes_verified=True,peer_q_to_P_verified=True,
        reference_id=REFERENCE,shared_reference_for_all_peer_trajectories=True,peer_keyframes=peer_keys,
        peer_anchor_progress=peer_anchors,astra_icl_keyframes=KEYFRAMES,astra_icl_anchor_progress=ANCHORS,
        different_progress_scales=True,no_inference_or_new_labeling=True,peer_root=str(args.peer_root),
        source_files_sha256={str(p):sha(p) for p in source_files}))
    write_json(args.output/'selected_peer_reference.json',dict(reference_id=REFERENCE,keyframes=key_data,
        trajectories=[dict(id=uid,dataset_quality_label=quality[uid],peer_generated_terminal_outcome=peer_outcome[uid],
                           reference_input_path=by_id[uid]['reference_input_path']) for uid in ids]))
    table=''.join(f'<tr><td style="color:{color[uid]}">{html.escape(uid)}</td><td>{QUALITY_ZH[quality[uid]]}</td>'
                  f'<td>{"是" if uid==REFERENCE else "否"}</td></tr>' for uid in ids)
    (args.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>香蕉放红盘：六组进度曲线</title>'
        '<style>body{font-family:system-ui;max-width:1500px;margin:30px auto;padding:0 20px}img{width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}table{border-collapse:collapse}</style>'
        '<h1>香蕉放到红盘：六组进度曲线</h1><p>相同轨迹使用相同颜色；Success = 成功，Suboptimal = 次优，Failure = 失败。图例结局取自原数据集，并非标注模型重新判断的结局。</p>'
        '<p>第一行：Astra 与同学标注；第二行：27B / 4000、5000；第三行：4B / 9000、12000。黄色菱形标记参考轨迹关键帧在各曲线中的预测位置。</p>'
        '<p>同学标注由 gpt-6.1-sol 生成，六条轨迹共用同一成功参考的七个关键帧，不是六套独立关键帧。第20帧在七帧标尺中为33.3%，在三帧标尺中为50%；大图保留各自原值，不做重标定。两份标注均不等同人工逐帧真值。同学发布包图片与原缓存存在小幅像素差异；已核验ID、帧数、图片校验和及对应画面，详情见 peer_image_comparison.json。</p>'
        '<p><a href="comparison_6panel.pdf">六子图 PDF</a> · <a href="comparison_6panel.svg">SVG</a> · <a href="all_curves.csv">全部曲线 CSV</a></p>'
        '<img src="comparison_6panel.png"><h2>实际参考关键帧</h2><p><a href="reference_keyframes_comparison.pdf">关键帧 PDF</a> · <a href="keyframe_usage.csv">六条轨迹的参考关系 CSV</a></p>'
        '<img src="reference_keyframes_comparison.png"><h2>轨迹与原数据集结局</h2><table><tr><th>轨迹 ID</th><th>原数据集结局</th><th>是否参考轨迹</th></tr>'+table+'</table>')
    (args.output/'plot_banana_label_comparison.py').write_bytes(Path(__file__).read_bytes())
    print(f'COMPLETE: {args.output}; 6 sources x 6 trajectories x 32 frames',flush=True)


if __name__=='__main__':
    main()
