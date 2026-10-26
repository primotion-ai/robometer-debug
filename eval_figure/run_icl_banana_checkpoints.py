#!/usr/bin/env python3
"""Sequential fixed-reference banana evaluation for four requested ICL checkpoints."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_figure.plot_icl_drawer_progress import read_data, write_json
from eval_figure.run_icl_drawer_checkpoints import audit

TASK = 'Put the banana on the red plate'
REFERENCE = '11210ee0-2e3d-4f82-9319-91b0ff5b3d0d'
KEYFRAMES = [0, 20, 31]
ANCHORS = [0., .5, 1.]
CHECKPOINTS = [('27b', 4000, 'icl_27b_32gpu_001'), ('27b', 5000, 'icl_27b_32gpu_001'),
               ('4b', 9000, 'icl_4b_001'), ('4b', 12000, 'icl_4b_001')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=Path('/mnt_slow/dataset/robometer-1m'))
    parser.add_argument('--output', type=Path, default=ROOT/'eval_figure/output/icl_banana_selected_checkpoints')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('batch-size must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    rows, arrays = read_data(args.dataset_root, TASK, REFERENCE)
    hashes = {uid:hashlib.sha256(a.tobytes()).hexdigest() for uid,a in arrays.items()}
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    results, identity = [], None
    for model,step,run in CHECKPOINTS:
        checkpoint = ROOT/'logs'/run/f'checkpoint-{step}'
        dest = args.output/f'icl_{model}_step{step}'
        dest.mkdir(exist_ok=True)
        reuse = (dest/'predictions.json').exists()
        if reuse:
            audit(json.loads((dest/'predictions.json').read_text()), checkpoint,step,args.batch_size,
                  REFERENCE,KEYFRAMES,ANCHORS,TASK)
        cmd = [sys.executable,str(ROOT/'eval_figure/plot_icl_drawer_progress.py'),
               '--checkpoint',str(checkpoint),'--dataset-root',str(args.dataset_root),
               '--output',str(dest),'--task',TASK,'--reference-id',REFERENCE,
               '--keyframes',*map(str,KEYFRAMES),'--anchors',*map(str,ANCHORS),
               '--figure-prefix','banana','--batch-size',str(args.batch_size)]
        if reuse:
            cmd.append('--plot-only')
        write_json(dest/'invocation.json',dict(command=cmd,gpu=args.gpu,reused_predictions=reuse))
        print(f'START {model} / {step}',flush=True)
        started = time.time()
        with (dest/'run.log').open('a') as stream:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        result=json.loads((dest/'predictions.json').read_text())
        current=audit(result,checkpoint,step,args.batch_size,REFERENCE,KEYFRAMES,ANCHORS,TASK)
        assert result['frame_sha256']==hashes
        if identity is not None:
            assert current==identity
        identity=current
        report=json.loads((dest/'checkpoint_load_report.json').read_text())
        assert report['missing_keys']==report['unexpected_keys']==[]
        assert report['collator_exact_training_equivalence']
        for ext in ('png','pdf'):
            assert (dest/f'banana_icl_progress.{ext}').stat().st_size>0
        results.append((model,step,dest,result))
        print(f'DONE {model} / {step}: {time.time()-started:.1f}s',flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(15,10),sharex=True,sharey=True)
    colors=['#2563eb','#0891b2','#d97706','#9333ea','#16a34a','#dc2626']
    for ax,(model,step,_,result) in zip(axes.flat,results):
        ordered=sorted(result['trajectories'],key=lambda r:(r['id']!=REFERENCE,r['quality_label'],r['id']))
        for row,color in zip(ordered,colors):
            ref=row['id']==REFERENCE
            ax.plot(row['frame_indices'],row['progress'],color=color,marker='o',markersize=2,
                    linestyle='--' if ref else '-',label=f"{row['quality_label']} {'[ref] ' if ref else ''}{row['id']}")
            if ref:
                ax.scatter(KEYFRAMES,[row['progress'][i] for i in KEYFRAMES],marker='D',s=65,
                           facecolors='#facc15',edgecolors=color,zorder=5)
        for k in KEYFRAMES:
            ax.axvline(k,color='#2563eb',linestyle=':',alpha=.2)
        ax.set(title=f'ICL {model.upper()} / step {step}',xlim=(-.6,31.6),ylim=(-.025,1.025))
        ax.set_xticks([0,4,8,12,16,20,24,28,31]);ax.set_yticks(ANCHORS,['0%','50%','100%'])
        ax.grid(alpha=.2)
    fig.supxlabel('Query frame index (zero-based)',y=.17)
    fig.supylabel('Probability-weighted progress')
    fig.suptitle(f'{TASK}\nReference indices [0, 20, 31] → [0%, 50%, 100%]; yellow diamonds mark reference queries')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',ncol=2,fontsize=8)
    fig.tight_layout(rect=[.02,.20,1,.93])
    for ext in ('png','pdf'):
        fig.savefig(args.output/f'comparison.{ext}',dpi=180)
    plt.close(fig)
    with (args.output/'endpoint_progress.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['model','step','trajectory_id','quality_label','is_reference','final_progress'])
        for model,step,_,result in results:
            for row in result['trajectories']:
                writer.writerow([model,step,row['id'],row['quality_label'],row['id']==REFERENCE,row['progress'][-1]])
    cards=[]
    for model,step,dest,_ in results:
        rel=dest.name
        cards.append(f'<section><h2>{model.upper()} / {step}</h2><p><a href="{rel}/banana_icl_progress.pdf">PDF</a> · '
                     f'<a href="{rel}/predictions.csv">CSV</a></p><img src="{rel}/banana_icl_progress.png"></section>')
    (args.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>ICL banana comparison</title>'
        '<style>body{font-family:system-ui;max-width:1500px;margin:24px auto}img{width:100%}section{margin:40px 0}</style>'
        f'<h1>{TASK}</h1><p>Reference: {REFERENCE}; zero-based frames [0,20,31] → [0%,50%,100%]. '
        'Three references + one independent query; raw weighted progress, no smoothing.</p>'
        '<img src="comparison.png">'+''.join(cards))
    write_json(args.output/'validation.json',dict(checkpoints=[f'{m}/{s}' for m,s,_,_ in results],
        trajectories_per_checkpoint=6,queries_per_checkpoint=192,total_queries=768,
        input_images_and_metadata_identical=True,probabilities_and_weighted_progress_verified=True,
        strict_weight_loading_verified=True,reference_id=REFERENCE,keyframes=KEYFRAMES,anchors=ANCHORS))
    provenance=args.output/'provenance';provenance.mkdir(exist_ok=True)
    for name in ('run_icl_banana_checkpoints.py','plot_icl_drawer_progress.py','icl_checkpoint_loader.py','run_icl_drawer_checkpoints.py'):
        (provenance/name).write_bytes((ROOT/'eval_figure'/name).read_bytes())
    print(f'COMPLETE: {args.output}',flush=True)


if __name__=='__main__':
    main()
