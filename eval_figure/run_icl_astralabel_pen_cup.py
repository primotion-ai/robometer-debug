#!/usr/bin/env python3
"""Evaluate an Astra-label ICL checkpoint using both pen/cup reference trajectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_figure.run_icl_pen_cup import ANCHORS, DEFAULT, TASK, audit, read_frames
from eval_figure.plot_icl_drawer_progress import write_json

REFERENCES = [('2', [0, 7, 15, 31]), ('1', [0, 7, 18, 31])]


def render(results, arrays, output, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {'1': '#d97706', '2': '#2563eb', '3': '#16a34a'}
    fig = plt.figure(figsize=(16, 8))
    grid = fig.add_gridspec(2, 8, height_ratios=[3, 1.25])
    for col, r in enumerate(results):
        ref = r['reference_id']; keys = r['reference_frame_indices']
        ax = fig.add_subplot(grid[0, col*4:(col+1)*4])
        for row in r['trajectories']:
            uid = row['id']; is_ref = uid == ref
            ax.plot(row['frame_indices'], row['progress'], color=colors[uid],
                    linestyle='--' if is_ref else '-', marker='o', markersize=3, linewidth=2)
            if is_ref:
                ax.scatter(keys, [row['progress'][k] for k in keys], marker='D', s=65,
                           facecolors='#facc15', edgecolors=colors[uid], zorder=5)
        for k in keys:
            ax.axvline(k, color=colors[ref], linestyle=':', alpha=.2)
        ax.set(title=f'Reference: trajectory {ref} / frames {keys}', xlim=(-.6,31.6),
               ylim=(-.025,1.025), xlabel='Query frame index (zero-based)', ylabel='Predicted progress')
        ax.set_xticks(sorted(set([0,4,11,19,23,27,31]+keys)))
        ax.set_yticks(ANCHORS, ['0%', '33.3%', '66.7%', '100%']); ax.grid(alpha=.22)
        for j, (k, a) in enumerate(zip(keys, ANCHORS)):
            img_ax = fig.add_subplot(grid[1, col*4+j]); img_ax.imshow(arrays[ref][k]); img_ax.axis('off')
            img_ax.set_title(f'Trajectory {ref} / frame {k}\nAnchor {a:.1%}', fontsize=9)
    handles = [Line2D([0],[0],color=colors[u],linewidth=2,label=f'Trajectory {u}') for u in arrays]
    handles += [Line2D([0],[0],color='gray',linestyle='--',label='Reference trajectory'),
                Line2D([0],[0],color='gray',marker='D',markerfacecolor='#facc15',linestyle='None',label='Reference keyframes')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.05), ncol=5, frameon=False)
    fig.suptitle(f'{name}\n{TASK}', fontsize=16, y=.98)
    fig.text(.5,.025,'4 fixed reference images + 1 current image; no query history. Progress = sum(p × [0, 1/3, 2/3, 1]).',ha='center',fontsize=10)
    fig.subplots_adjust(left=.065,right=.985,top=.87,bottom=.17,hspace=.35,wspace=.8)
    for ext in ('png','pdf','svg'):
        fig.savefig(output/f'icl_progress_comparison.{ext}', dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'logs/icl_4b_astralabel_001/checkpoint-15000')
    parser.add_argument('--input-dir',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--gpus',default='0,1')
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args(); args.checkpoint=args.checkpoint.resolve(); args.input_dir=args.input_dir.resolve()
    state=json.loads((args.checkpoint/'icl_state.json').read_text())
    assert state['model']=='4b'
    step=state['updates']; name=f'icl_4b_astralabel_001 / step {step}'
    output=(args.output or args.input_dir/f'icl_eval_astralabel_step{step}').resolve(); output.mkdir(parents=True,exist_ok=True)
    gpus=args.gpus.split(',')
    if len(gpus)!=2 or len(set(gpus))!=2:parser.error('Provide two distinct GPU indices')
    arrays=read_frames(args.input_dir)
    provenance=output/'provenance'; provenance.mkdir(exist_ok=True)
    for relative in ['eval_figure/run_icl_astralabel_pen_cup.py','eval_figure/run_icl_pen_cup.py',
                     'eval_figure/plot_icl_drawer_progress.py','eval_figure/icl_checkpoint_loader.py',
                     'robometer/icl_progress/collator.py','robometer/icl_progress/model.py','robometer/icl_progress/targets.py']:
        target=provenance/relative; target.parent.mkdir(parents=True,exist_ok=True); target.write_bytes((ROOT/relative).read_bytes())
    def run_one(spec,gpu):
        ref,keys=spec; dest=output/('ref'+ref+'_'+'_'.join(map(str,keys))); dest.mkdir(exist_ok=True)
        if not (dest/'predictions.json').exists():
            if args.plot_only:raise FileNotFoundError(dest/'predictions.json')
            cmd=[sys.executable,str(ROOT/'eval_figure/run_icl_pen_cup.py'),'--checkpoint',str(args.checkpoint),
                 '--input-dir',str(args.input_dir),'--output',str(dest),'--reference-id',ref,
                 '--keyframes',*map(str,keys),'--batch-size',str(args.batch_size),'--min-free-gpu-mib','35000']
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                     OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
            write_json(dest/'invocation.json',dict(command=cmd,gpu=gpu))
            print(f'START reference {ref}, GPU {gpu}',flush=True)
            with (dest/'run.log').open('a') as log:
                subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        r=json.loads((dest/'predictions.json').read_text())
        audit(r,arrays,args.checkpoint,args.batch_size,ref,keys)
        assert r['training_state']['updates']==step and r['explicit_anchor_progress']
        report=json.loads((dest/'checkpoint_load_report.json').read_text())
        assert report['missing_keys']==report['unexpected_keys']==[]
        assert report['explicit_anchor_progress'] and report['collator_exact_training_equivalence']
        assert (dest/'COMPLETE.json').exists()
        print(f'DONE reference {ref}: 96 queries',flush=True)
        return r
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(run_one,REFERENCES,gpus))
    assert results[0]['frame_sha256']==results[1]['frame_sha256']
    render(results,arrays,output,name)
    with (output/'all_predictions.csv').open('w') as f:
        w=csv.writer(f); w.writerow(['model','reference_id','trajectory_id','frame_index','progress','prob_0','prob_1_3','prob_2_3','prob_1'])
        for r in results:
            for row in r['trajectories']:
                w.writerows([name,r['reference_id'],row['id'],i,p,*probs] for i,p,probs in zip(row['frame_indices'],row['progress'],row['probabilities']))
    write_json(output/'validation.json',dict(checkpoint=str(args.checkpoint),updates=step,total_queries=192,
        references=[dict(id=ref,keyframes=keys) for ref,keys in REFERENCES],anchor_progress=ANCHORS,
        strict_weight_loading_verified=True,training_input_equivalence_verified=True,explicit_anchor_progress=True,
        probabilities_verified=True,input_images_identical=True,query_history=False,
        batch_vs_single=[r['batch_vs_single_check'] for r in results]))
    (output/'README.txt').write_text(f'{name}\nTask: {TASK}\nReference 2: [0,7,15,31]; reference 1: [0,7,18,31].\n'
        'Anchor progress: [0,1/3,2/3,1], equally spaced by keyframe order, not frame index.\n'
        'All 32 frames from all three trajectories are independently evaluated for each reference.\n'
        'Raw probability-weighted predictions; no smoothing or forced endpoints; no query history.\n'
        'FP32 checkpoint weights with BF16 autocast; batch size '+str(args.batch_size)+'.\n')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Astra ICL pen/cup</title>'
        '<style>body{font-family:system-ui;max-width:1600px;margin:30px auto}img{width:100%}</style>'
        f'<h1>{name}</h1><p>{TASK}</p><p>Reference 2: [0,7,15,31]; reference 1: [0,7,18,31]. Anchors: 0%, 33.3%, 66.7%, 100%.</p>'
        '<p><a href="icl_progress_comparison.pdf">PDF</a> | <a href="all_predictions.csv">CSV</a></p>'
        '<img src="icl_progress_comparison.png">')
    print(f'COMPLETE: {output}',flush=True)


if __name__=='__main__':
    main()
