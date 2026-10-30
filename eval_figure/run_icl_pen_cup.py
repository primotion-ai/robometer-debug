#!/usr/bin/env python3
"""Evaluate the three local pen/cup trajectories with four saved ICL checkpoints."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval_figure.plot_icl_drawer_progress import build_inputs, write_json

TASK = 'pick the pen and place it on the cup'
KEYS = [0, 7, 15, 31]
ANCHORS = [0., 1/3, 2/3, 1.]
SPECS = [('27b',4000,'icl_27b_32gpu_001'),('27b',5000,'icl_27b_32gpu_001'),
         ('4b',9000,'icl_4b_001'),('4b',12000,'icl_4b_001')]
DEFAULT = ROOT/'eval_figure'/TASK


def read_frames(folder):
    arrays={}
    for uid in ('1','2','3'):
        with np.load(folder/f'{uid}_frames.npz',allow_pickle=False) as f:
            a=f['frames'].copy()
        assert a.shape==(32,256,320,3) and a.dtype==np.uint8
        metadata=json.loads((folder/f'{uid}_metadata.json').read_text())
        assert hashlib.sha256(a.tobytes()).hexdigest()==metadata['frames_sha256']
        arrays[uid]=a
    return arrays


def audit(r, arrays, checkpoint, batch_size, reference_id, keys):
    assert r['checkpoint']==str(checkpoint.resolve()) and r['task']==TASK
    assert r['reference_id']==reference_id and r['reference_frame_indices']==keys and r['anchor_progress']==ANCHORS
    assert r['batch_size']==batch_size and r['query_history'] is False
    assert r['batch_vs_single_check']['passed'] and r['training_format_verified']
    assert r['frame_sha256']=={uid:hashlib.sha256(a.tobytes()).hexdigest() for uid,a in arrays.items()}
    assert len(r['trajectories'])==3 and {t['id'] for t in r['trajectories']}==set(arrays)
    for t in r['trajectories']:
        p=np.asarray(t['probabilities']);l=np.asarray(t['logits']);v=np.asarray(t['progress'])
        assert t['frame_indices']==list(range(32)) and p.shape==l.shape==(32,4) and v.shape==(32,)
        assert np.isfinite(p).all() and np.isfinite(l).all() and np.isfinite(v).all()
        assert ((p>=0)&(p<=1)).all() and ((v>=0)&(v<=1)).all()
        np.testing.assert_allclose(p.sum(-1),1,atol=1e-6)
        np.testing.assert_allclose(p@np.asarray(ANCHORS),v,atol=1e-6)
        e=np.exp(l-l.max(-1,keepdims=True))
        np.testing.assert_allclose(e/e.sum(-1,keepdims=True),p,atol=1e-6)


def worker(args,arrays):
    import torch
    from omegaconf import OmegaConf
    from transformers import AutoProcessor
    from robometer.icl_progress.collator import ICLCollator
    from robometer.icl_progress.targets import FrameSelection,ProgressSelection,soft_target
    from eval_figure.icl_checkpoint_loader import load_icl_checkpoint
    keys=args.keyframes;reference_id=args.reference_id
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'predictions.json').exists():
        raise FileExistsError('Refusing to overwrite cached inference')
    checkpoint=args.checkpoint.resolve()
    cfg=OmegaConf.load(checkpoint/'icl_config.yaml')
    state=json.loads((checkpoint/'icl_state.json').read_text())
    assert cfg.model.name==state['model'] and cfg.model.precision=='bf16' and cfg.data.max_keyframes>=4
    torch.manual_seed(42)
    model,report=load_icl_checkpoint(cfg,checkpoint,min_free_gpu_mib=args.min_free_gpu_mib)
    processor=AutoProcessor.from_pretrained(checkpoint/'processor',local_files_only=True)
    explicit_anchors=cfg.data.get('backend')=='astra'
    refs=[ICLCollator._pil(arrays[reference_id][k]) for k in keys]
    def inputs(jobs):
        batch=build_inputs(processor,refs,[ICLCollator._pil(arrays[u][i]) for u,i in jobs],
                           cfg.data.max_keyframes,cfg.data.max_pixels,TASK)
        if explicit_anchors:
            progress=torch.zeros(len(jobs),cfg.data.max_keyframes,dtype=torch.float32)
            progress[:,:4]=torch.tensor(ANCHORS)
            batch['anchor_progress']=progress
        return batch
    probe=next(i for i in range(keys[0]+1,keys[-1]) if i not in keys)
    selection=FrameSelection(tuple(keys),probe,soft_target(keys,probe))
    if explicit_anchors:
        selection=ProgressSelection(tuple(keys),probe,selection.target,tuple(ANCHORS),
                                    sum(p*a for p,a in zip(selection.target,ANCHORS)))
    actual=inputs([(reference_id,probe)])
    expected=ICLCollator(processor,args.input_dir,cfg.data.max_keyframes,cfg.data.max_pixels)([{'samples':[
        {'trajectory':dict(task=TASK,frames=str((args.input_dir/f'{reference_id}_frames.npz').resolve())),
         'selection':selection}]}])
    assert set(actual)==set(expected)-{'labels'}
    for key in actual:
        torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
    assert actual['image_grid_thw'].tolist()==[[1,16,20]]*5
    report.update(collator_exact_training_equivalence=True,image_grid_thw=actual['image_grid_thw'].tolist(),
                  explicit_anchor_progress=explicit_anchors)
    write_json(dest/'checkpoint_load_report.json',report)
    print('Strict checkpoint load and training-format equivalence passed',flush=True)
    def predict(jobs):
        inp={k:v.to('cuda:0') for k,v in inputs(jobs).items()}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(**inp)['logits'].float()
        probs=logits.softmax(-1)
        assert torch.isfinite(logits[:,:4]).all() and torch.isfinite(probs).all()
        assert torch.count_nonzero(probs[:,4:])==0
        torch.testing.assert_close(probs[:,:4].sum(-1),torch.ones(len(jobs),device='cuda:0'),atol=1e-6,rtol=1e-6)
        return logits[:,:4].cpu(),probs[:,:4].cpu()
    collected={uid:dict(id=uid,frame_indices=[],progress=[],probabilities=[],logits=[]) for uid in arrays}
    jobs=[(uid,i) for uid in arrays for i in range(32)]
    check=None
    for offset in range(0,len(jobs),args.batch_size):
        batch=jobs[offset:offset+args.batch_size];logits,probs=predict(batch)
        if offset==0:
            _,single=predict(batch[:1]);error=float((single[0]-probs[0]).abs().max())
            assert error<=.02,f'Batch/single difference: {error}'
            check=dict(passed=True,max_probability_difference=error,tolerance=.02,trajectory_id=batch[0][0],frame_index=batch[0][1])
        values=probs@torch.tensor(ANCHORS)
        for j,(uid,i) in enumerate(batch):
            row=collected[uid];row['frame_indices'].append(i);row['progress'].append(float(values[j]))
            row['probabilities'].append(probs[j].tolist());row['logits'].append(logits[j].tolist())
        print(f'PROGRESS {offset+len(batch)}/96',flush=True)
    result=dict(checkpoint=str(checkpoint),training_state=state,task=TASK,reference_id=reference_id,reference_frame_indices=keys,
        anchor_progress=ANCHORS,explicit_anchor_progress=explicit_anchors,index_base=0,batch_size=args.batch_size,query_history=False,training_format_verified=True,
        batch_vs_single_check=check,frame_sha256={uid:hashlib.sha256(a.tobytes()).hexdigest() for uid,a in arrays.items()},
        trajectories=list(collected.values()),image_size_width_height=[320,256])
    audit(result,arrays,checkpoint,args.batch_size,reference_id,keys)
    write_json(dest/'predictions.json',result)
    with (dest/'predictions.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['trajectory_id','frame_index','progress','prob_0','prob_1_3','prob_2_3','prob_1'])
        for row in result['trajectories']:
            w.writerows([row['id'],i,v,*p] for i,v,p in zip(row['frame_indices'],row['progress'],row['probabilities']))
    write_json(dest/'COMPLETE.json',dict(queries=96,trajectories=3,strict_loading_verified=True,training_format_verified=True,probabilities_verified=True))


def render(results,arrays,out):
    reference_id=results[0][1]['reference_id'];keys=results[0][1]['reference_frame_indices']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors={'1':'#d97706','2':'#2563eb','3':'#16a34a'}
    fig=plt.figure(figsize=(16,12));grid=fig.add_gridspec(3,4,height_ratios=[3,3,1.4])
    for n,(name,r) in enumerate(results):
        ax=fig.add_subplot(grid[n//2,(n%2)*2:(n%2)*2+2])
        for row in r['trajectories']:
            uid=row['id'];ref=uid==reference_id
            ax.plot(row['frame_indices'],row['progress'],color=colors[uid],linestyle='--' if ref else '-',
                    marker='o',markersize=3,linewidth=2.3 if ref else 1.8)
            if ref:
                ax.scatter(keys,[row['progress'][k] for k in keys],marker='D',s=65,facecolors='#facc15',edgecolors=colors[uid],zorder=5)
        for k in keys:ax.axvline(k,color=colors[reference_id],linestyle=':',alpha=.2)
        ax.set(title=name,xlim=(-.6,31.6),ylim=(-.025,1.025),xlabel='Query frame index (zero-based)',ylabel='Probability-weighted progress')
        ax.set_xticks(sorted(set([0,4,11,19,23,27,31]+keys)));ax.set_yticks(ANCHORS,['0%','33.3%','66.7%','100%']);ax.grid(alpha=.22)
    for n,(k,p) in enumerate(zip(keys,ANCHORS)):
        ax=fig.add_subplot(grid[2,n]);ax.imshow(arrays[reference_id][k]);ax.axis('off');ax.set_title(f'Trajectory {reference_id} / frame {k}\nAnchor {p:.1%}',fontsize=10)
    handles=[Line2D([0],[0],color=colors[uid],linewidth=2,linestyle='--' if uid==reference_id else '-',
                   label=f'Trajectory {uid}'+(' (ICL reference)' if uid==reference_id else '')) for uid in arrays]
    handles.append(Line2D([0],[0],color=colors[reference_id],marker='D',markerfacecolor='#facc15',linestyle='None',label='Reference keyframes on predicted curve'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.035),ncol=4,fontsize=10,frameon=False)
    fig.suptitle(TASK+'\nEach query: 4 fixed reference images + one current image; no query history',fontsize=16,y=.98)
    fig.text(.5,.015,'Progress = sum(p × [0, 1/3, 2/3, 1]). Raw predictions; no smoothing or forced endpoints.',ha='center',fontsize=10)
    fig.subplots_adjust(left=.065,right=.985,top=.90,bottom=.12,hspace=.48,wspace=.42)
    for ext in ('png','pdf','svg'):fig.savefig(out/f'icl_progress_comparison.{ext}',dpi=200)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path,default=DEFAULT);p.add_argument('--output',type=Path)
    p.add_argument('--gpu',default='0');p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--reference-id',choices=['1','2','3'],default='2')
    p.add_argument('--keyframes',type=int,nargs=4,default=KEYS)
    p.add_argument('--gpus',help='Four comma-separated GPU indices for concurrent checkpoint workers')
    p.add_argument('--min-free-gpu-mib',type=int,default=0)
    p.add_argument('--checkpoint',type=Path);p.add_argument('--plot-only',action='store_true')
    args=p.parse_args();args.input_dir=args.input_dir.resolve()
    default_output='icl_eval' if args.reference_id=='2' and args.keyframes==KEYS else 'icl_eval_ref'+args.reference_id+'_'+'_'.join(map(str,args.keyframes))
    args.output=(args.output or args.input_dir/default_output).resolve()
    if args.keyframes!=sorted(set(args.keyframes)) or args.keyframes[0]<0 or args.keyframes[-1]>31:
        p.error('Keyframes must be four distinct increasing indices within [0,31]')
    if args.keyframes[-1]-args.keyframes[0]<=3:p.error('Need a non-keyframe query for training-format validation')
    if args.batch_size<1:p.error('batch-size must be positive')
    arrays=read_frames(args.input_dir)
    if args.checkpoint:
        worker(args,arrays);return
    args.output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
    gpus=args.gpus.split(',') if args.gpus else [args.gpu]*len(SPECS)
    if len(gpus)!=len(SPECS):p.error('--gpus requires four GPU indices')
    if args.gpus and len(set(gpus))!=len(gpus):p.error('Concurrent workers require distinct GPUs')
    def run_one(spec,gpu):
        model,step,run=spec
        ckpt=ROOT/'logs'/run/f'checkpoint-{step}';dest=args.output/f'icl_{model}_step{step}';dest.mkdir(exist_ok=True)
        path=dest/'predictions.json'
        if not path.exists():
            if args.plot_only:raise FileNotFoundError(path)
            cmd=[sys.executable,str(Path(__file__).resolve()),'--input-dir',str(args.input_dir),'--output',str(dest),
                 '--checkpoint',str(ckpt),'--batch-size',str(args.batch_size),
                 '--reference-id',args.reference_id,'--keyframes',*map(str,args.keyframes),
                 '--min-free-gpu-mib',str(max(args.min_free_gpu_mib,165000 if model=='27b' else 35000))]
            write_json(dest/'invocation.json',dict(command=cmd,gpu=gpu))
            print(f'START {model}/{step}',flush=True)
            with (dest/'run.log').open('a') as f:subprocess.run(cmd,cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
        r=json.loads(path.read_text());audit(r,arrays,ckpt,args.batch_size,args.reference_id,args.keyframes)
        assert r['training_state']['model']==model and r['training_state']['updates']==step
        report=json.loads((dest/'checkpoint_load_report.json').read_text())
        assert report['missing_keys']==report['unexpected_keys']==[] and report['collator_exact_training_equivalence']
        print(f'DONE {model}/{step}',flush=True)
        return (f'ICL {model.upper()} / step {step}',r)
    with ThreadPoolExecutor(max_workers=4 if args.gpus else 1) as pool:
        results=list(pool.map(run_one,SPECS,gpus))
    render(results,arrays,args.output)
    with (args.output/'all_predictions.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['model','trajectory_id','frame_index','progress'])
        for name,r in results:
            for row in r['trajectories']:w.writerows([name,row['id'],i,v] for i,v in zip(row['frame_indices'],row['progress']))
    write_json(args.output/'validation.json',dict(models=[n for n,_ in results],total_queries=384,trajectories=3,frames_per_trajectory=32,
        reference_id=args.reference_id,keyframes=args.keyframes,anchors=ANCHORS,task=TASK,image_size_width_height=[320,256],
        strict_weight_loading_verified=True,training_input_equivalence_verified=True,probabilities_verified=True,input_images_identical_across_models=True))
    (args.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Pen / cup ICL progress</title><style>body{font-family:system-ui;max-width:1500px;margin:30px auto}img{width:100%}</style>'
        '<h1>'+TASK+f'</h1><p>Reference: trajectory {args.reference_id}, zero-based frames {args.keyframes}, anchors [0,1/3,2/3,1]. Four checkpoints, 3 trajectories, 32 queries each.</p>'
        '<p><a href="icl_progress_comparison.pdf">PDF</a> · <a href="icl_progress_comparison.svg">SVG</a> · <a href="all_predictions.csv">CSV</a></p><img src="icl_progress_comparison.png">')
    provenance=args.output/'provenance';provenance.mkdir(exist_ok=True)
    for file in [Path(__file__),ROOT/'eval_figure/plot_icl_drawer_progress.py',ROOT/'eval_figure/icl_checkpoint_loader.py']:
        (provenance/file.name).write_bytes(file.read_bytes())
    print(f'COMPLETE: {args.output}',flush=True)


if __name__=='__main__':main()
