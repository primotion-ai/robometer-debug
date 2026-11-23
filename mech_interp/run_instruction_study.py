"""Parallel runner on 2 B200 GPUs for Stage 3c/4c Counterfactual Language Instruction Conditioning."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mech_interp.data import load_ood_subset
from mech_interp.instruction_conditioning_analysis import (
    INSTRUCTION_CONDITIONS,
    run_stage3c_instruction_conditioning,
)
from mech_interp.loader import MODEL_SPECS, load_mech_model
from mech_interp.sam2_segmenter import ensure_sam2_masks_cached, load_cucumber_cross_embodiment


ALL_MODELS = [
    'base_4b',
    'temporal_4b',
    'yuheng_4b',
    'base_27b',
    'temporal_27b',
    'yuheng_27b',
]
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / 'outputs'


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def _load_batch1_circuit_heads(per_model_dir: Path, mkey: str) -> List[Tuple[int, int]]:
    s1_path = per_model_dir / f'{mkey}_step1.json'
    if s1_path.exists():
        s1 = json.loads(s1_path.read_text())
        return [(int(x[0]), int(x[1])) for x in s1.get('top5pct_pw_heads', [])]
    comb_path = per_model_dir / f'{mkey}.json'
    if comb_path.exists():
        s1 = json.loads(comb_path.read_text()).get('step1', {})
        return [(int(x[0]), int(x[1])) for x in s1.get('top5pct_pw_heads', [])]
    return []


def run_worker(model_keys: List[str], out_dir: Path, batch_size: int = 16, skip_existing: bool = True) -> None:
    per_model_dir = out_dir / 'per_model'
    per_model_dir.mkdir(parents=True, exist_ok=True)

    cuc_trajs = load_cucumber_cross_embodiment()
    xarm_trajs = load_ood_subset(verify_hashes=False)
    mask_cache = ensure_sam2_masks_cached(cuc_trajs + xarm_trajs, out_dir / 'batch2_sam2_masks', num_gpus=1)

    for mkey in model_keys:
        out_path = per_model_dir / f'{mkey}_stage3c_instr.json'
        if skip_existing and out_path.exists():
            print(f'[InstrWorker] Skipping {mkey} (already exists: {out_path})', flush=True)
            continue

        t0 = time.time()
        print(f'[InstrWorker] Loading {mkey} ...', flush=True)
        model, processor, cfg, ctrl, report = load_mech_model(mkey, device='cuda:0')
        circuit_heads = _load_batch1_circuit_heads(per_model_dir, mkey)
        print(f'[InstrWorker] Loaded {mkey} in {time.time() - t0:.1f}s (circuit_heads={len(circuit_heads)})', flush=True)

        partial_path = per_model_dir / f'{mkey}_stage3c_partial_cuc.json'
        if skip_existing and partial_path.exists():
            cuc_res = json.loads(partial_path.read_text())
            print(f'[InstrWorker] {mkey} loaded cached Cucumber partial checkpoint!', flush=True)
        else:
            t_cuc = time.time()
            cuc_res = run_stage3c_instruction_conditioning(
                model=model,
                processor=processor,
                cfg=cfg,
                ctrl=ctrl,
                report=report,
                trajectories=cuc_trajs,
                mask_cache=mask_cache,
                circuit_heads_lh=circuit_heads,
                cohort_name='cucumber',
                batch_size=batch_size,
            )
            partial_path.write_text(json.dumps(cuc_res))
            print(f'[InstrWorker] {mkey} Cucumber 4-instructions done & checkpointed in {time.time() - t_cuc:.1f}s', flush=True)

        t_x = time.time()
        xarm_res = run_stage3c_instruction_conditioning(
            model=model,
            processor=processor,
            cfg=cfg,
            ctrl=ctrl,
            report=report,
            trajectories=xarm_trajs,
            mask_cache=mask_cache,
            circuit_heads_lh=circuit_heads,
            cohort_name='xarm',
            batch_size=batch_size,
            resume_state_path=(per_model_dir / f'{mkey}_stage3c_state_xarm.pkl') if skip_existing else None,
        )
        print(f'[InstrWorker] {mkey} USC xArm 4-instructions done in {time.time() - t_x:.1f}s', flush=True)

        payload = {
            'model_key': mkey,
            'label': MODEL_SPECS[mkey]['label'],
            'cucumber': cuc_res,
            'xarm': xarm_res,
        }
        _atomic_write_json(out_path, payload)
        print(f'[InstrWorker] Saved {out_path} (total {time.time() - t0:.1f}s)', flush=True)

        ctrl.remove_hooks()
        del model, processor, cfg, ctrl
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_summary(out_dir: Path) -> None:
    per_model_dir = out_dir / 'per_model'
    rows = []
    summary = {}
    for mkey in ALL_MODELS:
        p = per_model_dir / f'{mkey}_stage3c_instr.json'
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        summary[mkey] = {}
        for cohort in ('cucumber', 'xarm'):
            summary[mkey][cohort] = {}
            for cond in INSTRUCTION_CONDITIONS:
                cd = d[cohort]['conditions'][cond]
                pw = cd['region_attention']['circuit_top5pct_pw_heads']
                ah = cd['region_attention']['all_heads']
                tg_pw = cd['task_text_grounding']['circuit_top5pct_pw_heads']
                tg_ah = cd['task_text_grounding']['all_heads']
                pm = cd['prediction_metrics']
                rec = {
                    'model_key': mkey,
                    'cohort': cohort,
                    'condition': cond,
                    'all_hop1_obj_obj_enr': round(ah['hop1_obj_to_obj_enrichment'], 4),
                    'all_hop1_emb_emb_enr': round(ah['hop1_emb_to_emb_enrichment'], 4),
                    'pw_hop1_obj_obj_enr': round(pw['hop1_obj_to_obj_enrichment'], 4),
                    'pw_hop1_bracket_obj_obj_enr': round(pw['hop1_bracket_obj_to_obj_enrichment'], 4),
                    'pw_hop1_emb_emb_enr': round(pw['hop1_emb_to_emb_enrichment'], 4),
                    'pw_hop1_obj_vs_emb_sel': round(pw['hop1_obj_vs_emb_selectivity'], 4),
                    'pw_hop2_ref_obj_enr': round(pw['hop2_ref_obj_enrichment'], 4),
                    'pw_hop2_ref_emb_enr': round(pw['hop2_ref_emb_enrichment'], 4),
                    'pw_hop2_ref_obj_vs_emb_sel': round(pw['hop2_ref_obj_vs_emb_selectivity'], 4),
                    'pw_hop2_qry_obj_enr': round(pw['hop2_qry_obj_enrichment'], 4),
                    'pw_hop2_qry_emb_enr': round(pw['hop2_qry_emb_enrichment'], 4),
                    'all_qvis_obj_vs_emb_to_task': round(tg_ah['qvis_obj_vs_emb_to_task_ratio'], 4),
                    'pw_qvis_obj_vs_emb_to_task': round(tg_pw['qvis_obj_vs_emb_to_task_ratio'], 4),
                    'pw_rvis_obj_vs_emb_to_task': round(tg_pw['rvis_obj_vs_emb_to_task_ratio'], 4),
                    'pw_qpos_to_task_pct': round(tg_pw['qpos_to_task_mass_pct'], 4),
                    'gt_mae_pct': round(pm['gt_mae_pct'], 4),
                    'drift_vs_orig_pct': round(pm['drift_vs_orig_instr_pct'], 4),
                    'within_acc_pct': round(pm['within_pairwise_acc'], 4),
                    'cross_acc_pct': round(pm['cross_pairwise_acc'], 4),
                    'mean_spearman': round(pm['mean_traj_spearman_vs_gt'], 4),
                    'robot_succ_terminal_pct': round(pm.get('robot_succ_terminal_pct', -1.0), 4),
                    'wuji_fail_terminal_pct': round(pm.get('wuji_fail_terminal_pct', -1.0), 4),
                }
                rows.append(rec)
                summary[mkey][cohort][cond] = rec

    _atomic_write_json(out_dir / 'stage3c_instruction_summary.json', summary)
    if rows:
        csv_path = out_dir / 'stage3c_instruction_conditioning_summary.csv'
        with csv_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f'[InstrMaster] Wrote {csv_path} ({len(rows)} rows)', flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-models', type=str, default='')
    parser.add_argument('--out-dir', type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--gpu0', type=str, default='base_4b,temporal_4b,yuheng_27b')
    parser.add_argument('--gpu1', type=str, default='yuheng_4b,base_27b,temporal_27b')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--no-skip', action='store_true')
    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    if args.aggregate_only:
        aggregate_summary(out_dir)
        return
    if args.worker_models:
        mkeys = [m.strip() for m in args.worker_models.split(',') if m.strip()]
        run_worker(mkeys, out_dir=out_dir, batch_size=args.batch_size, skip_existing=not args.no_skip)
        return

    log_dir = out_dir / 'worker_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    gpu_groups = []
    if args.gpu0.strip(): gpu_groups.append((0, [x.strip() for x in args.gpu0.split(',') if x.strip()]))
    if args.gpu1.strip(): gpu_groups.append((1, [x.strip() for x in args.gpu1.split(',') if x.strip()]))

    def _launch(gpu_id: int, models: List[str]) -> Tuple[int, int, str]:
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
        log_path = log_dir / f'instr_gpu{gpu_id}_{"_".join(models)}.log'
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            '--worker-models', ','.join(models),
            '--out-dir', str(out_dir),
            '--batch-size', str(args.batch_size),
        ]
        if args.no_skip:
            cmd.append('--no-skip')
        with log_path.open('w') as lf:
            proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
        return gpu_id, rc, str(log_path)

    t0 = time.time()
    print('[InstrMaster] Launching 2 B200 workers for Stage 3c/4c instruction study...', flush=True)
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(_launch, gid, ms) for gid, ms in gpu_groups]
        for fut in as_completed(futs):
            gid, rc, lp = fut.result()
            print(f'[InstrMaster] GPU {gid} finished with code {rc} (log: {lp})', flush=True)
            if rc != 0:
                raise RuntimeError(f'Worker on GPU {gid} failed! Check {lp}')

    aggregate_summary(out_dir)
    print(f'[InstrMaster] All 6 models completed in {time.time() - t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
