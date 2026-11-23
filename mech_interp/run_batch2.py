"""Orchestrator for Batch 2 Mechanistic Interpretability (Stages 3, 4a, and 4b across 6 models on 4 B200 GPUs)."""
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

# Ensure robometer root is importable when invoked directly as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mech_interp.counterfactual_occlusion_analysis import (
    render_counterfactual_examples_strip,
    run_stage4a_counterfactual_occlusion,
)
from mech_interp.data import load_ood_subset
from mech_interp.loader import load_mech_model
from mech_interp.plot_batch2 import plot_all_batch2_figures
from mech_interp.probing_analysis import run_stage4b_layerwise_probing
from mech_interp.region_attention_analysis import run_stage3_region_attention
from mech_interp.sam2_segmenter import (
    ensure_sam2_masks_cached,
    load_cucumber_cross_embodiment,
    load_multi_embodiment_probe_suite,
    render_sam2_qa_sheets,
)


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


def run_worker(
    model_keys: List[str],
    out_dir: Path,
    batch_size: int = 16,
    skip_existing: bool = True,
    stages: List[str] | None = None,
) -> None:
    stage_set = set(stages or ["3", "4a", "4b"])
    per_model_dir = out_dir / 'per_model'
    per_model_dir.mkdir(parents=True, exist_ok=True)

    cuc_trajs = load_cucumber_cross_embodiment()
    xarm_trajs = load_ood_subset(verify_hashes=False)
    mask_cache = ensure_sam2_masks_cached(cuc_trajs + xarm_trajs, out_dir / 'batch2_sam2_masks', num_gpus=1)
    probe_trajs, probe_meta = load_multi_embodiment_probe_suite(max_per_robot=12)

    for mkey in model_keys:
        s3_path = per_model_dir / f'{mkey}_stage3.json'
        s4a_path = per_model_dir / f'{mkey}_stage4a.json'
        s4b_path = per_model_dir / f'{mkey}_stage4b.json'

        req_paths = [(st, ph) for st, ph in [("3", s3_path), ("4a", s4a_path), ("4b", s4b_path)] if st in stage_set]
        if skip_existing and all(ph.exists() for _, ph in req_paths):
            print(f'[Worker] Skipping {mkey} (all Stage 3, 4a, 4b JSONs exist)', flush=True)
            continue

        t0 = time.time()
        print(f'[Worker] Loading {mkey} on cuda:0 ...', flush=True)
        model, processor, cfg, ctrl, report = load_mech_model(mkey, device='cuda:0')
        circuit_heads = _load_batch1_circuit_heads(per_model_dir, mkey)
        print(
            f'[Worker] Loaded {mkey} in {time.time() - t0:.1f}s (Batch-1 circuit heads={len(circuit_heads)})',
            flush=True,
        )

        # Stage 3: SAM2 Region Attention Routing (Cucumber + USC xArm)
        s3_res = None
        if "3" not in stage_set:
            if s3_path.exists():
                s3_res = json.loads(s3_path.read_text())
        elif skip_existing and s3_path.exists():
            print(f'[Worker] Reusing cached Stage 3 for {mkey}', flush=True)
            s3_res = json.loads(s3_path.read_text())
        else:
            t_s3 = time.time()
            print(f'[Worker] Running Stage 3 (Region Attention) for {mkey} ...', flush=True)
            s3_cuc = run_stage3_region_attention(
                model=model,
                processor=processor,
                cfg=cfg,
                ctrl=ctrl,
                report=report,
                trajectories=cuc_trajs,
                mask_cache=mask_cache,
                circuit_heads_lh=circuit_heads,
                cohort_name='cucumber',
                batch_size=min(batch_size, 16),
            )
            s3_xarm = run_stage3_region_attention(
                model=model,
                processor=processor,
                cfg=cfg,
                ctrl=ctrl,
                report=report,
                trajectories=xarm_trajs,
                mask_cache=mask_cache,
                circuit_heads_lh=circuit_heads,
                cohort_name='xarm',
                batch_size=min(batch_size, 16),
            )
            s3_res = {
                'model_key': mkey,
                'label': report['label'],
                'cucumber': s3_cuc,
                'xarm': s3_xarm,
            }
            _atomic_write_json(s3_path, s3_res)
            print(f'[Worker] Finished Stage 3 for {mkey} in {time.time() - t_s3:.1f}s', flush=True)

        # Stage 4a: Counterfactual Semantic Region Occlusion (Cucumber + USC xArm)
        if "4a" not in stage_set:
            pass
        elif skip_existing and s4a_path.exists():
            print(f'[Worker] Reusing cached Stage 4a for {mkey}', flush=True)
        else:
            t_s4a = time.time()
            print(f'[Worker] Running Stage 4a (Counterfactual Occlusion) for {mkey} ...', flush=True)
            s4a_cuc = run_stage4a_counterfactual_occlusion(
                model=model,
                processor=processor,
                cfg=cfg,
                ctrl=ctrl,
                report=report,
                trajectories=cuc_trajs,
                mask_cache=mask_cache,
                cohort_name='cucumber',
                clean_predictions=(s3_res['cucumber'].get('clean_predictions') if s3_res else None),
                batch_size=batch_size,
                keep_per_frame_curves=True,
            )
            s4a_xarm = run_stage4a_counterfactual_occlusion(
                model=model,
                processor=processor,
                cfg=cfg,
                ctrl=ctrl,
                report=report,
                trajectories=xarm_trajs,
                mask_cache=mask_cache,
                cohort_name='xarm',
                clean_predictions=(s3_res['xarm'].get('clean_predictions') if s3_res else None),
                batch_size=batch_size,
                keep_per_frame_curves=False,
            )
            s4a_res = {
                'model_key': mkey,
                'label': report['label'],
                'cucumber': s4a_cuc,
                'xarm': s4a_xarm,
            }
            _atomic_write_json(s4a_path, s4a_res)
            print(f'[Worker] Finished Stage 4a for {mkey} in {time.time() - t_s4a:.1f}s', flush=True)

        # Stage 4b: Layer-by-Layer Information Bottleneck Probing & 256-D Manifold
        if "4b" not in stage_set:
            pass
        elif skip_existing and s4b_path.exists():
            print(f'[Worker] Reusing cached Stage 4b for {mkey}', flush=True)
        else:
            t_s4b = time.time()
            print(f'[Worker] Running Stage 4b (Layerwise Probing & 256-D Manifold) for {mkey} ...', flush=True)
            s4b_core = run_stage4b_layerwise_probing(
                model=model,
                processor=processor,
                cfg=cfg,
                ctrl=ctrl,
                report=report,
                probe_trajectories=probe_trajs,
                probe_meta=probe_meta,
                batch_size=batch_size,
            )
            s4b_res = {
                'model_key': mkey,
                'label': report['label'],
                **s4b_core,
            }
            _atomic_write_json(s4b_path, s4b_res)
            print(f'[Worker] Finished Stage 4b for {mkey} in {time.time() - t_s4b:.1f}s', flush=True)

        ctrl.remove_hooks()
        del model, processor, ctrl
        gc.collect()
        torch.cuda.empty_cache()


def aggregate_and_plot(out_dir: Path, model_keys: List[str] = ALL_MODELS) -> None:
    per_model_dir = out_dir / 'per_model'
    s3_all: Dict[str, Dict] = {}
    s4a_all: Dict[str, Dict] = {}
    s4b_all: Dict[str, Dict] = {}

    for mk in model_keys:
        p3 = per_model_dir / f'{mk}_stage3.json'
        p4a = per_model_dir / f'{mk}_stage4a.json'
        p4b = per_model_dir / f'{mk}_stage4b.json'
        if p3.exists():
            s3_all[mk] = json.loads(p3.read_text())
        if p4a.exists():
            s4a_all[mk] = json.loads(p4a.read_text())
        if p4b.exists():
            s4b_all[mk] = json.loads(p4b.read_text())

    # 1. Stage 3 CSV
    s3_csv = out_dir / 'stage3_region_attention_summary.csv'
    s3_fields = [
        'model_key', 'cohort', 'head_subset',
        'hop1_obj_to_obj_enr', 'hop1_bracket_obj_to_obj_enr', 'hop1_taskfg_enr',
        'hop1_emb_to_emb_enr', 'hop1_obj_vs_emb_selectivity',
        'hop2_ref_obj_enr', 'hop2_ref_taskfg_enr', 'hop2_ref_emb_enr', 'hop2_ref_obj_vs_emb_selectivity',
        'hop2_qry_obj_enr', 'hop2_qry_emb_enr',
    ]
    with s3_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=s3_fields)
        w.writeheader()
        for mk, s3 in s3_all.items():
            for cohort in ('cucumber', 'xarm'):
                ov = s3[cohort]['overall']
                for hs_key, hs_name in [('all_heads', 'all_heads'), ('circuit_top5pct_pw_heads', 'top5pct_pw_circuit')]:
                    d = ov[hs_key]
                    w.writerow({
                        'model_key': mk,
                        'cohort': cohort,
                        'head_subset': hs_name,
                        'hop1_obj_to_obj_enr': f"{d['hop1_obj_to_obj_enrichment']:.4f}",
                        'hop1_bracket_obj_to_obj_enr': f"{d['hop1_bracket_obj_to_obj_enrichment']:.4f}",
                        'hop1_taskfg_enr': f"{d['hop1_taskfg_to_taskfg_enrichment']:.4f}",
                        'hop1_emb_to_emb_enr': f"{d['hop1_emb_to_emb_enrichment']:.4f}",
                        'hop1_obj_vs_emb_selectivity': f"{d['hop1_obj_vs_emb_selectivity']:.4f}",
                        'hop2_ref_obj_enr': f"{d['hop2_ref_obj_enrichment']:.4f}",
                        'hop2_ref_taskfg_enr': f"{d['hop2_ref_taskfg_enrichment']:.4f}",
                        'hop2_ref_emb_enr': f"{d['hop2_ref_emb_enrichment']:.4f}",
                        'hop2_ref_obj_vs_emb_selectivity': f"{d['hop2_ref_obj_vs_emb_selectivity']:.4f}",
                        'hop2_qry_obj_enr': f"{d['hop2_qry_obj_enrichment']:.4f}",
                        'hop2_qry_emb_enr': f"{d['hop2_qry_emb_enrichment']:.4f}",
                    })

    # 2. Stage 4a CSV
    s4a_csv = out_dir / 'stage4a_counterfactual_occlusion_summary.csv'
    s4a_fields = [
        'model_key', 'cohort', 'condition', 'masked_area_pct',
        'gt_mae_pct', 'within_pairwise_acc', 'cross_pairwise_acc',
        'drift_vs_clean_pct', 'drift_per_1pct_area', 'high_prog_drop_pct', 'pearson_r_vs_clean',
    ]
    with s4a_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=s4a_fields)
        w.writeheader()
        for mk, s4a in s4a_all.items():
            for cohort in ('cucumber', 'xarm'):
                for cond, cd in s4a[cohort]['conditions'].items():
                    w.writerow({
                        'model_key': mk,
                        'cohort': cohort,
                        'condition': cond,
                        'masked_area_pct': f"{cd['mean_masked_area_pct']:.2f}",
                        'gt_mae_pct': f"{cd['gt_mae_pct']:.2f}",
                        'within_pairwise_acc': f"{cd['within_pairwise_acc']:.2f}",
                        'cross_pairwise_acc': f"{cd['cross_pairwise_acc']:.2f}",
                        'drift_vs_clean_pct': f"{cd['drift_vs_clean_pct']:.2f}",
                        'drift_per_1pct_area': f"{cd['drift_per_1pct_area']:.3f}",
                        'high_prog_drop_pct': f"{cd['high_prog_drop_pct']:.2f}",
                        'pearson_r_vs_clean': f"{cd['pearson_r_vs_clean']:.4f}",
                    })

    # 3. Stage 4b CSV
    s4b_csv = out_dir / 'stage4b_probing_bottleneck_summary.csv'
    s4b_fields = [
        'model_key', 'model_head_gt_mae_pct',
        'vision_input_loeo_r2', 'query_proj_loeo_r2_all8', 'query_proj_loeo_r_all8',
        'query_proj_loeo_r2_cucumber3', 'query_proj_loeo_r_cucumber3',
        'peak_backbone_emb8_pca128_acc', 'query_proj_emb8_pca128_acc', 'emb8_drop_from_peak_pct',
        'peak_backbone_within_robot_vp_acc', 'query_proj_within_robot_vp_acc', 'within_robot_vp_drop_from_peak_pct',
        'peak_backbone_cucumber_3emb_acc', 'query_proj_cucumber_3emb_acc', 'cucumber_3emb_drop_from_peak_pct',
        'query_proj_snr_prog_over_emb', 'query_proj_cucumber_diag_margin', 'query_proj_all8_diag_margin',
    ]
    with s4b_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=s4b_fields)
        w.writeheader()
        for mk, s4b in s4b_all.items():
            bs = s4b['bottleneck_summary']
            w.writerow({
                'model_key': mk,
                **{k: f'{bs[k]:.4f}' if ('r2' in k or '_r_' in k or 'snr' in k or 'margin' in k) else f'{bs[k]:.2f}' for k in s4b_fields if k != 'model_key'},
            })

    # 4. Compact JSON summary
    compact = {
        'models_stage3': {
            mk: {
                c: {
                    'overall': s3[c]['overall'],
                    'subgroups': {sk: {'num_frames': sv['num_frames'], 'circuit_top5pct_pw_heads': sv['circuit_top5pct_pw_heads']} for sk, sv in s3[c]['subgroups'].items()},
                }
                for c in ('cucumber', 'xarm')
            }
            for mk, s3 in s3_all.items()
        },
        'models_stage4a': {
            mk: {
                c: {
                    'conditions': s4a[c]['conditions'],
                    'causal_specificity': s4a[c]['causal_specificity'],
                    **({'cucumber_breakdown': s4a[c]['cucumber_breakdown']} if 'cucumber_breakdown' in s4a[c] else {}),
                }
                for c in ('cucumber', 'xarm')
            }
            for mk, s4a in s4a_all.items()
        },
        'models_stage4b': {
            mk: {
                'bottleneck_summary': s4b['bottleneck_summary'],
                'similarity_matrices_summary': {
                    sk: {ck: {k: v for k, v in cv.items() if k != 'matrix'} for ck, cv in sv.items()}
                    for sk, sv in s4b['similarity_matrices'].items()
                },
            }
            for mk, s4b in s4b_all.items()
        },
    }
    _atomic_write_json(out_dir / 'batch2_summary.json', compact)

    if s3_all and s4a_all and s4b_all:
        plot_all_batch2_figures(s3_all, s4a_all, s4b_all, out_dir)
    print(f'[Aggregate] Saved Batch 2 CSVs, batch2_summary.json, and Figures 6-10 to {out_dir}', flush=True)


def run_parallel_4gpu(out_dir: Path, skip_existing: bool = True) -> None:
    cuc_trajs = load_cucumber_cross_embodiment()
    xarm_trajs = load_ood_subset(verify_hashes=False)
    cache = ensure_sam2_masks_cached(cuc_trajs + xarm_trajs, out_dir / 'batch2_sam2_masks', num_gpus=4)
    render_sam2_qa_sheets(cuc_trajs, xarm_trajs, cache, out_dir / 'figures')
    render_counterfactual_examples_strip(cuc_trajs, xarm_trajs, cache, out_dir / 'figures')

    plan = [
        (0, ['yuheng_4b', 'temporal_4b', 'base_4b'], 32),
        (1, ['yuheng_27b'], 24),
        (2, ['temporal_27b'], 24),
        (3, ['base_27b'], 24),
    ]
    logs_dir = out_dir / 'worker_logs'
    logs_dir.mkdir(parents=True, exist_ok=True)

    def _launch(gpu_id: int, models: List[str], bsz: int):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu_id),
            USE_TF='0',
            HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1',
            TOKENIZERS_PARALLELISM='false',
            OMP_NUM_THREADS='8',
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        )
        cmd = [
            sys.executable, '-u', str(Path(__file__).resolve()),
            '--worker-models', *models,
            '--output-dir', str(out_dir),
            '--batch-size', str(bsz),
        ]
        if not skip_existing:
            cmd.append('--no-skip-existing')
        log_path = logs_dir / f'batch2_gpu_{gpu_id}_{"_".join(models)}.log'
        with log_path.open('w') as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = '\n'.join(log_path.read_text().splitlines()[-50:])
            raise RuntimeError(f'GPU {gpu_id} worker ({models}) failed with code {proc.returncode}:\n{tail}')
        return gpu_id, models, str(log_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_launch, *job) for job in plan]
        for fut in as_completed(futures):
            gpu_id, models, lp = fut.result()
            print(f'[Master] GPU {gpu_id} completed {models} (log: {lp})', flush=True)

    aggregate_and_plot(out_dir, ALL_MODELS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--worker-models', nargs='+', choices=ALL_MODELS)
    parser.add_argument('--parallel-4gpu', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--stages', nargs='+', choices=['3', '4a', '4b'], default=['3', '4a', '4b'])
    parser.add_argument('--no-skip-existing', action='store_true')
    args = parser.parse_args()

    skip_existing = not args.no_skip_existing
    if args.aggregate_only:
        aggregate_and_plot(args.output_dir, ALL_MODELS)
    elif args.parallel_4gpu:
        run_parallel_4gpu(args.output_dir, skip_existing=skip_existing)
    elif args.worker_models:
        run_worker(args.worker_models, args.output_dir, batch_size=args.batch_size, skip_existing=skip_existing, stages=args.stages)
    else:
        raise ValueError('Specify --parallel-4gpu, --worker-models, or --aggregate-only')


if __name__ == '__main__':
    main()
