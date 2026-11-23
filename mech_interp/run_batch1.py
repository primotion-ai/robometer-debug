"""End-to-end runner for Batch 1 Mechanistic Interpretability (Semantic Bracketing & Knockout).

Supports both single-worker per-GPU execution (`--worker-models ...`) and parallel 4-GPU orchestration (`--parallel-4gpu`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List

sys.path.insert(0, '/mnt/liuzihao/project/robometer')


DEFAULT_OUTPUT_DIR = Path('/mnt/liuzihao/project/robometer/mech_interp/outputs')
ALL_MODELS = ['base_4b', 'temporal_4b', 'yuheng_4b', 'base_27b', 'temporal_27b', 'yuheng_27b']
STEP2_MODELS = {'base_4b', 'temporal_4b', 'yuheng_4b', 'base_27b', 'temporal_27b', 'yuheng_27b'}


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def run_worker(
    model_keys: List[str],
    out_dir: Path,
    batch_size_fwd: int,
    batch_size_grad: int,
    skip_existing: bool = True,
    phase: str = 'both',
) -> None:
    import torch
    from mech_interp.bracketing_analysis import run_step1_bracketing_analysis
    from mech_interp.data import load_ood_subset
    from mech_interp.knockout_analysis import run_step2_knockout_analysis
    from mech_interp.loader import load_mech_model

    trajs = load_ood_subset(verify_hashes=True)
    print(f'[Worker PID={os.getpid()}] Loaded {len(trajs)} USC xArm trajectories', flush=True)

    per_model_dir = out_dir / 'per_model'
    per_model_dir.mkdir(parents=True, exist_ok=True)

    # Special optimization: if both 'yuheng_27b' and 'base_27b' are requested in the same worker,
    # reuse the loaded Yuheng-27B model in-memory by toggling `default_disable_lora=True`!
    shared_27b = None
    if 'yuheng_27b' in model_keys and 'base_27b' in model_keys:
        need_any = any(not (per_model_dir / f'{mk}.json').exists() for mk in ('yuheng_27b', 'base_27b')) or not skip_existing
        if need_any:
            print('[Worker] Loading shared Yuheng-27B model for yuheng_27b + base_27b...', flush=True)
            shared_27b = load_mech_model('yuheng_27b', device='cuda:0')

    for mk in model_keys:
        target_json = per_model_dir / f'{mk}.json'
        if skip_existing and target_json.exists():
            print(f'[Worker] Skipping existing {mk}: {target_json}', flush=True)
            continue

        t0 = time.time()
        print(f'[Worker] === Starting {mk} ===', flush=True)
        owns_model = True
        if mk in ('yuheng_27b', 'base_27b') and shared_27b is not None:
            model, proc, cfg, ctrl, base_rep = shared_27b
            rep = dict(base_rep)
            if mk == 'base_27b':
                rep['label'] = 'Base Qwen3.8-27B (LoRA Disabled, +Yuheng Head)'
                rep['default_disable_lora'] = True
            else:
                rep['label'] = 'Yuheng-27B (Semantic ICL LoRA)'
                rep['default_disable_lora'] = False
            owns_model = False
        else:
            model, proc, cfg, ctrl, rep = load_mech_model(mk, device='cuda:0')

        s1_cache = per_model_dir / f'{mk}_step1.json'
        if skip_existing and s1_cache.exists():
            print(f'[Worker] Reusing cached Step 1 for {mk}: {s1_cache}', flush=True)
            s1 = json.loads(s1_cache.read_text())
        else:
            t_s1 = time.time()
            s1 = run_step1_bracketing_analysis(
                model_key=mk,
                model=model,
                processor=proc,
                cfg=cfg,
                ctrl=ctrl,
                report=rep,
                trajectories=trajs,
                batch_size_fwd=batch_size_fwd,
                batch_size_grad=batch_size_grad,
                compute_writer=True,
            )
            _atomic_write_json(s1_cache, s1)
            print(
                f'[Worker] {mk} Step 1 finished in {time.time() - t_s1:.1f}s | '
                f'MAE(int)={s1["task_performance"]["mae_non_ref_strict_interior_pct"]:.2f}%, '
                f'WithinAcc={s1["task_performance"]["within_pairwise_acc"]:.2f}%, '
                f'Hop1 Top5% DynBAM={s1["attention_non_ref_strict_interior"]["hop1_vis_to_ref_vis"]["top5pct_dynamic_bam"]:.4f}, '
                f'Hop2 Top5% DynBAM={s1["attention_non_ref_strict_interior"]["hop2_qry_to_ref_full"]["top5pct_dynamic_bam"]:.4f}',
                flush=True,
            )

        if phase == 'step1':
            if owns_model:
                ctrl.remove_hooks()
                del model, ctrl
                torch.cuda.empty_cache()
            continue

        s2 = None
        if mk in STEP2_MODELS:
            t_s2 = time.time()
            s2 = run_step2_knockout_analysis(
                model_key=mk,
                model=model,
                processor=proc,
                cfg=cfg,
                ctrl=ctrl,
                report=rep,
                trajectories=trajs,
                step1_result=s1,
                batch_size=batch_size_fwd,
            )
            ko_c = s2['conditions']
            print(
                f'[Worker] {mk} Step 2 finished in {time.time() - t_s2:.1f}s | '
                f'Clean MAE={ko_c["clean"]["gt_mae_interior_pct"]:.2f}% | '
                f'KeepBracket Drift={ko_c["keep_only_bracket"]["drift_vs_clean_mae_interior_pct"]:.2f}% (GT MAE={ko_c["keep_only_bracket"]["gt_mae_interior_pct"]:.2f}%) | '
                f'KOBracket Drift={ko_c["knockout_bracket"]["drift_vs_clean_mae_interior_pct"]:.2f}% (GT MAE={ko_c["knockout_bracket"]["gt_mae_interior_pct"]:.2f}%) | '
                f'KOAll Drift={ko_c["knockout_all_refs"]["drift_vs_clean_mae_interior_pct"]:.2f}%',
                flush=True,
            )

        # Strip bulky per-frame prediction arrays only after Step 2 has used them? Keep compact trajectories!
        # 37 trajs x 32 floats is tiny (~40 KB), so keeping it is great for downstream curve plotting!
        _atomic_write_json(target_json, {'model_key': mk, 'elapsed_sec': time.time() - t0, 'step1': s1, 'step2': s2})
        print(f'[Worker] Saved {target_json} (total {time.time() - t0:.1f}s)', flush=True)

        if owns_model:
            ctrl.remove_hooks()
            del model, ctrl
            torch.cuda.empty_cache()

    if shared_27b is not None:
        shared_27b[3].remove_hooks()
        del shared_27b
        torch.cuda.empty_cache()


def aggregate_and_plot(out_dir: Path, model_keys: List[str]) -> None:
    from mech_interp.plot_results import plot_all_batch1_figures

    per_model_dir = out_dir / 'per_model'
    step1_all: Dict[str, Dict] = {}
    step2_all: Dict[str, Dict] = {}

    for mk in model_keys:
        p = per_model_dir / f'{mk}.json'
        if not p.exists():
            print(f'[Aggregate] Warning: missing {p}', flush=True)
            continue
        data = json.loads(p.read_text())
        step1_all[mk] = data['step1']
        if data.get('step2') is not None:
            step2_all[mk] = data['step2']

    # Write Step 1 CSV table
    s1_csv = out_dir / 'step1_bam_and_writer_summary.csv'
    with s1_csv.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'model_key', 'label',
            'gt_mae_interior_pct', 'gt_mae_all_nonref_pct', 'within_pairwise_acc', 'cross_pairwise_acc',
            'hop1_mean_macro_bam', 'hop1_top5pct_macro_bam', 'hop1_top5pct_dynamic_bam',
            'hop2_mean_macro_bam', 'hop2_top5pct_macro_bam', 'hop2_top5pct_dynamic_bam',
            'hop2_vis_share_pct', 'hop2_anchor_share_pct', 'hop2_text_share_pct',
            'pw_spearman_rho', 'pw_spearman_pval', 'pw_top10pct_overlap', 'pw_top10pct_odds_ratio',
        ])
        for mk in model_keys:
            if mk not in step1_all:
                continue
            s1 = step1_all[mk]
            tp = s1['task_performance']
            h1 = s1['attention_non_ref_strict_interior']['hop1_vis_to_ref_vis']
            h2 = s1['attention_non_ref_strict_interior']['hop2_qry_to_ref_full']
            hb = s1['hop2_ref_component_breakdown_pct']
            wa = s1['writer_attribution']
            writer.writerow([
                mk, s1['label'],
                round(tp['mae_non_ref_strict_interior_pct'], 3),
                round(tp['mae_non_ref_all_pct'], 3),
                round(tp['within_pairwise_acc'], 3),
                round(tp['cross_pairwise_acc'], 3),
                round(h1['mean_macro_bam'], 4),
                round(h1['top5pct_macro_bam'], 4),
                round(h1['top5pct_dynamic_bam'], 4),
                round(h2['mean_macro_bam'], 4),
                round(h2['top5pct_macro_bam'], 4),
                round(h2['top5pct_dynamic_bam'], 4),
                round(hb['vision_patches_pct'], 2),
                round(hb['vision_end_anchor_pct'], 2),
                round(hb['progress_prefix_text_pct'], 2),
                round(wa['pointer_writer_spearman_rho'], 4),
                f'{wa["pointer_writer_spearman_pval"]:.3e}',
                wa['top10pct_overlap_count'],
                round(wa['top10pct_fisher_odds_ratio'], 3),
            ])

    # Write Step 2 CSV table
    s2_csv = out_dir / 'step2_knockout_summary.csv'
    cond_order = [
        'clean',
        'keep_only_bracket',
        'keep_random_2_non_bracket',
        'knockout_bracket',
        'knockout_all_refs',
        'ablate_top5pct_pw_heads',
        'ablate_random5pct_heads_mean',
    ]
    with s2_csv.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'model_key', 'condition',
            'drift_vs_clean_mae_interior_pct', 'drift_vs_clean_mae_all_pct',
            'corr_with_clean_pearson_interior', 'kl_clean_to_ko_interior',
            'gt_mae_interior_pct', 'gt_mae_all_pct',
            'within_pairwise_acc', 'cross_pairwise_acc',
            'mean_bracket_logit_margin', 'bracket_logit_margin_drop',
        ])
        for mk in model_keys:
            if mk not in step2_all:
                continue
            conds = step2_all[mk]['conditions']
            for ck in cond_order:
                if ck not in conds:
                    continue
                c = conds[ck]
                writer.writerow([
                    mk, ck,
                    round(c['drift_vs_clean_mae_interior_pct'], 3),
                    round(c['drift_vs_clean_mae_all_pct'], 3),
                    round(c['corr_with_clean_pearson_interior'], 4),
                    round(c['kl_clean_to_ko_interior'], 4),
                    round(c['gt_mae_interior_pct'], 3),
                    round(c['gt_mae_all_pct'], 3),
                    round(c['within_pairwise_acc'], 3),
                    round(c['cross_pairwise_acc'], 3),
                    round(c['mean_bracket_logit_margin_interior'], 4),
                    round(c['bracket_logit_margin_drop'], 4),
                ])

    # Write compact master summary JSON (excluding large grids for instant human inspection)
    compact = {'models_step1': {}, 'models_step2': {}}
    for mk, s1 in step1_all.items():
        h1 = s1['attention_non_ref_strict_interior']['hop1_vis_to_ref_vis']
        h2 = s1['attention_non_ref_strict_interior']['hop2_qry_to_ref_full']
        compact['models_step1'][mk] = {
            'label': s1['label'],
            'sdpa_equivalence': s1['sdpa_equivalence'],
            'cohort_counts': s1['cohort_counts'],
            'task_performance': s1['task_performance'],
            'hop2_ref_component_breakdown_pct': s1['hop2_ref_component_breakdown_pct'],
            'hop1_summary': {k: v for k, v in h1.items() if 'grid' not in k},
            'hop2_summary': {k: v for k, v in h2.items() if 'grid' not in k},
            'writer_summary': {k: v for k, v in s1['writer_attribution'].items() if 'grid' not in k},
            'bilinear_head_alignment': s1['bilinear_head_alignment'],
            'top10_heads': s1['top20_heads_detail'][:10],
        }
    for mk, s2 in step2_all.items():
        compact['models_step2'][mk] = s2

    _atomic_write_json(out_dir / 'batch1_summary.json', compact)
    plot_all_batch1_figures(step1_all, step2_all, out_dir)
    print(f'[Aggregate] Saved summary tables, JSON, and 5 figures to {out_dir}', flush=True)


def run_parallel_4gpu(out_dir: Path, skip_existing: bool = True, phase: str = "both") -> None:
    """Dispatch 6 model evaluations across 4 B200 GPUs concurrently."""
    plan = [
        (0, ['base_4b', 'temporal_4b'], 32, 8),
        (1, ['base_27b'], 24, 2),
        (2, ['yuheng_27b'], 24, 2),
        (3, ['temporal_27b'], 24, 2),
    ]
    logs_dir = out_dir / 'worker_logs'
    logs_dir.mkdir(parents=True, exist_ok=True)

    def _launch(gpu_id: int, models: List[str], b_fwd: int, b_grad: int):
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
            '--batch-size-fwd', str(b_fwd),
            '--batch-size-grad', str(b_grad),
            '--phase', phase,
        ]
        if not skip_existing:
            cmd.append('--no-skip-existing')
        log_path = logs_dir / f'gpu_{gpu_id}_{"_".join(models)}.log'
        with log_path.open('w') as lf:
            proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            tail = '\n'.join(log_path.read_text().splitlines()[-40:])
            raise RuntimeError(f'GPU {gpu_id} worker ({models}) failed with code {proc.returncode}:\n{tail}')
        return gpu_id, models, str(log_path)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_launch, *job) for job in plan]
        for fut in as_completed(futures):
            gpu_id, models, lp = fut.result()
            print(f'[Master] GPU {gpu_id} completed {models} (log: {lp})', flush=True)

    if phase != "step1":
        aggregate_and_plot(out_dir, ALL_MODELS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument('--worker-models', nargs='+', choices=ALL_MODELS)
    parser.add_argument('--parallel-4gpu', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--batch-size-fwd', type=int, default=8)
    parser.add_argument('--batch-size-grad', type=int, default=4)
    parser.add_argument('--no-skip-existing', action='store_true')
    parser.add_argument('--phase', choices=['both', 'step1', 'step2'], default='both')
    args = parser.parse_args()

    skip_existing = not args.no_skip_existing
    if args.aggregate_only:
        aggregate_and_plot(args.output_dir, ALL_MODELS)
    elif args.parallel_4gpu:
        run_parallel_4gpu(args.output_dir, skip_existing=skip_existing, phase=args.phase)
    elif args.worker_models:
        run_worker(args.worker_models, args.output_dir, args.batch_size_fwd, args.batch_size_grad, skip_existing=skip_existing, phase=args.phase)
    else:
        raise ValueError('Specify --parallel-4gpu, --worker-models, or --aggregate-only')


if __name__ == '__main__':
    main()
