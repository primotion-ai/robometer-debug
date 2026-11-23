"""Step 2: Causal Reference Attention Knockout and Pointer-Writer Head Ablation."""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch

from eval_astra_bench.adapters import build_icl_inputs

from .bracketing_analysis import compute_pairwise_metrics
from .data import TrajectoryRecord, find_bracket_index, parse_batch_token_spans
from .loader import MechInterpController, build_knockout_mask


def _det_random_non_bracket_keep2(traj_id: str, frame_idx: int, ell: int, num_refs: int = 5) -> List[int]:
    """Deterministically pick 2 non-bracketing references to KEEP, returning the 3 BLOCKED indices."""
    non_bracket = [j for j in range(num_refs) if j not in (ell, ell + 1)]
    seed_bytes = hashlib.sha256(f'{traj_id}:{frame_idx}:{ell}'.encode()).digest()[:4]
    seed = int.from_bytes(seed_bytes, 'little')
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(non_bracket, size=2, replace=False).tolist())
    blocked = [j for j in range(num_refs) if j not in keep]
    return blocked


def _kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    p_safe = p_safe / p_safe.sum(axis=-1, keepdims=True)
    q_safe = q_safe / q_safe.sum(axis=-1, keepdims=True)
    return float(np.mean(np.sum(p_safe * (np.log(p_safe) - np.log(q_safe)), axis=-1)))


def run_step2_knockout_analysis(
    model_key: str,
    model,
    processor,
    cfg,
    ctrl: MechInterpController,
    report: dict,
    trajectories: Sequence[TrajectoryRecord],
    step1_result: Dict,
    batch_size: int = 8,
) -> Dict:
    """Run Reference Attention Knockout & Top-5% Head Ablation on independent non-ref trajectories."""
    device = next(model.parameters()).device
    disable_lora = bool(report.get('default_disable_lora', False))
    num_refs = 5
    non_ref_trajs = [t for t in trajectories if not t.is_reference_trajectory]

    ref_img_cache: Dict[str, List] = {}
    clean_preds_map: Dict[str, List[float]] = step1_result['clean_predictions']
    clean_probs_map: Dict[str, List[List[float]]] = step1_result['clean_Anchor_probs']
    top5pct_heads: Set[Tuple[int, int]] = set(tuple(x) for x in step1_result['top5pct_pw_heads'])

    # Build 3 random-5% head sets excluding top5pct_heads for matched head ablation control
    all_heads = [
        (l_idx, h_idx)
        for l_idx in ctrl.full_attn_layer_indices
        for h_idx in range(ctrl.num_heads)
        if (l_idx, h_idx) not in top5pct_heads
    ]
    k_ablate = len(top5pct_heads)
    rand_head_sets: List[Set[Tuple[int, int]]] = []
    for seed in (101, 202, 303):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(all_heads), size=min(k_ablate, len(all_heads)), replace=False)
        rand_head_sets.append({all_heads[int(i)] for i in chosen})

    conditions = [
        'keep_only_bracket',
        'keep_random_2_non_bracket',
        'knockout_bracket',
        'knockout_all_refs',
        'ablate_top5pct_pw_heads',
        'ablate_rand5pct_seed0',
        'ablate_rand5pct_seed1',
        'ablate_rand5pct_seed2',
    ]

    cond_preds: Dict[str, Dict[str, List[float]]] = {c: {} for c in conditions}
    cond_probs: Dict[str, Dict[str, np.ndarray]] = {c: {} for c in conditions}
    cond_margins: Dict[str, List[float]] = {'clean': [], **{c: [] for c in conditions}}

    # First compute clean bracket margins on strict interior frames (or re-evaluate cleanly in one pass)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
        for traj in non_ref_trajs:
            gid = traj.group_id
            if gid not in ref_img_cache:
                ref_img_cache[gid] = traj.load_reference_images()
            ref_imgs = ref_img_cache[gid]
            ref_prog = traj.reference.progress
            qry_imgs = traj.load_query_images()
            scale = torch.tensor(ref_prog, dtype=torch.float32, device=device)

            per_cond_traj_preds: Dict[str, List[float]] = {c: [] for c in conditions}
            per_cond_traj_probs: Dict[str, List[np.ndarray]] = {c: [] for c in conditions}

            for start in range(0, traj.num_frames, batch_size):
                end = min(traj.num_frames, start + batch_size)
                sub_qrys = qry_imgs[start:end]
                f_indices = list(range(start, end))
                frame_info = [find_bracket_index(ref_prog, traj.progress[fi]) for fi in f_indices]
                ells = [fi_info[0] for fi_info in frame_info]

                batch = build_icl_inputs(
                    processor,
                    traj.instruction,
                    ref_imgs,
                    sub_qrys,
                    cfg.data.max_keyframes,
                    cfg.data.max_pixels,
                    reference_progress=ref_prog,
                )
                spans = parse_batch_token_spans(processor, batch['input_ids'], batch['attention_mask'], num_refs)
                gpu_batch = {k: v.to(device) for k, v in batch.items()}

                # Clean forward for exact logit margin comparison
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                    with ctrl.session(
                        spans=spans,
                        attention_mask_2d=gpu_batch['attention_mask'],
                        disable_lora=disable_lora,
                    ):
                        logits_clean = model(**gpu_batch)['logits'].float()[:, :num_refs]
                for bi, (ell, _, strict_int) in enumerate(frame_info):
                    if strict_int:
                        others = [j for j in range(num_refs) if j not in (ell, ell + 1)]
                        m_val = 0.5 * float(logits_clean[bi, ell] + logits_clean[bi, ell + 1]) - float(logits_clean[bi, others].mean())
                        cond_margins['clean'].append(m_val)

                # Evaluate each intervention condition on the exact same tokenized batch
                for cond in conditions:
                    ko_mask = None
                    abl_heads: Optional[Set[Tuple[int, int]]] = None

                    if cond == 'keep_only_bracket':
                        blocked_list = [[j for j in range(num_refs) if j not in (ell, ell + 1)] for ell in ells]
                        ko_mask = build_knockout_mask(spans, blocked_list, device)
                    elif cond == 'keep_random_2_non_bracket':
                        blocked_list = [
                            _det_random_non_bracket_keep2(traj.trajectory_id, f_indices[bi], ells[bi], num_refs)
                            for bi in range(len(f_indices))
                        ]
                        ko_mask = build_knockout_mask(spans, blocked_list, device)
                    elif cond == 'knockout_bracket':
                        blocked_list = [[ell, ell + 1] for ell in ells]
                        ko_mask = build_knockout_mask(spans, blocked_list, device)
                    elif cond == 'knockout_all_refs':
                        blocked_list = [list(range(num_refs)) for _ in ells]
                        ko_mask = build_knockout_mask(spans, blocked_list, device)
                    elif cond == 'ablate_top5pct_pw_heads':
                        abl_heads = top5pct_heads
                    elif cond.startswith('ablate_rand5pct_seed'):
                        s_idx = int(cond[-1])
                        abl_heads = rand_head_sets[s_idx]
                    else:
                        raise ValueError(f'Unknown knockout condition: {cond}')

                    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                        with ctrl.session(
                            spans=spans,
                            attention_mask_2d=gpu_batch['attention_mask'],
                            knockout_mask=ko_mask,
                            ablated_heads=abl_heads,
                            disable_lora=disable_lora,
                        ):
                            logits_c = model(**gpu_batch)['logits'].float()[:, :num_refs]
                        probs_c = logits_c.softmax(dim=-1)
                        prog_c = (probs_c * scale).sum(dim=-1).cpu().tolist()
                        probs_c_np = probs_c.cpu().numpy()

                    per_cond_traj_preds[cond].extend(prog_c)
                    per_cond_traj_probs[cond].append(probs_c_np)

                    for bi, (ell, _, strict_int) in enumerate(frame_info):
                        if strict_int:
                            others = [j for j in range(num_refs) if j not in (ell, ell + 1)]
                            m_val = 0.5 * float(logits_c[bi, ell] + logits_c[bi, ell + 1]) - float(logits_c[bi, others].mean())
                            cond_margins[cond].append(m_val)

            for cond in conditions:
                cond_preds[cond][traj.trajectory_id] = per_cond_traj_preds[cond]
                cond_probs[cond][traj.trajectory_id] = np.concatenate(per_cond_traj_probs[cond], axis=0)

    # Summarize metrics per condition
    def _eval_condition(preds_by_tid: Dict[str, List[float]], probs_by_tid: Dict[str, np.ndarray], margins_list: List[float]) -> Dict:
        gt_all, cl_all, ko_all = [], [], []
        gt_int, cl_int, ko_int = [], [], []
        p_clean_int, p_ko_int = [], []

        for traj in non_ref_trajs:
            tid = traj.trajectory_id
            ref_prog = traj.reference.progress
            for fi in range(traj.num_frames):
                q = traj.progress[fi]
                pc = clean_preds_map[tid][fi]
                pk = preds_by_tid[tid][fi]
                gt_all.append(q)
                cl_all.append(pc)
                ko_all.append(pk)
                _, _, strict_int = find_bracket_index(ref_prog, q)
                if strict_int:
                    gt_int.append(q)
                    cl_int.append(pc)
                    ko_int.append(pk)
                    p_clean_int.append(clean_probs_map[tid][fi])
                    p_ko_int.append(probs_by_tid[tid][fi])

        gt_all_a, cl_all_a, ko_all_a = np.array(gt_all), np.array(cl_all), np.array(ko_all)
        gt_int_a, cl_int_a, ko_int_a = np.array(gt_int), np.array(cl_int), np.array(ko_int)
        p_clean_int_a = np.array(p_clean_int)
        p_ko_int_a = np.array(p_ko_int)

        pw = compute_pairwise_metrics(trajectories, preds_by_tid)
        r_int = float(pearsonr(cl_int_a, ko_int_a)[0]) if np.std(ko_int_a) > 1e-8 else 0.0
        rho_int = float(spearmanr(cl_int_a, ko_int_a)[0]) if np.std(ko_int_a) > 1e-8 else 0.0

        clean_m = float(np.mean(cond_margins['clean']))
        this_m = float(np.mean(margins_list))
        return {
            'drift_vs_clean_mae_interior_pct': 100.0 * float(np.mean(np.abs(ko_int_a - cl_int_a))),
            'drift_vs_clean_mae_all_pct': 100.0 * float(np.mean(np.abs(ko_all_a - cl_all_a))),
            'corr_with_clean_pearson_interior': r_int,
            'corr_with_clean_spearman_interior': rho_int,
            'kl_clean_to_ko_interior': _kl_divergence(p_clean_int_a, p_ko_int_a),
            'gt_mae_interior_pct': 100.0 * float(np.mean(np.abs(ko_int_a - gt_int_a))),
            'gt_mae_all_pct': 100.0 * float(np.mean(np.abs(ko_all_a - gt_all_a))),
            'within_pairwise_acc': pw['within_pairwise_acc'],
            'cross_pairwise_acc': pw['cross_pairwise_acc'],
            'mean_bracket_logit_margin_interior': this_m,
            'bracket_logit_margin_drop': clean_m - this_m,
        }

    summary_by_cond: Dict[str, Dict] = {
        'clean': {
            'drift_vs_clean_mae_interior_pct': 0.0,
            'drift_vs_clean_mae_all_pct': 0.0,
            'corr_with_clean_pearson_interior': 1.0,
            'corr_with_clean_spearman_interior': 1.0,
            'kl_clean_to_ko_interior': 0.0,
            'gt_mae_interior_pct': step1_result['task_performance']['mae_non_ref_strict_interior_pct'],
            'gt_mae_all_pct': step1_result['task_performance']['mae_non_ref_all_pct'],
            'within_pairwise_acc': step1_result['task_performance']['within_pairwise_acc'],
            'cross_pairwise_acc': step1_result['task_performance']['cross_pairwise_acc'],
            'mean_bracket_logit_margin_interior': float(np.mean(cond_margins['clean'])),
            'bracket_logit_margin_drop': 0.0,
        }
    }

    for cond in conditions:
        summary_by_cond[cond] = _eval_condition(cond_preds[cond], cond_probs[cond], cond_margins[cond])

    # Aggregate the 3 random-5% head seeds into a single mean +/- std summary entry
    rand_keys = ['ablate_rand5pct_seed0', 'ablate_rand5pct_seed1', 'ablate_rand5pct_seed2']
    rand_agg = {}
    for metric_name in summary_by_cond['ablate_top5pct_pw_heads']:
        vals = [summary_by_cond[rk][metric_name] for rk in rand_keys]
        rand_agg[metric_name] = float(np.mean(vals))
        rand_agg[metric_name + '_std'] = float(np.std(vals))
    summary_by_cond['ablate_random5pct_heads_mean'] = rand_agg

    # Detailed Probability Redistribution Analysis under `knockout_bracket`
    # Test whether probability shifts smoothly to next-nearest neighbors (ell-1, ell+2)!
    mid_next_neighbor_shares = []      # ell in {1, 2}: share on {ell-1, ell+2} out of surviving 3 non-bracket refs (uniform = 66.67%)
    bound_nearest_neighbor_shares = [] # ell in {0, 3}: share on Ref_2 out of surviving 3 non-bracket refs (uniform = 33.33%)
    prob_clean_by_bracket = np.zeros((4, num_refs), dtype=np.float64)
    prob_kobr_by_bracket = np.zeros((4, num_refs), dtype=np.float64)
    prob_keepbr_by_bracket = np.zeros((4, num_refs), dtype=np.float64)
    br_counts = np.zeros(4, dtype=np.float64)

    offsets = list(range(-3, 5))
    delta_prob_by_offset = [[] for _ in offsets]

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
        for traj in non_ref_trajs:
            tid = traj.trajectory_id
            ref_prog = traj.reference.progress
            for fi in range(traj.num_frames):
                q = traj.progress[fi]
                ell, _, strict_int = find_bracket_index(ref_prog, q)
                if not strict_int:
                    continue
                pc = np.array(clean_probs_map[tid][fi], dtype=np.float64)
                p_kobr = cond_probs['knockout_bracket'][tid][fi].astype(np.float64)
                p_keep = cond_probs['keep_only_bracket'][tid][fi].astype(np.float64)

                br_counts[ell] += 1.0
                prob_clean_by_bracket[ell] += pc
                prob_kobr_by_bracket[ell] += p_kobr
                prob_keepbr_by_bracket[ell] += p_keep

                non_br = [j for j in range(num_refs) if j not in (ell, ell + 1)]
                surv_mass = float(p_kobr[non_br].sum()) + 1e-9
                if ell in (1, 2):
                    nn_mass = float(p_kobr[ell - 1] + p_kobr[ell + 2])
                    mid_next_neighbor_shares.append(nn_mass / surv_mass)
                else:
                    near_idx = 2  # For ell=0 ({0,1} blocked -> nearest is 2); for ell=3 ({3,4} blocked -> nearest is 2)
                    bound_nearest_neighbor_shares.append(float(p_kobr[near_idx]) / surv_mass)

                for oi, d in enumerate(offsets):
                    j = ell + d
                    if 0 <= j < num_refs:
                        delta_prob_by_offset[oi].append(float(p_kobr[j] - pc[j]))

        denom_br = np.maximum(br_counts[:, None], 1.0)
        redistribution = {
            'bracket_interior_counts': br_counts.astype(int).tolist(),
            'middle_brackets_next_neighbor_share_pct': 100.0 * float(np.mean(mid_next_neighbor_shares)),
            'middle_brackets_uniform_baseline_pct': 66.6667,
            'middle_brackets_count': len(mid_next_neighbor_shares),
            'boundary_brackets_nearest_neighbor_share_pct': 100.0 * float(np.mean(bound_nearest_neighbor_shares)),
            'boundary_brackets_uniform_baseline_pct': 33.3333,
            'boundary_brackets_count': len(bound_nearest_neighbor_shares),
            'offsets': offsets,
            'mean_prob_shift_knockout_bracket_by_offset': [
                float(np.mean(vals)) if vals else 0.0 for vals in delta_prob_by_offset
            ],
            'prob_clean_by_bracket': (prob_clean_by_bracket / denom_br).tolist(),
            'prob_knockout_bracket_by_bracket': (prob_kobr_by_bracket / denom_br).tolist(),
            'prob_keep_only_bracket_by_bracket': (prob_keepbr_by_bracket / denom_br).tolist(),
        }

        return {
            'model_key': model_key,
            'label': report.get('label', model_key),
            'num_ablated_heads_5pct': k_ablate,
            'conditions': summary_by_cond,
            'knockout_bracket_redistribution': redistribution,
        }
