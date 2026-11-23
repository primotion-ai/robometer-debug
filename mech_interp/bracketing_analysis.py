"""Step 1: Bracketing Attention Mass (BAM), State-Conditioned Shift, and Writer Attribution."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import fisher_exact, spearmanr
import torch
import torch.nn.functional as F

from eval_astra_bench.adapters import build_icl_inputs
from eval_astra_bench.core import relation

from .data import TrajectoryRecord, find_bracket_index, parse_batch_token_spans
from .loader import MechInterpController, verify_sdpa_equivalence


ATTN_KEYS = (
    'hop1_vis_to_ref_vis',
    'hop2_qry_to_ref_full',
    'hop2_qry_to_ref_vis',
    'hop2_qry_to_ref_anc',
    'hop2_qry_to_ref_txt',
)


def compute_pairwise_metrics(
    trajectories: Sequence[TrajectoryRecord],
    predictions: Dict[str, List[float]],
    tie_threshold: float = 0.1,
) -> Dict[str, float]:
    """Compute within-trajectory and cross-trajectory pairwise order agreement on non-reference rollouts."""
    non_ref = [t for t in trajectories if not t.is_reference_trajectory]
    within_ok, within_tot = 0, 0
    for t in non_ref:
        gt = t.progress
        pr = predictions[t.trajectory_id]
        n = len(gt)
        for i in range(n):
            for j in range(i + 1, n):
                g_rel = relation(gt[i], gt[j], tie_threshold)
                p_rel = relation(pr[i], pr[j], tie_threshold)
                within_ok += int(g_rel == p_rel)
                within_tot += 1

    by_group: Dict[str, List[TrajectoryRecord]] = defaultdict(list)
    for t in non_ref:
        by_group[t.group_id].append(t)

    cross_ok, cross_tot = 0, 0
    for gid, group_trajs in by_group.items():
        for a_idx in range(len(group_trajs)):
            for b_idx in range(a_idx + 1, len(group_trajs)):
                ta, tb = group_trajs[a_idx], group_trajs[b_idx]
                gta, pra = ta.progress, predictions[ta.trajectory_id]
                gtb, prb = tb.progress, predictions[tb.trajectory_id]
                for fa in range(len(gta)):
                    for fb in range(len(gtb)):
                        g_rel = relation(gta[fa], gtb[fb], tie_threshold)
                        p_rel = relation(pra[fa], prb[fb], tie_threshold)
                        cross_ok += int(g_rel == p_rel)
                        cross_tot += 1

    return {
        'within_pairwise_acc': 100.0 * within_ok / max(1, within_tot),
        'within_pairs': within_tot,
        'cross_pairwise_acc': 100.0 * cross_ok / max(1, cross_tot),
        'cross_pairs': cross_tot,
    }


def _summarize_confusion_matrices(
    conf_sum: np.ndarray,
    conf_count: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Given conf_sum (L, H, 4, 5) and conf_count (4,), compute macro_bam, null_bam, dynamic_bam, and offset curve."""
    # Avoid div by zero if any bracket were empty (all 4 brackets are populated here)
    denom = np.maximum(conf_count[None, None, :, None], 1.0)
    C = conf_sum / denom  # (L, H, 4, 5)
    valid_brackets = conf_count > 0
    n_valid = int(valid_brackets.sum())

    bracket_bams = np.stack([C[:, :, ell, ell] + C[:, :, ell, ell + 1] for ell in range(4)], axis=-1)  # (L, H, 4)
    macro_bam = bracket_bams[:, :, valid_brackets].mean(axis=-1)  # (L, H)

    # Marginal positional prior across populated brackets
    p_bar = C[:, :, valid_brackets, :].mean(axis=2)  # (L, H, 5)
    null_bams = np.stack([p_bar[:, :, ell] + p_bar[:, :, ell + 1] for ell in range(4)], axis=-1)
    null_bam = null_bams[:, :, valid_brackets].mean(axis=-1)  # (L, H)
    dynamic_bam = macro_bam - null_bam  # (L, H)

    # Signed offset profile Delta = i - ell in {-3..+4}
    offsets = list(range(-3, 5))
    offset_curve_per_head = np.zeros((C.shape[0], C.shape[1], len(offsets)), dtype=np.float64)
    for oi, delta in enumerate(offsets):
        vals = []
        for ell in range(4):
            if not valid_brackets[ell]:
                continue
            i = ell + delta
            if 0 <= i < 5:
                vals.append(C[:, :, ell, i])
        if vals:
            offset_curve_per_head[:, :, oi] = np.mean(vals, axis=0)

    return {
        'confusion': C,                       # (L, H, 4, 5)
        'macro_bam': macro_bam,               # (L, H)
        'null_bam': null_bam,                 # (L, H)
        'dynamic_bam': dynamic_bam,           # (L, H)
        'marginal_prior': p_bar,              # (L, H, 5)
        'offset_values': np.array(offsets),   # (8,)
        'offset_curve_per_head': offset_curve_per_head,  # (L, H, 8)
    }


def run_step1_bracketing_analysis(
    model_key: str,
    model,
    processor,
    cfg,
    ctrl: MechInterpController,
    report: dict,
    trajectories: Sequence[TrajectoryRecord],
    batch_size_fwd: int = 8,
    batch_size_grad: int = 4,
    compute_writer: bool = True,
) -> Dict:
    """Run complete Step 1 Bracketing Observation & Writer Attribution for one model."""
    device = next(model.parameters()).device
    disable_lora = bool(report.get('default_disable_lora', False))
    n_layers = len(ctrl.full_attn_layer_indices)
    n_heads = ctrl.num_heads
    num_refs = 5  # All 5 USC xArm task groups have K=5 keyframes [0, 0.25, 0.5, 0.75, 1.0]

    # Cache loaded reference images per group
    ref_img_cache: Dict[str, List] = {}
    did_equiv_check = False

    # Accumulators for normalized attention confusion matrices (L, H, 4, 5)
    # Cohort 1: non_ref_strict_interior (N=399)
    conf_nonref_int = {k: np.zeros((n_layers, n_heads, 4, num_refs), dtype=np.float64) for k in ATTN_KEYS}
    cnt_nonref_int = np.zeros(4, dtype=np.float64)
    micro_bam_sum_nonref_int = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in ATTN_KEYS}
    raw_ref_share_sum = {k: np.zeros((n_layers, n_heads), dtype=np.float64) for k in ATTN_KEYS}

    # Cohort 2: all_nonkeyframe_strict_interior (N=486, adds intermediate non-keyframe frames from ref trajectories)
    conf_all_int = {k: np.zeros((n_layers, n_heads, 4, num_refs), dtype=np.float64) for k in ATTN_KEYS}
    cnt_all_int = np.zeros(4, dtype=np.float64)

    # Projected cosine similarity & top-head softmax probability conditioned on bracket (4, 5)
    cos_by_bracket = np.zeros((4, num_refs), dtype=np.float64)
    prob_by_bracket = np.zeros((4, num_refs), dtype=np.float64)

    # Writer attribution accumulators across non_ref_strict_interior
    writer_qspan_by_bracket = np.zeros((n_layers, n_heads, 4), dtype=np.float64)
    writer_readout_by_bracket = np.zeros((n_layers, n_heads, 4), dtype=np.float64)
    writer_qspan_micro_sum = np.zeros((n_layers, n_heads), dtype=np.float64)
    writer_readout_micro_sum = np.zeros((n_layers, n_heads), dtype=np.float64)

    predictions: Dict[str, List[float]] = {}
    probs_per_traj: Dict[str, List[List[float]]] = {}
    abs_err_nonref_all: List[float] = []
    abs_err_nonref_int: List[float] = []

    sdpa_check_stats = None

    for traj in trajectories:
        gid = traj.group_id
        if gid not in ref_img_cache:
            ref_img_cache[gid] = traj.load_reference_images()
        ref_imgs = ref_img_cache[gid]
        ref_prog = traj.reference.progress
        assert len(ref_prog) == num_refs
        ref_fidx_set = set(traj.reference.frame_indices) if traj.is_reference_trajectory else set()

        qry_imgs = traj.load_query_images()
        traj_preds: List[float] = []
        traj_probs: List[List[float]] = []

        # 1) Clean forward pass with attention + projection capture
        for start in range(0, traj.num_frames, batch_size_fwd):
            end = min(traj.num_frames, start + batch_size_fwd)
            sub_qrys = qry_imgs[start:end]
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

            if not did_equiv_check:
                sdpa_check_stats = verify_sdpa_equivalence(
                    model, ctrl, batch, spans, num_refs, ref_prog, disable_lora=disable_lora
                )
                did_equiv_check = True

            gpu_batch = {k: v.to(device) for k, v in batch.items()}
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                with ctrl.session(
                    spans=spans,
                    attention_mask_2d=gpu_batch['attention_mask'],
                    capture_attention=True,
                    capture_projections=True,
                    disable_lora=disable_lora,
                ):
                    logits = model(**gpu_batch)['logits'].float()
                probs = logits.softmax(dim=-1)[:, :num_refs]
                scale = torch.tensor(ref_prog, dtype=torch.float32, device=device)
                pred_prog = (probs * scale).sum(dim=-1).cpu().tolist()
                probs_np = probs.cpu().numpy()

            traj_preds.extend(pred_prog)
            traj_probs.extend(probs_np.tolist())

            # Cosine similarity in projected 256-D bilinear head space
            anc_proj = ctrl.captured_head_features['anchor_proj'][:, :num_refs, :]  # (B, K, D)
            qry_proj = ctrl.captured_head_features['query_proj'][:, None, :]        # (B, 1, D)
            cos_sim = F.cosine_similarity(anc_proj, qry_proj, dim=-1).numpy()       # (B, K)

            # Stack captured attention into (B, L, H, K) per key
            batch_attn: Dict[str, np.ndarray] = {}
            for k in ATTN_KEYS:
                arr = np.stack(
                    [ctrl.captured_attention[l_idx][k].numpy() for l_idx in ctrl.full_attn_layer_indices],
                    axis=1,
                )  # (B, L, H, K)
                batch_attn[k] = arr

            for bi, f_idx in enumerate(range(start, end)):
                q_true = traj.progress[f_idx]
                p_hat = pred_prog[bi]
                ell, on_knot, strict_int = find_bracket_index(ref_prog, q_true)
                is_ref_dup_half = traj.is_reference_trajectory and (traj.trajectory_id != traj.reference.trajectory_id)
                is_exact_kf = is_ref_dup_half or (traj.is_reference_trajectory and (f_idx in ref_fidx_set))

                if not traj.is_reference_trajectory:
                    abs_err_nonref_all.append(abs(p_hat - q_true))
                    if strict_int:
                        abs_err_nonref_int.append(abs(p_hat - q_true))

                if strict_int and not is_exact_kf:
                    cnt_all_int[ell] += 1.0
                    for k in ATTN_KEYS:
                        raw = batch_attn[k][bi]  # (L, H, K)
                        tot = raw.sum(axis=-1, keepdims=True)
                        normed = raw / (tot + 1e-8)
                        conf_all_int[k][:, :, ell, :] += normed

                    if not traj.is_reference_trajectory:
                        cnt_nonref_int[ell] += 1.0
                        cos_by_bracket[ell] += cos_sim[bi]
                        prob_by_bracket[ell] += probs_np[bi]
                        for k in ATTN_KEYS:
                            raw = batch_attn[k][bi]
                            tot = raw.sum(axis=-1)
                            normed = raw / (tot[..., None] + 1e-8)
                            conf_nonref_int[k][:, :, ell, :] += normed
                            micro_bam_sum_nonref_int[k] += (normed[:, :, ell] + normed[:, :, ell + 1])
                            raw_ref_share_sum[k] += tot

        predictions[traj.trajectory_id] = traj_preds
        probs_per_traj[traj.trajectory_id] = traj_probs

        # 2) Writer first-order gradient attribution on non_ref_strict_interior frames
        if compute_writer and not traj.is_reference_trajectory:
            interior_frames = [
                f_idx for f_idx in range(traj.num_frames)
                if find_bracket_index(ref_prog, traj.progress[f_idx])[2]
            ]
            for s in range(0, len(interior_frames), batch_size_grad):
                f_chunk = interior_frames[s:s + batch_size_grad]
                sub_qrys = [qry_imgs[fi] for fi in f_chunk]
                ells = [find_bracket_index(ref_prog, traj.progress[fi])[0] for fi in f_chunk]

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

                with torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                    with ctrl.session(
                        spans=spans,
                        attention_mask_2d=gpu_batch['attention_mask'],
                        capture_writer_grad=True,
                        disable_lora=disable_lora,
                    ):
                        logits = model(**gpu_batch)['logits'].float()[:, :num_refs]
                        terms = []
                        for bi, ell in enumerate(ells):
                            pos_term = 0.5 * (logits[bi, ell] + logits[bi, ell + 1])
                            other_idx = [j for j in range(num_refs) if j not in (ell, ell + 1)]
                            neg_term = logits[bi, other_idx].mean()
                            terms.append(pos_term - neg_term)
                        # Sum across independent batch elements -> exact per-sample gradients!
                        total_obj = torch.stack(terms).sum()
                        total_obj.backward()
                    w_attr = ctrl.compute_writer_attributions(spans)

                wq = w_attr['writer_query_span'].numpy()    # (B, L, H)
                wr = w_attr['writer_readout_pos'].numpy()   # (B, L, H)
                for bi, ell in enumerate(ells):
                    writer_qspan_by_bracket[:, :, ell] += wq[bi]
                    writer_readout_by_bracket[:, :, ell] += wr[bi]
                    writer_qspan_micro_sum += wq[bi]
                    writer_readout_micro_sum += wr[bi]

    # Finalize Step 1 summaries
    n_nonref_int = float(cnt_nonref_int.sum())
    pairwise = compute_pairwise_metrics(trajectories, predictions)

    attn_summaries_nonref = {}
    attn_summaries_all_int = {}
    for k in ATTN_KEYS:
        s_nr = _summarize_confusion_matrices(conf_nonref_int[k], cnt_nonref_int)
        s_al = _summarize_confusion_matrices(conf_all_int[k], cnt_all_int)
        micro_bam = micro_bam_sum_nonref_int[k] / max(1.0, n_nonref_int)
        mean_ref_share = raw_ref_share_sum[k] / max(1.0, n_nonref_int)
        attn_summaries_nonref[k] = {
            **s_nr,
            'micro_bam': micro_bam,
            'mean_ref_attention_share': mean_ref_share,
        }
        attn_summaries_all_int[k] = s_al

    # Hop-2 token-type share breakdown (vis vs anchor vs prefix text)
    h2_vis_share = attn_summaries_nonref['hop2_qry_to_ref_vis']['mean_ref_attention_share'].mean()
    h2_anc_share = attn_summaries_nonref['hop2_qry_to_ref_anc']['mean_ref_attention_share'].mean()
    h2_txt_share = attn_summaries_nonref['hop2_qry_to_ref_txt']['mean_ref_attention_share'].mean()
    h2_tot_share = max(1e-9, h2_vis_share + h2_anc_share + h2_txt_share)

    # Writer summary & Pointer-Writer overlap
    denom_b = np.maximum(cnt_nonref_int[None, None, :], 1.0)
    writer_qspan_macro = (writer_qspan_by_bracket / denom_b).mean(axis=-1)
    writer_readout_macro = (writer_readout_by_bracket / denom_b).mean(axis=-1)
    writer_qspan_micro = writer_qspan_micro_sum / max(1.0, n_nonref_int)
    writer_readout_micro = writer_readout_micro_sum / max(1.0, n_nonref_int)

    # Combined Pointer score per head = max(dynamic_bam_hop1, dynamic_bam_hop2_full)
    dyn_h1 = attn_summaries_nonref['hop1_vis_to_ref_vis']['dynamic_bam']
    dyn_h2 = attn_summaries_nonref['hop2_qry_to_ref_full']['dynamic_bam']
    pointer_score = np.maximum(dyn_h1, dyn_h2)

    flat_ptr = pointer_score.reshape(-1)
    flat_wrt = writer_qspan_macro.reshape(-1)
    total_heads = flat_ptr.size
    k5 = max(1, int(round(0.05 * total_heads)))
    k10 = max(1, int(round(0.10 * total_heads)))

    if compute_writer:
        rho_pw, pval_pw = spearmanr(flat_ptr, flat_wrt)
        top10_ptr = flat_ptr >= np.partition(flat_ptr, -k10)[-k10]
        top10_wrt = flat_wrt >= np.partition(flat_wrt, -k10)[-k10]
        a11 = int(np.sum(top10_ptr & top10_wrt))
        a10 = int(np.sum(top10_ptr & (~top10_wrt)))
        a01 = int(np.sum((~top10_ptr) & top10_wrt))
        a00 = int(np.sum((~top10_ptr) & (~top10_wrt)))
        odds_ratio, fisher_p = fisher_exact([[a11, a10], [a01, a00]], alternative='greater')

        # Standardized joint Pointer + Writer score for Top-5% head selection
        z_ptr = (flat_ptr - flat_ptr.mean()) / (flat_ptr.std() + 1e-8)
        z_wrt = (flat_wrt - flat_wrt.mean()) / (flat_wrt.std() + 1e-8)
        joint_pw = (z_ptr + z_wrt).reshape(n_layers, n_heads)
    else:
        rho_pw, pval_pw, odds_ratio, fisher_p, a11 = 0.0, 1.0, 1.0, 1.0, 0
        joint_pw = pointer_score.copy()

    # Extract Top-5% Pointer-Writer heads as (actual_layer_idx, head_idx)
    flat_order = np.argsort(joint_pw.reshape(-1))[::-1]
    top5pct_heads: List[Tuple[int, int]] = []
    top_heads_detail: List[dict] = []
    for rank_idx, flat_idx in enumerate(flat_order[:max(k5, 20)]):
        li, hi = divmod(int(flat_idx), n_heads)
        actual_layer = ctrl.full_attn_layer_indices[li]
        if rank_idx < k5:
            top5pct_heads.append((actual_layer, hi))
        if rank_idx < 20:
            top_heads_detail.append({
                'rank': rank_idx + 1,
                'layer_idx': actual_layer,
                'full_layer_pos': li,
                'head_idx': hi,
                'hop1_macro_bam': float(attn_summaries_nonref['hop1_vis_to_ref_vis']['macro_bam'][li, hi]),
                'hop1_dynamic_bam': float(dyn_h1[li, hi]),
                'hop2_macro_bam': float(attn_summaries_nonref['hop2_qry_to_ref_full']['macro_bam'][li, hi]),
                'hop2_dynamic_bam': float(dyn_h2[li, hi]),
                'writer_query_span_macro': float(writer_qspan_macro[li, hi]),
                'writer_readout_macro': float(writer_readout_macro[li, hi]),
                'joint_pw_zscore': float(joint_pw[li, hi]),
            })

    cos_mat = cos_by_bracket / np.maximum(cnt_nonref_int[:, None], 1.0)
    prob_mat = prob_by_bracket / np.maximum(cnt_nonref_int[:, None], 1.0)

    def _pack_attn_dict(s_dict: Dict[str, np.ndarray], include_micro: bool = True) -> dict:
        macro = s_dict['macro_bam']
        dyn = s_dict['dynamic_bam']
        flat_d = dyn.reshape(-1)
        top_k5_dyn = float(np.sort(flat_d)[-k5:].mean())
        top_k5_macro = float(np.sort(macro.reshape(-1))[-k5:].mean())
        top_idx = np.argsort(flat_d)[-k5:]
        # Offset curve averaged across Top-5% dynamic bracketing heads vs all heads
        off_all = s_dict['offset_curve_per_head'].reshape(-1, 8).mean(axis=0)
        off_top5 = s_dict['offset_curve_per_head'].reshape(-1, 8)[top_idx].mean(axis=0)
        conf_top5 = s_dict['confusion'].reshape(-1, 4, 5)[top_idx].mean(axis=0)
        out = {
            'mean_macro_bam': float(macro.mean()),
            'max_macro_bam': float(macro.max()),
            'top5pct_macro_bam': top_k5_macro,
            'mean_null_bam': float(s_dict['null_bam'].mean()),
            'mean_dynamic_bam': float(dyn.mean()),
            'max_dynamic_bam': float(dyn.max()),
            'top5pct_dynamic_bam': top_k5_dyn,
            'layer_mean_macro_bam': macro.mean(axis=-1).tolist(),
            'layer_max_macro_bam': macro.max(axis=-1).tolist(),
            'layer_mean_dynamic_bam': dyn.mean(axis=-1).tolist(),
            'layer_max_dynamic_bam': dyn.max(axis=-1).tolist(),
            'macro_bam_grid': macro.tolist(),
            'dynamic_bam_grid': dyn.tolist(),
            'offsets': s_dict['offset_values'].tolist(),
            'offset_curve_all_heads': off_all.tolist(),
            'offset_curve_top5pct_heads': off_top5.tolist(),
            'confusion_all_heads': s_dict['confusion'].mean(axis=(0, 1)).tolist(),
            'confusion_top5pct_heads': conf_top5.tolist(),
        }
        if include_micro:
            out['mean_micro_bam'] = float(s_dict['micro_bam'].mean())
            out['top5pct_micro_bam'] = float(np.sort(s_dict['micro_bam'].reshape(-1))[-k5:].mean())
            out['mean_ref_attention_share'] = float(s_dict['mean_ref_attention_share'].mean())
        return out

    return {
        'model_key': model_key,
        'label': report.get('label', model_key),
        'full_attn_layer_indices': ctrl.full_attn_layer_indices,
        'num_full_layers': n_layers,
        'num_heads': n_heads,
        'total_full_heads': total_heads,
        'sdpa_equivalence': sdpa_check_stats,
        'cohort_counts': {
            'non_ref_all_frames': len(abs_err_nonref_all),
            'non_ref_strict_interior_frames': int(n_nonref_int),
            'non_ref_strict_interior_by_bracket': cnt_nonref_int.astype(int).tolist(),
            'all_nonkey_strict_interior_frames': int(cnt_all_int.sum()),
            'all_nonkey_strict_interior_by_bracket': cnt_all_int.astype(int).tolist(),
        },
        'task_performance': {
            'mae_non_ref_all_pct': 100.0 * float(np.mean(abs_err_nonref_all)),
            'mae_non_ref_strict_interior_pct': 100.0 * float(np.mean(abs_err_nonref_int)),
            **pairwise,
        },
        'hop2_ref_component_breakdown_pct': {
            'vision_patches_pct': 100.0 * float(h2_vis_share / h2_tot_share),
            'vision_end_anchor_pct': 100.0 * float(h2_anc_share / h2_tot_share),
            'progress_prefix_text_pct': 100.0 * float(h2_txt_share / h2_tot_share),
        },
        'attention_non_ref_strict_interior': {
            k: _pack_attn_dict(attn_summaries_nonref[k], include_micro=True) for k in ATTN_KEYS
        },
        'attention_all_nonkey_strict_interior': {
            k: _pack_attn_dict(attn_summaries_all_int[k], include_micro=False)
            for k in ('hop1_vis_to_ref_vis', 'hop2_qry_to_ref_full')
        },
        'writer_attribution': {
            'computed': compute_writer,
            'writer_query_span_macro_grid': writer_qspan_macro.tolist(),
            'writer_readout_macro_grid': writer_readout_macro.tolist(),
            'writer_query_span_micro_grid': writer_qspan_micro.tolist(),
            'layer_pos_writer_sum': np.maximum(writer_qspan_macro, 0.0).sum(axis=-1).tolist(),
            'layer_net_writer_sum': writer_qspan_macro.sum(axis=-1).tolist(),
            'pointer_writer_spearman_rho': float(rho_pw),
            'pointer_writer_spearman_pval': float(pval_pw),
            'top10pct_overlap_count': int(a11),
            'top10pct_expected_random': float(k10 * k10 / total_heads),
            'top10pct_fisher_odds_ratio': float(odds_ratio) if np.isfinite(odds_ratio) else 999.0,
            'top10pct_fisher_pval': float(fisher_p),
        },
        'bilinear_head_alignment': {
            'projected_cosine_by_bracket': cos_mat.tolist(),
            'softmax_prob_by_bracket': prob_mat.tolist(),
        },
        'top5pct_pw_heads': top5pct_heads,
        'top20_heads_detail': top_heads_detail,
        'clean_predictions': predictions,
        'clean_Anchor_probs': probs_per_traj,
    }
