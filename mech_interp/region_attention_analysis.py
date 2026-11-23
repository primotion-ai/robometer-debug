"""Stage 3: SAM2 Semantic Region Cross-Image Attention Attribution (Object vs Embodiment vs Background)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from eval_astra_bench.adapters import build_icl_inputs

from .data import TrajectoryRecord, find_bracket_index, parse_batch_token_spans
from .loader import MechInterpController
from .sam2_segmenter import REGION_NAMES


EPS = 1e-9


def _summarize_region_accumulators(
    hop1_prob_sum: np.ndarray,       # (L, H, 4, 4)
    hop1_br_prob_sum: np.ndarray,    # (L, H, 4, 4)
    hop2_ref_prob_sum: np.ndarray,   # (L, H, 4)
    hop2_qry_prob_sum: np.ndarray,   # (L, H, 4)
    null_hop1_sum: np.ndarray,       # (4, 4)
    q_area_sum: np.ndarray,          # (4,)
    r_area_sum: np.ndarray,          # (4,)
    count: int,
    full_attn_layer_indices: List[int],
    circuit_heads_lh: List[Tuple[int, int]],
) -> Dict:
    """Compute area-normalized enrichment matrices, circuit-head subsets, and layer-wise curves."""
    n = max(1, count)
    hop1_p = hop1_prob_sum / n           # (L, H, 4, 4)
    hop1_br_p = hop1_br_prob_sum / n     # (L, H, 4, 4)
    hop2_rp = hop2_ref_prob_sum / n      # (L, H, 4)
    hop2_qp = hop2_qry_prob_sum / n      # (L, H, 4)

    null_1 = null_hop1_sum / n           # (4, 4)
    qa = q_area_sum / n                  # (4,)
    ra = r_area_sum / n                  # (4,)

    layer_pos_map = {l_idx: li for li, l_idx in enumerate(full_attn_layer_indices)}
    pw_mask = np.zeros(hop1_p.shape[:2], dtype=bool)
    for (l_idx, h_idx) in circuit_heads_lh:
        if l_idx in layer_pos_map and 0 <= h_idx < hop1_p.shape[1]:
            pw_mask[layer_pos_map[l_idx], h_idx] = True
    if not pw_mask.any():
        pw_mask[:, :] = True

    def _metrics_from_avg(
        p1: np.ndarray,      # (4, 4)
        p1_br: np.ndarray,   # (4, 4)
        p2_r: np.ndarray,    # (4,)
        p2_q: np.ndarray,    # (4,)
    ) -> Dict:
        enr1 = p1 / np.maximum(null_1, EPS)
        enr1_br = p1_br / np.maximum(null_1, EPS)
        enr2_r = p2_r / np.maximum(ra, EPS)
        enr2_q = p2_q / np.maximum(qa, EPS)

        # Outgoing conditional routing P(ref_reg | qry_reg) and enrichment vs ra
        row_sums = np.maximum(p1.sum(axis=-1, keepdims=True), EPS)
        cond_p1 = p1 / row_sums
        cond_enr1 = cond_p1 / np.maximum(ra[None, :], EPS)

        # Task foreground = object (0) + container (1)
        tfg_p1 = float(p1[0:2, 0:2].sum())
        tfg_null1 = float(null_1[0:2, 0:2].sum())
        tfg_enr1 = tfg_p1 / max(tfg_null1, EPS)

        tfg_br_p1 = float(p1_br[0:2, 0:2].sum())
        tfg_br_enr1 = tfg_br_p1 / max(tfg_null1, EPS)

        obj_obj_enr = float(enr1[0, 0])
        emb_emb_enr = float(enr1[2, 2])
        bg_bg_enr = float(enr1[3, 3])

        tfg_p2_r = float(p2_r[0] + p2_r[1])
        tfg_enr2_r = tfg_p2_r / max(float(ra[0] + ra[1]), EPS)
        tfg_p2_q = float(p2_q[0] + p2_q[1])
        tfg_enr2_q = tfg_p2_q / max(float(qa[0] + qa[1]), EPS)

        return {
            'hop1_prob_matrix_4x4': p1.tolist(),
            'hop1_enrichment_matrix_4x4': enr1.tolist(),
            'hop1_bracket_enrichment_matrix_4x4': enr1_br.tolist(),
            'hop1_cond_prob_given_qreg_4x4': cond_p1.tolist(),
            'hop1_cond_enrichment_given_qreg_4x4': cond_enr1.tolist(),
            'hop1_obj_to_obj_prob': float(p1[0, 0]),
            'hop1_obj_to_obj_enrichment': obj_obj_enr,
            'hop1_bracket_obj_to_obj_enrichment': float(enr1_br[0, 0]),
            'hop1_taskfg_to_taskfg_prob': tfg_p1,
            'hop1_taskfg_to_taskfg_enrichment': tfg_enr1,
            'hop1_bracket_taskfg_to_taskfg_enrichment': tfg_br_enr1,
            'hop1_emb_to_emb_prob': float(p1[2, 2]),
            'hop1_emb_to_emb_enrichment': emb_emb_enr,
            'hop1_bg_to_bg_enrichment': bg_bg_enr,
            'hop1_obj_vs_emb_selectivity': obj_obj_enr / max(emb_emb_enr, EPS),
            'hop1_taskfg_vs_emb_selectivity': tfg_enr1 / max(emb_emb_enr, EPS),
            'hop2_ref_prob_4': p2_r.tolist(),
            'hop2_ref_enrichment_4': enr2_r.tolist(),
            'hop2_ref_obj_enrichment': float(enr2_r[0]),
            'hop2_ref_taskfg_enrichment': tfg_enr2_r,
            'hop2_ref_emb_enrichment': float(enr2_r[2]),
            'hop2_ref_obj_vs_emb_selectivity': float(enr2_r[0]) / max(float(enr2_r[2]), EPS),
            'hop2_qry_prob_4': p2_q.tolist(),
            'hop2_qry_enrichment_4': enr2_q.tolist(),
            'hop2_qry_obj_enrichment': float(enr2_q[0]),
            'hop2_qry_taskfg_enrichment': tfg_enr2_q,
            'hop2_qry_emb_enrichment': float(enr2_q[2]),
            'hop2_qry_obj_vs_emb_selectivity': float(enr2_q[0]) / max(float(enr2_q[2]), EPS),
        }

    all_heads_summary = _metrics_from_avg(
        hop1_p.mean(axis=(0, 1)),
        hop1_br_p.mean(axis=(0, 1)),
        hop2_rp.mean(axis=(0, 1)),
        hop2_qp.mean(axis=(0, 1)),
    )
    circuit_heads_summary = _metrics_from_avg(
        hop1_p[pw_mask].mean(axis=0),
        hop1_br_p[pw_mask].mean(axis=0),
        hop2_rp[pw_mask].mean(axis=0),
        hop2_qp[pw_mask].mean(axis=0),
    )

    # Also find Top-5% Object-Centric Heads by Hop1 Obj->Obj enrichment & Hop2 Ref-Obj enrichment
    head_enr1_obj = hop1_p[:, :, 0, 0] / max(float(null_1[0, 0]), EPS)
    head_enr1_emb = hop1_p[:, :, 2, 2] / max(float(null_1[2, 2]), EPS)
    head_enr2_robj = hop2_rp[:, :, 0] / max(float(ra[0]), EPS)
    head_enr2_remb = hop2_rp[:, :, 2] / max(float(ra[2]), EPS)

    k5 = max(1, int(round(0.05 * hop1_p.shape[0] * hop1_p.shape[1])))
    top5_hop1_obj_enr = float(np.sort(head_enr1_obj.ravel())[-k5:].mean())
    top5_hop1_emb_enr = float(np.sort(head_enr1_emb.ravel())[-k5:].mean())
    top5_hop2_robj_enr = float(np.sort(head_enr2_robj.ravel())[-k5:].mean())
    top5_hop2_remb_enr = float(np.sort(head_enr2_remb.ravel())[-k5:].mean())

    # Layer-by-layer curves across full-attention layers
    layer_curves = []
    for li, l_idx in enumerate(full_attn_layer_indices):
        lp1 = hop1_p[li].mean(axis=0)
        lp2_r = hop2_rp[li].mean(axis=0)
        lp2_q = hop2_qp[li].mean(axis=0)
        layer_curves.append({
            'layer_idx': int(l_idx),
            'hop1_obj_obj_enr': float(lp1[0, 0] / max(float(null_1[0, 0]), EPS)),
            'hop1_taskfg_enr': float(lp1[0:2, 0:2].sum() / max(float(null_1[0:2, 0:2].sum()), EPS)),
            'hop1_emb_emb_enr': float(lp1[2, 2] / max(float(null_1[2, 2]), EPS)),
            'hop1_bg_bg_enr': float(lp1[3, 3] / max(float(null_1[3, 3]), EPS)),
            'hop2_ref_obj_enr': float(lp2_r[0] / max(float(ra[0]), EPS)),
            'hop2_ref_taskfg_enr': float((lp2_r[0] + lp2_r[1]) / max(float(ra[0] + ra[1]), EPS)),
            'hop2_ref_emb_enr': float(lp2_r[2] / max(float(ra[2]), EPS)),
            'hop2_qry_obj_enr': float(lp2_q[0] / max(float(qa[0]), EPS)),
            'hop2_qry_taskfg_enr': float((lp2_q[0] + lp2_q[1]) / max(float(qa[0] + qa[1]), EPS)),
            'hop2_qry_emb_enr': float(lp2_q[2] / max(float(qa[2]), EPS)),
        })

    return {
        'num_frames': int(count),
        'region_names': list(REGION_NAMES),
        'query_area_share_4': qa.tolist(),
        'ref_area_share_4': ra.tolist(),
        'null_hop1_area_matrix_4x4': null_1.tolist(),
        'all_heads': all_heads_summary,
        'circuit_top5pct_pw_heads': circuit_heads_summary,
        'top5pct_specialized_heads': {
            'k_heads': int(k5),
            'hop1_top5_obj_obj_enrichment': top5_hop1_obj_enr,
            'hop1_top5_emb_emb_enrichment': top5_hop1_emb_enr,
            'hop2_top5_ref_obj_enrichment': top5_hop2_robj_enr,
            'hop2_top5_ref_emb_enrichment': top5_hop2_remb_enr,
        },
        'layer_curves': layer_curves,
    }


def run_stage3_region_attention(
    model,
    processor,
    cfg,
    ctrl: MechInterpController,
    report: dict,
    trajectories: Sequence[TrajectoryRecord],
    mask_cache: Dict[str, Dict[str, np.ndarray]],
    circuit_heads_lh: List[Tuple[int, int]],
    cohort_name: str,
    batch_size: int = 8,
) -> Dict:
    """Run Stage 3 SAM2 region-level cross-image attention attribution on a trajectory cohort."""
    device = next(model.parameters()).device
    disable_lora = bool(report.get('default_disable_lora', False))
    n_layers = len(ctrl.full_attn_layer_indices)
    n_heads = ctrl.num_heads

    # Global accumulators across non-reference trajectories
    hop1_prob_sum = np.zeros((n_layers, n_heads, 4, 4), dtype=np.float64)
    hop1_br_prob_sum = np.zeros((n_layers, n_heads, 4, 4), dtype=np.float64)
    hop2_ref_prob_sum = np.zeros((n_layers, n_heads, 4), dtype=np.float64)
    hop2_qry_prob_sum = np.zeros((n_layers, n_heads, 4), dtype=np.float64)
    null_hop1_sum = np.zeros((4, 4), dtype=np.float64)
    q_area_sum = np.zeros(4, dtype=np.float64)
    r_area_sum = np.zeros(4, dtype=np.float64)
    total_nonref_frames = 0

    # Per-subset / per-embodiment sub-accumulators (especially informative on Cucumber: Human vs YAM vs Wuji_Succ vs Wuji_Fail)
    sub_acc: Dict[str, dict] = {}

    def _get_sub(key: str) -> dict:
        if key not in sub_acc:
            sub_acc[key] = {
                'h1': np.zeros((n_layers, n_heads, 4, 4), dtype=np.float64),
                'h1_br': np.zeros((n_layers, n_heads, 4, 4), dtype=np.float64),
                'h2_r': np.zeros((n_layers, n_heads, 4), dtype=np.float64),
                'h2_q': np.zeros((n_layers, n_heads, 4), dtype=np.float64),
                'null1': np.zeros((4, 4), dtype=np.float64),
                'qa': np.zeros(4, dtype=np.float64),
                'ra': np.zeros(4, dtype=np.float64),
                'n': 0,
            }
        return sub_acc[key]

    ref_img_cache: Dict[str, List] = {}
    ref_reg_cache: Dict[str, np.ndarray] = {}
    clean_predictions: Dict[str, List[float]] = {}

    for traj in trajectories:
        gid = traj.group_id
        ref = traj.reference
        num_refs = len(ref.progress)
        if gid not in ref_img_cache:
            ref_img_cache[gid] = traj.load_reference_images()
            r_tw = mask_cache[ref.trajectory_id]['token_weights']  # (T_ref, 80, 4)
            ref_reg_cache[gid] = np.stack([r_tw[idx] for idx in ref.frame_indices], axis=0)  # (K, 80, 4)

        ref_imgs = ref_img_cache[gid]
        r_reg_k80 = ref_reg_cache[gid]  # (K, 80, 4)
        ra_vec = r_reg_k80.mean(axis=(0, 1)).astype(np.float64)  # (4,)

        qry_imgs = traj.load_query_images()
        q_tw_all = mask_cache[traj.trajectory_id]['token_weights']  # (T, 80, 4)
        traj_preds: List[float] = []

        sub_key = f'{traj.subset_id}_{traj.terminal_outcome}' if cohort_name == 'cucumber' else traj.subset_id

        for start in range(0, traj.num_frames, batch_size):
            end = min(traj.num_frames, start + batch_size)
            bsz = end - start
            sub_qrys = qry_imgs[start:end]
            batch = build_icl_inputs(
                processor,
                traj.instruction,
                ref_imgs,
                sub_qrys,
                cfg.data.max_keyframes,
                cfg.data.max_pixels,
                reference_progress=ref.progress,
            )
            spans = parse_batch_token_spans(processor, batch['input_ids'], batch['attention_mask'], num_refs)

            q_rw_batch = torch.from_numpy(q_tw_all[start:end]).float()  # (B, 80, 4)
            r_rw_batch = torch.from_numpy(np.broadcast_to(r_reg_k80[None], (bsz, num_refs, 80, 4)).copy()).float()

            gpu_batch = {k: v.to(device) for k, v in batch.items()}
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                with ctrl.session(
                    spans=spans,
                    attention_mask_2d=gpu_batch['attention_mask'],
                    capture_attention=False,
                    capture_region_attention=True,
                    query_reg_weights=q_rw_batch,
                    ref_reg_weights=r_rw_batch,
                    disable_lora=disable_lora,
                ):
                    logits = model(**gpu_batch)['logits'].float()
                    probs = logits.softmax(dim=-1)[:, :num_refs]
                    scale = torch.tensor(ref.progress, dtype=torch.float32, device=device)
                    preds_b = (probs * scale).sum(dim=-1).cpu().tolist()
                    traj_preds.extend([float(x) for x in preds_b])

            if traj.is_reference_trajectory:
                continue

            # Stack captured region tensors across full-attention layers
            # hop1: (L, B, H, K, 4, 4), hop2_r: (L, B, H, K, 4), hop2_q: (L, B, H, 4)
            h1_stack = np.stack(
                [ctrl.captured_region_attention[l]['hop1_qreg_to_rreg_per_ref'].numpy() for l in ctrl.full_attn_layer_indices],
                axis=0,
            )
            h2r_stack = np.stack(
                [ctrl.captured_region_attention[l]['hop2_qpos_to_rreg_per_ref'].numpy() for l in ctrl.full_attn_layer_indices],
                axis=0,
            )
            h2q_stack = np.stack(
                [ctrl.captured_region_attention[l]['hop2_qpos_to_qreg'].numpy() for l in ctrl.full_attn_layer_indices],
                axis=0,
            )

            for bi in range(bsz):
                f_idx = start + bi
                gt_q = float(traj.progress[f_idx])
                ell, _, _ = find_bracket_index(ref.progress, gt_q)
                ell = max(0, min(num_refs - 2, ell))

                qa_vec = q_tw_all[f_idx].mean(axis=0).astype(np.float64)  # (4,)
                null_mat = np.outer(qa_vec, ra_vec)                       # (4, 4)

                # Sum across all K references -> (L, H, 4, 4) and normalize per (l, h)
                h1_all = h1_stack[:, bi].sum(axis=2)                      # (L, H, 4, 4)
                h1_all_norm = h1_all / np.maximum(h1_all.sum(axis=(-2, -1), keepdims=True), EPS)

                # Sum across bracketing pair {ell, ell+1} -> (L, H, 4, 4) and normalize per (l, h)
                h1_br = h1_stack[:, bi, :, ell:ell + 2].sum(axis=2)       # (L, H, 4, 4)
                h1_br_norm = h1_br / np.maximum(h1_br.sum(axis=(-2, -1), keepdims=True), EPS)

                # Hop 2 -> Ref visual regions (summed across K refs) & Query visual regions
                h2_r = h2r_stack[:, bi].sum(axis=2)                       # (L, H, 4)
                h2_r_norm = h2_r / np.maximum(h2_r.sum(axis=-1, keepdims=True), EPS)

                h2_q = h2q_stack[:, bi]                                   # (L, H, 4)
                h2_q_norm = h2_q / np.maximum(h2_q.sum(axis=-1, keepdims=True), EPS)

                hop1_prob_sum += h1_all_norm
                hop1_br_prob_sum += h1_br_norm
                hop2_ref_prob_sum += h2_r_norm
                hop2_qry_prob_sum += h2_q_norm
                null_hop1_sum += null_mat
                q_area_sum += qa_vec
                r_area_sum += ra_vec
                total_nonref_frames += 1

                sb = _get_sub(sub_key)
                sb['h1'] += h1_all_norm
                sb['h1_br'] += h1_br_norm
                sb['h2_r'] += h2_r_norm
                sb['h2_q'] += h2_q_norm
                sb['null1'] += null_mat
                sb['qa'] += qa_vec
                sb['ra'] += ra_vec
                sb['n'] += 1

        clean_predictions[traj.trajectory_id] = traj_preds

    overall = _summarize_region_accumulators(
        hop1_prob_sum,
        hop1_br_prob_sum,
        hop2_ref_prob_sum,
        hop2_qry_prob_sum,
        null_hop1_sum,
        q_area_sum,
        r_area_sum,
        total_nonref_frames,
        ctrl.full_attn_layer_indices,
        circuit_heads_lh,
    )

    subgroups = {}
    for sk, sb in sorted(sub_acc.items()):
        subgroups[sk] = _summarize_region_accumulators(
            sb['h1'],
            sb['h1_br'],
            sb['h2_r'],
            sb['h2_q'],
            sb['null1'],
            sb['qa'],
            sb['ra'],
            sb['n'],
            ctrl.full_attn_layer_indices,
            circuit_heads_lh,
        )

    return {
        'cohort_name': cohort_name,
        'overall': overall,
        'subgroups': subgroups,
        'clean_predictions': clean_predictions,
    }
