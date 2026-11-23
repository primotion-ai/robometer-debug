"""Stage 4a: Counterfactual Semantic Region Occlusion (Mask Embodiment vs Mask Object / Task-FG)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import pearsonr, spearmanr
import torch

from qwen_vl_utils import process_vision_info
from eval_astra_bench.adapters import build_icl_inputs

from .bracketing_analysis import compute_pairwise_metrics
from .data import TrajectoryRecord, parse_batch_token_spans
from .loader import MechInterpController
from .sam2_segmenter import apply_counterfactual_mask


OCCLUSION_MODES = (
    'mask_embodiment',
    'mask_bg_emb_matched',
    'mask_object',
    'mask_bg_obj_matched',
    'mask_task_fg',
)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0, 0.0
    pr = float(pearsonr(a, b)[0])
    sr = float(spearmanr(a, b)[0])
    return (0.0 if np.isnan(pr) else pr), (0.0 if np.isnan(sr) else sr)


def _summarize_mode_metrics(
    non_ref_trajs: Sequence[TrajectoryRecord],
    clean_preds: Dict[str, List[float]],
    mode_preds: Dict[str, List[float]],
    area_fracs: List[float],
) -> Dict[str, float]:
    gts, clns, mds = [], [], []
    high_prog_drops = []
    within_rhos = []

    for t in non_ref_trajs:
        gt = np.asarray(t.progress, dtype=np.float64)
        cl = np.asarray(clean_preds[t.trajectory_id], dtype=np.float64)
        md = np.asarray(mode_preds[t.trajectory_id], dtype=np.float64)
        gts.append(gt)
        clns.append(cl)
        mds.append(md)
        hi = gt >= 0.65
        if hi.any():
            high_prog_drops.extend((cl[hi] - md[hi]).tolist())
        if len(gt) >= 4 and np.std(md) > 1e-8 and np.std(gt) > 1e-8:
            r_s = float(spearmanr(md, gt)[0])
            if not np.isnan(r_s):
                within_rhos.append(r_s)

    gt_all = np.concatenate(gts) if gts else np.zeros(1)
    cl_all = np.concatenate(clns) if clns else np.zeros(1)
    md_all = np.concatenate(mds) if mds else np.zeros(1)

    gt_mae = 100.0 * float(np.mean(np.abs(md_all - gt_all)))
    drift = 100.0 * float(np.mean(np.abs(md_all - cl_all)))
    signed_shift = 100.0 * float(np.mean(md_all - cl_all))
    high_drop = 100.0 * float(np.mean(high_prog_drops)) if high_prog_drops else 0.0
    pr_clean, sr_clean = _safe_corr(cl_all, md_all)
    pr_gt, sr_gt = _safe_corr(gt_all, md_all)
    pw = compute_pairwise_metrics(non_ref_trajs, mode_preds)

    area_pct = 100.0 * float(np.mean(area_fracs)) if area_fracs else 0.0
    drift_per_pct = drift / max(area_pct, 1e-4) if area_pct > 0 else 0.0

    return {
        'num_frames': int(len(gt_all)),
        'mean_masked_area_pct': area_pct,
        'gt_mae_pct': gt_mae,
        'within_pairwise_acc': float(pw['within_pairwise_acc']),
        'cross_pairwise_acc': float(pw['cross_pairwise_acc']),
        'mean_traj_spearman_vs_gt': float(np.mean(within_rhos)) if within_rhos else 0.0,
        'pearson_r_vs_gt': pr_gt,
        'spearman_rho_vs_gt': sr_gt,
        'drift_vs_clean_pct': drift,
        'signed_shift_vs_clean_pct': signed_shift,
        'high_prog_drop_pct': high_drop,
        'drift_per_1pct_area': drift_per_pct,
        'pearson_r_vs_clean': pr_clean,
        'spearman_rho_vs_clean': sr_clean,
    }


def run_stage4a_counterfactual_occlusion(
    model,
    processor,
    cfg,
    ctrl: MechInterpController,
    report: dict,
    trajectories: Sequence[TrajectoryRecord],
    mask_cache: Dict[str, Dict[str, np.ndarray]],
    cohort_name: str,
    clean_predictions: Optional[Dict[str, List[float]]] = None,
    batch_size: int = 16,
    keep_per_frame_curves: bool = False,
) -> Dict:
    """Evaluate counterfactual pixel-space semantic occlusions on query trajectories."""
    device = next(model.parameters()).device
    disable_lora = bool(report.get('default_disable_lora', False))
    non_ref_trajs = [t for t in trajectories if not t.is_reference_trajectory]

    ref_img_cache: Dict[str, List[Image.Image]] = {}

    need_clean = not (clean_predictions is not None and all(t.trajectory_id in clean_predictions for t in non_ref_trajs))
    modes_to_run = (['clean'] + list(OCCLUSION_MODES)) if need_clean else list(OCCLUSION_MODES)
    all_mode_preds: Dict[str, Dict[str, List[float]]] = {m: {} for m in modes_to_run}
    mode_fracs: Dict[str, List[float]] = {m: [] for m in modes_to_run}
    if not need_clean:
        all_mode_preds['clean'] = {t.trajectory_id: list(clean_predictions[t.trajectory_id]) for t in non_ref_trajs}

    # Trajectory-outer loop: decode video & build reference batch ONCE per trajectory slice, swap query pixel_values bit-exactly
    for traj in non_ref_trajs:
        gid = traj.group_id
        ref = traj.reference
        num_refs = len(ref.progress)
        num_imgs_per_sample = num_refs + 1
        if gid not in ref_img_cache:
            ref_img_cache[gid] = traj.load_reference_images()
        ref_imgs = ref_img_cache[gid]

        raw_qrys = traj.load_query_images()
        cms = mask_cache[traj.trajectory_id]['masks']

        masked_by_mode: Dict[str, List[Image.Image]] = {}
        for m_name in modes_to_run:
            mq_list: List[Image.Image] = []
            for fi, im in enumerate(raw_qrys):
                m_im, frac = apply_counterfactual_mask(im, cms[fi], mode=m_name, seed_key=f'{traj.trajectory_id}:f{fi}')
                mq_list.append(m_im)
                mode_fracs[m_name].append(frac)
            masked_by_mode[m_name] = mq_list

        traj_preds_by_mode: Dict[str, List[float]] = {m: [] for m in modes_to_run}
        scale_t = torch.tensor(ref.progress, dtype=torch.float32, device=device)

        for start in range(0, traj.num_frames, batch_size):
            end = min(traj.num_frames, start + batch_size)
            bsz = end - start
            first_m = modes_to_run[0]
            base_batch = build_icl_inputs(
                processor,
                traj.instruction,
                ref_imgs,
                masked_by_mode[first_m][start:end],
                cfg.data.max_keyframes,
                cfg.data.max_pixels,
                reference_progress=ref.progress,
            )
            spans = parse_batch_token_spans(processor, base_batch['input_ids'], base_batch['attention_mask'], num_refs)
            thw = base_batch['image_grid_thw']
            img_rows = (thw[:, 0] * thw[:, 1] * thw[:, 2]).tolist()
            offsets = [0]
            for r_cnt in img_rows:
                offsets.append(offsets[-1] + r_cnt)

            gpu_batch = {k: v.to(device) for k, v in base_batch.items()}
            for m_idx, m_name in enumerate(modes_to_run):
                if m_idx > 0:
                    mp_kw = {'max_pixels': cfg.data.max_pixels} if cfg.data.max_pixels is not None else {}
                    q_convs = [[{'role': 'user', 'content': [{'type': 'image', 'image': q_im, **mp_kw}]}] for q_im in masked_by_mode[m_name][start:end]]
                    q_imgs, _ = process_vision_info(q_convs, image_patch_size=processor.image_processor.patch_size)
                    q_pv = processor.image_processor(
                        images=q_imgs,
                        do_resize=False,
                        return_tensors='pt',
                    )['pixel_values'].to(device)
                    q_off = 0
                    for bi in range(bsz):
                        q_img_idx = bi * num_imgs_per_sample + num_refs
                        s_row, e_row = offsets[q_img_idx], offsets[q_img_idx + 1]
                        r_len = e_row - s_row
                        gpu_batch['pixel_values'][s_row:e_row] = q_pv[q_off:q_off + r_len]
                        q_off += r_len

                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                    with ctrl.session(
                        spans=spans,
                        attention_mask_2d=gpu_batch['attention_mask'],
                        use_custom_attn_backend=False,
                        disable_lora=disable_lora,
                    ):
                        logits = model(**gpu_batch)['logits'].float()
                        probs = logits.softmax(dim=-1)[:, :num_refs]
                        preds_b = (probs * scale_t).sum(dim=-1).cpu().tolist()
                        traj_preds_by_mode[m_name].extend([float(x) for x in preds_b])

        for m_name in modes_to_run:
            all_mode_preds[m_name][traj.trajectory_id] = traj_preds_by_mode[m_name]

    clean_map = all_mode_preds['clean']
    conditions_summary: Dict[str, Dict] = {
        'clean': _summarize_mode_metrics(non_ref_trajs, clean_map, clean_map, [0.0] * sum(t.num_frames for t in non_ref_trajs))
    }
    for mode in OCCLUSION_MODES:
        conditions_summary[mode] = _summarize_mode_metrics(non_ref_trajs, clean_map, all_mode_preds[mode], mode_fracs[mode])

    # Derived area-controlled causal specificity indices
    d_obj = conditions_summary['mask_object']['drift_vs_clean_pct']
    d_bg_obj = conditions_summary['mask_bg_obj_matched']['drift_vs_clean_pct']
    d_emb = conditions_summary['mask_embodiment']['drift_vs_clean_pct']
    d_bg_emb = conditions_summary['mask_bg_emb_matched']['drift_vs_clean_pct']
    d_tfg = conditions_summary['mask_task_fg']['drift_vs_clean_pct']

    d_obj_norm = conditions_summary['mask_object']['drift_per_1pct_area']
    d_emb_norm = conditions_summary['mask_embodiment']['drift_per_1pct_area']

    causal_specificity = {
        'excess_drift_object_over_bg_pct': float(d_obj - d_bg_obj),
        'excess_drift_embodiment_over_bg_pct': float(d_emb - d_bg_emb),
        'raw_drift_task_fg_vs_embodiment_diff_pct': float(d_tfg - d_emb),
        'raw_drift_object_vs_embodiment_ratio': float(d_obj / max(d_emb, 1e-6)),
        'raw_drift_task_fg_vs_embodiment_ratio': float(d_tfg / max(d_emb, 1e-6)),
        'per_area_sensitivity_object_vs_embodiment_ratio': float(d_obj_norm / max(d_emb_norm, 1e-6)),
        'mae_increase_mask_embodiment_pct': float(
            conditions_summary['mask_embodiment']['gt_mae_pct'] - conditions_summary['clean']['gt_mae_pct']
        ),
        'mae_increase_mask_object_pct': float(
            conditions_summary['mask_object']['gt_mae_pct'] - conditions_summary['clean']['gt_mae_pct']
        ),
        'mae_increase_mask_task_fg_pct': float(
            conditions_summary['mask_task_fg']['gt_mae_pct'] - conditions_summary['clean']['gt_mae_pct']
        ),
        'high_prog_drop_task_fg_vs_embodiment_diff_pct': float(
            conditions_summary['mask_task_fg']['high_prog_drop_pct']
            - conditions_summary['mask_embodiment']['high_prog_drop_pct']
        ),
    }

    # Special cross-embodiment outcome breakdown for cucumber (Human ref -> YAM / Wuji success vs Wuji failure)
    cucumber_breakdown = None
    if cohort_name == 'cucumber':
        succ_robot = [
            t for t in non_ref_trajs
            if t.terminal_outcome == 'success' and 'human' not in t.subset_id
        ]
        fail_robot = [t for t in non_ref_trajs if t.terminal_outcome != 'success']
        cucumber_breakdown = {'cross_emb_success_robots': {}, 'failed_drop_rollout': {}}
        for m_name, m_preds in all_mode_preds.items():
            if succ_robot:
                term_vals = [float(np.mean(m_preds[t.trajectory_id][26:32])) for t in succ_robot]
                init_vals = [float(np.mean(m_preds[t.trajectory_id][0:4])) for t in succ_robot]
                sub_summary = _summarize_mode_metrics(succ_robot, clean_map, m_preds, [])
                cucumber_breakdown['cross_emb_success_robots'][m_name] = {
                    'init_progress_pct': 100.0 * float(np.mean(init_vals)),
                    'terminal_progress_pct': 100.0 * float(np.mean(term_vals)),
                    'gt_mae_pct': sub_summary['gt_mae_pct'],
                    'drift_vs_clean_pct': sub_summary['drift_vs_clean_pct'],
                    'mean_traj_spearman_vs_gt': sub_summary['mean_traj_spearman_vs_gt'],
                }
            if fail_robot:
                t_f = fail_robot[0]
                arr_f = np.asarray(m_preds[t_f.trajectory_id], dtype=np.float64)
                cucumber_breakdown['failed_drop_rollout'][m_name] = {
                    'mid_grasp_peak_pct': 100.0 * float(np.max(arr_f[10:20])),
                    'terminal_after_drop_pct': 100.0 * float(np.mean(arr_f[26:32])),
                    'false_completion_error_pct': 100.0 * float(np.mean(np.abs(arr_f[26:32] - 0.0))),
                }

    res = {
        'cohort_name': cohort_name,
        'num_non_ref_trajectories': len(non_ref_trajs),
        'conditions': conditions_summary,
        'causal_specificity': causal_specificity,
    }
    if cucumber_breakdown is not None:
        res['cucumber_breakdown'] = cucumber_breakdown
    if keep_per_frame_curves:
        res['per_frame_curves'] = {
            mode: {
                t.trajectory_id: {
                    'subset_id': t.subset_id,
                    'outcome': t.terminal_outcome,
                    'gt': list(t.progress),
                    'pred': list(all_mode_preds[mode][t.trajectory_id]),
                }
                for t in non_ref_trajs
            }
            for mode in ('clean', *OCCLUSION_MODES)
        }
    return res


def render_counterfactual_examples_strip(
    cucumber_trajs: Sequence[TrajectoryRecord],
    xarm_trajs: Sequence[TrajectoryRecord],
    mask_cache: Dict[str, Dict[str, np.ndarray]],
    out_dir: Path,
) -> None:
    """Save a visual strip showing Clean vs Counterfactual Occlusions across embodiments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {t.trajectory_id: t for t in list(cucumber_trajs) + list(xarm_trajs)}

    # Pick representative frames: Human, YAM gripper, Wuji dexterous hand, and 2 xArm tasks
    exemplars = []
    for tid, fi, title in [
        ('cucumber_2', 16, 'Human Hand (f=16)'),
        ('cucumber_4', 18, 'YAM Gripper (f=18)'),
        ('cucumber_6', 16, 'Wuji Dexterous (f=16)'),
    ]:
        if tid in by_id:
            exemplars.append((by_id[tid], fi, title))

    seen_xarm = set()
    for t in xarm_trajs:
        if not t.is_reference_trajectory and t.group_id not in seen_xarm and 'banana' in t.instruction.lower():
            exemplars.append((t, t.num_frames // 2, 'USC xArm Banana'))
            seen_xarm.add(t.group_id)
        elif not t.is_reference_trajectory and t.group_id not in seen_xarm and 'cup' in t.instruction.lower():
            exemplars.append((t, t.num_frames // 2, 'USC xArm Cup'))
            seen_xarm.add(t.group_id)

    cols = [
        ('clean', 'Clean Input'),
        ('mask_embodiment', 'Mask Embodiment'),
        ('mask_object', 'Mask Object'),
        ('mask_task_fg', 'Mask Obj+Container'),
        ('mask_bg_emb_matched', 'Area-Matched BG'),
    ]
    cw, ch = 256, 204
    canvas = Image.new('RGB', (cw * len(cols), ch * len(exemplars)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for r, (traj, fi, row_lbl) in enumerate(exemplars):
        im = traj.load_query_images()[fi]
        cm = mask_cache[traj.trajectory_id]['masks'][fi]
        for c, (m_mode, col_lbl) in enumerate(cols):
            m_im, frac = apply_counterfactual_mask(im, cm, m_mode, seed_key=f'{traj.trajectory_id}:f{fi}')
            tile = m_im.resize((cw, ch))
            canvas.paste(tile, (c * cw, r * ch))
            draw.rectangle([c * cw, r * ch, c * cw + cw - 1, r * ch + 20], fill=(15, 15, 15))
            txt = f'{row_lbl} | {col_lbl}' if c == 0 else f'{col_lbl} ({100*frac:.1f}%)'
            draw.text((c * cw + 5, r * ch + 4), txt[:36], fill=(255, 235, 80))

    canvas.save(out_dir / 'sam2_counterfactual_examples.jpg', quality=92)
