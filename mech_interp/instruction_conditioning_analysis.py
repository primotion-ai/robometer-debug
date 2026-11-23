"""Stage 3c & 4c: Counterfactual Language Instruction Conditioning on Region Attention & Progress Prediction.

Fused single-vision-prep implementation: decodes & patches images ONCE per trajectory batch,
reusing exact GPU `pixel_values` and `image_grid_thw` across all 4 counterfactual instructions
via verified lossless BPE prefix splicing.
"""
from __future__ import annotations

from pathlib import Path
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.stats import pearsonr, spearmanr
import torch

from eval_astra_bench.adapters import build_icl_inputs
from robometer.icl_progress.collator import build_conversation

from .bracketing_analysis import compute_pairwise_metrics
from .data import TrajectoryRecord, find_bracket_index, parse_batch_token_spans
from .loader import MechInterpController
from .region_attention_analysis import EPS, REGION_NAMES, _summarize_region_accumulators


INSTRUCTION_CONDITIONS = (
    'object_original',
    'embodiment_centric',
    'task_agnostic',
    'wrong_object',
)

ANCHOR_PHRASE = 'The following ordered reference keyframes'


def resolve_counterfactual_instruction(cohort_name: str, orig_instruction: str, condition: str) -> str:
    if condition == 'object_original':
        return orig_instruction
    if condition == 'embodiment_centric':
        if cohort_name == 'cucumber':
            return 'Move the robot arm, hand, and fingers forward to the target pose and retract.'
        return 'Move the xArm robot arm and gripper jaws from the initial pose to the target pose.'
    if condition == 'task_agnostic':
        return 'Estimate relative progress from start to finish based on the ordered reference keyframes.'
    if condition == 'wrong_object':
        return 'Pour water from the glass bottle into the metal kettle.'
    raise ValueError(f'Unknown instruction condition: {condition}')


def build_prefix_splice_spec(processor, task_str: str, dummy_img: Image.Image, max_pixels: int) -> Dict:
    """Compute exact token span [ts0, ts1) for `{task_str}` AND prefix token IDs up to ANCHOR_PHRASE."""
    conv = build_conversation(task_str, [dummy_img, dummy_img], dummy_img, max_pixels)
    full_text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=False)
    needle = f'Task: {task_str}'
    idx = full_text.find(needle)
    cut = full_text.find(ANCHOR_PHRASE)
    if idx < 0 or cut < 0:
        raise RuntimeError(f'Could not locate {needle!r} or {ANCHOR_PHRASE!r} in formatted template')
    prefix_before = full_text[:idx] + 'Task:'
    prefix_with_task = prefix_before + f' {task_str}'
    prefix_up_to_anchor = full_text[:cut]

    ts0 = len(processor.tokenizer.encode(prefix_before, add_special_tokens=False))
    ts1 = len(processor.tokenizer.encode(prefix_with_task, add_special_tokens=False))
    pre_ids = torch.tensor(processor.tokenizer.encode(prefix_up_to_anchor, add_special_tokens=False), dtype=torch.long)
    return {
        'task_str': task_str,
        'ts0': ts0,
        'ts1': ts1,
        'pre_ids': pre_ids,
        'pre_len': int(len(pre_ids)),
    }


def splice_batch_for_instruction(
    processor,
    base_batch: Dict[str, torch.Tensor],
    orig_pre_len: int,
    target_spec: Dict,
    num_refs: int,
    max_keyframes: int,
) -> Dict[str, torch.Tensor]:
    """Losslessly splice new instruction prefix tokens onto base_batch without touching pixel_values."""
    bsz = base_batch['input_ids'].shape[0]
    pre_ids = target_spec['pre_ids'][None, :].expand(bsz, -1)
    suffix_ids = base_batch['input_ids'][:, orig_pre_len:]
    new_input_ids = torch.cat([pre_ids, suffix_ids], dim=1)

    pre_mask = torch.ones((bsz, target_spec['pre_len']), dtype=base_batch['attention_mask'].dtype)
    new_attn_mask = torch.cat([pre_mask, base_batch['attention_mask'][:, orig_pre_len:]], dim=1)

    end_token = processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')
    positions = torch.zeros((bsz, max_keyframes), dtype=torch.long)
    mask = torch.zeros((bsz, max_keyframes), dtype=torch.bool)
    for i in range(bsz):
        ends = torch.nonzero(new_input_ids[i] == end_token, as_tuple=False).flatten()
        positions[i, :num_refs] = ends[:num_refs]
        mask[i, :num_refs] = True

    out = {
        'input_ids': new_input_ids,
        'attention_mask': new_attn_mask,
        'anchor_positions': positions,
        'anchor_mask': mask,
        'query_positions': new_attn_mask.sum(-1) - 1,
    }
    if 'mm_token_type_ids' in base_batch:
        pre_mm = torch.zeros((bsz, target_spec['pre_len']), dtype=base_batch['mm_token_type_ids'].dtype)
        out['mm_token_type_ids'] = torch.cat([pre_mm, base_batch['mm_token_type_ids'][:, orig_pre_len:]], dim=1)
    if 'anchor_progress' in base_batch:
        out['anchor_progress'] = base_batch['anchor_progress']
    return out


def _safe_corr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0, 0.0
    pr = float(pearsonr(a, b)[0])
    sr = float(spearmanr(a, b)[0])
    return (0.0 if np.isnan(pr) else pr), (0.0 if np.isnan(sr) else sr)


def _summarize_prediction_metrics(
    non_ref_trajs: Sequence[TrajectoryRecord],
    preds_by_traj: Dict[str, List[float]],
    orig_preds_by_traj: Optional[Dict[str, List[float]]],
    cohort_name: str,
) -> Dict:
    gts, prs, origs = [], [], []
    within_rhos = []
    for t in non_ref_trajs:
        gt = np.asarray(t.progress, dtype=np.float64)
        pr = np.asarray(preds_by_traj[t.trajectory_id], dtype=np.float64)
        gts.append(gt)
        prs.append(pr)
        if orig_preds_by_traj is not None and t.trajectory_id in orig_preds_by_traj:
            origs.append(np.asarray(orig_preds_by_traj[t.trajectory_id], dtype=np.float64))
        if len(gt) >= 4 and np.std(pr) > 1e-8 and np.std(gt) > 1e-8:
            r_s = float(spearmanr(pr, gt)[0])
            if not np.isnan(r_s):
                within_rhos.append(r_s)

    gt_all = np.concatenate(gts) if gts else np.zeros(1)
    pr_all = np.concatenate(prs) if prs else np.zeros(1)
    gt_mae = 100.0 * float(np.mean(np.abs(pr_all - gt_all)))
    pr_gt, sr_gt = _safe_corr(gt_all, pr_all)
    pw = compute_pairwise_metrics(non_ref_trajs, preds_by_traj)

    if origs:
        orig_all = np.concatenate(origs)
        drift_orig = 100.0 * float(np.mean(np.abs(pr_all - orig_all)))
        signed_shift = 100.0 * float(np.mean(pr_all - orig_all))
        pr_orig, sr_orig = _safe_corr(orig_all, pr_all)
    else:
        drift_orig, signed_shift, pr_orig, sr_orig = 0.0, 0.0, 1.0, 1.0

    out = {
        'num_frames': int(len(gt_all)),
        'gt_mae_pct': gt_mae,
        'within_pairwise_acc': float(pw['within_pairwise_acc']),
        'cross_pairwise_acc': float(pw['cross_pairwise_acc']),
        'mean_traj_spearman_vs_gt': float(np.mean(within_rhos)) if within_rhos else 0.0,
        'pearson_r_vs_gt': pr_gt,
        'spearman_rho_vs_gt': sr_gt,
        'drift_vs_orig_instr_pct': drift_orig,
        'signed_shift_vs_orig_instr_pct': signed_shift,
        'pearson_r_vs_orig_instr': pr_orig,
        'spearman_rho_vs_orig_instr': sr_orig,
    }

    if cohort_name == 'cucumber':
        robot_succ_ids = [
            t.trajectory_id for t in non_ref_trajs
            if t.subset_id != 'cucumber_human_hand' and t.terminal_outcome == 'success'
        ]
        if robot_succ_ids:
            out['robot_succ_terminal_pct'] = float(
                np.mean([100.0 * preds_by_traj[tid][-1] for tid in robot_succ_ids])
            )
        if 'cucumber_7' in preds_by_traj:
            c7 = preds_by_traj['cucumber_7']
            out['wuji_fail_terminal_pct'] = float(100.0 * c7[-1])
            out['wuji_fail_peak_pct'] = float(100.0 * np.max(c7))
            out['wuji_fail_mean_last8_pct'] = float(100.0 * np.mean(c7[-8:]))
        out['per_traj_predictions'] = {tid: [round(float(x), 5) for x in seq] for tid, seq in preds_by_traj.items()}

    return out


def _summarize_task_grounding(
    qpos_task_sum: np.ndarray,
    qreg_task_sum: np.ndarray,
    rreg_task_sum: np.ndarray,
    task_tok_len_sum: float,
    count: int,
    full_attn_layer_indices: List[int],
    circuit_heads_lh: List[Tuple[int, int]],
) -> Dict:
    n = max(1, count)
    mean_tok_len = max(1.0, task_tok_len_sum / n)
    qpos_t = qpos_task_sum / n
    qreg_t = qreg_task_sum / n
    rreg_t = rreg_task_sum / n

    layer_pos_map = {l_idx: li for li, l_idx in enumerate(full_attn_layer_indices)}
    pw_mask = np.zeros(qpos_t.shape[:2], dtype=bool)
    for (l_idx, h_idx) in circuit_heads_lh:
        if l_idx in layer_pos_map and 0 <= h_idx < qpos_t.shape[1]:
            pw_mask[layer_pos_map[l_idx], h_idx] = True
    if not pw_mask.any():
        pw_mask[:, :] = True

    def _pack(qp: float, qr: np.ndarray, rr: np.ndarray) -> Dict:
        return {
            'mean_task_token_len': float(mean_tok_len),
            'qpos_to_task_mass_pct': 100.0 * float(qp),
            'qpos_to_task_per_tok_pct': 100.0 * float(qp / mean_tok_len),
            'qreg_per_patch_to_task_pct_4': (100.0 * qr).tolist(),
            'qreg_per_patch_per_tok_pct_4': (100.0 * qr / mean_tok_len).tolist(),
            'qvis_obj_to_task_pct': 100.0 * float(qr[0]),
            'qvis_emb_to_task_pct': 100.0 * float(qr[2]),
            'qvis_obj_vs_emb_to_task_ratio': float(qr[0] / max(float(qr[2]), EPS)),
            'rreg_per_patch_to_task_pct_4': (100.0 * rr).tolist(),
            'rvis_obj_to_task_pct': 100.0 * float(rr[0]),
            'rvis_emb_to_task_pct': 100.0 * float(rr[2]),
            'rvis_obj_vs_emb_to_task_ratio': float(rr[0] / max(float(rr[2]), EPS)),
        }

    return {
        'all_heads': _pack(float(qpos_t.mean()), qreg_t.mean(axis=(0, 1)), rreg_t.mean(axis=(0, 1))),
        'circuit_top5pct_pw_heads': _pack(float(qpos_t[pw_mask].mean()), qreg_t[pw_mask].mean(axis=0), rreg_t[pw_mask].mean(axis=0)),
    }


def run_stage3c_instruction_conditioning(
    model,
    processor,
    cfg,
    ctrl: MechInterpController,
    report: dict,
    trajectories: Sequence[TrajectoryRecord],
    mask_cache: Dict[str, Dict[str, np.ndarray]],
    circuit_heads_lh: List[Tuple[int, int]],
    cohort_name: str,
    batch_size: int = 32,
    resume_state_path: Optional[Path] = None,
) -> Dict:
    """Fused evaluation across all 4 instruction conditions reusing GPU pixel_values per trajectory batch."""
    device = next(model.parameters()).device
    disable_lora = bool(report.get('default_disable_lora', False))
    n_layers = len(ctrl.full_attn_layer_indices)
    n_heads = ctrl.num_heads
    non_ref_trajs = [t for t in trajectories if not t.is_reference_trajectory]

    acc = {}
    for cond in INSTRUCTION_CONDITIONS:
        acc[cond] = {
            'h1': np.zeros((n_layers, n_heads, 4, 4), dtype=np.float64),
            'h1_br': np.zeros((n_layers, n_heads, 4, 4), dtype=np.float64),
            'h2_r': np.zeros((n_layers, n_heads, 4), dtype=np.float64),
            'h2_q': np.zeros((n_layers, n_heads, 4), dtype=np.float64),
            'qpos_t': np.zeros((n_layers, n_heads), dtype=np.float64),
            'qreg_t': np.zeros((n_layers, n_heads, 4), dtype=np.float64),
            'rreg_t': np.zeros((n_layers, n_heads, 4), dtype=np.float64),
            'tok_len_sum': 0.0,
            'preds': {},
        }

    null_hop1_sum = np.zeros((4, 4), dtype=np.float64)
    q_area_sum = np.zeros(4, dtype=np.float64)
    r_area_sum = np.zeros(4, dtype=np.float64)
    total_frames = 0
    done_tids = set()
    if resume_state_path is not None and resume_state_path.exists():
        st = pickle.loads(resume_state_path.read_bytes())
        acc = st['acc']
        null_hop1_sum = st['null_hop1_sum']
        q_area_sum = st['q_area_sum']
        r_area_sum = st['r_area_sum']
        total_frames = st['total_frames']
        done_tids = set(st['done_tids'])
        print(f'[InstrWorker] Resumed {cohort_name} from {resume_state_path.name}: {len(done_tids)}/{len(non_ref_trajs)} trajs done', flush=True)

    ref_img_cache: Dict[str, List[Image.Image]] = {}
    ref_reg_cache: Dict[str, np.ndarray] = {}
    spec_cache: Dict[str, Dict] = {}
    dummy_img = Image.new('RGB', (224, 224))

    def _get_spec(instr_str: str) -> Dict:
        if instr_str not in spec_cache:
            spec_cache[instr_str] = build_prefix_splice_spec(processor, instr_str, dummy_img, cfg.data.max_pixels)
        return spec_cache[instr_str]

    for traj_idx, traj in enumerate(non_ref_trajs, 1):
        if traj.trajectory_id in done_tids:
            continue
        gid = traj.group_id
        ref = traj.reference
        num_refs = len(ref.progress)
        if gid not in ref_img_cache:
            ref_img_cache[gid] = traj.load_reference_images()
            r_tw = mask_cache[ref.trajectory_id]['token_weights']
            ref_reg_cache[gid] = np.stack([r_tw[idx] for idx in ref.frame_indices], axis=0)

        ref_imgs = ref_img_cache[gid]
        r_reg_k80 = ref_reg_cache[gid]
        ra_vec = r_reg_k80.mean(axis=(0, 1)).astype(np.float64)

        qry_imgs = traj.load_query_images()
        q_tw_all = mask_cache[traj.trajectory_id]['token_weights']
        orig_spec = _get_spec(traj.instruction)

        for cond in INSTRUCTION_CONDITIONS:
            acc[cond]['preds'][traj.trajectory_id] = []

        for start in range(0, traj.num_frames, batch_size):
            end = min(traj.num_frames, start + batch_size)
            bsz = end - start
            sub_qrys = qry_imgs[start:end]

            # Build vision pixel_values ONCE for this batch!
            base_batch = build_icl_inputs(
                processor,
                traj.instruction,
                ref_imgs,
                sub_qrys,
                cfg.data.max_keyframes,
                cfg.data.max_pixels,
                reference_progress=ref.progress,
            )
            gpu_pixel_values = base_batch['pixel_values'].to(device)
            gpu_grid_thw = base_batch['image_grid_thw'].to(device)
            q_rw_batch = torch.from_numpy(q_tw_all[start:end]).float()
            r_rw_batch = torch.from_numpy(np.broadcast_to(r_reg_k80[None], (bsz, num_refs, 80, 4)).copy()).float()

            # Precompute frame geometry once per batch
            ells = []
            for bi in range(bsz):
                f_idx = start + bi
                gt_q = float(traj.progress[f_idx])
                ell, _, _ = find_bracket_index(ref.progress, gt_q)
                ells.append(max(0, min(num_refs - 2, ell)))
                qa_vec = q_tw_all[f_idx].mean(axis=0).astype(np.float64)
                null_hop1_sum += np.outer(qa_vec, ra_vec)
                q_area_sum += qa_vec
                r_area_sum += ra_vec
                total_frames += 1

            for cond in INSTRUCTION_CONDITIONS:
                instr = resolve_counterfactual_instruction(cohort_name, traj.instruction, cond)
                tspec = _get_spec(instr)
                if cond == 'object_original':
                    sub_b = {k: v for k, v in base_batch.items() if k not in ('pixel_values', 'image_grid_thw')}
                else:
                    sub_b = splice_batch_for_instruction(
                        processor, base_batch, orig_spec['pre_len'], tspec, num_refs, cfg.data.max_keyframes
                    )

                ts0, ts1 = tspec['ts0'], tspec['ts1']
                tok_len = max(1, ts1 - ts0)
                if start == 0:
                    dec = processor.tokenizer.decode(sub_b['input_ids'][0, ts0:ts1]).strip()
                    if dec != instr.strip():
                        raise AssertionError(f'Task span mismatch: {dec!r} != {instr!r}')

                if bsz > 1 and bool((sub_b['input_ids'] == sub_b['input_ids'][:1]).all()):
                    spans = parse_batch_token_spans(processor, sub_b['input_ids'][:1], sub_b['attention_mask'][:1], num_refs) * bsz
                else:
                    spans = parse_batch_token_spans(processor, sub_b['input_ids'], sub_b['attention_mask'], num_refs)
                gpu_batch = {k: v.to(device) for k, v in sub_b.items()}
                gpu_batch['pixel_values'] = gpu_pixel_values
                gpu_batch['image_grid_thw'] = gpu_grid_thw

                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=True):
                    with ctrl.session(
                        spans=spans,
                        attention_mask_2d=gpu_batch['attention_mask'],
                        capture_attention=False,
                        capture_region_attention=True,
                        query_reg_weights=q_rw_batch,
                        ref_reg_weights=r_rw_batch,
                        task_text_spans=[(ts0, ts1)] * bsz,
                        disable_lora=disable_lora,
                    ):
                        logits = model(**gpu_batch)['logits'].float()
                        probs = logits.softmax(dim=-1)[:, :num_refs]
                        scale = torch.tensor(ref.progress, dtype=torch.float32, device=device)
                        preds_b = (probs * scale).sum(dim=-1).cpu().tolist()
                        acc[cond]['preds'][traj.trajectory_id].extend([float(x) for x in preds_b])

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
                qpt_stack = np.stack(
                    [ctrl.captured_region_attention[l]['qpos_to_task_text'].numpy() for l in ctrl.full_attn_layer_indices],
                    axis=0,
                )
                qrt_stack = np.stack(
                    [ctrl.captured_region_attention[l]['qreg_per_patch_to_task_text'].numpy() for l in ctrl.full_attn_layer_indices],
                    axis=0,
                )
                rrt_stack = np.stack(
                    [ctrl.captured_region_attention[l]['rreg_per_patch_to_task_text'].numpy() for l in ctrl.full_attn_layer_indices],
                    axis=0,
                )

                ca = acc[cond]
                for bi in range(bsz):
                    ell = ells[bi]
                    h1_all = h1_stack[:, bi].sum(axis=2)
                    ca['h1'] += h1_all / np.maximum(h1_all.sum(axis=(-2, -1), keepdims=True), EPS)
                    h1_br = h1_stack[:, bi, :, ell:ell + 2].sum(axis=2)
                    ca['h1_br'] += h1_br / np.maximum(h1_br.sum(axis=(-2, -1), keepdims=True), EPS)
                    h2_r = h2r_stack[:, bi].sum(axis=2)
                    ca['h2_r'] += h2_r / np.maximum(h2_r.sum(axis=-1, keepdims=True), EPS)
                    h2_q = h2q_stack[:, bi]
                    ca['h2_q'] += h2_q / np.maximum(h2_q.sum(axis=-1, keepdims=True), EPS)
                    ca['qpos_t'] += qpt_stack[:, bi]
                    ca['qreg_t'] += qrt_stack[:, bi]
                    ca['rreg_t'] += rrt_stack[:, bi]
                    ca['tok_len_sum'] += float(tok_len)

            del gpu_pixel_values, gpu_grid_thw

        done_tids.add(traj.trajectory_id)
        if resume_state_path is not None:
            tmp_p = resume_state_path.with_suffix('.pkl.tmp')
            tmp_p.write_bytes(pickle.dumps({
                'acc': acc,
                'null_hop1_sum': null_hop1_sum,
                'q_area_sum': q_area_sum,
                'r_area_sum': r_area_sum,
                'total_frames': total_frames,
                'done_tids': list(done_tids),
            }))
            tmp_p.replace(resume_state_path)
        if len(done_tids) % 5 == 0 or len(done_tids) == len(non_ref_trajs):
            print(f'[InstrWorker] {cohort_name} progress: {len(done_tids)}/{len(non_ref_trajs)} trajectories ({total_frames} frames)', flush=True)

    if resume_state_path is not None and resume_state_path.exists():
        resume_state_path.unlink()

    orig_preds = acc['object_original']['preds']
    results = {}
    for cond in INSTRUCTION_CONDITIONS:
        ca = acc[cond]
        reg_sum = _summarize_region_accumulators(
            ca['h1'], ca['h1_br'], ca['h2_r'], ca['h2_q'],
            null_hop1_sum, q_area_sum, r_area_sum, total_frames,
            ctrl.full_attn_layer_indices, circuit_heads_lh,
        )
        grd_sum = _summarize_task_grounding(
            ca['qpos_t'], ca['qreg_t'], ca['rreg_t'], ca['tok_len_sum'],
            total_frames, ctrl.full_attn_layer_indices, circuit_heads_lh,
        )
        prd_sum = _summarize_prediction_metrics(non_ref_trajs, ca['preds'], orig_preds, cohort_name)
        results[cond] = {
            'condition': cond,
            'example_instruction': resolve_counterfactual_instruction(cohort_name, non_ref_trajs[0].instruction, cond),
            'region_attention': reg_sum,
            'task_text_grounding': grd_sum,
            'prediction_metrics': prd_sum,
        }

    return {
        'cohort_name': cohort_name,
        'conditions': results,
    }
