"""Grounded-SAM2 video segmentation, token-grid alignment, and counterfactual masking for Batch 2."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import binary_dilation
import torch

from .data import ReferenceSpec, TrajectoryRecord, load_ood_subset


SAM2_CHECKPOINT_DIR = Path('/mnt_slow/base_model/sam2.1-hiera-large')
GROUNDING_DINO_DIR = Path('/mnt_slow/base_model/mm_grounding_dino_large_all')
QWEN_GROUNDER_DIR = Path('/mnt/base_model/Qwen3-VL-4B-Instruct')

CUCUMBER_DIR = Path('/mnt/liuzihao/project/robometer/eval_figure/place_the_cucumber_in_the_blue_crate')

# Canonical order of the 4 disjoint semantic regions
REGION_NAMES = ('object', 'container', 'embodiment', 'background')
# Pixel label map codes: 0=background, 1=object, 2=container, 3=embodiment
CODE_TO_REGION_IDX = {1: 0, 2: 1, 3: 2, 0: 3}

CUCUMBER_META: Dict[str, Dict[str, object]] = {
    '1': {'embodiment': 'human_hand', 'viewpoint': 'overhead_human_desk', 'outcome': 'success', 'is_ref': True},
    '2': {'embodiment': 'human_hand', 'viewpoint': 'overhead_human_desk', 'outcome': 'success', 'is_ref': False},
    '3': {'embodiment': 'yam_gripper', 'viewpoint': 'side_yam_board', 'outcome': 'success', 'is_ref': False},
    '4': {'embodiment': 'yam_gripper', 'viewpoint': 'side_yam_board', 'outcome': 'success', 'is_ref': False},
    '5': {'embodiment': 'wuji_dexterous', 'viewpoint': 'front_wuji_table', 'outcome': 'success', 'is_ref': False},
    '6': {'embodiment': 'wuji_dexterous', 'viewpoint': 'front_wuji_table', 'outcome': 'success', 'is_ref': False},
    '7': {'embodiment': 'wuji_dexterous', 'viewpoint': 'front_wuji_table', 'outcome': 'failure', 'is_ref': False},
}

TASK_GROUNDING_SPECS: Dict[str, Tuple[str, str, str]] = {
    'Close the drawer': (
        'the protruding gray or dark inner drawer box on the upper middle-right that slides right to close',
        'the black outer drawer frame and vertical metal legs on the upper right',
        'each separate visible white or black robot arm part, top wrist/gripper, and left robot base column',
    ),
    'Stack the green shape on the red cylinder': (
        'the small green cylinder or block shape',
        'the large red cylinder in the center of the table',
        'each separate visible white or black robot arm part, top wrist/gripper, and left robot base column',
    ),
    'Put blue cup in sink': (
        'the small light-blue plastic cup',
        'the large blue toy sink with grey faucet on the right',
        'each separate visible white or black robot arm part, top wrist/gripper, and left robot base column',
    ),
    'Put the banana on the red plate': (
        'the small yellow toy banana',
        'the large round red plate',
        'each separate visible white or black robot arm part, top wrist/gripper, and left robot base column',
    ),
    'Put the eggplant in the black bowl': (
        'the small purple toy eggplant',
        'the round black bowl',
        'each separate visible white or black robot arm part, top wrist/gripper, and left robot base column',
    ),
    'Place the cucumber in the blue crate.': (
        'the green cucumber',
        'the blue plastic crate or blue basket',
        'ONLY the active manipulating human hand and white sleeve OR robot gripper/hand and robotic arm reaching over the table (do NOT box any person sitting in the background behind the table)',
    ),
}


def _piecewise_cucumber_progress(uid: str, num_frames: int = 32) -> List[float]:
    """Construct reference-calibrated progress curve for cucumber rollouts (used for monotone/outcome metrics)."""
    keys = [0, 14, 18, 29, 31]
    vals = [0.0, 0.33, 0.66, 1.0, 1.0]
    if uid == '7':
        # Failed Wuji trial: touches/lifts cucumber near f=14, drops onto table by f=19..31
        f_pts = [0, 10, 14, 18, 22, 31]
        p_pts = [0.0, 0.20, 0.33, 0.20, 0.02, 0.0]
        return [float(np.interp(i, f_pts, p_pts)) for i in range(num_frames)]
    return [float(np.interp(i, keys, vals)) for i in range(num_frames)]


def load_cucumber_cross_embodiment(cucumber_dir: Path = CUCUMBER_DIR) -> List[TrajectoryRecord]:
    """Load the 7 cross-embodiment cucumber trajectories (Human ref -> Human / YAM / Wuji)."""
    ref_uid = '1'
    ref_npz = str(cucumber_dir / f'{ref_uid}_frames.npz')
    ref_pngs = [str(cucumber_dir / f'{ref_uid}_frames/frame_{i}.png') for i in range(32)]
    ref_spec = ReferenceSpec(
        group_id='cucumber_cross_embodiment',
        instruction='Place the cucumber in the blue crate.',
        trajectory_id='cucumber_1',
        frame_indices=[0, 14, 18, 29],
        progress=[0.0, 0.33, 0.66, 1.0],
        image_paths=ref_pngs,
        npz_path=ref_npz,
        num_total_frames=32,
        reference_sha256='cucumber_ref1_0_14_18_29',
    )

    records: List[TrajectoryRecord] = []
    for uid in sorted(CUCUMBER_META.keys(), key=int):
        meta = CUCUMBER_META[uid]
        pngs = [str(cucumber_dir / f'{uid}_frames/frame_{i}.png') for i in range(32)]
        npz_p = str(cucumber_dir / f'{uid}_frames.npz')
        records.append(
            TrajectoryRecord(
                trajectory_id=f'cucumber_{uid}',
                group_id='cucumber_cross_embodiment',
                subset_id=f"cucumber_{meta['embodiment']}",
                instruction='Place the cucumber in the blue crate.',
                num_frames=32,
                progress=_piecewise_cucumber_progress(uid, 32),
                terminal_outcome=str(meta['outcome']),
                is_reference_trajectory=bool(meta['is_ref']),
                image_paths=pngs,
                npz_path=npz_p,
                reference=ref_spec,
            )
        )
    return records


def load_multi_embodiment_probe_suite(max_per_robot: int = 12) -> Tuple[List[TrajectoryRecord], Dict[str, Dict[str, str]]]:
    """Load a balanced multi-embodiment & multi-viewpoint trajectory suite for Stage 4b linear probing.

    Returns:
      (trajectories, meta_by_traj_id) where meta_by_traj_id[tid] provides:
        - 'embodiment': e.g. 'xarm', 'franka', 'koch', 'so101', 'trossen', 'human_hand', 'yam_gripper', 'wuji_dexterous'
        - 'viewpoint': distinct camera viewpoint / workspace scene identifier
        - 'cohort': 'ood_5robot' or 'cucumber_3emb'
    """
    ood_root = Path('/mnt/dataset/robometer-1m-astralabel/ood/subsets')
    robot_subsets = [
        ('xarm', 'high_front_xarm_kitchen', 'aliangdw_usc_xarm_policy_ranking_usc_xarm_policy_ranking'),
        ('franka', 'angled_franka_counter', 'aliangdw_usc_franka_policy_ranking_usc_franka_policy_ranking'),
        ('koch', 'overhead_koch_table', 'jesbu1_usc_koch_p_ranking_rfm_usc_koch_p_ranking_all'),
        ('so101', 'front_so101_bench', 'jesbu1_utd_so101_clean_policy_ranking_top_utd_so101_clean_policy_ranking_top'),
        ('trossen', 'angled_trossen_stove', 'ykorkmaz_usc_trossen_rfm_usc_trossen'),
    ]

    all_trajs: List[TrajectoryRecord] = []
    meta_map: Dict[str, Dict[str, str]] = {}

    for emb_name, view_name, sub_dir in robot_subsets:
        ts = load_ood_subset(ood_root / sub_dir, verify_hashes=False)
        non_ref = [t for t in ts if not t.is_reference_trajectory]
        # Stratified round-robin across task groups so every task group is represented
        by_grp: Dict[str, List[TrajectoryRecord]] = {}
        for t in non_ref:
            by_grp.setdefault(t.group_id, []).append(t)
        picked: List[TrajectoryRecord] = []
        grp_keys = sorted(by_grp.keys())
        round_idx = 0
        while len(picked) < max_per_robot:
            added_any = False
            for gk in grp_keys:
                if round_idx < len(by_grp[gk]):
                    picked.append(by_grp[gk][round_idx])
                    added_any = True
                    if len(picked) >= max_per_robot:
                        break
            if not added_any:
                break
            round_idx += 1

        for t in picked:
            all_trajs.append(t)
            meta_map[t.trajectory_id] = {
                'embodiment': emb_name,
                'viewpoint': f'{view_name}::{t.group_id}',
                'scene_family': view_name,
                'cohort': 'ood_5robot',
            }

    for t in load_cucumber_cross_embodiment():
        uid = t.trajectory_id.split('_')[1]
        cmeta = CUCUMBER_META[uid]
        all_trajs.append(t)
        meta_map[t.trajectory_id] = {
            'embodiment': str(cmeta['embodiment']),
            'viewpoint': str(cmeta['viewpoint']),
            'scene_family': str(cmeta['viewpoint']),
            'cohort': 'cucumber_3emb',
        }

    return all_trajs, meta_map


def pixel_mask_to_token_weights(mask_hw: np.ndarray, h_tok: int = 8, w_tok: int = 10) -> np.ndarray:
    """Convert (H, W) uint8 code mask (0=bg, 1=obj, 2=cont, 3=emb) into exact (h_tok*w_tok, 4) fractional weights.

    Region channel order: [object (1), container (2), embodiment (3), background (0)].
    """
    H, W = mask_hw.shape
    out = np.zeros((h_tok, w_tok, 4), dtype=np.float32)
    # Exact block boundaries matching Qwen3-VL / Qwen3.5 row-major merged patch grid
    r_edges = np.linspace(0, H, h_tok + 1, dtype=int)
    c_edges = np.linspace(0, W, w_tok + 1, dtype=int)
    for r in range(h_tok):
        r0, r1 = r_edges[r], r_edges[r + 1]
        for c in range(w_tok):
            c0, c1 = c_edges[c], c_edges[c + 1]
            patch = mask_hw[r0:r1, c0:c1]
            tot = float(patch.size)
            out[r, c, 0] = float((patch == 1).sum()) / tot
            out[r, c, 1] = float((patch == 2).sum()) / tot
            out[r, c, 2] = float((patch == 3).sum()) / tot
            out[r, c, 3] = float((patch == 0).sum()) / tot
    return out.reshape(h_tok * w_tok, 4)


def _detect_boxes_qwen(
    q_proc,
    q_model,
    im: Image.Image,
    prompt: str,
    device: str,
) -> List[Tuple[str, List[float]]]:
    msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': im}, {'type': 'text', 'text': prompt}]}]
    txt = q_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = q_proc(text=[txt], images=[im], return_tensors='pt').to(device)
    with torch.inference_mode():
        gen = q_model.generate(**inp, max_new_tokens=256, do_sample=False)
    ans = q_proc.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
    decoder = json.JSONDecoder()
    parsed = None
    for match in re.finditer(r'\[', ans):
        try:
            cand, _ = decoder.raw_decode(ans[match.start():])
            if isinstance(cand, list) and (len(cand) == 0 or any(isinstance(x, dict) for x in cand)):
                parsed = cand
                break
        except json.JSONDecodeError:
            continue
    if parsed is None:
        m = re.search(r'\[.*\]', ans, re.S)
        if not m:
            return []
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            return []
    out: List[Tuple[str, List[float]]] = []
    for d in parsed:
        if not isinstance(d, dict) or 'bbox_2d' not in d or 'label' not in d:
            continue
        bx = d['bbox_2d']
        if not isinstance(bx, (list, tuple)) or len(bx) != 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bx]
        px_box = [
            max(0.0, min(float(im.width), x1 * im.width / 1000.0)),
            max(0.0, min(float(im.height), y1 * im.height / 1000.0)),
            max(0.0, min(float(im.width), x2 * im.width / 1000.0)),
            max(0.0, min(float(im.height), y2 * im.height / 1000.0)),
        ]
        if px_box[2] - px_box[0] >= 2.0 and px_box[3] - px_box[1] >= 2.0:
            out.append((str(d['label']).strip().lower(), px_box))
    return out


def segment_video_frames(
    frames: Sequence[Image.Image],
    instruction: str,
    q_proc,
    q_model,
    sv_proc,
    sv_model,
    device: str,
) -> np.ndarray:
    """Segment a video sequence into (T, H, W) uint8 codes: 0=bg, 1=object, 2=container, 3=embodiment."""
    rgb_frames = [f.convert('RGB') for f in frames]
    T = len(rgb_frames)
    H, W = rgb_frames[0].height, rgb_frames[0].width

    if instruction in TASK_GROUNDING_SPECS:
        obj_desc, cont_desc, emb_desc = TASK_GROUNDING_SPECS[instruction]
    else:
        obj_desc = f'the manipulated target object in "{instruction}"'
        cont_desc = f'the target container or goal surface in "{instruction}"'
        emb_desc = 'the robot arm, gripper, or human hand performing the task'

    # Specific embodiment refinement for cucumber trajectories
    if instruction == 'Place the cucumber in the blue crate.':
        emb_desc = (
            'ONLY the active manipulating human hand and white sleeve OR robot arm and gripper/five-fingered hand '
            'interacting over the foreground table (do NOT box any bystander person sitting behind the table)'
        )

    session = sv_proc.init_video_session(video=rgb_frames, inference_device=device, dtype=torch.bfloat16)
    obj_id_to_cls: Dict[int, str] = {}
    next_oid = 1

    # 1. Ground object & container on unoccluded frame 0 (and fallback frame T//2 if missing)
    p_obj_cont = (
        f'Detect 2D bounding boxes in JSON format [{{"bbox_2d": [x1, y1, x2, y2], "label": "..."}}] '
        f'using ONLY labels "object" ({obj_desc}) and "container" ({cont_desc}). '
        f'Return tight boxes and ignore distractor objects.'
    )
    dets_f0 = _detect_boxes_qwen(q_proc, q_model, rgb_frames[0], p_obj_cont, device)
    found_labels = {lbl for lbl, _ in dets_f0}

    # Articulated drawer fallback: split left protruding drawer box (object) vs right outer frame (container)
    if 'drawer' in instruction.lower():
        cont_boxes = [bx for lbl, bx in dets_f0 if lbl == 'container']
        obj_boxes = [bx for lbl, bx in dets_f0 if lbl == 'object']
        if cont_boxes and not obj_boxes:
            x1, y1, x2, y2 = cont_boxes[0]
            mid_x = x1 + 0.62 * (x2 - x1)
            dets_f0 = [('object', [x1, y1, mid_x, y2]), ('container', [mid_x - 0.15 * (x2 - x1), y1, x2, y2])]
        elif obj_boxes and not cont_boxes:
            x1, y1, x2, y2 = obj_boxes[0]
            dets_f0.append(('container', [x1 + 0.4 * (x2 - x1), y1, float(W), y2]))

    b_f0, oids_f0 = [], []
    for lbl, bx in dets_f0:
        if lbl in ('object', 'container'):
            obj_id_to_cls[next_oid] = lbl
            oids_f0.append(next_oid)
            b_f0.append(bx)
            next_oid += 1

    if b_f0:
        sv_proc.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=oids_f0, input_boxes=[b_f0])
        with torch.inference_mode():
            sv_model(inference_session=session, frame_idx=0)

    # If object was missed at frame 0, check frame T // 3
    if 'object' not in {obj_id_to_cls[k] for k in oids_f0} and T > 4:
        alt_fi = T // 3
        dets_alt = _detect_boxes_qwen(q_proc, q_model, rgb_frames[alt_fi], p_obj_cont, device)
        b_alt, oids_alt = [], []
        for lbl, bx in dets_alt:
            if lbl == 'object':
                obj_id_to_cls[next_oid] = 'object'
                oids_alt.append(next_oid)
                b_alt.append(bx)
                next_oid += 1
        if b_alt:
            sv_proc.add_inputs_to_inference_session(session, frame_idx=alt_fi, obj_ids=oids_alt, input_boxes=[b_alt])
            with torch.inference_mode():
                sv_model(inference_session=session, frame_idx=alt_fi)

    # 2. Ground moving embodiment across sparse keyframes [0, T//3, 2*T//3, T-1]
    emb_frames = sorted({0, T // 3, (2 * T) // 3, max(0, T - 2)})
    p_emb = (
        f'Detect 2D bounding boxes in JSON format [{{"bbox_2d": [x1, y1, x2, y2], "label": "embodiment"}}] '
        f'for: {emb_desc}. Use separate tight boxes for disconnected arm/base parts.'
    )
    latest_emb_fi = 0
    for fi in emb_frames:
        dets_e = _detect_boxes_qwen(q_proc, q_model, rgb_frames[fi], p_emb, device)
        be, oe = [], []
        for _, bx in dets_e:
            # Guard against bystander head/torso in upper-center of Wuji scene (x in [0.22W, 0.56W], y < 0.28H)
            if instruction == 'Place the cucumber in the blue crate.':
                cx = 0.5 * (bx[0] + bx[2]) / W
                cy = 0.5 * (bx[1] + bx[3]) / H
                if 0.20 <= cx <= 0.56 and cy <= 0.26 and (bx[3] / H) <= 0.34:
                    continue
            obj_id_to_cls[next_oid] = 'embodiment'
            oe.append(next_oid)
            be.append(bx)
            next_oid += 1
        if be:
            latest_emb_fi = max(latest_emb_fi, fi)
            sv_proc.add_inputs_to_inference_session(session, frame_idx=fi, obj_ids=oe, input_boxes=[be])
            with torch.inference_mode():
                sv_model(inference_session=session, frame_idx=fi)

    per_frame_bool: List[Dict[str, np.ndarray]] = [
        {
            'object': np.zeros((H, W), dtype=bool),
            'container': np.zeros((H, W), dtype=bool),
            'embodiment': np.zeros((H, W), dtype=bool),
        }
        for _ in range(T)
    ]

    if obj_id_to_cls:
        with torch.inference_mode():
            # Forward pass from frame 0 to T-1
            for out in sv_model.propagate_in_video_iterator(session, start_frame_idx=0, reverse=False):
                fidx = int(out.frame_idx)
                pm = sv_proc.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0]
                for k_i, oid in enumerate(out.object_ids):
                    cls_name = obj_id_to_cls.get(int(oid))
                    if cls_name in per_frame_bool[fidx]:
                        per_frame_bool[fidx][cls_name] |= (pm[k_i, 0].cpu().numpy() > 0)

            # Reverse pass from latest conditioning frame back to 0 so mid-trajectory embodiment prompts cover early frames
            if latest_emb_fi > 0:
                for out in sv_model.propagate_in_video_iterator(session, start_frame_idx=latest_emb_fi, reverse=True):
                    fidx = int(out.frame_idx)
                    pm = sv_proc.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0]
                    for k_i, oid in enumerate(out.object_ids):
                        cls_name = obj_id_to_cls.get(int(oid))
                        if cls_name == 'embodiment':
                            per_frame_bool[fidx]['embodiment'] |= (pm[k_i, 0].cpu().numpy() > 0)

    # Compose disjoint label map with semantic priority: object (1) > container (2) > embodiment (3) > background (0)
    # Exception: when gripper moves IN FRONT of a background container (e.g. YAM arm occluding crate), embodiment (3)
    # is actually closer to camera than container (2), EXCEPT for object (1) which is tiny and must remain visible!
    # Wait: in SAM2, object masks are disjoint when non-occluded; giving priority object (1) > embodiment (3) > container (2)
    # ensures robot arms passing in front of large sinks/plates/crates are labeled embodiment, while the grasped object stays object!
    masks_thw = np.zeros((T, H, W), dtype=np.uint8)
    for t in range(T):
        cm = masks_thw[t]
        cm[per_frame_bool[t]['container']] = 2
        cm[per_frame_bool[t]['embodiment']] = 3
        cm[per_frame_bool[t]['object']] = 1
    return masks_thw


def _segment_worker(gpu_id: int, job_items: List[dict], out_dir_str: str) -> None:
    torch.cuda.set_device(gpu_id)
    device = f'cuda:{gpu_id}'
    out_dir = Path(out_dir_str)

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Sam2VideoModel, Sam2VideoProcessor

    q_proc = AutoProcessor.from_pretrained(str(QWEN_GROUNDER_DIR))
    q_model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(QWEN_GROUNDER_DIR), dtype=torch.bfloat16
    ).to(device).eval()
    sv_proc = Sam2VideoProcessor.from_pretrained(str(SAM2_CHECKPOINT_DIR))
    sv_model = Sam2VideoModel.from_pretrained(
        str(SAM2_CHECKPOINT_DIR), dtype=torch.bfloat16
    ).to(device).eval()

    for idx, item in enumerate(job_items):
        tid = item['trajectory_id']
        save_p = out_dir / f'{tid}.npz'
        if save_p.exists():
            try:
                with np.load(save_p, allow_pickle=False) as _cf:
                    if int(_cf["masks"].max()) > 0:
                        continue
            except Exception:
                pass
        frames = [Image.open(p).convert('RGB') for p in item['image_paths']] if item['image_paths'] else None
        if frames is None:
            with np.load(item['npz_path'], allow_pickle=False) as f:
                arr = f['frames']
            frames = [Image.fromarray(arr[i]).convert('RGB') for i in range(arr.shape[0])]

        masks_thw = segment_video_frames(
            frames=frames,
            instruction=item['instruction'],
            q_proc=q_proc,
            q_model=q_model,
            sv_proc=sv_proc,
            sv_model=sv_model,
            device=device,
        )
        tok_weights = np.stack([pixel_mask_to_token_weights(masks_thw[t], 8, 10) for t in range(masks_thw.shape[0])], axis=0)
        tmp_p = save_p.with_name(save_p.name + '.tmp.npz')
        np.savez_compressed(tmp_p, masks=masks_thw, token_weights=tok_weights)
        tmp_p.replace(save_p)
        print(f'[SAM2 GPU {gpu_id}] ({idx + 1}/{len(job_items)}) saved {tid} shape={masks_thw.shape}', flush=True)


def ensure_sam2_masks_cached(
    trajectories: Sequence[TrajectoryRecord],
    cache_dir: Path,
    num_gpus: int = 4,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Ensure every trajectory (including reference trajectories) has cached SAM2 masks & (T, 80, 4) token weights."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate trajectories (also include reference trajectory media if not already in list)
    by_id: Dict[str, dict] = {}
    for t in trajectories:
        if t.trajectory_id not in by_id:
            by_id[t.trajectory_id] = {
                'trajectory_id': t.trajectory_id,
                'instruction': t.instruction,
                'image_paths': t.image_paths,
                'npz_path': t.npz_path,
            }
        ref = t.reference
        if ref.trajectory_id not in by_id:
            by_id[ref.trajectory_id] = {
                'trajectory_id': ref.trajectory_id,
                'instruction': ref.instruction,
                'image_paths': ref.image_paths,
                'npz_path': ref.npz_path,
            }

    def _is_valid_cache(npz_file: Path) -> bool:
        if not npz_file.exists():
            return False
        try:
            with np.load(npz_file, allow_pickle=False) as f:
                return ("masks" in f and "token_weights" in f and int(f["masks"].max()) > 0)
        except Exception:
            return False

    missing = [item for tid, item in sorted(by_id.items()) if not _is_valid_cache(cache_dir / f'{tid}.npz')]
    if missing:
        print(f'[SAM2] Segmenting {len(missing)} trajectories across {num_gpus} GPUs -> {cache_dir}', flush=True)
        ctx = mp.get_context('spawn')
        shards = [missing[g::num_gpus] for g in range(num_gpus)]
        procs = []
        for g in range(num_gpus):
            if not shards[g]:
                continue
            p = ctx.Process(target=_segment_worker, args=(g, shards[g], str(cache_dir)))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f'SAM2 worker exited with code {p.exitcode}')

    loaded: Dict[str, Dict[str, np.ndarray]] = {}
    for tid in sorted(by_id.keys()):
        with np.load(cache_dir / f'{tid}.npz', allow_pickle=False) as f:
            loaded[tid] = {
                'masks': f['masks'].copy(),
                'token_weights': f['token_weights'].copy(),
            }
    return loaded


def render_sam2_qa_sheets(
    cucumber_trajs: Sequence[TrajectoryRecord],
    xarm_trajs: Sequence[TrajectoryRecord],
    mask_cache: Dict[str, Dict[str, np.ndarray]],
    out_dir: Path,
) -> None:
    """Save visual QA overlay contact sheets for Cucumber cross-embodiment and USC xArm OOD masks."""
    out_dir.mkdir(parents=True, exist_ok=True)

    def _overlay(im: Image.Image, cm: np.ndarray) -> Image.Image:
        vis = np.asarray(im.convert('RGB'), dtype=np.float32).copy()
        vis[cm == 3] = 0.42 * vis[cm == 3] + 0.58 * np.array([255, 65, 85])   # Embodiment = Coral Red
        vis[cm == 2] = 0.42 * vis[cm == 2] + 0.58 * np.array([50, 135, 255])  # Container  = Royal Blue
        vis[cm == 1] = 0.32 * vis[cm == 1] + 0.68 * np.array([0, 255, 85])    # Object     = Bright Green
        return Image.fromarray(vis.astype(np.uint8))

    # 1. Cucumber 7 trajectories x 4 frames
    c_canvas = Image.new('RGB', (320 * 4, 256 * len(cucumber_trajs)), (255, 255, 255))
    c_draw = ImageDraw.Draw(c_canvas)
    for r, t in enumerate(cucumber_trajs):
        ims = t.load_query_images()
        cms = mask_cache[t.trajectory_id]['masks']
        for c, fi in enumerate([0, 14, 18, 29]):
            ov = _overlay(ims[fi], cms[fi]).resize((320, 256))
            c_canvas.paste(ov, (c * 320, r * 256))
            c_draw.rectangle([c * 320, r * 256, c * 320 + 215, r * 256 + 22], fill=(0, 0, 0))
            c_draw.text((c * 320 + 5, r * 256 + 4), f'{t.trajectory_id} ({t.subset_id.replace("cucumber_", "")}) f={fi}', fill=(255, 255, 0))
    c_canvas.save(out_dir / 'sam2_qa_cucumber.jpg', quality=92)

    # 2. xArm 1 sample per task group x 4 frames
    seen_grp = {}
    for t in xarm_trajs:
        if not t.is_reference_trajectory and t.group_id not in seen_grp:
            seen_grp[t.group_id] = t
    x_canvas = Image.new('RGB', (320 * 4, 240 * len(seen_grp)), (255, 255, 255))
    x_draw = ImageDraw.Draw(x_canvas)
    for r, (_, t) in enumerate(sorted(seen_grp.items())):
        ims = t.load_query_images()
        cms = mask_cache[t.trajectory_id]['masks']
        f_idxs = [0, t.num_frames // 3, (2 * t.num_frames) // 3, t.num_frames - 1]
        for c, fi in enumerate(f_idxs):
            ov = _overlay(ims[fi], cms[fi]).resize((320, 240))
            x_canvas.paste(ov, (c * 320, r * 240))
            x_draw.rectangle([c * 320, r * 240, c * 320 + 310, r * 240 + 22], fill=(0, 0, 0))
            x_draw.text((c * 320 + 5, r * 240 + 4), f'{t.instruction[:34]} f={fi}', fill=(255, 255, 0))
    x_canvas.save(out_dir / 'sam2_qa_xarm.jpg', quality=92)


def _deterministic_bg_patch(bg_mask: np.ndarray, target_pixels: int, seed_str: str) -> np.ndarray:
    """Select a contiguous area-matched region strictly inside background (cm == 0)."""
    out = np.zeros_like(bg_mask, dtype=bool)
    if target_pixels <= 0 or not bg_mask.any():
        return out
    ys, xs = np.where(bg_mask)
    if len(ys) <= target_pixels:
        return bg_mask.copy()
    h_int = int(hashlib.sha256(seed_str.encode('utf-8')).hexdigest()[:8], 16)
    pick_idx = h_int % len(ys)
    cy, cx = float(ys[pick_idx]), float(xs[pick_idx])
    dist2 = (ys - cy) ** 2 + (xs - cx) ** 2
    order = np.argsort(dist2)[:target_pixels]
    out[ys[order], xs[order]] = True
    return out


def apply_counterfactual_mask(
    im: Image.Image,
    cm: np.ndarray,
    mode: str,
    seed_key: str = '',
) -> Tuple[Image.Image, float]:
    """Apply counterfactual semantic occlusion to a single RGB frame.

    Modes:
      - 'clean': unmodified image
      - 'mask_embodiment': erase robot arm / gripper / hand (protecting grasped object pixels!)
      - 'mask_object': erase manipulated target object
      - 'mask_task_fg': erase both manipulated object and target container (leaving ONLY embodiment + background)
      - 'mask_bg_obj_matched': erase a contiguous background patch of the EXACT same pixel count as 'mask_object'
      - 'mask_bg_emb_matched': erase a contiguous background patch of the EXACT same pixel count as 'mask_embodiment'

    Returns:
      (masked_pil_image, masked_pixel_fraction)
    """
    if mode == 'clean':
        return im, 0.0

    rgb = np.asarray(im.convert('RGB'), dtype=np.float32)
    H, W, _ = rgb.shape
    obj_raw = cm == 1
    cont_raw = cm == 2
    emb_raw = cm == 3
    bg_raw = cm == 0

    obj_dil3 = binary_dilation(obj_raw, iterations=3) if obj_raw.any() else obj_raw
    obj_guard = binary_dilation(obj_raw, iterations=1) if obj_raw.any() else obj_raw
    cont_dil3 = binary_dilation(cont_raw, iterations=3) if cont_raw.any() else cont_raw
    emb_dil3 = (binary_dilation(emb_raw, iterations=3) & (~obj_guard)) if emb_raw.any() else emb_raw

    if mode == 'mask_embodiment':
        m = emb_dil3
    elif mode == 'mask_object':
        m = obj_dil3
    elif mode == 'mask_task_fg':
        m = obj_dil3 | cont_dil3
    elif mode == 'mask_bg_obj_matched':
        n_px = int(obj_dil3.sum())
        safe_bg = bg_raw & (~obj_dil3) & (~emb_dil3) & (~cont_dil3)
        m = _deterministic_bg_patch(safe_bg if safe_bg.any() else bg_raw, n_px, seed_key + ':obj')
    elif mode == 'mask_bg_emb_matched':
        n_px = int(emb_dil3.sum())
        safe_bg = bg_raw & (~obj_dil3) & (~emb_dil3) & (~cont_dil3)
        m = _deterministic_bg_patch(safe_bg if safe_bg.any() else bg_raw, n_px, seed_key + ':emb')
    else:
        raise ValueError(f'Unknown counterfactual mask mode: {mode}')

    frac = float(m.sum()) / float(H * W)
    if not m.any():
        return im, 0.0

    # Smooth tabletop-neutral replacement: blend local heavy blur of background with median background RGB
    bg_pixels = rgb[bg_raw] if bg_raw.sum() >= 20 else rgb.reshape(-1, 3)
    bg_median = np.median(bg_pixels, axis=0)  # (3,)
    # Replace foreground pixels with bg_median BEFORE heavy Gaussian blur so object/arm colors cannot bleed into fill!
    clean_bg_canvas = rgb.copy()
    non_bg = ~bg_raw
    clean_bg_canvas[non_bg] = bg_median
    blurred_bg = np.asarray(
        Image.fromarray(np.clip(clean_bg_canvas, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=14)),
        dtype=np.float32,
    )
    fill_rgb = 0.75 * blurred_bg + 0.25 * bg_median[None, None, :]

    out = rgb.copy()
    out[m] = fill_rgb[m]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), frac
