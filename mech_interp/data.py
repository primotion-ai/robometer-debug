"""Dataset and token-span utilities for mechanistic interpretability on Progress-Studio OOD subsets."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch


DEFAULT_LABELS_ROOT = Path('/mnt/dataset/robometer-1m-astralabel')
DEFAULT_RAW_ROOT = Path('/mnt/dataset/robometer-1m')
DEFAULT_SUBSET_DIR = (
    DEFAULT_LABELS_ROOT
    / 'ood/subsets/aliangdw_usc_xarm_policy_ranking_usc_xarm_policy_ranking'
)


@dataclass
class ReferenceSpec:
    group_id: str
    instruction: str
    trajectory_id: str
    frame_indices: List[int]
    progress: List[float]
    image_paths: Optional[List[str]]
    npz_path: Optional[str]
    num_total_frames: int
    reference_sha256: str


@dataclass
class TrajectoryRecord:
    trajectory_id: str
    group_id: str
    subset_id: str
    instruction: str
    num_frames: int
    progress: List[float]
    terminal_outcome: str
    is_reference_trajectory: bool
    image_paths: Optional[List[str]]
    npz_path: Optional[str]
    reference: ReferenceSpec

    def load_query_images(self) -> List[Image.Image]:
        return _load_trajectory_images(self.image_paths, self.npz_path, self.num_frames)

    def load_reference_images(self) -> List[Image.Image]:
        all_imgs = _load_trajectory_images(
            self.reference.image_paths,
            self.reference.npz_path,
            self.reference.num_total_frames,
        )
        return [all_imgs[idx] for idx in self.reference.frame_indices]


@dataclass
class SampleTokenSpans:
    seq_len: int
    valid_len: int
    num_refs: int
    ref_prefix_spans: List[Tuple[int, int]]
    ref_vision_spans: List[Tuple[int, int]]
    ref_anchor_positions: List[int]
    ref_full_spans: List[Tuple[int, int]]
    query_vision_span: Tuple[int, int]
    query_pos: int
    query_all_span: Tuple[int, int]


def _remap_nas_path(
    path_str: str,
    labels_root: Path = DEFAULT_LABELS_ROOT,
    raw_root: Path = DEFAULT_RAW_ROOT,
) -> Path:
    prefix_labels = '/root/nas/dataset/robometer-1m-astralabel/'
    prefix_raw = '/root/nas/dataset/robometer-1m/'
    if path_str.startswith(prefix_labels):
        return labels_root / path_str[len(prefix_labels):]
    if path_str.startswith(prefix_raw):
        return raw_root / path_str[len(prefix_raw):]
    return Path(path_str)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load_npz_frames(npz_path: str, expected_frames: int) -> List[Image.Image]:
    with np.load(npz_path, allow_pickle=False) as cached:
        frames = cached['frames']
        shape = tuple(int(x) for x in cached['shape']) if 'shape' in cached else None
        if frames.ndim == 4:
            arr = frames
        elif shape and frames.size == int(np.prod(shape)):
            arr = frames.reshape(shape)
        else:
            raise ValueError(f'Cannot decode frames array from {npz_path}: shape={frames.shape}')
    if len(arr) != expected_frames:
        raise ValueError(f'Expected {expected_frames} frames in {npz_path}, got {len(arr)}')
    out: List[Image.Image] = []
    for frame in arr:
        if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
            frame = np.transpose(frame, (1, 2, 0))
        if frame.dtype != np.uint8:
            raise ValueError(f'Expected uint8 frame in {npz_path}, got {frame.dtype}')
        out.append(Image.fromarray(frame).convert('RGB'))
    return out


def _load_trajectory_images(
    image_paths: Optional[Sequence[str]],
    npz_path: Optional[str],
    expected_frames: int,
) -> List[Image.Image]:
    if image_paths:
        if len(image_paths) != expected_frames:
            raise ValueError(f'Expected {expected_frames} PNG paths, got {len(image_paths)}')
        imgs: List[Image.Image] = []
        for p in image_paths:
            with Image.open(p) as im:
                imgs.append(im.convert('RGB'))
        return imgs
    if npz_path:
        return _load_npz_frames(npz_path, expected_frames)
    raise ValueError('Trajectory has neither PNG image_paths nor npz_path')


def find_bracket_index(ref_progress: Sequence[float], q: float) -> Tuple[int, bool, bool]:
    """Return (bracket_idx l in 0..K-2, is_on_knot, is_strict_interior).

    For q in [p_l, p_{l+1}], returns l such that Ref_l and Ref_{l+1} bracket q.
    """
    k = len(ref_progress)
    if k < 2:
        raise ValueError('Need at least 2 reference keyframes')
    on_knot = any(abs(q - rp) <= 1e-6 for rp in ref_progress)
    if q <= ref_progress[0] + 1e-6:
        return 0, on_knot, False
    if q >= ref_progress[-1] - 1e-6:
        return k - 2, on_knot, False
    # Interior of (0, 1)
    idx = int(np.searchsorted(ref_progress, q, side='right')) - 1
    idx = max(0, min(idx, k - 2))
    strict_interior = not on_knot
    return idx, on_knot, strict_interior


def load_ood_subset(
    subset_dir: Path = DEFAULT_SUBSET_DIR,
    labels_root: Path = DEFAULT_LABELS_ROOT,
    raw_root: Path = DEFAULT_RAW_ROOT,
    verify_hashes: bool = True,
) -> List[TrajectoryRecord]:
    """Load all included trajectories and reference specs for the target OOD subset's task groups."""
    subset_dir = Path(subset_dir).resolve()
    selections = sorted((subset_dir / 'selections').glob('v*.json'))
    if not selections:
        raise FileNotFoundError(f'No selection JSONs found under {subset_dir / "selections"}')
    sel = json.loads(selections[-1].read_text())
    group_map = {g['id']: g for g in sel['groups']}

    backup = labels_root / '_platform/backups/latest.sqlite3'
    if not backup.exists():
        raise FileNotFoundError(f'Missing Astralabel SQLite backup: {backup}')

    with sqlite3.connect(backup.as_uri() + '?mode=ro&immutable=1', uri=True) as conn:
        raw_records = {
            uid: (json.loads(body), json.loads(dec))
            for uid, body, dec in conn.execute("SELECT id, body, decision FROM records WHERE ds='ood' ORDER BY id")
        }
        raw_results = {
            tid: json.loads(body)
            for tid, body in conn.execute("SELECT tid, body FROM results WHERE ds='ood'")
        }

    # Build ReferenceSpec for each group in the subset
    ref_specs: Dict[str, ReferenceSpec] = {}
    for gid, ginfo in sorted(group_map.items()):
        ref_path = _remap_nas_path(ginfo['_reference'], labels_root, raw_root)
        ref_json = json.loads(ref_path.read_text())
        ref_tid = ref_json['reference_trajectory_id']
        if ref_tid not in raw_records:
            raise KeyError(f'Reference trajectory {ref_tid} for group {gid} missing from backup')
        ref_body, _ = raw_records[ref_tid]
        mapping = sorted(ref_json['mapping'], key=lambda m: m['frame_index'])
        frame_indices = [int(m['frame_index']) for m in mapping]
        progress = [float(m['progress']) for m in mapping]

        ref_pngs = None
        if ref_body.get('_frames'):
            ref_pngs = [str(_remap_nas_path(p, labels_root, raw_root)) for p in ref_body['_frames']]
        ref_npz = None
        if (ref_body.get('_npz') or ref_body.get('media', {}).get('npz')):
            ref_npz = str(_remap_nas_path((ref_body.get('_npz') or ref_body['media']['npz']), labels_root, raw_root))

        ref_specs[gid] = ReferenceSpec(
            group_id=gid,
            instruction=ginfo['instruction'],
            trajectory_id=ref_tid,
            frame_indices=frame_indices,
            progress=progress,
            image_paths=ref_pngs,
            npz_path=ref_npz,
            num_total_frames=int(ref_body['num_frames']),
            reference_sha256=ref_json['reference_sha256'],
        )

    trajectories: List[TrajectoryRecord] = []
    for uid, (body, dec) in sorted(raw_records.items()):
        gid = dec.get('group_id')
        if gid not in ref_specs:
            continue
        if dec.get('status') != 'included' or uid not in raw_results:
            continue
        if dec.get('human_review') or dec.get('return_review', {}).get('status', 'resolved') == 'pending':
            continue

        res = raw_results[uid]
        final_path = _remap_nas_path(res['final'], labels_root, raw_root)
        if verify_hashes and _sha256_file(final_path) != res['final_sha256']:
            raise ValueError(f'Final label SHA256 mismatch for {uid}')
        label = json.loads(final_path.read_text())
        num_frames = int(body['num_frames'])
        frame_labels = label['frame_labels']
        if len(frame_labels) != num_frames or [f['frame_index'] for f in frame_labels] != list(range(num_frames)):
            raise ValueError(f'Unexpected frame_labels ordering for {uid}')
        progress = [float(f['progress']) for f in frame_labels]

        png_paths = None
        if body.get('_frames'):
            png_paths = [str(_remap_nas_path(p, labels_root, raw_root)) for p in body['_frames']]
            for p in png_paths:
                if not Path(p).exists():
                    raise FileNotFoundError(f'Missing PNG frame {p} for {uid}')
        npz_path = None
        raw_npz = body.get('_npz') or body.get('media', {}).get('npz')
        if raw_npz:
            candidate = _remap_nas_path(raw_npz, labels_root, raw_root)
            if candidate.exists():
                npz_path = str(candidate)
        if not png_paths and not npz_path:
            raise FileNotFoundError(f'No accessible media found for {uid}')

        ref = ref_specs[gid]
        trajectories.append(
            TrajectoryRecord(
                trajectory_id=uid,
                group_id=gid,
                subset_id=str(dec.get('subset_id', body.get('source', 'ood'))),
                instruction=dec['instruction'],
                num_frames=num_frames,
                progress=progress,
                terminal_outcome=str(label['terminal_outcome']['label']),
                is_reference_trajectory=(uid == ref.trajectory_id or body.get("augmentation", {}).get("parent_id") == ref.trajectory_id),
                image_paths=png_paths,
                npz_path=npz_path,
                reference=ref,
            )
        )

    return trajectories


def parse_batch_token_spans(
    processor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    num_refs: int,
) -> List[SampleTokenSpans]:
    """Parse exact reference and query token spans for each sequence in a collated batch."""
    vs_id = processor.tokenizer.convert_tokens_to_ids('<|vision_start|>')
    ve_id = processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')
    # Locate 'Reference 1 of' marker in decoded prefix to find exact start of Ref_0 text
    marker_ids = processor.tokenizer.encode('Reference 1 of', add_special_tokens=False)

    spans: List[SampleTokenSpans] = []
    bsz, seq_len = input_ids.shape
    for b in range(bsz):
        ids = input_ids[b].tolist()
        valid_len = int(attention_mask[b].sum().item())
        starts = [idx for idx, tok in enumerate(ids[:valid_len]) if tok == vs_id]
        ends = [idx for idx, tok in enumerate(ids[:valid_len]) if tok == ve_id]
        if len(starts) != num_refs + 1 or len(ends) != num_refs + 1:
            raise ValueError(
                f'Expected {num_refs + 1} vision spans, got starts={len(starts)}, ends={len(ends)}'
            )

        # Find start of 'Reference 1 of ...' right before starts[0]
        ref0_text_start = max(0, starts[0] - 22)
        if marker_ids:
            m_len = len(marker_ids)
            for pos in range(starts[0] - m_len, -1, -1):
                if ids[pos:pos + m_len] == marker_ids:
                    ref0_text_start = pos
                    break

        ref_prefix_spans: List[Tuple[int, int]] = []
        ref_vision_spans: List[Tuple[int, int]] = []
        ref_anchor_positions: List[int] = []
        ref_full_spans: List[Tuple[int, int]] = []

        for i in range(num_refs):
            p_start = ref0_text_start if i == 0 else (ends[i - 1] + 1)
            p_end = starts[i]
            v_start = starts[i] + 1
            v_end = ends[i]
            anc = ends[i]
            f_start = p_start
            f_end = ends[i] + 1
            ref_prefix_spans.append((p_start, p_end))
            ref_vision_spans.append((v_start, v_end))
            ref_anchor_positions.append(anc)
            ref_full_spans.append((f_start, f_end))

        q_vis_span = (starts[num_refs] + 1, ends[num_refs])
        q_pos = valid_len - 1
        q_all_span = (starts[num_refs], valid_len)

        spans.append(
            SampleTokenSpans(
                seq_len=seq_len,
                valid_len=valid_len,
                num_refs=num_refs,
                ref_prefix_spans=ref_prefix_spans,
                ref_vision_spans=ref_vision_spans,
                ref_anchor_positions=ref_anchor_positions,
                ref_full_spans=ref_full_spans,
                query_vision_span=q_vis_span,
                query_pos=q_pos,
                query_all_span=q_all_span,
            )
        )
    return spans
