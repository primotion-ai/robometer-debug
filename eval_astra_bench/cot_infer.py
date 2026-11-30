"""Sequential CoT inference & evaluation for ICLProgressModel on OOD benchmarks.

Maintains per-trajectory sequential state across frames t = 0..T-1:
  - Memory pool (chronological, bounded by max_memory, updated via memory_op_head
    and memory_drop_scorer at each step).
  - Recent frames window (chronological, bounded by max_recent=2, carrying the
    most recent predicted relative progress values [t-2, t-1]).

Supports both thinking mode (autoregressive <think>...</think> CoT generation
followed by exact progress & memory head forward) and fast mode (single forward
pass without generation, matching the fast-thinking training path).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
from dataclasses import dataclass, field
import fcntl
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Sequence

from PIL import Image

from .core import (
    PREDICTION_SCHEMA,
    canonical,
    file_hash,
    load_benchmark,
    prediction_row,
    read_jsonl,
    relation,
    score as score_pairs_only,
    unique_by_id,
    validate_predictions,
    write_json,
)

DEFAULT_OOD_BENCHMARK = Path(
    '/mnt_slow/liuzihao/project/progress_model_baseline/benchmarks/ood_1101_20261108_v1'
)
MEMORY_OP_NAMES = ('keep', 'add', 'replace', 'remove')
REF_SECTION_MARKER = '\n\n[Current Frame]\n'


def update_memory_pool(
    memory_pool: Sequence[tuple[int, Any]],
    frame_idx: int,
    frame_obj: Any,
    memory_op: int,
    drop_probs: Sequence[float],
    *,
    max_memory: int = 4,
    drop_threshold: float = 0.5,
) -> tuple[list[tuple[int, Any]], list[int]]:
    """Apply a predicted memory operation to the chronological memory pool.

    Ops:
      0 = keep:    keep pool unchanged
      1 = add:     append current frame; if already at max_memory, evict the
                   highest-drop-probability slot first
      2 = replace: drop slots with drop_prob >= drop_threshold (fallback to
                   argmax slot), then append current frame; if pool is empty,
                   degenerates to add
      3 = remove:  drop slots with drop_prob >= drop_threshold (fallback to
                   argmax slot); if pool is empty, no-op

    Returns (new_pool, dropped_slot_indices).
    """
    if max_memory <= 0:
        return [], []
    pool = list(memory_pool)
    m = len(pool)
    probs = [float(p) for p in drop_probs[:m]]

    def _select_drop_slots() -> list[int]:
        if m == 0:
            return []
        slots = [i for i, p in enumerate(probs) if p >= drop_threshold]
        if not slots:
            best = max(range(m), key=lambda i: probs[i]) if probs else 0
            slots = [int(best)]
        return sorted(slots)

    op = int(memory_op)
    if op == 0:
        return pool, []
    if op == 1:
        if m < max_memory:
            return pool + [(frame_idx, frame_obj)], []
        evict = int(max(range(m), key=lambda i: probs[i])) if probs else 0
        kept = [item for i, item in enumerate(pool) if i != evict]
        return kept + [(frame_idx, frame_obj)], [evict]
    if op == 2:
        if m == 0:
            return [(frame_idx, frame_obj)], []
        dropped = _select_drop_slots()
        drop_set = set(dropped)
        kept = [item for i, item in enumerate(pool) if i not in drop_set]
        if len(kept) >= max_memory:
            kept = kept[-(max_memory - 1):] if max_memory > 1 else []
        return kept + [(frame_idx, frame_obj)], dropped
    if op == 3:
        if m == 0:
            return [], []
        dropped = _select_drop_slots()
        drop_set = set(dropped)
        kept = [item for i, item in enumerate(pool) if i not in drop_set]
        return kept, dropped
    raise ValueError(f'Unknown memory_op: {memory_op}')


def update_recent_history(
    recent_history: Sequence[tuple[int, Any, float]],
    frame_idx: int,
    frame_obj: Any,
    pred_progress: float,
    *,
    max_recent: int = 2,
) -> list[tuple[int, Any, float]]:
    """Append the current frame + predicted progress and retain up to max_recent frames."""
    if max_recent <= 0:
        return []
    clipped = min(1.0, max(0.0, float(pred_progress)))
    updated = list(recent_history) + [(int(frame_idx), frame_obj, clipped)]
    return updated[-max_recent:]


def trim_generated_ids(
    token_ids: Sequence[int],
    *,
    end_think_id: int,
    im_end_id: int,
    pad_token_id: int | None = None,
) -> tuple[list[int], bool]:
    """Extract thought token IDs up to </think> (or <|im_end|>/pad)."""
    kept: list[int] = []
    for tid in token_ids:
        tid_int = int(tid)
        if tid_int == end_think_id:
            return kept, True
        if tid_int == im_end_id or (pad_token_id is not None and tid_int == pad_token_id):
            return kept, False
        kept.append(tid_int)
    return kept, False


def sanitize_thought_text(text: str) -> str:
    """Remove accidental control tokens so Stage-B anchor localization stays unambiguous."""
    cleaned = text.replace('</think>', '').replace('<|im_start|>', '').replace('<|im_end|>', '')
    return cleaned


def extract_ref_cot_section(thought_text: str) -> str | None:
    """Extract the [Reference Keyframes] block preceding [Current Frame], if well-formed."""
    idx = thought_text.find(REF_SECTION_MARKER)
    if idx <= 0:
        return None
    section = thought_text[:idx].strip()
    if not section.startswith('[Reference Keyframes]'):
        return None
    return section


def assemble_structured_text(prompt_text: str, thought_text: str | None, *, thinking: bool) -> str:
    """Build exact Stage-B text matching ICLCollator's structured output prefix."""
    if not thinking:
        return f'{prompt_text}Progress Estimate:\nMemory Update:'
    cleaned = sanitize_thought_text(thought_text or '')
    if cleaned.endswith('\n'):
        return f'{prompt_text}{cleaned}</think>\n\nProgress Estimate:\nMemory Update:'
    if cleaned:
        return f'{prompt_text}{cleaned.rstrip()}\n</think>\n\nProgress Estimate:\nMemory Update:'
    return f'{prompt_text}\n</think>\n\nProgress Estimate:\nMemory Update:'


def _load_pil(path: str | Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert('RGB')


def load_trajectory_images(row: dict[str, Any], data_root: Path | None = None) -> tuple[list[Image.Image], list[float], list[Image.Image]]:
    """Load (reference_images, reference_progress, query_frames) for a benchmark row."""
    ref_info = row['icl_reference']
    ref_paths = ref_info.get('image_paths')
    frame_paths = row.get('image_paths')
    if ref_paths and frame_paths:
        ref_images = [_load_pil(p) for p in ref_paths]
        frames = [_load_pil(p) for p in frame_paths]
    else:
        if data_root is None:
            raise ValueError(f'Row {row["trajectory_id"]} lacks image_paths and no data_root was provided')
        from .adapters import load_frames
        from .core import REFERENCE_FRAMES

        ref_frames_dir = ref_info.get('frames_dir')
        if not ref_frames_dir:
            raise ValueError(f'Row {row["trajectory_id"]} lacks icl_reference.image_paths and frames_dir')
        ref_indices = ref_info.get('frame_indices') or REFERENCE_FRAMES
        ref_images = load_frames(data_root, ref_frames_dir, ref_indices)
        frames = load_frames(data_root, row['frames_dir'], list(range(row['num_frames'])))

    ref_prog = ref_info.get('progress')
    if ref_prog is None:
        k = len(ref_images)
        ref_prog = [i / (k - 1) for i in range(k)]
    else:
        ref_prog = [float(x) for x in ref_prog]

    if len(frames) != int(row['num_frames']):
        raise ValueError(f'Expected {row["num_frames"]} frames for {row["trajectory_id"]}, got {len(frames)}')
    if len(ref_images) != len(ref_prog):
        raise ValueError(f'Reference image/progress length mismatch for {row["trajectory_id"]}')
    return ref_images, ref_prog, frames


def resolve_inference_attention(configured: str, override: str = 'auto') -> str:
    """Resolve attention backend for CoT inference.

    FA4 (`flash_attn.cute`) targets training/prefill tiles and exhibits numerical
    drift under left-padded `DynamicCache` Q=1 decoding, so `auto` maps
    `flash_attention_4` checkpoints back to `sdpa` for generation while preserving
    explicit overrides.
    """
    valid = ('auto', 'sdpa', 'flash_attention_2', 'flash_attention_4', 'eager')
    if override not in valid:
        raise ValueError(f'Unsupported attention override: {override} (expected one of {valid})')
    target = str(configured) if override == 'auto' else override
    if override == 'auto' and target == 'flash_attention_4':
        return 'sdpa'
    if target == 'flash_attention_4':
        from transformers.utils import is_flash_attn_4_available

        if not is_flash_attn_4_available():
            if override == 'auto':
                return 'sdpa'
            raise RuntimeError('flash_attention_4 requested, but flash-attn-4 is not installed')
    return target


def load_cot_model(
    checkpoint: Path,
    *,
    base_model: Path | None = None,
    dtype: str = 'bf16',
    merge_lora: bool = True,
    device_map: str = 'single',
    max_gpu_weight_gib: float = 32.0,
    attention: str = 'auto',
):
    """Load a CoT ICLProgressModel checkpoint (LoRA export or full weights)."""
    import torch
    from omegaconf import OmegaConf
    from safetensors.torch import load_file
    from transformers import AutoProcessor
    from robometer.icl_progress.lora import HEADS, load_adapter_head
    from robometer.icl_progress.model import load_model

    if dtype not in ('bf16', 'fp32'):
        raise ValueError(f'Unsupported dtype: {dtype} (expected bf16 or fp32)')
    if device_map not in ('single', 'auto'):
        raise ValueError(f'Unsupported device_map: {device_map}')
    if not torch.cuda.is_available():
        raise RuntimeError('CoT ICL inference requires CUDA')

    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

    checkpoint = Path(checkpoint).resolve()
    cfg = OmegaConf.load(checkpoint / 'icl_config.yaml')
    state_path = checkpoint / 'icl_state.json'
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    export_dir = checkpoint / 'lora_export'
    is_lora = export_dir.is_dir()

    if is_lora:
        saved_cfg = OmegaConf.load(export_dir / 'icl_model_config.yaml')
        if OmegaConf.to_container(saved_cfg) != OmegaConf.to_container(cfg.model):
            raise ValueError('Portable lora_export/icl_model_config.yaml differs from checkpoint icl_config.yaml')

    if base_model is not None:
        cfg.model.path = str(Path(base_model).resolve())
    cfg.model.gradient_checkpointing = False
    cfg.model.attention = resolve_inference_attention(cfg.model.attention, attention)

    print(
        f'[cot_infer] Loading base {cfg.model.path} from checkpoint {checkpoint} '
        f'(lora={is_lora}, attention={cfg.model.attention})',
        flush=True,
    )
    model, _ = load_model(cfg.model, enable_cot_heads=True)

    counts: dict[str, int] = {}
    if is_lora:
        from peft import get_peft_model_state_dict

        load_adapter_head(model, export_dir)
        actual_adapter = get_peft_model_state_dict(model.backbone, save_embedding_layers=False)
        actual_heads = {k: v for k, v in model.state_dict().items() if k.startswith(HEADS)}
        for filename, actual in [
            ('adapter_model.safetensors', actual_adapter),
            ('icl_head.safetensors', actual_heads),
        ]:
            expected = load_file(str(export_dir / filename))
            if set(expected) != set(actual):
                raise ValueError(f'Export keys differ after loading: {filename}')
            for key, tensor in expected.items():
                if actual[key].dtype != tensor.dtype or not torch.equal(tensor, actual[key].cpu()):
                    raise ValueError(f'Export tensor mismatch after loading: {key}')
            counts[filename] = len(expected)
        del actual_adapter, actual_heads, expected
        if merge_lora:
            model.backbone = model.backbone.merge_and_unload()
    else:
        safetensors_files = sorted(checkpoint.glob('*.safetensors'))
        if not safetensors_files:
            raise FileNotFoundError(f'No lora_export or *.safetensors weights found in {checkpoint}')
        merged_state = {}
        for sf in safetensors_files:
            merged_state.update(load_file(str(sf)))
        missing, unexpected = model.load_state_dict(merged_state, strict=False)
        if missing or unexpected:
            raise ValueError(f'Full checkpoint weight mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}')
        counts['full_safetensors'] = len(merged_state)

    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise ValueError('Unmaterialized model tensors after loading')

    target_dtype = torch.bfloat16 if dtype == 'bf16' else torch.float32
    model.eval().requires_grad_(False)
    if target_dtype != next(model.parameters()).dtype:
        model.to(dtype=target_dtype)

    size_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    placement: dict[str, Any] = {'': 0}
    if device_map == 'single':
        free_bytes = torch.cuda.mem_get_info(0)[0]
        if size_bytes > free_bytes - 4 * 2**30:
            raise RuntimeError(
                f'Insufficient GPU memory on cuda:0: weights={size_bytes / 2**30:.2f} GiB, '
                f'free={free_bytes / 2**30:.2f} GiB'
            )
        model.to('cuda:0')
    else:
        from accelerate import dispatch_model, infer_auto_device_map
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module

        if max_gpu_weight_gib <= 0:
            raise ValueError('max_gpu_weight_gib must be positive')
        memory: dict[Any, int] = {
            i: int(min(max_gpu_weight_gib * 2**30, max(0, torch.cuda.mem_get_info(i)[0] - 8 * 2**30) / 1.4))
            for i in range(torch.cuda.device_count())
        }
        memory['cpu'] = 0
        placement = infer_auto_device_map(
            model,
            max_memory=memory,
            dtype=target_dtype,
            no_split_module_classes=['Qwen3_5DecoderLayer', 'Qwen3_5VisionModel'],
        )
        if any(str(v) in ('cpu', 'disk') for v in placement.values()):
            raise RuntimeError('Insufficient GPU memory across devices for device_map=auto')
        if '' not in placement:
            head_roots = (
                'anchor_projection',
                'query_projection',
                'query_vis_projection',
                'scorer',
                'memory_query_projection',
                'memory_slot_projection',
                'memory_op_head',
                'memory_drop_scorer',
            )
            for head in head_roots:
                for key in list(placement):
                    if key == head or key.startswith(head + '.'):
                        del placement[key]
                placement[head] = 0
        model = dispatch_model(model, device_map=placement, main_device=torch.device('cuda:0'))
        add_hook_to_module(
            model.backbone,
            AlignDevicesHook(execution_device='cuda:0', io_same_device=True),
            append=True,
        )

    proc_dir = checkpoint / 'processor' if (checkpoint / 'processor').is_dir() else Path(cfg.model.path)
    processor = AutoProcessor.from_pretrained(proc_dir, local_files_only=True)

    report = dict(
        checkpoint=str(checkpoint),
        model=str(cfg.model.name),
        format='lora_export' if is_lora else 'full_safetensors',
        lora_merged=bool(is_lora and merge_lora),
        base_model=str(Path(cfg.model.path).resolve()),
        parameter_dtype=str(target_dtype),
        compute_autocast='bfloat16',
        attention=str(cfg.model.attention),
        training_state=state,
        export_tensors_verified=counts,
        device_map=placement,
        weight_gib=round(size_bytes / 2**30, 3),
    )
    print(
        f'[cot_infer] Loaded {cfg.model.name} ({report["format"]}, merged={report["lora_merged"]}, '
        f'dtype={dtype}, weights={report["weight_gib"]:.2f} GiB, verified={counts})',
        flush=True,
    )
    return model, processor, cfg, report


@dataclass
class ActiveTrajectoryState:
    row: dict[str, Any]
    ref_images: list[Image.Image]
    ref_progress: list[float]
    frames: list[Image.Image]
    t: int = 0
    memory_pool: list[tuple[int, Image.Image]] = field(default_factory=list)
    recent_history: list[tuple[int, Image.Image, float]] = field(default_factory=list)
    pred_progress: list[float] = field(default_factory=list)
    frame_traces: list[dict[str, Any]] = field(default_factory=list)
    cached_ref_cot: str | None = None
    vision_cache: dict[int, tuple[Any, Any]] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def trajectory_id(self) -> str:
        return str(self.row['trajectory_id'])


class CoTProgressPredictor:
    """Runs batched CoT generation + exact progress/memory head scoring."""

    def __init__(
        self,
        model,
        processor,
        *,
        mode: str = 'thinking',
        max_pixels: int | None = 200704,
        max_memory: int = 4,
        max_recent: int = 2,
        drop_threshold: float = 0.5,
        max_think_tokens: int = 1024,
        cache_ref_cot: bool = True,
        generate_explanation: bool = False,
        max_explanation_tokens: int = 192,
    ):
        if mode not in ('thinking', 'fast'):
            raise ValueError(f'Unsupported mode: {mode}')
        self.model = model
        self.processor = processor
        self.mode = mode
        self.max_pixels = int(max_pixels) if max_pixels is not None else None
        self.max_memory = int(max_memory)
        self.max_recent = int(max_recent)
        self.drop_threshold = float(drop_threshold)
        self.max_think_tokens = int(max_think_tokens)
        self.cache_ref_cot = bool(cache_ref_cot)
        self.generate_explanation = bool(generate_explanation)
        self.max_explanation_tokens = int(max_explanation_tokens)

        tok = processor.tokenizer
        self.start_token = tok.convert_tokens_to_ids('<|vision_start|>')
        self.end_token = tok.convert_tokens_to_ids('<|vision_end|>')
        self.im_start_token = tok.convert_tokens_to_ids('<|im_start|>')
        self.end_think_token = tok.convert_tokens_to_ids('</think>')
        self.im_end_token = tok.convert_tokens_to_ids('<|im_end|>')
        self.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else self.im_end_token
        self.end_ref_pattern = tok.encode('END REFERENCE KEYFRAMES\n', add_special_tokens=False)
        self.prog_pattern = tok.encode('Progress Estimate:', add_special_tokens=False)
        self.mem_pattern = tok.encode('Memory Update:', add_special_tokens=False)
        self.colon_token = self.prog_pattern[-1]
        self.patch_size = processor.image_processor.patch_size
        self.merge_length = int(processor.image_processor.merge_size) ** 2
        self.image_token = processor.image_token
        self._has_mm_token_type_ids = hasattr(processor, 'create_mm_token_type_ids')
        self.device = next(model.parameters()).device

    def _set_backbone_use_cache(self, enabled: bool) -> None:
        cfg = self.model.backbone.config
        cfg.use_cache = enabled
        if hasattr(cfg, 'text_config') and cfg.text_config is not None:
            cfg.text_config.use_cache = enabled

    def _vision_backbone(self):
        base = self.model.backbone.get_base_model() if hasattr(self.model.backbone, 'get_base_model') else self.model.backbone
        return base.model if hasattr(base, 'model') else base

    @contextlib.contextmanager
    def _cached_image_features(self, embeds_tuple: tuple[Any, ...]):
        """Inject precomputed per-image vision embeddings while keeping mRoPE grid_thw intact."""
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        inner = self._vision_backbone()
        orig = inner.get_image_features

        def _fake_get_image_features(pixel_values, image_grid_thw=None, return_dict=True, **kwargs):
            out = BaseModelOutputWithPooling(pooler_output=embeds_tuple)
            return out if return_dict else (None, embeds_tuple)

        inner.get_image_features = _fake_get_image_features
        try:
            yield
        finally:
            inner.get_image_features = orig

    def _ensure_vision_cached(
        self,
        image_pairs: list[tuple[ActiveTrajectoryState, Image.Image]],
    ) -> tuple[tuple[Any, ...], Any]:
        """Cache per-image ViT embeddings on GPU + grid_thw on CPU across trajectory steps & stages."""
        import torch
        from qwen_vl_utils.vision_process import fetch_image

        missing_keys: list[tuple[ActiveTrajectoryState, int]] = []
        missing_imgs: list[Image.Image] = []
        seen_missing: set[tuple[int, int]] = set()
        for st, img in image_pairs:
            img_id = id(img)
            if img_id not in st.vision_cache:
                dedup = (id(st), img_id)
                if dedup not in seen_missing:
                    seen_missing.add(dedup)
                    missing_keys.append((st, img_id))
                    missing_imgs.append(img)

        if missing_imgs:
            extras = {} if self.max_pixels is None else {'max_pixels': self.max_pixels}
            resized = [
                fetch_image({'image': img, **extras}, image_patch_size=self.patch_size)
                for img in missing_imgs
            ]
            ip_out = self.processor.image_processor(
                images=resized,
                do_resize=False,
                return_tensors='pt',
            )
            inner = self._vision_backbone()
            vis_device = next(inner.visual.parameters()).device
            all_thw_cpu = ip_out['image_grid_thw']
            pv_gpu = ip_out['pixel_values'].to(vis_device, non_blocking=True)
            thw_gpu = all_thw_cpu.to(vis_device, non_blocking=True)
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                vis_out = inner.get_image_features(pv_gpu, thw_gpu, return_dict=True)
            embeds = vis_out.pooler_output
            for idx, (st, img_id) in enumerate(missing_keys):
                st.vision_cache[img_id] = (embeds[idx].detach(), all_thw_cpu[idx])
            del pv_gpu, thw_gpu, vis_out, embeds

        embeds_list = []
        thws = []
        for st, img in image_pairs:
            emb, thw = st.vision_cache[id(img)]
            embeds_list.append(emb)
            thws.append(thw)
        return tuple(embeds_list), torch.stack(thws, dim=0)

    def _assemble_batch_inputs(
        self,
        texts: list[str],
        image_grid_thw: Any,
        *,
        padding_side: str,
    ) -> dict[str, Any]:
        """Expand image placeholders and tokenize identically to Qwen3VLProcessor.__call__."""
        import torch

        expanded = list(texts)
        img_idx = 0
        for i in range(len(expanded)):
            while self.image_token in expanded[i]:
                num_image_tokens = int(image_grid_thw[img_idx].prod().item()) // self.merge_length
                expanded[i] = expanded[i].replace(self.image_token, '<|placeholder|>' * num_image_tokens, 1)
                img_idx += 1
            expanded[i] = expanded[i].replace('<|placeholder|>', self.image_token)
        if img_idx != int(image_grid_thw.shape[0]):
            raise ValueError(f'Image placeholder count mismatch: expanded={img_idx}, grid={image_grid_thw.shape[0]}')

        self.processor.tokenizer.padding_side = padding_side
        tok_out = self.processor.tokenizer(
            expanded,
            padding=True,
            truncation=False,
            return_tensors='pt',
        )
        batch = dict(tok_out)
        # 1-element sentinel triggers get_image_features on prefill and is cleared on decode steps.
        batch['pixel_values'] = torch.empty((1,), dtype=torch.bfloat16)
        batch['image_grid_thw'] = image_grid_thw
        if self._has_mm_token_type_ids:
            batch['mm_token_type_ids'] = torch.tensor(
                self.processor.create_mm_token_type_ids(tok_out['input_ids'].tolist()),
                dtype=torch.long,
            )
        return batch

    def predict_step_batch(self, active_states: list[ActiveTrajectoryState]) -> list[dict[str, Any]]:
        """Predict one frame step for a batch of active trajectories and return per-item results."""
        import torch
        import torch.nn.functional as F
        from robometer.icl_progress.collator import (
            _find_subsequence,
            build_cot_user_conversation,
            format_memory_op,
            resolve_reference_anchor_positions,
        )

        batch_size = len(active_states)
        thinking = self.mode == 'thinking'
        base_prompts = []
        gen_prompts = []
        used_ref_prefixes: list[str | None] = []
        image_pairs: list[tuple[ActiveTrajectoryState, Image.Image]] = []
        meta = []

        for st in active_states:
            mem_indices = [idx for idx, _ in st.memory_pool]
            mem_images = [img for _, img in st.memory_pool]
            rec_indices = [idx for idx, _, _ in st.recent_history]
            rec_images = [img for _, img, _ in st.recent_history]
            rec_progress = [prog for _, _, prog in st.recent_history]
            query_img = st.frames[st.t]
            ref_descs = (st.row.get('icl_reference') or {}).get('descriptions')

            conv = build_cot_user_conversation(
                st.row['instruction'],
                st.ref_images,
                mem_images,
                rec_images,
                rec_progress,
                query_img,
                max_pixels=self.max_pixels,
                reference_progress=st.ref_progress,
                reference_descriptions=ref_descs,
            )
            prompt_text = self.processor.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )
            base_prompts.append(prompt_text)

            for img in st.ref_images:
                image_pairs.append((st, img))
            for img in mem_images:
                image_pairs.append((st, img))
            for img in rec_images:
                image_pairs.append((st, img))
            image_pairs.append((st, query_img))

            ref_prefix = st.cached_ref_cot if (thinking and self.cache_ref_cot and st.cached_ref_cot) else None
            used_ref_prefixes.append(ref_prefix)
            if ref_prefix is not None:
                gen_prompts.append(prompt_text + ref_prefix + REF_SECTION_MARKER)
            else:
                gen_prompts.append(prompt_text)

            meta.append(
                dict(
                    k=len(st.ref_images),
                    m=len(mem_images),
                    r=len(rec_images),
                    mem_indices=mem_indices,
                    rec_indices=rec_indices,
                    rec_progress=rec_progress,
                    ref_descriptions=ref_descs,
                )
            )

        cached_embeds, image_grid_thw = self._ensure_vision_cached(image_pairs)

        thoughts: list[str | None] = [None] * batch_size
        thought_tokens: list[int] = [0] * batch_size
        thought_truncated: list[bool] = [False] * batch_size

        # Stage A: Autoregressive CoT generation in thinking mode.
        if thinking:
            gen_inputs = self._assemble_batch_inputs(
                gen_prompts,
                image_grid_thw,
                padding_side='left',
            )
            gen_inputs = {k: v.to(self.device) for k, v in gen_inputs.items()}
            prompt_width = int(gen_inputs['input_ids'].shape[1])

            self._set_backbone_use_cache(True)
            with self._cached_image_features(cached_embeds), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                gen_out = self.model.backbone.generate(
                    **gen_inputs,
                    max_new_tokens=self.max_think_tokens,
                    do_sample=False,
                    eos_token_id=[self.end_think_token, self.im_end_token],
                    pad_token_id=self.pad_token_id,
                    use_cache=True,
                )

            for i in range(batch_size):
                new_ids = gen_out[i, prompt_width:].tolist()
                kept_ids, closed = trim_generated_ids(
                    new_ids,
                    end_think_id=self.end_think_token,
                    im_end_id=self.im_end_token,
                    pad_token_id=self.pad_token_id,
                )
                decoded = self.processor.tokenizer.decode(kept_ids, skip_special_tokens=False)
                if used_ref_prefixes[i] is not None:
                    full_thought = used_ref_prefixes[i] + REF_SECTION_MARKER + decoded
                else:
                    full_thought = decoded
                thoughts[i] = full_thought
                thought_tokens[i] = len(kept_ids)
                thought_truncated[i] = not closed
                if self.cache_ref_cot and active_states[i].cached_ref_cot is None:
                    extracted = extract_ref_cot_section(full_thought)
                    if extracted is not None:
                        active_states[i].cached_ref_cot = extracted

            del gen_inputs, gen_out

        # Stage B: Exact head forward pass (right-padded, use_cache=False, matching training).
        full_texts = [
            assemble_structured_text(base_prompts[i], thoughts[i], thinking=thinking)
            for i in range(batch_size)
        ]
        fwd_inputs = self._assemble_batch_inputs(
            full_texts,
            image_grid_thw,
            padding_side='right',
        )

        max_k = max(item['k'] for item in meta)
        max_m = max(1, self.max_memory, max(item['m'] for item in meta))
        anchor_positions = torch.zeros(batch_size, max_k, dtype=torch.long)
        anchor_mask = torch.zeros(batch_size, max_k, dtype=torch.bool)
        anchor_progress = torch.zeros(batch_size, max_k, dtype=torch.float32)
        memory_positions = torch.zeros(batch_size, max_m, dtype=torch.long)
        memory_mask = torch.zeros(batch_size, max_m, dtype=torch.bool)
        prog_query_positions = torch.zeros(batch_size, dtype=torch.long)
        query_vis_positions = torch.zeros(batch_size, dtype=torch.long)
        mem_query_positions = torch.zeros(batch_size, dtype=torch.long)

        tok = self.processor.tokenizer
        for i, (st, info_i) in enumerate(zip(active_states, meta)):
            ids_tensor = fwd_inputs['input_ids'][i]
            valid_len = int(fwd_inputs['attention_mask'][i].sum().item())
            ids_list = ids_tensor[:valid_len].tolist()
            k, m, r = info_i['k'], info_i['m'], info_i['r']

            starts = torch.nonzero(ids_tensor[:valid_len] == self.start_token, as_tuple=False).flatten()
            ends = torch.nonzero(ids_tensor[:valid_len] == self.end_token, as_tuple=False).flatten()
            expected_images = k + m + r + 1
            if len(ends) != expected_images or len(starts) != expected_images:
                raise ValueError(
                    f'Expected {expected_images} images (K={k}, M={m}, R={r}, Q=1) for {st.trajectory_id} t={st.t}; '
                    f'found starts={len(starts)}, ends={len(ends)}'
                )
            ref_anchor_pos = resolve_reference_anchor_positions(
                ids_list,
                starts,
                ends,
                k,
                st.ref_progress,
                info_i.get('ref_descriptions'),
                tok,
                self.end_ref_pattern,
            )
            anchor_positions[i, :k] = torch.tensor(ref_anchor_pos, dtype=torch.long)
            anchor_mask[i, :k] = True
            anchor_progress[i, :k] = torch.tensor(st.ref_progress, dtype=torch.float32)
            query_vis_positions[i] = ends[-1]
            if m > 0:
                memory_positions[i, :m] = ends[k:k + m]
                memory_mask[i, :m] = True

            im_starts = [idx for idx, tid in enumerate(ids_list) if tid == self.im_start_token]
            if not im_starts:
                raise ValueError('Missing <|im_start|> token in inference sequence')
            asst_im_start = im_starts[-1]
            try:
                end_think_pos = ids_list.index(self.end_think_token, asst_im_start)
            except ValueError as exc:
                raise ValueError(f'Missing </think> token for {st.trajectory_id} t={st.t}') from exc

            prog_start = _find_subsequence(ids_list, self.prog_pattern, start=end_think_pos + 1)
            if prog_start < 0:
                raise ValueError('Missing "Progress Estimate:" after </think>')
            prog_colon = prog_start + len(self.prog_pattern) - 1

            mem_start = _find_subsequence(ids_list, self.mem_pattern, start=prog_colon + 1)
            if mem_start < 0:
                raise ValueError('Missing "Memory Update:" after "Progress Estimate:"')
            mem_colon = mem_start + len(self.mem_pattern) - 1

            if ids_list[prog_colon] != self.colon_token or ids_list[mem_colon] != self.colon_token:
                raise ValueError('Colon anchor alignment mismatch in CoT structured output')
            prog_query_positions[i] = prog_colon
            mem_query_positions[i] = mem_colon

        model_kwargs = {k: v.to(self.device) for k, v in fwd_inputs.items()}
        model_kwargs.update(
            anchor_positions=anchor_positions.to(self.device),
            query_positions=prog_query_positions.to(self.device),
            query_vis_positions=query_vis_positions.to(self.device),
            anchor_mask=anchor_mask.to(self.device),
            anchor_progress=anchor_progress.to(self.device),
            memory_positions=memory_positions.to(self.device),
            memory_mask=memory_mask.to(self.device),
            memory_query_positions=mem_query_positions.to(self.device),
        )

        self._set_backbone_use_cache(False)
        with self._cached_image_features(cached_embeds), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            outputs = self.model(**model_kwargs)

        prog_probs_all = F.softmax(outputs['logits'].float(), dim=-1).cpu()
        mem_op_probs_all = F.softmax(outputs['memory_op_logits'].float(), dim=-1).cpu()
        mem_drop_probs_all = torch.sigmoid(outputs['memory_drop_logits'].float()).cpu()

        step_results: list[dict[str, Any]] = []
        expl_prompts: list[str] = []
        for i, (st, info_i) in enumerate(zip(active_states, meta)):
            k, m = info_i['k'], info_i['m']
            probs_k = prog_probs_all[i, :k].tolist()
            pred_prog = sum(p * a for p, a in zip(probs_k, st.ref_progress))
            pred_prog = min(1.0, max(0.0, float(pred_prog)))

            op_probs = mem_op_probs_all[i].tolist()
            mem_op = int(max(range(len(op_probs)), key=lambda idx: op_probs[idx]))
            drop_probs = mem_drop_probs_all[i, :m].tolist() if m > 0 else []

            new_pool, dropped_slots = update_memory_pool(
                st.memory_pool,
                st.t,
                st.frames[st.t],
                mem_op,
                drop_probs,
                max_memory=self.max_memory,
                drop_threshold=self.drop_threshold,
            )

            step_results.append(
                dict(
                    t=st.t,
                    progress=pred_prog,
                    anchor_probs=[round(x, 6) for x in probs_k],
                    memory_in_indices=info_i['mem_indices'],
                    recent_in_indices=info_i['rec_indices'],
                    recent_in_progress=[round(x, 6) for x in info_i['rec_progress']],
                    memory_op=mem_op,
                    memory_op_name=MEMORY_OP_NAMES[mem_op],
                    memory_op_probs=[round(x, 6) for x in op_probs],
                    memory_drop_probs=[round(x, 6) for x in drop_probs],
                    dropped_slots=dropped_slots,
                    memory_out_indices=[idx for idx, _ in new_pool],
                    new_pool=new_pool,
                    thought=thoughts[i],
                    thought_tokens=thought_tokens[i],
                    thought_truncated=thought_truncated[i],
                    used_cached_ref_cot=used_ref_prefixes[i] is not None,
                )
            )
            if self.generate_explanation:
                op_text = format_memory_op(mem_op, dropped_slots)
                expl_prompts.append(f'{full_texts[i]} {op_text}\nExplanation:')

        # Optional Stage C: Generate Explanation text (does not affect scores or memory state).
        if self.generate_explanation:
            expl_inputs = self._assemble_batch_inputs(
                expl_prompts,
                image_grid_thw,
                padding_side='left',
            )
            expl_inputs = {k: v.to(self.device) for k, v in expl_inputs.items()}
            expl_width = int(expl_inputs['input_ids'].shape[1])
            self._set_backbone_use_cache(True)
            with self._cached_image_features(cached_embeds), torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                expl_out = self.model.backbone.generate(
                    **expl_inputs,
                    max_new_tokens=self.max_explanation_tokens,
                    do_sample=False,
                    eos_token_id=[self.im_end_token],
                    pad_token_id=self.pad_token_id,
                    use_cache=True,
                )
            for i in range(batch_size):
                new_ids = expl_out[i, expl_width:].tolist()
                kept_ids, _ = trim_generated_ids(
                    new_ids,
                    end_think_id=-1,
                    im_end_id=self.im_end_token,
                    pad_token_id=self.pad_token_id,
                )
                step_results[i]['explanation'] = self.processor.tokenizer.decode(
                    kept_ids, skip_special_tokens=True
                ).strip()
            del expl_inputs, expl_out

        return step_results


def _outcome_bucket(value: float) -> str:
    return 'failure' if value < 1.0 / 3.0 else 'suboptimal' if value < 2.0 / 3.0 else 'success'


def compute_ood_metrics(
    predictions: dict[str, dict[str, Any]],
    inputs: list[dict[str, Any]],
    targets: dict[str, dict[str, Any]],
    pairs: list[dict[str, Any]],
    *,
    tie_threshold: float = 0.1,
) -> tuple[dict[str, Any], dict[str, dict[str, int]]]:
    """Compute full OOD 1101 metrics (pairwise + terminal agreement + MAE)."""
    counts = defaultdict(lambda: [0, 0])
    for pair in pairs:
        a, b = pair['a'], pair['b']
        sa = targets[a[0]]['terminal_outcome'] == 'success'
        sb = targets[b[0]]['terminal_outcome'] == 'success'
        group = 'success' if sa and sb else 'non_success' if not sa and not sb else 'mixed'
        gold = relation(targets[a[0]]['progress'][a[1]], targets[b[0]]['progress'][b[1]], tie_threshold)
        if gold != pair['gold_relation']:
            raise ValueError(f'Gold relation mismatch on pair {pair.get("pair_id")}')
        estimated = relation(
            predictions[a[0]]['progress'][a[1]],
            predictions[b[0]]['progress'][b[1]],
            tie_threshold,
        )
        for key in [('all', 'all'), (pair['mode'], 'all'), (pair['mode'], group)]:
            counts[key][0] += int(estimated == gold)
            counts[key][1] += 1

    def accuracy(key):
        correct, total = counts[key]
        return 100.0 * correct / total if total else None

    def mae(success: bool | None = None):
        errors = []
        for row in inputs:
            uid = row['trajectory_id']
            if success is None or (targets[uid]['terminal_outcome'] == 'success') == success:
                errors.extend(abs(a - b) for a, b in zip(predictions[uid]['progress'], targets[uid]['progress']))
        return 100.0 * math.fsum(errors) / len(errors) if errors else None

    term_agree = (
        100.0
        * sum(
            _outcome_bucket(predictions[r['trajectory_id']]['progress'][-1])
            == targets[r['trajectory_id']]['terminal_outcome']
            for r in inputs
        )
        / len(inputs)
        if inputs
        else None
    )
    result: dict[str, Any] = {
        'within_success': accuracy(('within', 'success')),
        'within_non_success': accuracy(('within', 'non_success')),
        'within_overall': accuracy(('within', 'all')),
        'cross_success_success': accuracy(('cross', 'success')),
        'cross_non_success_non_success': accuracy(('cross', 'non_success')),
        'cross_success_non_success': accuracy(('cross', 'mixed')),
        'cross_overall': accuracy(('cross', 'all')),
        'overall_pair': accuracy(('all', 'all')),
        'terminal_agreement': term_agree,
        'mae_success': mae(True),
        'mae_non_success': mae(False),
        'mae_overall': mae(),
    }
    avg_components = [
        result[k]
        for k in ('within_overall', 'cross_overall', 'terminal_agreement')
        if result[k] is not None
    ]
    result['average'] = sum(avg_components) / len(avg_components) if len(avg_components) == 3 else None
    count_summary = {f'{mode}_{group}': {'correct': c, 'total': n} for (mode, group), (c, n) in counts.items()}
    return result, count_summary


def score_predictions(
    benchmark: Path,
    predictions_path: Path,
    out_dir: Path,
    *,
    model_id: str,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Validate and score predictions against benchmark targets/pairs."""
    benchmark = Path(benchmark).resolve()
    info, all_inputs = load_benchmark(benchmark)
    raw = read_jsonl(predictions_path)
    predictions = validate_predictions(info, all_inputs, raw, allow_partial=allow_partial)

    is_partial = len(predictions) != len(all_inputs)
    targets_path = benchmark / 'targets.jsonl'
    pairs_path = benchmark / 'pairs.jsonl'

    if targets_path.is_file() and pairs_path.is_file():
        targets = {r['trajectory_id']: r for r in read_jsonl(targets_path)}
        pairs_all = read_jsonl(pairs_path)
        active_ids = set(predictions.keys())
        active_inputs = [r for r in all_inputs if r['trajectory_id'] in active_ids]
        active_pairs = [p for p in pairs_all if p['a'][0] in active_ids and p['b'][0] in active_ids]
        tie_threshold = float(info.get('tie_threshold', 0.1))

        metrics, counts = compute_ood_metrics(
            predictions, active_inputs, targets, active_pairs, tie_threshold=tie_threshold
        )
        metrics_payload = dict(
            benchmark_id=info['benchmark_id'],
            partial=is_partial,
            scored_trajectories=len(active_inputs),
            total_trajectories=len(all_inputs),
            scored_pairs=len(active_pairs),
            metrics=dict(model_id=model_id, **metrics),
            counts=counts,
            predictions_sha256=file_hash(predictions_path),
        )
        write_json(out_dir / 'metrics.json', metrics_payload)

        if any('evaluation_subset' in r for r in active_inputs):
            subsets = {}
            for subset in sorted({r['evaluation_subset'] for r in active_inputs if 'evaluation_subset' in r}):
                selected = [r for r in active_inputs if r.get('evaluation_subset') == subset]
                ids = {r['trajectory_id'] for r in selected}
                selected_pairs = [p for p in active_pairs if p['a'][0] in ids and p['b'][0] in ids]
                sub_metrics, sub_counts = compute_ood_metrics(
                    predictions, selected, targets, selected_pairs, tie_threshold=tie_threshold
                )
                subsets[subset] = dict(trajectories=len(selected), metrics=sub_metrics, counts=sub_counts)
            write_json(out_dir / 'subset_metrics.json', subsets)

        if any('task_id' in r for r in active_inputs):
            tasks = []
            for task in sorted({r['task_id'] for r in active_inputs if 'task_id' in r}):
                selected = [r for r in active_inputs if r.get('task_id') == task]
                task_pairs = [p for p in active_pairs if p.get('task_id') == task]
                task_metrics, task_counts = compute_ood_metrics(
                    predictions, selected, targets, task_pairs, tie_threshold=tie_threshold
                )
                tasks.append(
                    dict(
                        task_id=task,
                        instruction=selected[0]['instruction'],
                        trajectories=len(selected),
                        metrics=task_metrics,
                        counts=task_counts,
                    )
                )
            write_json(out_dir / 'by_task.json', tasks)
        return metrics_payload

    if is_partial:
        raise ValueError('Pair-only benchmark scoring requires complete predictions (no targets.jsonl found)')
    score_dir = out_dir / 'score'
    if score_dir.exists():
        for child in score_dir.iterdir():
            child.unlink()
    return score_pairs_only(benchmark, predictions_path, score_dir)


def _resolve_output_paths(output: Path, shard_id: int, num_shards: int) -> tuple[Path, Path, Path]:
    if output.suffix == '.jsonl':
        out_dir = output.parent
        pred_path = output
        trace_path = output.with_name(output.stem + '.traces.jsonl')
    else:
        out_dir = output
        if num_shards > 1:
            pred_path = out_dir / f'predictions.shard{shard_id}of{num_shards}.jsonl'
            trace_path = out_dir / f'traces.shard{shard_id}of{num_shards}.jsonl'
        else:
            pred_path = out_dir / 'predictions.jsonl'
            trace_path = out_dir / 'traces.jsonl'
    return out_dir, pred_path, trace_path


def _merge_shard_files(
    benchmark: Path,
    shard_paths: list[Path],
    output: Path,
    *,
    model_id: str,
    run_score: bool,
) -> None:
    info, all_rows = load_benchmark(benchmark)
    out_dir, pred_path, _ = _resolve_output_paths(output, 0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged: list[dict[str, Any]] = []
    for sp in shard_paths:
        merged.extend(read_jsonl(sp))
    validated = validate_predictions(info, all_rows, merged, allow_partial=True)
    ordered = [validated[r['trajectory_id']] for r in all_rows if r['trajectory_id'] in validated]
    tmp = pred_path.with_suffix('.jsonl.tmp')
    with tmp.open('w') as f:
        for row in ordered:
            f.write(canonical(row) + '\n')
    tmp.replace(pred_path)
    print(f'[cot_infer] Merged {len(ordered)}/{len(all_rows)} trajectories into {pred_path}', flush=True)
    if run_score:
        report = score_predictions(
            benchmark,
            pred_path,
            out_dir,
            model_id=model_id,
            allow_partial=(len(ordered) != len(all_rows)),
        )
        print(json.dumps(report.get('metrics', report), ensure_ascii=False, indent=2), flush=True)


def run_inference(args: argparse.Namespace) -> None:
    if args.merge_from:
        _merge_shard_files(
            args.benchmark,
            args.merge_from,
            args.output,
            model_id=args.model_id,
            run_score=args.score,
        )
        return

    out_dir, pred_path, trace_path = _resolve_output_paths(args.output, args.shard_id, args.num_shards)

    if args.score_only:
        report = score_predictions(
            args.benchmark,
            pred_path,
            out_dir,
            model_id=args.model_id,
            allow_partial=args.allow_partial_score,
        )
        print(json.dumps(report.get('metrics', report), ensure_ascii=False, indent=2), flush=True)
        return

    if args.checkpoint is None:
        raise ValueError('--checkpoint is required unless --score-only or --merge-from is specified')
    if args.batch_size < 1:
        raise ValueError('--batch-size must be >= 1')
    if args.num_shards < 1 or not (0 <= args.shard_id < args.num_shards):
        raise ValueError('--shard-id must satisfy 0 <= shard_id < num_shards')

    info, all_rows = load_benchmark(args.benchmark)
    data_root = args.data_root.resolve() if args.data_root else (
        Path(info['data_root']).resolve() if info.get('data_root') else None
    )

    selected_rows = list(all_rows)
    if args.subset:
        selected_rows = [r for r in selected_rows if r.get('evaluation_subset') == args.subset]
        if not selected_rows:
            raise ValueError(f'No trajectories found for subset={args.subset!r}')
    if args.trajectory_ids:
        wanted = {tid.strip() for tid in args.trajectory_ids.split(',') if tid.strip()}
        selected_rows = [r for r in selected_rows if r['trajectory_id'] in wanted]
        if not selected_rows:
            raise ValueError('No trajectories matched --trajectory-ids')
    if args.num_shards > 1:
        selected_rows = [r for idx, r in enumerate(selected_rows) if idx % args.num_shards == args.shard_id]
    if args.limit is not None:
        selected_rows = selected_rows[: args.limit]

    run_config = dict(
        schema_version=PREDICTION_SCHEMA,
        benchmark=str(args.benchmark.resolve()),
        benchmark_id=info['benchmark_id'],
        checkpoint=str(args.checkpoint.resolve()),
        model_id=args.model_id,
        mode=args.mode,
        dtype=args.dtype,
        attention=args.attention,
        merge_lora=args.merge_lora,
        batch_size=args.batch_size,
        max_memory=args.max_memory,
        max_recent=args.max_recent,
        drop_threshold=args.drop_threshold,
        max_think_tokens=args.max_think_tokens,
        max_pixels=args.max_pixels,
        cache_ref_cot=args.cache_ref_cot,
        generate_explanation=args.generate_explanation,
        subset=args.subset,
        shard_id=args.shard_id,
        num_shards=args.num_shards,
        selected_trajectories=len(selected_rows),
        selected_frames=sum(int(r['num_frames']) for r in selected_rows),
    )

    if args.dry_run:
        print(json.dumps(run_config, ensure_ascii=False, indent=2))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = pred_path.with_suffix('.lock')
    with lock_path.open('w') as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)

        done_ids: set[str] = set()
        if pred_path.exists():
            if not args.resume:
                raise FileExistsError(f'Output exists (pass --resume to continue): {pred_path}')
            existing = read_jsonl(pred_path)
            done_map = validate_predictions(info, all_rows, existing, allow_partial=True)
            done_ids = set(done_map.keys())
            print(f'[cot_infer] Resuming: {len(done_ids)} trajectories already completed in {pred_path}', flush=True)

        pending_rows = sorted(
            [r for r in selected_rows if r['trajectory_id'] not in done_ids],
            key=lambda r: (str(r.get('evaluation_subset', '')) == 'robofac340', int(r['num_frames']), str(r['trajectory_id'])),
        )
        run_meta_path = pred_path.with_suffix('.run.json')
        write_json(run_meta_path, run_config)

        if pending_rows:
            import torch

            model, processor, cfg, load_report = load_cot_model(
                args.checkpoint,
                base_model=args.base_model,
                dtype=args.dtype,
                merge_lora=args.merge_lora,
                device_map=args.device_map,
                max_gpu_weight_gib=args.max_gpu_weight_gib,
                attention=args.attention,
            )
            max_pixels = args.max_pixels if args.max_pixels is not None else cfg.data.get('max_pixels', 200704)
            run_config['max_pixels'] = max_pixels
            write_json(run_meta_path, run_config)
            load_report['max_pixels'] = max_pixels
            write_json(pred_path.with_suffix('.load.json'), load_report)

            predictor = CoTProgressPredictor(
                model,
                processor,
                mode=args.mode,
                max_pixels=max_pixels,
                max_memory=args.max_memory,
                max_recent=args.max_recent,
                drop_threshold=args.drop_threshold,
                max_think_tokens=args.max_think_tokens,
                cache_ref_cot=args.cache_ref_cot,
                generate_explanation=args.generate_explanation,
                max_explanation_tokens=args.max_explanation_tokens,
            )

            torch.cuda.reset_peak_memory_stats()
            t_start = time.monotonic()
            pending_iter = iter(pending_rows)
            active: list[ActiveTrajectoryState] = []
            completed_now = 0
            frames_now = 0
            total_pending_frames = sum(int(r['num_frames']) for r in pending_rows)
            step_idx = 0
            op_counts = [0, 0, 0, 0]
            truncated_thoughts = 0

            def _refill_active() -> None:
                while len(active) < args.batch_size:
                    nxt = next(pending_iter, None)
                    if nxt is None:
                        break
                    ref_imgs, ref_prog, frames = load_trajectory_images(nxt, data_root=data_root)
                    active.append(
                        ActiveTrajectoryState(
                            row=nxt,
                            ref_images=ref_imgs,
                            ref_progress=ref_prog,
                            frames=frames,
                        )
                    )

            trace_ctx = trace_path.open('a') if not args.no_traces else None
            try:
                with pred_path.open('a') as pred_stream:
                    _refill_active()
                    while active:
                        step_results = predictor.predict_step_batch(active)
                        step_idx += 1
                        frames_now += len(step_results)
                        if args.log_every > 0 and (step_idx == 1 or step_idx % args.log_every == 0):
                            elapsed = max(1e-6, time.monotonic() - t_start)
                            fps = frames_now / elapsed
                            eta_min = (total_pending_frames - frames_now) / max(fps, 1e-6) / 60.0
                            peak_gib = torch.cuda.max_memory_allocated() / 2**30
                            print(
                                f'[cot_infer] Step {step_idx} | active={len(active)} | '
                                f'frames={frames_now}/{total_pending_frames} | '
                                f'{fps:.2f} frames/s | ETA {eta_min:.1f} min | peak_vram={peak_gib:.1f} GiB',
                                flush=True,
                            )
                        still_active: list[ActiveTrajectoryState] = []
                        for st, res in zip(active, step_results):
                            st.pred_progress.append(res['progress'])
                            st.memory_pool = res['new_pool']
                            st.recent_history = update_recent_history(
                                st.recent_history,
                                st.t,
                                st.frames[st.t],
                                res['progress'],
                                max_recent=args.max_recent,
                            )
                            keep_vision_ids = (
                                {id(img) for img in st.ref_images}
                                | {id(img) for _, img in st.memory_pool}
                                | {id(img) for _, img, _ in st.recent_history}
                            )
                            for vid in list(st.vision_cache.keys()):
                                if vid not in keep_vision_ids:
                                    del st.vision_cache[vid]
                            op_counts[res['memory_op']] += 1
                            if res['thought_truncated']:
                                truncated_thoughts += 1

                            trace_entry = {k: v for k, v in res.items() if k != 'new_pool'}
                            st.frame_traces.append(trace_entry)
                            st.t += 1

                            if st.t >= st.num_frames:
                                st.vision_cache.clear()
                                pred_row = prediction_row(info, st.row, st.pred_progress)
                                pred_stream.write(canonical(pred_row) + '\n')
                                pred_stream.flush()
                                if trace_ctx is not None:
                                    trace_row = dict(
                                        trajectory_id=st.trajectory_id,
                                        instruction=st.row['instruction'],
                                        num_frames=st.num_frames,
                                        mode=args.mode,
                                        reference_progress=st.ref_progress,
                                        progress=st.pred_progress,
                                        frames=st.frame_traces,
                                    )
                                    trace_ctx.write(canonical(trace_row) + '\n')
                                    trace_ctx.flush()
                                completed_now += 1
                                elapsed = max(1e-6, time.monotonic() - t_start)
                                mem_final = [idx for idx, _ in st.memory_pool]
                                print(
                                    f'[cot_infer] Done {len(done_ids) + completed_now}/{len(selected_rows)} '
                                    f'({st.trajectory_id}, T={st.num_frames}, p_end={st.pred_progress[-1]:.3f}, '
                                    f'mem_final={mem_final}) | {frames_now / elapsed:.2f} frames/s',
                                    flush=True,
                                )
                            else:
                                still_active.append(st)
                        active = still_active
                        _refill_active()
            finally:
                if trace_ctx is not None:
                    trace_ctx.close()

            elapsed = max(1e-6, time.monotonic() - t_start)
            runtime = dict(
                benchmark_id=info['benchmark_id'],
                mode=args.mode,
                newly_predicted_trajectories=completed_now,
                newly_predicted_frames=frames_now,
                total_completed_trajectories=len(done_ids) + completed_now,
                prediction_seconds=round(elapsed, 3),
                frames_per_second=round(frames_now / elapsed, 4),
                seconds_per_frame=round(elapsed / max(1, frames_now), 4),
                peak_cuda_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                memory_op_counts={MEMORY_OP_NAMES[i]: op_counts[i] for i in range(4)},
                truncated_thoughts=truncated_thoughts,
                batch_size=args.batch_size,
                cache_ref_cot=args.cache_ref_cot,
            )
            write_json(pred_path.with_suffix('.runtime.json'), runtime)
            print(f'[cot_infer] Runtime summary: {json.dumps(runtime, ensure_ascii=False)}', flush=True)
        else:
            print('[cot_infer] All selected trajectories already completed.', flush=True)

        all_saved = read_jsonl(pred_path)
        validate_predictions(info, all_rows, all_saved, allow_partial=True)
        print(f'[cot_infer] Validated {len(all_saved)}/{len(all_rows)} predictions in {pred_path}', flush=True)

        if args.score:
            allow_partial = args.allow_partial_score or (len(all_saved) != len(all_rows))
            report = score_predictions(
                args.benchmark,
                pred_path,
                out_dir,
                model_id=args.model_id,
                allow_partial=allow_partial,
            )
            print('[cot_infer] Evaluation metrics:', flush=True)
            print(json.dumps(report.get('metrics', report), ensure_ascii=False, indent=2), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Sequential CoT inference & OOD benchmark evaluation with memory pool and recent-2-frame tracking.'
    )
    parser.add_argument('--benchmark', type=Path, default=DEFAULT_OOD_BENCHMARK,
                        help='Frozen astra_order_bench/v1 directory (default: OOD 1101).')
    parser.add_argument('--checkpoint', type=Path,
                        help='Training checkpoint directory containing icl_config.yaml and lora_export/ or *.safetensors.')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output directory (or .jsonl predictions file path).')
    parser.add_argument('--model-id', default='icl_cot', help='Model identifier recorded in run/metrics JSON.')
    parser.add_argument('--base-model', type=Path, help='Optional override for frozen base model path.')
    parser.add_argument('--data-root', type=Path, help='Optional data root for legacy fixtures without image_paths.')

    parser.add_argument('--mode', choices=['thinking', 'fast'], default='thinking',
                        help='thinking: generate <think>...</think> CoT then score heads; fast: direct single-pass head scoring.')
    parser.add_argument('--dtype', choices=['bf16', 'fp32'], default='bf16',
                        help='Parameter dtype on GPU (bf16 recommended for fast generation; fp32 uses BF16 autocast).')
    parser.add_argument('--attention', choices=['auto', 'sdpa', 'flash_attention_2', 'flash_attention_4', 'eager'],
                        default='auto',
                        help='Attention backend override (default auto: maps flash_attention_4 checkpoints to sdpa for safe decoding).')
    parser.add_argument('--merge-lora', action=argparse.BooleanOptionalAction, default=True,
                        help='Merge LoRA weights into backbone before generation (faster decoding).')
    parser.add_argument('--device-map', choices=['single', 'auto'], default='single')
    parser.add_argument('--max-gpu-weight-gib', type=float, default=32.0)

    parser.add_argument('--batch-size', type=int, default=8,
                        help='Number of trajectories stepped concurrently in lockstep.')
    parser.add_argument('--max-memory', type=int, default=4,
                        help='Maximum number of frames maintained in the trajectory memory pool.')
    parser.add_argument('--max-recent', type=int, default=2,
                        help='Number of most recent frames [t-2, t-1] passed with predicted relative progress.')
    parser.add_argument('--drop-threshold', type=float, default=0.5,
                        help='Sigmoid threshold on memory_drop_scorer for replace/remove ops.')
    parser.add_argument('--max-think-tokens', type=int, default=1024,
                        help='Maximum new tokens generated inside <think>...</think>.')
    parser.add_argument('--max-pixels', type=int, default=None,
                        help='Override max_pixels from checkpoint icl_config.yaml.')
    parser.add_argument('--cache-ref-cot', action=argparse.BooleanOptionalAction, default=True,
                        help='In thinking mode, reuse frame-0 [Reference Keyframes] CoT prefix on frames 1..T-1 (default: True; pass --no-cache-ref-cot to disable).')
    parser.add_argument('--generate-explanation', action='store_true',
                        help='Also autoregressively generate the Explanation text into traces.jsonl.')
    parser.add_argument('--max-explanation-tokens', type=int, default=192)
    parser.add_argument('--no-traces', action='store_true', help='Disable writing per-frame traces.jsonl.')
    parser.add_argument('--log-every', type=int, default=8,
                        help='Print step-level throughput/ETA every N batch steps (0 disables).')

    parser.add_argument('--subset', help='Filter by evaluation_subset (e.g. legacy502, half259, robofac340).')
    parser.add_argument('--trajectory-ids', help='Comma-separated trajectory IDs to evaluate.')
    parser.add_argument('--limit', type=int, help='Evaluate only the first N selected trajectories.')
    parser.add_argument('--num-shards', type=int, default=1, help='Total shards for multi-GPU parallel runs.')
    parser.add_argument('--shard-id', type=int, default=0, help='0-based shard index.')
    parser.add_argument('--resume', action='store_true', help='Resume from existing predictions.jsonl.')
    parser.add_argument('--dry-run', action='store_true', help='Print resolved run configuration and exit.')

    parser.add_argument('--score', action='store_true', help='Compute OOD metrics after inference/merging.')
    parser.add_argument('--score-only', action='store_true', help='Only score existing predictions without inference.')
    parser.add_argument('--allow-partial-score', action='store_true',
                        help='Allow scoring a partial predictions file with --score-only.')
    parser.add_argument('--merge-from', type=Path, nargs='+',
                        help='Merge shard prediction JSONL files into --output (optionally with --score).')
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_inference(args)


if __name__ == '__main__':
    main()
