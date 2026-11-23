"""Standalone model loader and attention/attribution controller for Yuheng ICL models."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from accelerate import init_empty_weights
from omegaconf import OmegaConf
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
from transformers import AutoConfig, AutoProcessor, Qwen3VLModel, Qwen3_5Model
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from robometer.icl_progress.lora import attach_lora, audit_lora, load_adapter_head
from robometer.icl_progress.model import ICLProgressModel
from robometer.utils.qwen_kernels import configure_qwen_linear_attention

from .data import SampleTokenSpans


ROBOMETER_SLOW_LOGS = Path('/mnt_slow/liuzihao/project/robometer-slow/logs')

MODEL_SPECS: Dict[str, Dict[str, str]] = {
    'yuheng_4b': {
        'kind': '4b_ckpt',
        'checkpoint': str(ROBOMETER_SLOW_LOGS / 'icl_4b_astralabel_001/checkpoint-3000'),
        'label': 'Yuheng-4B (Semantic ICL)',
    },
    'temporal_4b': {
        'kind': '4b_ckpt',
        'checkpoint': str(ROBOMETER_SLOW_LOGS / 'icl_4b_001/checkpoint-3000'),
        'label': 'Temporal-ICL-4B',
    },
    'base_4b': {
        'kind': '4b_base_with_yuheng_head',
        'base_model': '/mnt/base_model/Qwen3-VL-4B-Instruct',
        'head_checkpoint': str(ROBOMETER_SLOW_LOGS / 'icl_4b_astralabel_001/checkpoint-3000'),
        'label': 'Base Qwen3-VL-4B (+Yuheng Head)',
    },
    'yuheng_27b': {
        'kind': '27b_lora_ckpt',
        'checkpoint': str(ROBOMETER_SLOW_LOGS / 'icl_27b_lora_astralabel_001/checkpoint-1500'),
        'label': 'Yuheng-27B (Semantic ICL LoRA)',
    },
    'temporal_27b': {
        'kind': '27b_lora_ckpt',
        'checkpoint': str(ROBOMETER_SLOW_LOGS / 'icl_27b_lora_4gpu_001/checkpoint-1000'),
        'label': 'Temporal-ICL-27B (LoRA)',
    },
    'base_27b': {
        'kind': '27b_base_disable_lora',
        'checkpoint': str(ROBOMETER_SLOW_LOGS / 'icl_27b_lora_astralabel_001/checkpoint-1500'),
        'label': 'Base Qwen3.8-27B (LoRA Disabled, +Yuheng Head)',
    },
}


# Active controller used by the registered HuggingFace attention function during forward passes.
_ACTIVE_CONTROLLER: Optional['MechInterpController'] = None


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def mech_interp_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Exact post-RoPE/post-QKNorm causal attention with span mass capture and knockout masking."""
    ctrl = _ACTIVE_CONTROLLER
    key_states = _repeat_kv(key, module.num_key_value_groups)
    value_states = _repeat_kv(value, module.num_key_value_groups)

    bsz, num_heads, q_len, _ = query.shape
    k_len = key_states.shape[2]

    # Compute logits in float32 for numerical stability and exact matching with SDPA/eager.
    attn_scores = (torch.matmul(query, key_states.transpose(2, 3)) * scaling).float()

    # Enforce strict causal mask (future tokens j > i are always masked).
    if q_len == k_len:
        causal_future = torch.triu(
            torch.ones((q_len, k_len), dtype=torch.bool, device=query.device), diagonal=1
        )
        attn_scores = attn_scores.masked_fill(causal_future[None, None, :, :], float('-inf'))
    elif attention_mask is not None:
        attn_scores = attn_scores + attention_mask.float()

    # Apply 2D padding mask on keys if present (right-padded sequences).
    if ctrl is not None and ctrl.current_2d_mask is not None:
        valid_keys = ctrl.current_2d_mask.to(device=query.device, dtype=torch.bool)
        # Only mask invalid key columns j >= valid_len for valid query rows; for padded rows j == i stays valid via causal mask if unmasked, so keep diagonal safe:
        invalid_cols = ~valid_keys[:, None, None, :]
        diag_eye = torch.eye(q_len, k_len, dtype=torch.bool, device=query.device)[None, None, :, :]
        attn_scores = attn_scores.masked_fill(invalid_cols & (~diag_eye), float('-inf'))

    # Apply custom knockout mask (True = block attention from query_row to ref_col).
    layer_idx = int(getattr(module, 'layer_idx', -1))
    if ctrl is not None and ctrl.knockout_mask is not None:
        if ctrl.knockout_layers is None or layer_idx in ctrl.knockout_layers:
            attn_scores = attn_scores.masked_fill(ctrl.knockout_mask[:, None, :, :], float('-inf'))

    attn_weights = torch.softmax(attn_scores, dim=-1, dtype=torch.float32)
    if dropout > 0.0 and module.training:
        attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=True)

    # Record per-reference attention mass summaries directly on GPU in compact (B, H, K) tensors.
    if ctrl is not None and ctrl.capture_attention and ctrl.current_spans is not None:
        spans = ctrl.current_spans
        num_refs = spans[0].num_refs
        hop1_vis = torch.zeros((bsz, num_heads, num_refs), dtype=torch.float32, device=query.device)
        hop2_full = torch.zeros((bsz, num_heads, num_refs), dtype=torch.float32, device=query.device)
        hop2_vis = torch.zeros((bsz, num_heads, num_refs), dtype=torch.float32, device=query.device)
        hop2_anc = torch.zeros((bsz, num_heads, num_refs), dtype=torch.float32, device=query.device)
        hop2_txt = torch.zeros((bsz, num_heads, num_refs), dtype=torch.float32, device=query.device)

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            probs_detached = attn_weights.detach().float()
            for b, sp in enumerate(spans):
                qv0, qv1 = sp.query_vision_span
                qpos = sp.query_pos
                pb = probs_detached[b]  # (H, L, L)
                q_vis_rows = pb[:, qv0:qv1, :]  # (H, N_qvis, L)
                q_pos_row = pb[:, qpos, :]      # (H, L)
                for i in range(num_refs):
                    rv0, rv1 = sp.ref_vision_spans[i]
                    rf0, rf1 = sp.ref_full_spans[i]
                    rp0, rp1 = sp.ref_prefix_spans[i]
                    ranc = sp.ref_anchor_positions[i]
                    hop1_vis[b, :, i] = q_vis_rows[:, :, rv0:rv1].sum(dim=-1).mean(dim=-1)
                    hop2_full[b, :, i] = q_pos_row[:, rf0:rf1].sum(dim=-1)
                    hop2_vis[b, :, i] = q_pos_row[:, rv0:rv1].sum(dim=-1)
                    hop2_anc[b, :, i] = q_pos_row[:, ranc]
                    hop2_txt[b, :, i] = q_pos_row[:, rp0:rp1].sum(dim=-1)

        ctrl.captured_attention[layer_idx] = {
            'hop1_vis_to_ref_vis': hop1_vis.cpu(),
            'hop2_qry_to_ref_full': hop2_full.cpu(),
            'hop2_qry_to_ref_vis': hop2_vis.cpu(),
            'hop2_qry_to_ref_anc': hop2_anc.cpu(),
            'hop2_qry_to_ref_txt': hop2_txt.cpu(),
        }

    # Optional Stage 3 semantic region-level patch attention capture on GPU.
    if (
        ctrl is not None
        and ctrl.capture_region_attention
        and ctrl.current_spans is not None
        and ctrl.current_query_reg_weights is not None
        and ctrl.current_ref_reg_weights is not None
    ):
        spans = ctrl.current_spans
        q_rw = ctrl.current_query_reg_weights.to(device=query.device, dtype=torch.float32)  # (B, N_q, C)
        r_rw = ctrl.current_ref_reg_weights.to(device=query.device, dtype=torch.float32)    # (B, K, N_r, C)
        num_refs = r_rw.shape[1]
        num_reg = q_rw.shape[-1]
        hop1_reg = torch.zeros((bsz, num_heads, num_refs, num_reg, num_reg), dtype=torch.float32, device=query.device)
        hop2_rreg = torch.zeros((bsz, num_heads, num_refs, num_reg), dtype=torch.float32, device=query.device)
        hop2_qreg = torch.zeros((bsz, num_heads, num_reg), dtype=torch.float32, device=query.device)

        with torch.no_grad():
            probs_detached = attn_weights.detach()
            sp0 = spans[0]
            nr0 = (sp0.ref_vision_spans[0][1] - sp0.ref_vision_spans[0][0]) if num_refs > 0 else 0
            uniform_spans = (
                bsz > 1
                and all(
                    sp.query_vision_span == sp0.query_vision_span
                    and sp.query_pos == sp0.query_pos
                    and sp.ref_vision_spans == sp0.ref_vision_spans
                    for sp in spans
                )
                and all((rv1 - rv0) == nr0 for (rv0, rv1) in sp0.ref_vision_spans)
            )
            if uniform_spans:
                qv0, qv1 = sp0.query_vision_span
                qpos = sp0.query_pos
                q_vis_rows = probs_detached[:, :, qv0:qv1, :]  # (B, H, N_q, L)
                q_pos_rows = probs_detached[:, :, qpos, :]      # (B, H, L)
                hop2_qreg = torch.einsum("bhq,bqc->bhc", q_pos_rows[:, :, qv0:qv1], q_rw)
                if num_refs > 0:
                    sub_qr = torch.stack([q_vis_rows[:, :, :, rv0:rv1] for (rv0, rv1) in sp0.ref_vision_spans], dim=2)
                    sub_pr = torch.stack([q_pos_rows[:, :, rv0:rv1] for (rv0, rv1) in sp0.ref_vision_spans], dim=2)
                    hop1_reg = torch.einsum("bhkqr,bqc,bkrd->bhkcd", sub_qr, q_rw, r_rw)
                    hop2_rreg = torch.einsum("bhkr,bkrc->bhkc", sub_pr, r_rw)
            else:
                for b, sp in enumerate(spans):
                    qv0, qv1 = sp.query_vision_span
                    qpos = sp.query_pos
                    pb = probs_detached[b]
                    q_vis_rows = pb[:, qv0:qv1, :]
                    q_pos_row = pb[:, qpos, :]
                    qb_w = q_rw[b]
                    hop2_qreg[b] = torch.matmul(q_pos_row[:, qv0:qv1], qb_w)
                    for i in range(num_refs):
                        rv0, rv1 = sp.ref_vision_spans[i]
                        rb_w = r_rw[b, i]
                        sub_qr = q_vis_rows[:, :, rv0:rv1]
                        hop1_reg[b, :, i] = torch.einsum("hqr,qc,rd->hcd", sub_qr, qb_w, rb_w)
                        hop2_rreg[b, :, i] = torch.matmul(q_pos_row[:, rv0:rv1], rb_w)

        extra_task = {}
        if ctrl.current_task_text_spans is not None:
            qpos_t = torch.zeros((bsz, num_heads), dtype=torch.float32, device=query.device)
            qreg_t = torch.zeros((bsz, num_heads, num_reg), dtype=torch.float32, device=query.device)
            rreg_t = torch.zeros((bsz, num_heads, num_reg), dtype=torch.float32, device=query.device)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                ts0_first, ts1_first = ctrl.current_task_text_spans[0]
                uniform_ts = uniform_spans and all(ts == (ts0_first, ts1_first) for ts in ctrl.current_task_text_spans)
                if uniform_ts and ts1_first > ts0_first:
                    qv0, qv1 = sp0.query_vision_span
                    qpos = sp0.query_pos
                    qpos_t = probs_detached[:, :, qpos, ts0_first:ts1_first].sum(dim=-1)
                    qb_norm = q_rw / q_rw.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    qv_task = probs_detached[:, :, qv0:qv1, ts0_first:ts1_first].sum(dim=-1)
                    qreg_t = torch.einsum("bhq,bqc->bhc", qv_task, qb_norm)
                    if num_refs > 0:
                        rb_norm = r_rw / r_rw.sum(dim=2, keepdim=True).clamp_min(1e-6)
                        rv_task = torch.stack(
                            [probs_detached[:, :, rv0:rv1, ts0_first:ts1_first].sum(dim=-1) for (rv0, rv1) in sp0.ref_vision_spans],
                            dim=2,
                        )
                        rreg_t = torch.einsum("bhkr,bkrc->bhc", rv_task, rb_norm) / max(1, num_refs)
                else:
                    for b, sp in enumerate(spans):
                        ts0, ts1 = ctrl.current_task_text_spans[b]
                        if ts1 > ts0:
                            qv0, qv1 = sp.query_vision_span
                            qpos = sp.query_pos
                            pb = probs_detached[b]
                            qpos_t[b] = pb[:, qpos, ts0:ts1].sum(dim=-1)
                            qb_w = q_rw[b]
                            qb_norm = qb_w / qb_w.sum(dim=0, keepdim=True).clamp_min(1e-6)
                            qv_task = pb[:, qv0:qv1, ts0:ts1].sum(dim=-1)
                            qreg_t[b] = torch.matmul(qv_task, qb_norm)
                            acc_r = torch.zeros((num_heads, num_reg), dtype=torch.float32, device=query.device)
                            for i in range(num_refs):
                                rv0, rv1 = sp.ref_vision_spans[i]
                                rb_w = r_rw[b, i]
                                rb_norm = rb_w / rb_w.sum(dim=0, keepdim=True).clamp_min(1e-6)
                                rv_task = pb[:, rv0:rv1, ts0:ts1].sum(dim=-1)
                                acc_r += torch.matmul(rv_task, rb_norm)
                            rreg_t[b] = acc_r / max(1, num_refs)
            extra_task = {
                "qpos_to_task_text": qpos_t.float().cpu(),
                "qreg_per_patch_to_task_text": qreg_t.float().cpu(),
                "rreg_per_patch_to_task_text": rreg_t.float().cpu(),
            }

        ctrl.captured_region_attention[layer_idx] = {
            "hop1_qreg_to_rreg_per_ref": hop1_reg.float().cpu(),
            "hop2_qpos_to_rreg_per_ref": hop2_rreg.float().cpu(),
            "hop2_qpos_to_qreg": hop2_qreg.float().cpu(),
            **extra_task,
        }

    attn_output = torch.matmul(attn_weights.to(query.dtype), value_states)  # (B, H, L, head_dim)

    # Optional head-level query-row ablation (leaves reference anchor representations untouched).
    if ctrl is not None and ctrl.ablated_heads and ctrl.current_spans is not None:
        heads_here = [h for (l, h) in ctrl.ablated_heads if l == layer_idx]
        if heads_here:
            attn_output = attn_output.clone()
            for b, sp in enumerate(ctrl.current_spans):
                qa0, qa1 = sp.query_all_span
                attn_output[b, heads_here, qa0:qa1, :] = 0

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


if 'mech_interp' not in ALL_ATTENTION_FUNCTIONS:
    ALL_ATTENTION_FUNCTIONS.register('mech_interp', mech_interp_attention_forward)


@dataclass
class MechInterpController:
    model: ICLProgressModel
    full_attn_layer_indices: List[int]
    num_heads: int
    head_dim: int
    is_peft_lora: bool = False

    # Per-pass runtime configuration
    current_spans: Optional[List[SampleTokenSpans]] = None
    current_2d_mask: Optional[torch.Tensor] = None
    capture_attention: bool = False
    capture_region_attention: bool = False
    current_query_reg_weights: Optional[torch.Tensor] = None
    current_ref_reg_weights: Optional[torch.Tensor] = None
    current_task_text_spans: Optional[List[Tuple[int, int]]] = None
    capture_layer_states: bool = False
    capture_writer_grad: bool = False
    capture_projections: bool = False
    knockout_mask: Optional[torch.Tensor] = None
    knockout_layers: Optional[Set[int]] = None
    ablated_heads: Set[Tuple[int, int]] = field(default_factory=set)

    # Outputs populated during forward
    captured_attention: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    captured_region_attention: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)
    captured_layer_states: Dict[str, Dict[str, torch.Tensor]] = field(default_factory=dict)
    captured_oproj_inputs: Dict[int, torch.Tensor] = field(default_factory=dict)
    captured_head_features: Dict[str, torch.Tensor] = field(default_factory=dict)
    _hooks: List[torch.utils.hooks.RemovableHandle] = field(default_factory=list)

    def _language_model(self) -> nn.Module:
        bb = self.model.backbone
        if hasattr(bb, 'base_model') and hasattr(bb.base_model, 'model'):
            return bb.base_model.model.language_model
        return bb.language_model

    def set_attention_backend(self, impl: str) -> None:
        lm = self._language_model()
        lm.config._attn_implementation = impl
        for l_idx in self.full_attn_layer_indices:
            attn = lm.layers[l_idx].self_attn
            attn.config._attn_implementation = impl

    def attach_hooks(self) -> None:
        self.remove_hooks()
        self.model.requires_grad_(False)
        lm = self._language_model()

        def _embed_hook(mod, args, out):
            if self.capture_writer_grad and isinstance(out, torch.Tensor) and not out.requires_grad:
                return out.requires_grad_(True)
            return out

        self._hooks.append(lm.embed_tokens.register_forward_hook(_embed_hook))
        for l_idx in self.full_attn_layer_indices:
            o_proj = lm.layers[l_idx].self_attn.o_proj

            def _make_pre_hook(layer_id: int):
                def _pre_hook(mod, args):
                    if self.capture_writer_grad and args:
                        x = args[0]
                        if x.requires_grad:
                            x.retain_grad()
                            self.captured_oproj_inputs[layer_id] = x
                return _pre_hook

            self._hooks.append(o_proj.register_forward_pre_hook(_make_pre_hook(l_idx)))

        def _anc_hook(mod, args, out):
            if self.capture_projections:
                self.captured_head_features['anchor_proj'] = out.detach().float().cpu()

        def _qry_hook(mod, args, out):
            if self.capture_projections or self.capture_layer_states:
                t_cpu = out.detach().float().cpu()
                if self.capture_projections:
                    self.captured_head_features['query_proj'] = t_cpu
                if self.capture_layer_states:
                    self.captured_layer_states.setdefault('qpos', {})['query_proj'] = t_cpu

        def _extract_span_vecs(hidden: torch.Tensor, site_name: str) -> None:
            if not self.capture_layer_states or self.current_spans is None:
                return
            bsz = len(self.current_spans)
            d = hidden.shape[-1]
            qpos_vecs = torch.empty((bsz, d), dtype=torch.float32)
            qvis_vecs = torch.empty((bsz, d), dtype=torch.float32)
            with torch.no_grad():
                h_det = hidden.detach()
                for b, sp in enumerate(self.current_spans):
                    qv0, qv1 = sp.query_vision_span
                    qpos_vecs[b] = h_det[b, sp.query_pos].float().cpu()
                    qvis_vecs[b] = h_det[b, qv0:qv1].float().mean(dim=0).cpu()
            self.captured_layer_states.setdefault('qpos', {})[site_name] = qpos_vecs
            self.captured_layer_states.setdefault('qvis_mean', {})[site_name] = qvis_vecs

        def _l0_pre_hook(mod, args):
            if self.capture_layer_states and args and isinstance(args[0], torch.Tensor):
                _extract_span_vecs(args[0], 'input_embed')

        self._hooks.append(lm.layers[0].register_forward_pre_hook(_l0_pre_hook))

        for all_l_idx, layer_mod in enumerate(lm.layers):
            def _make_layer_hook(idx: int):
                site = f'layer_{idx:02d}'
                def _l_hook(mod, args, out):
                    if self.capture_layer_states:
                        h = out[0] if isinstance(out, tuple) else out
                        _extract_span_vecs(h, site)
                return _l_hook
            self._hooks.append(layer_mod.register_forward_hook(_make_layer_hook(all_l_idx)))

        def _norm_hook(mod, args, out):
            if self.capture_layer_states:
                h = out[0] if isinstance(out, tuple) else out
                _extract_span_vecs(h, 'final_norm')

        self._hooks.append(lm.norm.register_forward_hook(_norm_hook))
        self._hooks.append(self.model.anchor_projection.register_forward_hook(_anc_hook))
        self._hooks.append(self.model.query_projection.register_forward_hook(_qry_hook))

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def clear_buffers(self) -> None:
        self.captured_attention.clear()
        self.captured_region_attention.clear()
        self.captured_layer_states.clear()
        self.captured_oproj_inputs.clear()
        self.captured_head_features.clear()

    @contextmanager
    def session(
        self,
        spans: Optional[List[SampleTokenSpans]] = None,
        attention_mask_2d: Optional[torch.Tensor] = None,
        capture_attention: bool = False,
        capture_region_attention: bool = False,
        query_reg_weights: Optional[torch.Tensor] = None,
        ref_reg_weights: Optional[torch.Tensor] = None,
        task_text_spans: Optional[List[Tuple[int, int]]] = None,
        capture_layer_states: bool = False,
        capture_writer_grad: bool = False,
        capture_projections: bool = False,
        use_custom_attn_backend: Optional[bool] = None,
        knockout_mask: Optional[torch.Tensor] = None,
        knockout_layers: Optional[Set[int]] = None,
        ablated_heads: Optional[Set[Tuple[int, int]]] = None,
        disable_lora: bool = False,
    ):
        global _ACTIVE_CONTROLLER
        prev_ctrl = _ACTIVE_CONTROLLER
        _ACTIVE_CONTROLLER = self
        self.clear_buffers()
        self.current_spans = spans
        self.current_2d_mask = attention_mask_2d
        self.capture_attention = capture_attention
        self.capture_region_attention = capture_region_attention
        self.current_query_reg_weights = query_reg_weights
        self.current_ref_reg_weights = ref_reg_weights
        self.current_task_text_spans = task_text_spans
        self.capture_layer_states = capture_layer_states
        self.capture_writer_grad = capture_writer_grad
        self.capture_projections = capture_projections
        self.knockout_mask = knockout_mask
        self.knockout_layers = knockout_layers
        self.ablated_heads = set(ablated_heads) if ablated_heads else set()
        need_custom = (
            use_custom_attn_backend
            if use_custom_attn_backend is not None
            else bool(
                capture_attention
                or capture_region_attention
                or knockout_mask is not None
                or ablated_heads
                or capture_writer_grad
            )
        )
        if need_custom:
            self.set_attention_backend('mech_interp')
        try:
            if disable_lora and self.is_peft_lora:
                with self.model.backbone.disable_adapter():
                    yield self
            else:
                yield self
        finally:
            if need_custom:
                self.set_attention_backend('sdpa')
            self.current_spans = None
            self.current_2d_mask = None
            self.capture_attention = False
            self.capture_region_attention = False
            self.current_query_reg_weights = None
            self.current_ref_reg_weights = None
            self.current_task_text_spans = None
            self.capture_layer_states = False
            self.capture_writer_grad = False
            self.capture_projections = False
            self.knockout_mask = None
            self.knockout_layers = None
            self.ablated_heads.clear()
            _ACTIVE_CONTROLLER = prev_ctrl

    def compute_writer_attributions(self, spans: List[SampleTokenSpans]) -> Dict[str, torch.Tensor]:
        """Extract first-order <grad, o_proj_input> per (sample, layer_pos, head).

        Returns tensors of shape (B, num_full_layers, num_heads) for:
          - 'writer_readout_pos': attribution at t = query_pos
          - 'writer_query_span': attribution summed across t in query_all_span
        """
        bsz = len(spans)
        n_layers = len(self.full_attn_layer_indices)
        out_readout = torch.zeros((bsz, n_layers, self.num_heads), dtype=torch.float32)
        out_qspan = torch.zeros((bsz, n_layers, self.num_heads), dtype=torch.float32)

        for li, l_idx in enumerate(self.full_attn_layer_indices):
            x = self.captured_oproj_inputs.get(l_idx)
            if x is None or x.grad is None:
                raise RuntimeError(f'Missing retained gradient for layer {l_idx} o_proj input')
            # Elementwise grad * activation in float32, reshaped to (B, L, H, D)
            contrib = (x.detach().float() * x.grad.detach().float()).view(
                bsz, x.shape[1], self.num_heads, self.head_dim
            ).sum(dim=-1)  # (B, L, H)
            for b, sp in enumerate(spans):
                qa0, qa1 = sp.query_all_span
                out_readout[b, li] = contrib[b, sp.query_pos].cpu()
                out_qspan[b, li] = contrib[b, qa0:qa1].sum(dim=0).cpu()
        self.captured_oproj_inputs.clear()
        return {
            'writer_readout_pos': out_readout,
            'writer_query_span': out_qspan,
        }


def build_knockout_mask(
    spans: Sequence[SampleTokenSpans],
    blocked_refs_per_sample: Sequence[Iterable[int]],
    device: torch.device,
) -> torch.Tensor:
    """Build (B, L, L) bool mask where True blocks attention from query_all_span to blocked ref_full_spans."""
    bsz = len(spans)
    seq_len = spans[0].seq_len
    mask = torch.zeros((bsz, seq_len, seq_len), dtype=torch.bool, device=device)
    for b, (sp, blocked) in enumerate(zip(spans, blocked_refs_per_sample)):
        qa0, qa1 = sp.query_all_span
        for r_idx in blocked:
            rf0, rf1 = sp.ref_full_spans[r_idx]
            mask[b, qa0:qa1, rf0:rf1] = True
    return mask


def _inspect_backbone_attention_geometry(backbone: nn.Module) -> Tuple[List[int], int, int]:
    bb = backbone.base_model.model if (hasattr(backbone, 'base_model') and hasattr(backbone.base_model, 'model')) else backbone
    tc = bb.config.text_config
    num_layers = int(tc.num_hidden_layers)
    layer_types = getattr(tc, 'layer_types', None) or ['full_attention'] * num_layers
    full_indices = [i for i, t in enumerate(layer_types) if t == 'full_attention']
    num_heads = int(tc.num_attention_heads)
    head_dim = int(getattr(tc, 'head_dim', tc.hidden_size // num_heads))
    return full_indices, num_heads, head_dim


def _load_4b_checkpoint(checkpoint: Path, device: str) -> Tuple[ICLProgressModel, AutoProcessor, OmegaConf, dict]:
    cfg = OmegaConf.load(checkpoint / 'icl_config.yaml')
    state = json.loads((checkpoint / 'icl_state.json').read_text())
    config = AutoConfig.from_pretrained(cfg.model.path, local_files_only=True)
    config._attn_implementation = 'sdpa'
    config.use_cache = config.text_config.use_cache = False
    with init_empty_weights():
        backbone = Qwen3VLModel(config)
        model = ICLProgressModel(backbone, cfg.model.head_dim)
    weights = load_file(str(checkpoint / 'model.safetensors'), device='cpu')
    res = model.load_state_dict(weights, strict=True, assign=True)
    if any(t.is_meta for t in list(model.parameters()) + list(model.buffers())):
        raise ValueError('Unmaterialized meta tensors remain after load_state_dict(assign=True)')
    del weights
    if hasattr(model.backbone, 'gradient_checkpointing_disable'):
        model.backbone.gradient_checkpointing_disable()
    model.eval()
    model.to(device)
    processor = AutoProcessor.from_pretrained(checkpoint / 'processor', local_files_only=True)
    return model, processor, cfg, {'checkpoint': str(checkpoint), 'state': state, 'load_result': str(res)}


def _load_4b_base_with_head(base_path: Path, head_ckpt: Path, device: str) -> Tuple[ICLProgressModel, AutoProcessor, OmegaConf, dict]:
    cfg = OmegaConf.load(head_ckpt / 'icl_config.yaml')
    backbone = Qwen3VLModel.from_pretrained(
        str(base_path),
        torch_dtype=torch.float32,
        attn_implementation='sdpa',
        local_files_only=True,
    )
    backbone.config.use_cache = backbone.config.text_config.use_cache = False
    if hasattr(backbone, 'gradient_checkpointing_disable'):
        backbone.gradient_checkpointing_disable()
    model = ICLProgressModel(backbone, cfg.model.head_dim)
    head_tensors = {}
    with safe_open(str(head_ckpt / 'model.safetensors'), framework='pt', device='cpu') as f:
        for k in f.keys():
            if k.startswith(('anchor_projection.', 'query_projection.', 'scorer.')):
                head_tensors[k] = f.get_tensor(k)
    res = model.load_state_dict(head_tensors, strict=False)
    if res.unexpected_keys:
        raise ValueError(f'Unexpected head keys: {res.unexpected_keys}')
    model.eval()
    model.to(device)
    processor = AutoProcessor.from_pretrained(head_ckpt / 'processor', local_files_only=True)
    return model, processor, cfg, {'base_model': str(base_path), 'head_from': str(head_ckpt), 'head_keys': len(head_tensors)}


def _load_27b_lora_checkpoint(checkpoint: Path, device: str) -> Tuple[ICLProgressModel, AutoProcessor, OmegaConf, dict]:
    cfg = OmegaConf.load(checkpoint / 'icl_config.yaml')
    state = json.loads((checkpoint / 'icl_state.json').read_text())
    export_dir = checkpoint / 'lora_export'
    base_path = Path(cfg.model.path)
    config = AutoConfig.from_pretrained(str(base_path), local_files_only=True)
    config._attn_implementation = 'sdpa'
    config.use_cache = config.text_config.use_cache = False

    # Load Qwen3.5 backbone via robometer's standard loader (handles Qwen3.5 key remapping + FLA linear attention)
    from types import SimpleNamespace
    from robometer.utils.setup_utils import _load_base_model_standard
    m_cfg = SimpleNamespace(
        base_model_id=str(base_path),
        trust_remote_code=False,
        linear_attention_backend=cfg.model.linear_attention,
        experts_implementation=None,
    )
    backbone = _load_base_model_standard(
        m_cfg, torch.float32, {'attn_implementation': 'sdpa', 'local_files_only': True}, None
    )
    backbone.config.use_cache = backbone.config.text_config.use_cache = False
    backbone.visual.requires_grad_(False)
    backbone = attach_lora(backbone, cfg.model.lora)
    if hasattr(backbone, 'gradient_checkpointing_disable'):
        backbone.gradient_checkpointing_disable()
    model = ICLProgressModel(backbone, cfg.model.head_dim)
    audit_info = audit_lora(model)
    load_adapter_head(model, export_dir)
    model.eval()
    model.to(device)
    processor = AutoProcessor.from_pretrained(checkpoint / 'processor', local_files_only=True)
    return model, processor, cfg, {'checkpoint': str(checkpoint), 'state': state, 'lora_audit': audit_info}


def load_mech_model(
    model_key_or_path: str,
    device: str = 'cuda:0',
) -> Tuple[ICLProgressModel, AutoProcessor, OmegaConf, MechInterpController, dict]:
    """Load any supported 4B / 27B / Base / Temporal-ICL model with MechInterpController attached."""
    spec = MODEL_SPECS.get(model_key_or_path)
    is_peft_lora = False
    default_disable_lora = False

    if spec is not None:
        kind = spec['kind']
        if kind == '4b_ckpt':
            model, processor, cfg, report = _load_4b_checkpoint(Path(spec['checkpoint']), device)
        elif kind == '4b_base_with_yuheng_head':
            model, processor, cfg, report = _load_4b_base_with_head(
                Path(spec['base_model']), Path(spec['head_checkpoint']), device
            )
        elif kind in ('27b_lora_ckpt', '27b_base_disable_lora'):
            model, processor, cfg, report = _load_27b_lora_checkpoint(Path(spec['checkpoint']), device)
            is_peft_lora = True
            default_disable_lora = (kind == '27b_base_disable_lora')
        else:
            raise ValueError(f'Unknown model kind: {kind}')
        report['label'] = spec['label']
        report['default_disable_lora'] = default_disable_lora
    else:
        ckpt = Path(model_key_or_path).resolve()
        cfg = OmegaConf.load(ckpt / 'icl_config.yaml')
        if cfg.model.name == '27b_lora':
            model, processor, cfg, report = _load_27b_lora_checkpoint(ckpt, device)
            is_peft_lora = True
        else:
            model, processor, cfg, report = _load_4b_checkpoint(ckpt, device)
        report['label'] = ckpt.name
        report['default_disable_lora'] = False

    full_indices, num_heads, head_dim = _inspect_backbone_attention_geometry(model.backbone)
    ctrl = MechInterpController(
        model=model,
        full_attn_layer_indices=full_indices,
        num_heads=num_heads,
        head_dim=head_dim,
        is_peft_lora=is_peft_lora,
    )
    ctrl.attach_hooks()
    return model, processor, cfg, ctrl, report


def verify_sdpa_equivalence(
    model: ICLProgressModel,
    ctrl: MechInterpController,
    batch_inputs: Dict[str, torch.Tensor],
    spans: List[SampleTokenSpans],
    num_refs: int,
    ref_progress: Sequence[float],
    disable_lora: bool = False,
) -> Dict[str, float]:
    """Assert that custom mech_interp attention forward matches native SDPA to numerical precision."""
    device = next(model.parameters()).device
    gpu_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
    scale = torch.tensor(ref_progress, dtype=torch.float32, device=device)

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        if disable_lora and ctrl.is_peft_lora:
            with model.backbone.disable_adapter():
                logits_sdpa = model(**gpu_inputs)['logits'].float()
        else:
            logits_sdpa = model(**gpu_inputs)['logits'].float()
        probs_sdpa = logits_sdpa.softmax(dim=-1)
        prog_sdpa = (probs_sdpa[:, :num_refs] * scale).sum(dim=-1)

    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        with ctrl.session(
            spans=spans,
            attention_mask_2d=gpu_inputs['attention_mask'],
            capture_attention=True,
            disable_lora=disable_lora,
        ):
            logits_mi = model(**gpu_inputs)['logits'].float()
        probs_mi = logits_mi.softmax(dim=-1)
        prog_mi = (probs_mi[:, :num_refs] * scale).sum(dim=-1)

    max_logit_diff = float((logits_sdpa[:, :num_refs] - logits_mi[:, :num_refs]).abs().max().item())
    max_prog_diff = float((prog_sdpa - prog_mi).abs().max().item())
    if not math.isfinite(max_logit_diff) or max_logit_diff > 0.25 or max_prog_diff > 3e-2:
        raise AssertionError(
            f'SDPA vs mech_interp mismatch too large: max_logit_diff={max_logit_diff}, max_prog_diff={max_prog_diff}'
        )
    return {
        'max_abs_logit_diff': max_logit_diff,
        'max_abs_progress_diff': max_prog_diff,
        'captured_full_layers': len(ctrl.captured_attention),
    }
