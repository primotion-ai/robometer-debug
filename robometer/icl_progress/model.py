import os

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def progress_loss(logits, labels, anchor_mask):
    # Finite padding logit avoids 0 * -inf in soft-target CE; its probability
    # underflows to zero. Mask before softmax, not after normalization.
    masked = logits.float().masked_fill(~anchor_mask, torch.finfo(torch.float32).min)
    loss = -(labels.float() * F.log_softmax(masked, dim=-1)).sum(-1).mean()
    return loss, masked


def focal_cross_entropy(logits, targets, gamma=2.0):
    """Unweighted multi-class focal loss over 4 memory operations."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    target_logp = log_probs.gather(-1, targets[:, None]).squeeze(-1)
    pt = target_logp.exp()
    ce = -target_logp
    if gamma > 0:
        return (((1.0 - pt) ** gamma) * ce).mean()
    return ce.mean()


def masked_drop_bce(logits, targets, slot_mask):
    """Masked BCE loss over input memory slots; always stays graph-connected for DDP."""
    bce = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction='none')
    mask_f = slot_mask.float()
    denom = mask_f.sum()
    loss = (bce * mask_f).sum() / denom.clamp_min(1.0)
    return loss, denom


def chunked_lm_loss(lm_head, hidden_states, lm_labels, chunk_size=1024):
    """Compute next-token CE on valid assistant tokens in memory-bounded chunks."""
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = lm_labels[:, 1:]
    valid = shift_labels != -100
    valid_hidden = shift_hidden[valid]
    valid_targets = shift_labels[valid]
    total_tokens = valid_targets.numel()
    if total_tokens == 0:
        return hidden_states.sum() * 0.0, 0

    def _chunk_sum(h_chunk, t_chunk):
        logits = lm_head(h_chunk).float()
        return F.cross_entropy(logits, t_chunk, reduction='sum')

    loss_sum = hidden_states.new_zeros((), dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled() and valid_hidden.requires_grad
    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        h_chunk = valid_hidden[start:end]
        t_chunk = valid_targets[start:end]
        if use_ckpt:
            loss_sum = loss_sum + checkpoint(_chunk_sum, h_chunk, t_chunk, use_reentrant=False)
        else:
            loss_sum = loss_sum + _chunk_sum(h_chunk, t_chunk)
    return loss_sum / float(total_tokens), total_tokens


class ICLProgressModel(nn.Module):
    def __init__(self, backbone, head_dim=256, enable_cot_heads=False, loss_cfg=None, query_vis_dropout=None):
        super().__init__()
        self.backbone = backbone
        self.enable_cot_heads = bool(enable_cot_heads)
        self.enable_query_vis = bool(enable_cot_heads and query_vis_dropout is not None)
        self.query_vis_dropout = float(query_vis_dropout) if self.enable_query_vis else 0.0
        self.progress_weight = float(getattr(loss_cfg, 'progress_weight', 1.0)) if loss_cfg is not None else 1.0
        self.lm_weight = float(getattr(loss_cfg, 'lm_weight', 0.1)) if loss_cfg is not None else 0.1
        self.memory_op_weight = float(getattr(loss_cfg, 'memory_op_weight', 0.5)) if loss_cfg is not None else 0.5
        self.memory_drop_weight = float(getattr(loss_cfg, 'memory_drop_weight', 0.5)) if loss_cfg is not None else 0.5
        self.memory_focal_gamma = float(getattr(loss_cfg, 'memory_focal_gamma', 2.0)) if loss_cfg is not None else 2.0
        self.lm_chunk_size = int(getattr(loss_cfg, 'lm_chunk_size', 1024)) if loss_cfg is not None else 1024

        hidden = backbone.config.text_config.hidden_size
        self.anchor_projection = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, head_dim), nn.GELU())
        self.query_projection = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, head_dim), nn.GELU())
        if self.enable_query_vis:
            self.query_vis_projection = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, head_dim), nn.GELU())
        # The same score function is applied to every real anchor, for any K.
        self.scorer = nn.Sequential(nn.Linear(head_dim * 3 + 1, head_dim), nn.GELU(), nn.Linear(head_dim, 1))

        if self.enable_cot_heads:
            self.memory_query_projection = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, head_dim), nn.GELU())
            self.memory_slot_projection = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, head_dim), nn.GELU())
            self.memory_op_head = nn.Linear(head_dim, 4)
            self.memory_drop_scorer = nn.Sequential(
                nn.Linear(head_dim * 3, head_dim), nn.GELU(), nn.Linear(head_dim, 1)
            )

        dtype = next(backbone.parameters()).dtype
        for name in ('anchor_projection', 'query_projection', 'query_vis_projection', 'scorer',
                     'memory_query_projection', 'memory_slot_projection',
                     'memory_op_head', 'memory_drop_scorer'):
            module = getattr(self, name, None)
            if module is not None:
                module.to(dtype=dtype)

    def _unwrap_causal_lm(self):
        base = self.backbone.get_base_model() if hasattr(self.backbone, 'get_base_model') else self.backbone
        if hasattr(base, 'model') and hasattr(base, 'lm_head'):
            return base.model, base.lm_head
        return self.backbone, None

    def forward(
        self,
        anchor_positions,
        query_positions,
        anchor_mask,
        labels=None,
        anchor_progress=None,
        query_vis_positions=None,
        lm_labels=None,
        memory_positions=None,
        memory_mask=None,
        memory_query_positions=None,
        memory_op_labels=None,
        memory_drop_targets=None,
        memory_drop_valid=None,
        thinking_mask=None,
        sampling_stats=None,
        **inputs,
    ):
        base_model, lm_head = self._unwrap_causal_lm()
        outputs = base_model(**inputs, use_cache=False, return_dict=True)
        hidden = outputs.last_hidden_state
        batch_index = torch.arange(hidden.shape[0], device=hidden.device)

        anchors = hidden[batch_index[:, None], anchor_positions]
        query = hidden[batch_index, query_positions]
        a = self.anchor_projection(anchors)
        q_vec = self.query_projection(query)
        if self.enable_query_vis:
            if query_vis_positions is None:
                raise ValueError('query_vis_positions is required when query_vis_projection is enabled')
            q_vis = self.query_vis_projection(hidden[batch_index, query_vis_positions])
            keep_prob = 1.0 - self.query_vis_dropout
            if self.training:
                if keep_prob <= 0.0:
                    mask = q_vis.new_zeros((q_vis.shape[0], 1))
                elif keep_prob >= 1.0:
                    mask = q_vis.new_ones((q_vis.shape[0], 1))
                else:
                    mask = (torch.rand(q_vis.shape[0], 1, device=q_vis.device) < keep_prob).to(q_vis.dtype)
                q_vec = q_vec + q_vis * mask
            else:
                q_vec = q_vec + q_vis * keep_prob
        q = q_vec[:, None, :].expand_as(a)
        if anchor_progress is None:
            positions = torch.arange(a.shape[1], device=a.device)[None, :].expand(a.shape[:2])
            scale = positions / (anchor_mask.sum(-1, keepdim=True) - 1).clamp_min(1)
        else:
            scale = anchor_progress
        features = torch.cat([a, q, a * q, scale[..., None].to(a.dtype)], dim=-1)
        logits = self.scorer(features).squeeze(-1)
        if labels is None:
            labels = torch.zeros_like(logits)
        loss_prog, logits = progress_loss(logits, labels, anchor_mask)

        result = {'logits': logits, 'loss_prog': loss_prog}
        if not self.enable_cot_heads or (
            lm_labels is None and memory_op_labels is None and memory_query_positions is None
        ):
            result['loss'] = loss_prog
            return result

        total_loss = self.progress_weight * loss_prog

        if lm_labels is not None:
            if lm_head is None:
                raise RuntimeError('Causal LM loss requested but backbone has no lm_head')
            loss_lm, lm_tokens = chunked_lm_loss(lm_head, hidden, lm_labels, self.lm_chunk_size)
            total_loss = total_loss + self.lm_weight * loss_lm
            result['loss_lm'] = loss_lm
            result['lm_tokens'] = lm_tokens

        if memory_query_positions is not None and memory_positions is not None:
            q_mem = self.memory_query_projection(hidden[batch_index, memory_query_positions])
            mem_op_logits = self.memory_op_head(q_mem)
            result['memory_op_logits'] = mem_op_logits

            mem_slots = hidden[batch_index[:, None], memory_positions]
            m = self.memory_slot_projection(mem_slots)
            q_mem_exp = q_mem[:, None, :].expand_as(m)
            drop_features = torch.cat([m, q_mem_exp, m * q_mem_exp], dim=-1)
            mem_drop_logits = self.memory_drop_scorer(drop_features).squeeze(-1)
            result['memory_drop_logits'] = mem_drop_logits

            if memory_op_labels is not None:
                loss_mem_op = focal_cross_entropy(mem_op_logits, memory_op_labels, self.memory_focal_gamma)
                total_loss = total_loss + self.memory_op_weight * loss_mem_op
                result['loss_mem_op'] = loss_mem_op

            if memory_drop_targets is not None and memory_mask is not None and memory_drop_valid is not None:
                slot_mask = memory_mask & memory_drop_valid[:, None]
                loss_mem_drop, drop_active_slots = masked_drop_bce(mem_drop_logits, memory_drop_targets, slot_mask)
                total_loss = total_loss + self.memory_drop_weight * loss_mem_drop
                result['loss_mem_drop'] = loss_mem_drop
                result['drop_active_slots'] = drop_active_slots

        result['loss'] = total_loss
        return result


def _load_qwen3_5_causal_lm(cfg, dtype):
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration, Qwen3_5MoeForConditionalGeneration
    from robometer.utils.qwen_kernels import (
        configure_qwen_linear_attention,
        optimize_qwen_moe_expert_backward,
        stabilize_qwen_fp16_shared_experts,
    )

    model_config = AutoConfig.from_pretrained(cfg.path, local_files_only=True)
    if model_config.model_type not in {'qwen3_5', 'qwen3_5_moe'}:
        raise ValueError(f'Unsupported backbone for CoT CausalLM: {model_config.model_type} ({cfg.path})')

    def finish(backbone):
        backbone = configure_qwen_linear_attention(backbone, cfg.linear_attention).to(dtype=dtype)
        stabilize_qwen_fp16_shared_experts(backbone)
        if model_config.model_type == 'qwen3_5_moe' and dtype == torch.float16 and cfg.name == '397b':
            optimize_qwen_moe_expert_backward(backbone)
        return backbone

    model_cls = Qwen3_5MoeForConditionalGeneration if model_config.model_type == 'qwen3_5_moe' else Qwen3_5ForConditionalGeneration
    if cfg.name == '397b':
        model_config._experts_implementation = 'eager'
    model_config.use_cache = False
    model_config.text_config.use_cache = False

    if (
        os.environ.get('ACCELERATE_USE_FSDP', '').lower() == 'true'
        and os.environ.get('FSDP_CPU_RAM_EFFICIENT_LOADING', '').lower() == 'true'
        and torch.distributed.is_initialized()
        and torch.distributed.get_rank() != 0
    ):
        from accelerate import init_empty_weights

        model_config._attn_implementation = cfg.attention
        with init_empty_weights():
            backbone = model_cls(model_config)
        return finish(backbone)

    backbone, loading_info = model_cls.from_pretrained(
        cfg.path,
        config=model_config,
        dtype=dtype,
        attn_implementation=cfg.attention,
        local_files_only=True,
        output_loading_info=True,
    )
    if loading_info.get('missing_keys') or loading_info.get('mismatched_keys'):
        raise ValueError(f'Incomplete Qwen3.5 CausalLM loading: {loading_info}')
    return finish(backbone)


def load_model(cfg, enable_cot_heads=True):
    import warnings
    from transformers import AutoProcessor

    if cfg.attention == 'flash_attention_4':
        warnings.filterwarnings('ignore', message=r'.*is deprecated.*', module=r'^(cutlass|flash_attn\.cute|quack)\b')
        warnings.filterwarnings('ignore', message=r'Argument aux_data .* cannot be converted to a JitArgument.*')

    dtype = torch.float16 if cfg.precision == 'pure_fp16' else torch.float32
    if enable_cot_heads:
        backbone = _load_qwen3_5_causal_lm(cfg, dtype)
    else:
        from types import SimpleNamespace
        from robometer.utils.setup_utils import _load_base_model_standard

        model_cfg = SimpleNamespace(
            base_model_id=cfg.path,
            trust_remote_code=False,
            linear_attention_backend=cfg.linear_attention,
            experts_implementation='eager' if cfg.name == '397b' else None,
        )
        backbone = _load_base_model_standard(
            model_cfg, dtype, {'attn_implementation': cfg.attention, 'local_files_only': True}, None
        )
    backbone.config.use_cache = False
    backbone.config.text_config.use_cache = False
    if cfg.freeze_vision:
        visual = backbone.model.visual if hasattr(backbone, 'model') and hasattr(backbone.model, 'visual') else backbone.visual
        visual.requires_grad_(False)
    if cfg.get('lora') is not None:
        from .lora import attach_lora

        backbone = attach_lora(backbone, cfg.lora)
    if cfg.gradient_checkpointing and cfg.precision != 'pure_fp16':
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model = ICLProgressModel(
        backbone,
        cfg.head_dim,
        enable_cot_heads=enable_cot_heads,
        loss_cfg=cfg.get('loss'),
        query_vis_dropout=cfg.get('query_vis_dropout', None),
    )
    if cfg.get('lora') is not None:
        from .lora import audit_lora

        model.lora_audit = audit_lora(model)
    processor = AutoProcessor.from_pretrained(cfg.path, local_files_only=True)
    return model, processor
