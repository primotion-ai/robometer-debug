import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import PretrainedConfig

from robometer.icl_progress.config import load_config
from robometer.icl_progress.model import ICLProgressModel
from robometer.icl_progress.lora import attach_lora, audit_lora, write_lora_export, load_adapter_head


class ICLLoRATestBlock(nn.Module):
    def __init__(self, full):
        super().__init__()
        self.full = full
        if full:
            self.self_attn = nn.ModuleDict({k: nn.Linear(16, 16, bias=False)
                                          for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj')})
        else:
            self.linear_attn = nn.Linear(16, 16)
        self.mlp = nn.Linear(16, 16)

    def forward(self, x):
        if self.full:
            for layer in self.self_attn.values():
                x = x + layer(x).tanh()
        else:
            x = x + self.linear_attn(x).tanh()
        return x + self.mlp(x).tanh()


class TinyLoRABackbone(nn.Module):
    _no_split_modules = ['ICLLoRATestBlock']

    def __init__(self, vocab=64):
        super().__init__()
        self.config = PretrainedConfig()
        self.config.text_config = SimpleNamespace(hidden_size=16, layer_types=['linear_attention', 'full_attention'])
        self.visual = nn.ModuleDict({'q_proj': nn.Linear(16, 16)})  # Must never match.
        self.language_model = nn.Module()
        self.language_model.embedding = nn.Embedding(vocab, 16)
        self.language_model.layers = nn.ModuleList([ICLLoRATestBlock(False), ICLLoRATestBlock(True)])

    def forward(self, input_ids, **kwargs):
        x = self.language_model.embedding(input_ids)
        for layer in self.language_model.layers:
            x = layer(x)
        return SimpleNamespace(last_hidden_state=x)


def tiny_lora_model(vocab=64):
    cfg = load_config('27b_lora').model
    return ICLProgressModel(attach_lora(TinyLoRABackbone(vocab), cfg.lora), 8)


class LoRATests(unittest.TestCase):
    def test_qwen_checkpointed_gradient_through_frozen_linear_attention(self):
        from transformers import Qwen3_5Config, Qwen3_5Model
        from transformers.models.qwen3_5 import modeling_qwen3_5 as implementation
        from robometer.utils.qwen_kernels import configure_qwen_linear_attention
        config = Qwen3_5Config(text_config=dict(
            hidden_size=64, intermediate_size=128, num_hidden_layers=8,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=64,
            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=4,
            linear_num_value_heads=4, layer_types=['linear_attention'] * 3 + ['full_attention']
            + ['linear_attention'] * 3 + ['full_attention'],
            rope_parameters=dict(rope_type='default', rope_theta=10000, partial_rotary_factor=0.25,
                                 mrope_section=[1, 1, 0], mrope_interleaved=True)),
            vision_config=dict(hidden_size=64, intermediate_size=128, depth=1, num_heads=4,
                               out_hidden_size=64, num_position_embeddings=256))
        config._attn_implementation = 'sdpa'
        # CPU reference kernels only for this test; the actual recipe still requires FLA.
        with patch.object(implementation, 'FusedRMSNormGated', None):
            backbone = Qwen3_5Model(config)
        backbone = configure_qwen_linear_attention(backbone, 'torch')
        backbone = attach_lora(backbone, load_config('27b_lora').model.lora)
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model = ICLProgressModel(backbone, 8).train()
        self.assertEqual(audit_lora(model)['full_attention_layers'], 2)
        batch = dict(input_ids=torch.arange(32).reshape(2, 16), attention_mask=torch.ones(2, 16, dtype=torch.long),
                     anchor_positions=torch.tensor([[2, 5], [2, 5]]), query_positions=torch.tensor([14, 15]),
                     anchor_mask=torch.ones(2, 2, dtype=torch.bool), labels=torch.tensor([[.2, .8], [.7, .3]]))
        model(**batch)['loss'].backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
            else:
                self.assertIsNone(param.grad, name)
        first = dict(model.named_parameters())[
            'backbone.base_model.model.language_model.layers.3.self_attn.q_proj.lora_B.default.weight']
        self.assertGreater(first.grad.abs().sum().item(), 0)

    def test_scope_updates_and_export_roundtrip(self):
        torch.manual_seed(42)
        model = tiny_lora_model()
        audit = audit_lora(model)
        self.assertEqual(audit['adapted_projections'], 4)
        self.assertEqual(audit['rank'], 256)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        trainable = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        batch = dict(input_ids=torch.arange(24).reshape(2, 12),
                     anchor_positions=torch.tensor([[1, 3], [1, 3]]), query_positions=torch.tensor([9, 11]),
                     anchor_mask=torch.ones(2, 2, dtype=torch.bool), labels=torch.tensor([[.3, .7], [.6, .4]]))
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        for _ in range(2):
            opt.zero_grad()
            model(**batch)['loss'].backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters() if p.requires_grad))
            opt.step()
        for name, p in model.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(p, frozen[name]), name)
        changed = {n for n, p in model.named_parameters() if n in trainable and not torch.equal(p, trainable[n])}
        self.assertTrue(any('.lora_A.' in n for n in changed))
        self.assertTrue(any('.lora_B.' in n for n in changed))
        self.assertTrue(any(n.startswith('scorer.') for n in changed))
        with tempfile.TemporaryDirectory() as tmp:
            write_lora_export(model, model.state_dict(), tmp, load_config('27b_lora').model)
            torch.manual_seed(42)
            restored = tiny_lora_model()
            load_adapter_head(restored, tmp)
            model.eval(); restored.eval()
            torch.testing.assert_close(model(**batch)['logits'], restored(**batch)['logits'], rtol=0, atol=0)
            self.assertTrue((Path(tmp) / 'icl_head.safetensors').is_file())

    def test_recipe_and_launchers(self):
        cfg = load_config('27b_lora')
        self.assertEqual((cfg.train.batch_size, cfg.data.workers, cfg.train.learning_rate), (16, 10, 1e-5))
        self.assertEqual((cfg.train.max_steps, cfg.train.save_steps), (2500, 500))
        self.assertEqual(cfg.train.max_steps * cfg.train.warmup_ratio, 250)
        self.assertEqual(cfg.data.root, '/mnt/dataset/robometer-1m')
        self.assertIsNone(load_config('27b').model.get('lora'))
        for override in ('model.lora.target_modules=[q_proj,gate_proj]', 'model.lora.r=0', 'model.freeze_vision=false'):
            with self.assertRaises(ValueError):
                load_config('27b_lora', [override])
        env = dict(os.environ)
        for key in ('NNODES', 'NODE_RANK', 'GROUP_RANK', 'RANK', 'LOCAL_RANK', 'OMPI_COMM_WORLD_RANK',
                    'WORLD_SIZE', 'GPUS_PER_NODE', 'NPROC_PER_NODE'):
            env.pop(key, None)
        env.update(RUN_NAME='lora_test', MASTER_ADDR='127.0.0.1', NODE_RANK='1', NPROC_PER_NODE='8', WORLD_SIZE='16')
        multi = subprocess.check_output(['bash', 'run_scripts/icl/27b_lora_multi.sh', '--dry-run'], env=env, text=True)
        self.assertIn('--num_processes 16 --num_machines 2 --machine_rank 1', multi)
        debug = subprocess.check_output(['bash', 'run_scripts/icl/27b_lora_debug.sh', '--dry-run',
                                         'logging.swanlab=true'], env=env, text=True)
        self.assertIn('Per-GPU batch=16', debug)
        self.assertIn('SwanLab=False', debug)
        self.assertNotIn('data.workers=2', debug)


if __name__ == '__main__':
    unittest.main()
