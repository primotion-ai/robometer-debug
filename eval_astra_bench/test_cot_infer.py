"""Unit tests for sequential CoT OOD inference helpers and model inference outputs."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from eval_astra_bench.cot_infer import (
    assemble_structured_text,
    build_parser,
    extract_ref_cot_section,
    resolve_inference_attention,
    trim_generated_ids,
    update_memory_pool,
    update_recent_history,
)
from robometer.icl_progress.model import ICLProgressModel


class _DummyBackbone(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=hidden))
        self.embed = nn.Embedding(32, hidden)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(last_hidden_state=self.embed(input_ids))


class TestMemoryAndRecentState(unittest.TestCase):
    def test_keep_op(self):
        pool = [(0, 'f0'), (3, 'f3')]
        new_pool, dropped = update_memory_pool(pool, 5, 'f5', 0, [0.9, 0.9], max_memory=4)
        self.assertEqual(new_pool, [(0, 'f0'), (3, 'f3')])
        self.assertEqual(dropped, [])

    def test_add_op_under_and_at_capacity(self):
        pool = [(0, 'f0'), (2, 'f2')]
        new_pool, dropped = update_memory_pool(pool, 4, 'f4', 1, [0.1, 0.8], max_memory=4)
        self.assertEqual(new_pool, [(0, 'f0'), (2, 'f2'), (4, 'f4')])
        self.assertEqual(dropped, [])

        full = [(0, 'f0'), (2, 'f2'), (4, 'f4'), (6, 'f6')]
        new_pool, dropped = update_memory_pool(full, 8, 'f8', 1, [0.1, 0.7, 0.2, 0.3], max_memory=4)
        self.assertEqual(new_pool, [(0, 'f0'), (4, 'f4'), (6, 'f6'), (8, 'f8')])
        self.assertEqual(dropped, [1])

    def test_replace_op_threshold_fallback_and_empty(self):
        pool = [(0, 'f0'), (2, 'f2'), (5, 'f5')]
        # Multi-slot drop above threshold
        new_pool, dropped = update_memory_pool(pool, 7, 'f7', 2, [0.6, 0.1, 0.8], max_memory=4, drop_threshold=0.5)
        self.assertEqual(new_pool, [(2, 'f2'), (7, 'f7')])
        self.assertEqual(dropped, [0, 2])

        # Fallback to argmax when none exceed threshold
        new_pool, dropped = update_memory_pool(pool, 7, 'f7', 2, [0.1, 0.42, 0.3], max_memory=4, drop_threshold=0.5)
        self.assertEqual(new_pool, [(0, 'f0'), (5, 'f5'), (7, 'f7')])
        self.assertEqual(dropped, [1])

        # Empty pool degenerates to add
        new_pool, dropped = update_memory_pool([], 0, 'f0', 2, [], max_memory=4)
        self.assertEqual(new_pool, [(0, 'f0')])
        self.assertEqual(dropped, [])

    def test_remove_op_and_empty_noop(self):
        pool = [(1, 'f1'), (4, 'f4')]
        new_pool, dropped = update_memory_pool(pool, 6, 'f6', 3, [0.2, 0.9], max_memory=4)
        self.assertEqual(new_pool, [(1, 'f1')])
        self.assertEqual(dropped, [1])

        # Fallback to argmax
        new_pool, dropped = update_memory_pool(pool, 6, 'f6', 3, [0.35, 0.12], max_memory=4)
        self.assertEqual(new_pool, [(4, 'f4')])
        self.assertEqual(dropped, [0])

        # Empty pool is no-op
        new_pool, dropped = update_memory_pool([], 0, 'f0', 3, [], max_memory=4)
        self.assertEqual(new_pool, [])
        self.assertEqual(dropped, [])

    def test_zero_max_memory(self):
        new_pool, dropped = update_memory_pool([], 0, 'f0', 1, [], max_memory=0)
        self.assertEqual(new_pool, [])
        self.assertEqual(dropped, [])

    def test_recent_history_rolling_window(self):
        hist = []
        hist = update_recent_history(hist, 0, 'f0', 0.05, max_recent=2)
        self.assertEqual([(i, p) for i, _, p in hist], [(0, 0.05)])
        hist = update_recent_history(hist, 1, 'f1', 0.25, max_recent=2)
        self.assertEqual([(i, p) for i, _, p in hist], [(0, 0.05), (1, 0.25)])
        hist = update_recent_history(hist, 2, 'f2', 1.00001, max_recent=2)
        self.assertEqual([(i, p) for i, _, p in hist], [(1, 0.25), (2, 1.0)])
        hist = update_recent_history(hist, 3, 'f3', -0.0001, max_recent=2)
        self.assertEqual([(i, p) for i, _, p in hist], [(2, 1.0), (3, 0.0)])
        self.assertEqual(update_recent_history(hist, 4, 'f4', 0.5, max_recent=0), [])


class TestThoughtParsing(unittest.TestCase):
    def test_trim_generated_ids(self):
        ids, closed = trim_generated_ids([10, 11, 248069, 99], end_think_id=248069, im_end_id=248046, pad_token_id=0)
        self.assertEqual(ids, [10, 11])
        self.assertTrue(closed)

        ids, closed = trim_generated_ids([10, 11, 248046, 0], end_think_id=248069, im_end_id=248046, pad_token_id=0)
        self.assertEqual(ids, [10, 11])
        self.assertFalse(closed)

        ids, closed = trim_generated_ids([10, 11, 12], end_think_id=248069, im_end_id=248046, pad_token_id=0)
        self.assertEqual(ids, [10, 11, 12])
        self.assertFalse(closed)

    def test_extract_ref_cot_section(self):
        thought = (
            '[Reference Keyframes]\nReference 1 (0.0000%): start\nReference 2 (100.0000%): end'
            '\n\n[Current Frame]\ncurrent state\n\n[Memory Analysis]\nkeep.'
        )
        self.assertEqual(
            extract_ref_cot_section(thought),
            '[Reference Keyframes]\nReference 1 (0.0000%): start\nReference 2 (100.0000%): end',
        )
        self.assertIsNone(extract_ref_cot_section('malformed text without marker'))

    def test_assemble_structured_text(self):
        self.assertEqual(
            assemble_structured_text('PROMPT', None, thinking=False),
            'PROMPTProgress Estimate:\nMemory Update:',
        )
        self.assertEqual(
            assemble_structured_text('PROMPT', 'abc\n', thinking=True),
            'PROMPTabc\n</think>\n\nProgress Estimate:\nMemory Update:',
        )
        self.assertEqual(
            assemble_structured_text('PROMPT', 'abc</think>xyz', thinking=True),
            'PROMPTabcxyz\n</think>\n\nProgress Estimate:\nMemory Update:',
        )


class TestModelInferenceHeads(unittest.TestCase):
    def test_cot_heads_returned_without_labels(self):
        model = ICLProgressModel(_DummyBackbone(hidden=16), head_dim=8, enable_cot_heads=True)
        model.eval()
        input_ids = torch.arange(12, dtype=torch.long).unsqueeze(0)
        anchor_positions = torch.tensor([[1, 2, 3, 0]], dtype=torch.long)
        anchor_mask = torch.tensor([[True, True, True, False]])
        anchor_progress = torch.tensor([[0.0, 0.5, 1.0, 0.0]])
        memory_positions = torch.tensor([[4, 5, 0, 0]], dtype=torch.long)
        memory_mask = torch.tensor([[True, True, False, False]])
        query_positions = torch.tensor([9], dtype=torch.long)
        memory_query_positions = torch.tensor([11], dtype=torch.long)

        with torch.inference_mode():
            out = model(
                input_ids=input_ids,
                anchor_positions=anchor_positions,
                query_positions=query_positions,
                anchor_mask=anchor_mask,
                anchor_progress=anchor_progress,
                memory_positions=memory_positions,
                memory_mask=memory_mask,
                memory_query_positions=memory_query_positions,
            )
        self.assertIn('logits', out)
        self.assertIn('memory_op_logits', out)
        self.assertIn('memory_drop_logits', out)
        self.assertEqual(tuple(out['logits'].shape), (1, 4))
        self.assertEqual(tuple(out['memory_op_logits'].shape), (1, 4))
        self.assertEqual(tuple(out['memory_drop_logits'].shape), (1, 4))

        # Backward compatibility: legacy call without memory_query_positions
        with torch.inference_mode():
            legacy_out = model(
                input_ids=input_ids,
                anchor_positions=anchor_positions,
                query_positions=query_positions,
                anchor_mask=anchor_mask,
            )
        self.assertIn('logits', legacy_out)
        self.assertNotIn('memory_op_logits', legacy_out)


class TestCLIDefaults(unittest.TestCase):
    def test_cache_ref_cot_default_and_disable(self):
        parser = build_parser()
        args_default = parser.parse_args(['--output', '/tmp/out'])
        self.assertTrue(args_default.cache_ref_cot)
        self.assertIsNone(args_default.max_pixels)
        self.assertEqual(args_default.attention, 'auto')
        self.assertEqual(resolve_inference_attention('flash_attention_4', 'auto'), 'sdpa')
        self.assertEqual(resolve_inference_attention('sdpa', 'auto'), 'sdpa')
        self.assertEqual(resolve_inference_attention('flash_attention_4', 'sdpa'), 'sdpa')
        args_disabled = parser.parse_args(['--output', '/tmp/out', '--no-cache-ref-cot', '--max-pixels', '200704'])
        self.assertFalse(args_disabled.cache_ref_cot)
        self.assertEqual(args_disabled.max_pixels, 200704)


class TestCoTTrainingFormatAndWeights(unittest.TestCase):
    def test_cot_assistant_text_and_lm_weight(self):
        from robometer.icl_progress.collator import build_cot_assistant_text
        from robometer.icl_progress.config import load_config

        cfg = load_config('4b_lora')
        self.assertAlmostEqual(float(cfg.model.loss.lm_weight), 0.1)
        self.assertAlmostEqual(float(cfg.model.query_vis_dropout), 0.5)
        self.assertAlmostEqual(float(cfg.data.cot.ref_desc_drop_prob), 0.5)
        model = ICLProgressModel(
            _DummyBackbone(hidden=16),
            head_dim=8,
            enable_cot_heads=True,
            loss_cfg=cfg.model.loss,
            query_vis_dropout=cfg.model.query_vis_dropout,
        )
        self.assertAlmostEqual(model.lm_weight, 0.1)
        self.assertTrue(model.enable_query_vis)
        self.assertAlmostEqual(model.query_vis_dropout, 0.5)

        cot = dict(
            query_description='Gripper approaches the drawer handle.',
            memory_op=2,
            memory_drop_slots=(0,),
            add_reason='Capture approach state.',
            rem_reason='Initial idle frame is redundant.',
            thinking_mode=True,
        )
        asst = build_cot_assistant_text(cot, (0.0, 0.5, 1.0))
        self.assertNotIn('[Reference Keyframes]', asst)
        self.assertNotIn('[Progress Analysis]', asst)
        self.assertNotIn('Explanation:', asst)
        expected = (
            '[Current Frame]\nGripper approaches the drawer handle.\n\n'
            '[Memory Analysis]\nAdd current frame: Capture approach state. Drop Memory 1: Initial idle frame is redundant.\n'
            '</think>\n\n'
            'Progress Estimate:\nMemory Update: replace (drop Memory 1)<|im_end|>'
        )
        self.assertEqual(asst, expected)
        thought_only = asst.split('\n</think>')[0]
        self.assertIsNone(extract_ref_cot_section(thought_only))

        fast_asst = build_cot_assistant_text({**cot, 'thinking_mode': False}, (0.0, 0.5, 1.0))
        self.assertEqual(fast_asst, 'Progress Estimate:\nMemory Update: replace (drop Memory 1)<|im_end|>')

    def test_query_vis_branch_dropout_and_eval_scaling(self):
        torch.manual_seed(0)
        backbone = _DummyBackbone(hidden=16)
        model = ICLProgressModel(backbone, head_dim=8, enable_cot_heads=True, query_vis_dropout=0.5)
        batch = dict(
            input_ids=torch.arange(48, dtype=torch.long).reshape(4, 12) % 32,
            anchor_positions=torch.tensor([[1, 2, 3]] * 4, dtype=torch.long),
            anchor_mask=torch.ones(4, 3, dtype=torch.bool),
            anchor_progress=torch.tensor([[0.0, 0.5, 1.0]] * 4),
            query_positions=torch.tensor([9] * 4, dtype=torch.long),
            query_vis_positions=torch.tensor([6] * 4, dtype=torch.long),
            labels=torch.tensor([[0.0, 0.5, 0.5]] * 4),
        )

        # Even if all masks are 0 (query_vis_dropout=1.0), query_vis_projection keeps finite 0 grads for DDP.
        model_all_drop = ICLProgressModel(backbone, head_dim=8, enable_cot_heads=True, query_vis_dropout=1.0)
        model_all_drop.train()
        out_drop = model_all_drop(**batch)
        out_drop['loss'].backward()
        for name, param in model_all_drop.named_parameters():
            if name.startswith('query_vis_projection.'):
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.all(param.grad == 0), name)

        # Eval mode uses exact expected scaling (q_colon + 0.5 * q_vis).
        model.eval()
        captured_q = []
        handle = model.scorer[0].register_forward_pre_hook(lambda _mod, args: captured_q.append(args[0].detach()))
        with torch.inference_mode():
            model(**batch)
            hidden = backbone(batch['input_ids']).last_hidden_state
            q_colon = model.query_projection(hidden[torch.arange(4), batch['query_positions']])
            q_vis = model.query_vis_projection(hidden[torch.arange(4), batch['query_vis_positions']])
            expected_q = q_colon + 0.5 * q_vis
        handle.remove()
        torch.testing.assert_close(captured_q[0][:, 0, 8:16], expected_q)

        # Train mode draws independent Bernoulli(0.5) per sample (either q_colon or q_colon + q_vis).
        model.train()
        seen_zero = seen_one = False
        for _ in range(32):
            captured_train = []
            h = model.scorer[0].register_forward_pre_hook(lambda _mod, args: captured_train.append(args[0].detach()))
            model(**batch)
            h.remove()
            q_used = captured_train[0][:, 0, 8:16]
            for b in range(4):
                if torch.allclose(q_used[b], q_colon[b], atol=1e-6):
                    seen_zero = True
                elif torch.allclose(q_used[b], q_colon[b] + q_vis[b], atol=1e-6):
                    seen_one = True
                else:
                    self.fail('Training query vector must be either q_colon or q_colon + q_vis')
        self.assertTrue(seen_zero and seen_one)

    def test_real_qwen35_collator_mixed_keyframe_desc_and_query_vis(self):
        from pathlib import Path
        import tempfile
        import numpy as np
        from transformers import AutoProcessor
        from robometer.icl_progress.collator import ICLCollator
        from robometer.icl_progress.targets import ProgressSelection

        proc_path = Path('/mnt/base_model/Qwen3.5-4B')
        if not proc_path.is_dir():
            self.skipTest('Local Qwen3.5-4B processor unavailable')
        processor = AutoProcessor.from_pretrained(proc_path, local_files_only=True)
        tok = processor.tokenizer
        end_vis_id = tok.convert_tokens_to_ids('<|vision_end|>')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / 'frames.npz', frames=np.zeros((5, 64, 64, 3), dtype=np.uint8))
            traj = dict(id='t1', frames=str(root / 'frames.npz'), num_frames=5, task='Close the drawer')
            sel = ProgressSelection((0, 2, 4), 3, (0.0, 0.5, 0.5), (0.0, 0.5, 1.0), 0.75)

            # Mix per-keyframe descriptions: period-terminated, dropped (None), and word-terminated!
            ref_variants = [
                ('First reference ends with period.', None, 'Final reference ends with word'),
                (None, None, None),
                (None, 'Middle reference description only!', None),
                ('One.', 'Two', 'Three.'),
            ]
            samples = []
            for (op, thinking), ref_descs in zip([(0, True), (1, False), (2, True), (3, False)], ref_variants):
                samples.append(dict(
                    trajectory=traj,
                    query_trajectory=traj,
                    selection=sel,
                    cot=dict(
                        task='Close the drawer',
                        ref_descriptions=ref_descs,
                        query_description='Current observation text.',
                        memory_indices=(0, 1),
                        memory_op=op,
                        memory_drop_slots=(1,) if op in (2, 3) else (),
                        add_reason='Add reason.',
                        rem_reason='Remove reason.',
                        recent_indices=(2,),
                        recent_progress=(0.5,),
                        thinking_mode=thinking,
                    ),
                ))
            collator = ICLCollator(processor, root, max_keyframes=11, max_pixels=4096, max_memory=4, cot_enabled=True)
            batch = collator([dict(samples=samples)])
            self.assertEqual(tuple(batch['query_positions'].shape), (4,))
            self.assertEqual(tuple(batch['query_vis_positions'].shape), (4,))
            self.assertEqual(tuple(batch['memory_query_positions'].shape), (4,))

            expected_end_tokens = [
                ('.', None, 'word'),
                (None, None, None),
                (None, '!', None),
                ('.', 'Two', '.'),
            ]
            for i in range(4):
                ids_i = batch['input_ids'][i]
                # Query visual position must always be the final <|vision_end|> (Current Query Image).
                all_ends = torch.nonzero(ids_i == end_vis_id, as_tuple=False).flatten().tolist()
                self.assertEqual(int(batch['query_vis_positions'][i].item()), all_ends[-1])

                for k_idx, exp_tok in enumerate(expected_end_tokens[i]):
                    apos = int(batch['anchor_positions'][i, k_idx].item())
                    if exp_tok is None:
                        self.assertEqual(apos, all_ends[k_idx])
                    else:
                        self.assertGreater(apos, all_ends[k_idx])
                        decoded_tok = tok.decode([int(ids_i[apos].item())], skip_special_tokens=False).strip()
                        self.assertEqual(decoded_tok, exp_tok)

                sup_ids = [t for t in batch['lm_labels'][i].tolist() if t != -100]
                sup_text = tok.decode(sup_ids, skip_special_tokens=False)
                self.assertTrue(sup_text.endswith('<|im_end|>'))
                self.assertNotIn('[Reference Keyframes]', sup_text)
                self.assertNotIn('[Progress Analysis]', sup_text)
                self.assertNotIn('Explanation:', sup_text)
                if batch['thinking_mask'][i]:
                    self.assertIn('[Current Frame]', sup_text)
                    self.assertIn('[Memory Analysis]', sup_text)
                else:
                    self.assertTrue(sup_text.startswith('Progress Estimate:'))


if __name__ == '__main__':
    unittest.main()
