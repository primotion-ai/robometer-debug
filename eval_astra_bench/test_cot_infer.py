"""Unit tests for sequential CoT OOD inference helpers and model inference outputs."""
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from eval_astra_bench.cot_infer import (
    assemble_structured_text,
    build_parser,
    extract_ref_cot_section,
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
        args_disabled = parser.parse_args(['--output', '/tmp/out', '--no-cache-ref-cot', '--max-pixels', '200704'])
        self.assertFalse(args_disabled.cache_ref_cot)
        self.assertEqual(args_disabled.max_pixels, 200704)


if __name__ == '__main__':
    unittest.main()
