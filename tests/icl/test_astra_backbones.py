"""Local processors + reduced real Qwen architectures, no pretrained weight load."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from robometer.icl_progress.collator import ICLCollator
from robometer.icl_progress.model import ICLProgressModel
from robometer.icl_progress.targets import ProgressSelection


class AstraBackboneTests(unittest.TestCase):
    def check_backbone(self, name, path):
        if not Path(path).is_dir():
            self.skipTest('Local processor/config unavailable')
        from transformers import AutoConfig, AutoProcessor, Qwen3VLModel, Qwen3_5Model
        processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        text = config.text_config
        text.hidden_size = 64; text.intermediate_size = 128; text.num_hidden_layers = 2
        text.num_attention_heads = 4; text.num_key_value_heads = 2; text.head_dim = 16
        text.rope_parameters = dict(rope_type='default', rope_theta=10000,
                                   mrope_section=[3,3,2], mrope_interleaved=True)
        if name == '27b':
            text.layer_types = ['full_attention'] * 2
            text.rope_parameters['partial_rotary_factor'] = 1.0
        vision = config.vision_config
        vision.hidden_size = 64; vision.intermediate_size = 128; vision.depth = 2
        vision.num_heads = 4; vision.out_hidden_size = 64
        if name == '4b': vision.deepstack_visual_indexes = [0]
        config._attn_implementation = 'sdpa'
        backbone = (Qwen3VLModel if name == '4b' else Qwen3_5Model)(config).float()
        model = ICLProgressModel(backbone, 8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            np.savez(root/'ref.npz',frames=np.zeros((3,64,64,3),dtype=np.uint8))
            np.savez(root/'query.npz',frames=np.full((3,64,64,3),180,dtype=np.uint8))
            ref=dict(frames=str(root/'ref.npz'),num_frames=3,task='Place the object.')
            query=dict(frames=str(root/'query.npz'),num_frames=3)
            samples=[dict(trajectory=ref,query_trajectory=query,
                          selection=ProgressSelection((0,1,2),1,(0,.25,.75),(0,.2,1),.8)),
                     dict(trajectory=ref,query_trajectory=query,
                          selection=ProgressSelection((1,2),0,(.5,.5),(0,1),.5))]
            collator=ICLCollator(processor,root,max_keyframes=11,max_pixels=4096)
            batch=collator([dict(samples=samples)])
        self.assertEqual(batch['image_grid_thw'].shape[0],7)
        torch.testing.assert_close(batch['anchor_progress'][0,:3],torch.tensor([0,.2,1]))
        self.assertEqual(batch['anchor_mask'].sum(-1).tolist(),[3,2])
        captured=[]
        handle=model.scorer[0].register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        out=model(**batch)
        handle.remove()
        # Head's scalar feature is true normalized progress, not the anchor index.
        torch.testing.assert_close(captured[0][0,:3,-1],torch.tensor([0,.2,1]))
        out['loss'].backward()
        self.assertTrue(torch.isfinite(out['loss']))
        self.assertTrue(torch.isfinite(model.scorer[0].weight.grad).all())
        self.assertGreater(model.scorer[0].weight.grad.abs().sum(),0)
        self.assertEqual(out['logits'].softmax(-1)[1,2:].sum().item(),0)

    def test_4b_processor_and_real_qwen3vl_backward(self):
        self.check_backbone('4b','/mnt/base_model/Qwen3-VL-4B-Instruct')

    def test_27b_processor_and_real_qwen35_backward(self):
        self.check_backbone('27b','/mnt/base_model/Qwen3.8-27B')


if __name__=='__main__':unittest.main()
