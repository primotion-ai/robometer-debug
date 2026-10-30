"""Web-reference integrity and explicit-progress inference regressions."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from .prepare_web_ood import exclusion_reason, retain_pairs, web_reference


class WebProtocolTests(unittest.TestCase):
    def test_holds_and_selection_are_not_completion(self):
        d=dict(status='included',instruction='pick')
        self.assertEqual(exclusion_reason(d,False),'no_completed_result')
        self.assertEqual(exclusion_reason(dict(d,return_review={'status':'pending'}),True),'pending_return')
        self.assertEqual(exclusion_reason(dict(d,human_review={'status':'excluded'}),True),'human_review_hold')
        self.assertEqual(exclusion_reason(dict(d,human_review={'status':'relabel'}),True),'human_review_hold')
        self.assertIsNone(exclusion_reason(dict(d,return_review={'status':'resolved'}),True))

    def test_reference_uses_mapping_not_time_or_base_progress(self):
        records={'ref':dict(num_frames=32,image_paths=list(range(32)))}
        progress=[0.]*32;progress[8]=.2;progress[31]=1.
        targets={'ref':dict(terminal_outcome='success',progress=progress)}
        ref=dict(reference_trajectory_id='ref',reference_sha256='sha',mapping=[
            dict(frame_index=i,progress=p,base_progress=q) for i,p,q in [(0,0.,0.),(8,.2,.7),(31,1.,1.)]])
        actual=web_reference(ref,records,targets)
        self.assertEqual(actual['progress'],[0.,.2,1.]);self.assertEqual(actual['image_paths'],[0,8,31])
        targets['ref']['terminal_outcome']='failure'
        with self.assertRaisesRegex(ValueError,'eligible'):web_reference(ref,records,targets)
        targets['ref']['terminal_outcome']='success';targets['ref']['progress'][8]=.7
        with self.assertRaisesRegex(ValueError,'A/B'):web_reference(ref,records,targets)

    def test_same_instruction_does_not_allow_cross_task_pairs(self):
        rows=[dict(trajectory_id=u,instruction='same task text',task_id=g,reference_group=g,reference_key='sha',
                   icl_reference=dict(trajectory_id='a')) for u,g in [('a','g1'),('b','g2')]]
        target=[dict(trajectory_id=u,progress=[0.,1.]) for u in ('a','b')]
        pair=dict(pair_id='pair',mode='cross',a=['a',0],b=['b',1],gold_relation='eq')
        with self.assertRaisesRegex(ValueError,'task/scale'):retain_pairs([pair],rows,target,.1)
        rows[1].update(task_id='g1',reference_group='g1')
        result=retain_pairs([pair],rows,target,.1)[0]
        self.assertEqual(result['gold_relation'],'lt');self.assertEqual(result['pair_id'],'pair')
        self.assertEqual(result['a'],pair['a']);self.assertTrue(result['involves_icl_reference'])

    def test_nonuniform_prompt_and_head_match_training_tensors(self):
        import numpy as np
        import torch
        from transformers import AutoProcessor
        from robometer.icl_progress.collator import ICLCollator
        from robometer.icl_progress.targets import ProgressSelection
        from .adapters import build_icl_inputs
        processor_path=Path('logs/icl_4b_astralabel_001/checkpoint-3000/processor')
        if not processor_path.exists():self.skipTest('Local trained processor unavailable')
        processor=AutoProcessor.from_pretrained(processor_path,local_files_only=True)
        frames=np.random.default_rng(17).integers(0,256,(32,56,56,3),dtype=np.uint8)
        keys=(0,8,31);anchor_progress=(0.,.2,1.)
        selection=ProgressSelection(keys,25,(0.,.25,.75),anchor_progress,.8)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'frames.npz';np.savez(path,frames=frames)
            expected=ICLCollator(processor,tmp,11,None)([{'samples':[dict(
                trajectory=dict(frames=str(path),task='Pick object'),selection=selection)]}])
            actual=build_icl_inputs(processor,'Pick object',[ICLCollator._pil(frames[i]) for i in keys],
                                   [ICLCollator._pil(frames[25])],11,None,reference_progress=anchor_progress)
            self.assertEqual(set(actual),set(expected)-{'labels'})
            for key in actual:torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)
            text=processor.tokenizer.decode(actual['input_ids'][0])
            self.assertIn('progress 20.0000%',text)
            self.assertNotIn('progress 50.0000%',text)

    def test_expected_progress_uses_actual_anchors_and_ignores_padding(self):
        import torch
        from .loaded_inference import predict_icl
        from .prefetch import LoadedRow
        scale=[0.,.2,1.]
        loaded=LoadedRow(dict(icl_reference=dict(progress=scale,explicit_progress=True),instruction='pick'),
                         images=[None]*32,references=[None]*3,indices=list(range(32)))
        def build(*args,reference_progress):
            self.assertEqual(reference_progress,scale)
            return dict(anchor_progress=torch.tensor([scale+[0.]*8]*len(args[3])))
        def model(anchor_progress):
            torch.testing.assert_close(anchor_progress[0,:3],torch.tensor(scale))
            logits=torch.tensor([.1,.2,.7]).log().repeat(len(anchor_progress),1)
            return dict(logits=torch.cat([logits,torch.full((len(logits),8),float('-inf'))],dim=1))
        adapter=SimpleNamespace(batch_size=7,processor=None,model=model,
            cfg=SimpleNamespace(data=SimpleNamespace(max_keyframes=11,max_pixels=None),model=SimpleNamespace(precision='bf16')))
        original=torch.Tensor.to
        def cpu_to(t,*args,**kwargs):
            if args and args[0]=='cuda:0':args=('cpu',)+args[1:]
            return original(t,*args,**kwargs)
        with patch('eval_astra_bench.loaded_inference.build_icl_inputs',side_effect=build),patch.object(torch.Tensor,'to',cpu_to),patch('torch.autocast',return_value=nullcontext()):
            values=predict_icl(adapter,loaded)
        self.assertEqual(len(values),32)
        for p in values:self.assertAlmostEqual(p,.74,places=6)


if __name__=='__main__':unittest.main()
