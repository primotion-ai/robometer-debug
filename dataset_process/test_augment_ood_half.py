import unittest
import numpy as np
import torch

from dataset_process.augment_ood_half import half_values
from dataset_process.merge_libero import make_indices


class HalfTrajectoryTests(unittest.TestCase):
    def example(self):
        # Original failure may still be selected by Astra success. Geometry is
        # deliberately non-square to detect accidental spatial truncation.
        frames=np.arange(32*6*10*3,dtype=np.uint8).reshape(32,6,10,3)
        row=dict(id='parent',task='pick',data_source='source',is_robot=True,
                 quality_label='failure',partial_success=.3,frames='old.npz',
                 frames_path='original_full.mp4',frames_shape=list(frames.shape),
                 num_frames=32,frames_processed=True,embeddings_path='old.pt',
                 video_embedding_shape=[32,8],text_embedding_shape=[4],
                 preference_group_id='old-group',preference_rank=1)
        embedding=dict(video_embeddings=torch.arange(32*8).reshape(32,8),
                       text_embedding=torch.arange(4),video_shape=torch.Size([32,8]),text_shape=torch.Size([4]))
        return row,frames,embedding

    def test_exact_temporal_prefix_and_no_mutation(self):
        row,frames,emb=self.example()
        child,short,derived=half_values(row,frames,emb,'subset',10)
        self.assertEqual(child['id'],'parent-half')
        self.assertEqual(child['quality_label'],'suboptimal')
        self.assertEqual(child['frames_shape'],[16,6,10,3])
        self.assertIsNone(child['frames_path'])
        self.assertIsNone(child['partial_success'])
        self.assertIsNone(child['preference_rank'])
        np.testing.assert_array_equal(short,frames[:16])
        torch.testing.assert_close(derived['video_embeddings'],emb['video_embeddings'][:16])
        torch.testing.assert_close(derived['text_embedding'],emb['text_embedding'])
        short[0]=0;derived['video_embeddings'][0]=999
        self.assertNotEqual(int(emb['video_embeddings'][0,0]),999)
        self.assertTrue(np.any(frames[0]!=0))
        self.assertEqual(row['quality_label'],'failure')
        self.assertEqual(row['num_frames'],32)

    def test_child_is_negative_and_original_index_is_preserved(self):
        row,frames,emb=self.example();row['quality_label']='successful';row['partial_success']=None
        child,_,_=half_values(row,frames,emb,'subset',1)
        idx=make_indices([row,child])
        self.assertEqual(idx['optimal_by_task']['pick'],[0])
        self.assertEqual(idx['suboptimal_by_task']['pick'],[1])
        self.assertEqual(idx['quality_indices']['suboptimal'],[1])
        self.assertEqual(idx['task_indices']['pick'],[0,1])
        self.assertEqual(idx['source_indices']['source'],[0,1])
        self.assertEqual(idx['partial_success_indices'],{})

    def test_invalid_parent_or_embedding_is_rejected(self):
        row,frames,emb=self.example()
        with self.assertRaises(ValueError):half_values(row,frames[:16],emb,'subset',1)
        row['id']='parent-half'
        with self.assertRaises(ValueError):half_values(row,frames,emb,'subset',1)
        row['id']='parent';emb['video_embeddings']=emb['video_embeddings'][:16]
        with self.assertRaises(ValueError):half_values(row,frames,emb,'subset',1)


if __name__=='__main__':unittest.main()
