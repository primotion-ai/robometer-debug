"""Offline tests: synthetic website snapshots and media only, zero model calls."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from robometer.icl_progress.astra import (AstraTrajectoryStore, file_sha, freeze_manifest,
                                          prepare_manifest, read_label)
from robometer.icl_progress.collator import ICLCollator, build_conversation
from robometer.icl_progress.config import load_config
from robometer.icl_progress.data import ICLBatchDataset
from robometer.icl_progress.targets import (collect_progress_batch, has_valid_icl, plateau_edge,
    progress_soft_target, select_progress_keys)


def fixture(root):
    """The production ingestion API, exercised with an isolated SQLite file."""
    cfg = load_config('4b').data
    cfg.dataset_mix = OmegaConf.create({'toy': True, 'ood': False})
    cfg.labels_root = str(root)
    cfg.status_backup = str(root / 'backup.sqlite3')
    cfg.path_maps = OmegaConf.create([{'old': '/producer', 'new': str(root)}])
    conn = sqlite3.connect(cfg.status_backup)
    conn.executescript('''
    CREATE TABLE datasets(id TEXT,revision INTEGER);
    CREATE TABLE groups(ds TEXT,id TEXT,body TEXT);
    CREATE TABLE records(ds TEXT,id TEXT,body TEXT,decision TEXT);
    CREATE TABLE results(ds TEXT,tid TEXT,batch TEXT,body TEXT);
    CREATE TABLE workspace_hidden_groups(ds TEXT,gid TEXT);
    INSERT INTO datasets VALUES('toy',1);
    ''')
    for gid in ('g1', 'g2', 'returned_group', 'hidden_group', 'disabled_group'):
        body = dict(instruction='same instruction', id=gid)
        if gid == 'returned_group': body['return_review'] = {'status': 'pending'}
        if gid == 'disabled_group': body['annotation_enabled'] = False
        conn.execute('INSERT INTO groups VALUES(?,?,?)', ('toy', gid, json.dumps(body)))
    conn.execute('INSERT INTO workspace_hidden_groups VALUES(?,?)', ('toy', 'hidden_group'))
    np.savez(root / 'frames.npz', frames=np.zeros((3, 16, 16, 3), dtype=np.uint8))

    def add(tid, outcome='success', gid='g1', decision=None, result=True):
        dec = dict(status='included', group_id=gid, instruction='same instruction', subset_id='initial')
        dec.update(decision or {})
        body = dict(id=tid, num_frames=3, _npz='/producer/frames.npz', source='toy')
        conn.execute('INSERT INTO records VALUES(?,?,?,?)', ('toy', tid, json.dumps(body), json.dumps(dec)))
        if result:
            label = root / f'{tid}.json'
            label.write_text(json.dumps(dict(trajectory_id=tid, terminal_outcome={'label': outcome},
                frame_labels=[dict(frame_index=i, progress=p, base_progress=0.99) for i,p in enumerate([.5,.6,1])],
                reference_sha256='reference')))
            conn.execute('INSERT INTO results VALUES(?,?,?,?)', ('toy', tid, 'batch', json.dumps(dict(
                final=f'/producer/{tid}.json', final_sha256=file_sha(label), terminal=outcome))))
    add('success'); add('suboptimal', 'suboptimal'); add('failure', 'failure')
    add('other_task', gid='g2')
    add('unmarked', decision={'status': 'unreviewed'})
    add('excluded', decision={'status': 'excluded'})
    add('human_excluded', decision={'human_review': {'status': 'excluded'}})
    add('relabel', decision={'human_review': {'status': 'relabel'}, 'return_review': {'status': 'resolved'}})
    add('pending', decision={'return_review': {'status': 'pending'}})
    add('resolved', decision={'return_review': {'status': 'resolved'}})
    add('missing_result', result=False)
    add('group_return', gid='returned_group'); add('hidden', gid='hidden_group'); add('disabled', gid='disabled_group')
    conn.commit(); conn.close()
    return cfg


class AstraTests(unittest.TestCase):
    def test_filter_snapshot_and_resume_ignore_new_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg = fixture(root); out = root / 'run'
            with patch('numpy.load', side_effect=AssertionError('Metadata scan must not decode images')):
                manifest = prepare_manifest(cfg, out)
                store = AstraTrajectoryStore(cfg, manifest)
            rows = json.loads(manifest.read_text())['records']
            self.assertEqual({r['id'] for r in rows}, {'success','suboptimal','failure','other_task','resolved'})
            self.assertEqual(store.datasets['toy'][0]['progress'], (.5,.6,1))  # Not base_progress.
            self.assertTrue(all(Path(r['frames']).is_file() for r in rows))
            checkpoint = root / 'ckpt'; checkpoint.mkdir()
            (checkpoint/'training_manifest.json').write_bytes(manifest.read_bytes())
            (checkpoint/'icl_state.json').write_text(json.dumps({'manifest_sha256':file_sha(manifest)}))
            # Simulate newly completed work after training started.
            with sqlite3.connect(cfg.status_backup) as conn:
                conn.execute("UPDATE records SET decision=? WHERE id='excluded'", (json.dumps(dict(
                    status='included', group_id='g1', instruction='same instruction', subset_id='initial')),))
            resumed = prepare_manifest(cfg, root/'resumed', checkpoint)
            self.assertEqual(file_sha(manifest), file_sha(resumed))
            self.assertNotIn('excluded', {r['id'] for r in json.loads(resumed.read_text())['records']})
            cfg.dataset_mix.toy = False
            with self.assertRaisesRegex(ValueError, 'configuration mismatch'):
                AstraTrajectoryStore(cfg, resumed)

    def test_invalid_or_ambiguous_labels_stop_before_manifest(self):
        for kind in ('changed', 'ambiguous', 'missing_media'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temp:
                root = Path(temp); cfg = fixture(root); target = root/'manifest.json'
                if kind == 'changed': (root/'success.json').write_text('{}')
                elif kind == 'missing_media': (root/'frames.npz').unlink()
                else:
                    with sqlite3.connect(cfg.status_backup) as conn:
                        conn.execute("INSERT INTO results SELECT ds,tid,'another',body FROM results WHERE tid='success'")
                with self.assertRaises((ValueError, FileNotFoundError)): freeze_manifest(cfg, target)
                self.assertFalse(target.exists())

    def test_plateau_boundaries_random_choice_and_monotonicity(self):
        self.assertFalse(plateau_edge(.5,.51,.01))
        self.assertTrue(plateau_edge(.5,.508,.01))
        outcomes=set()
        for seed in range(100):
            keys=select_progress_keys([.5,.5,1],3,3,np.random.default_rng(seed))
            outcomes.add(keys)
            self.assertIsNone(select_progress_keys([.5,.508,.516],3,3,np.random.default_rng(seed)))
            self.assertIsNone(select_progress_keys([.5,.49,1],3,3,np.random.default_rng(seed)))
        self.assertEqual(outcomes,{(0,2),(1,2)})
        self.assertEqual(select_progress_keys([.5,.508,.516],3,3,np.random.default_rng(0),'keep'),(0,1,2))
        self.assertFalse(has_valid_icl([.5,.508,.516],3,'random_keep_one',.01))
        self.assertTrue(has_valid_icl([.5,.508,.516],3,'keep',.01))
        self.assertFalse(has_valid_icl([1,.5,0],3,'keep',.01))
        self.assertFalse(has_valid_icl([.5,.5,.5],3,'keep',.01))

    def test_progress_targets_ties_and_prompt(self):
        np.testing.assert_allclose(progress_soft_target([0,.2,1],.8),(0,.25,.75))
        np.testing.assert_allclose(progress_soft_target([0,.2,.2,1],.8),(0,.125,.125,.75))
        self.assertEqual(progress_soft_target([0,.2,.2,1],.2),(0,.5,.5,0))
        self.assertEqual(progress_soft_target([0,1],0),(1,0))
        self.assertEqual(progress_soft_target([0,1],1),(0,1))
        with self.assertRaises(ValueError): progress_soft_target([0,1],1.01)
        c=build_conversation('task',['a','b','c'],'q',reference_progress=[0,.2,1])
        text=''.join(x.get('text','') for x in c[0]['content'])
        self.assertIn('progress 20.0000%',text)
        self.assertNotIn('progress 50.0000%',text)
        self.assertNotIn('80.0000%',text)  # Current progress must not leak into prompt.

    def test_two_b_refill_retains_successes(self):
        calls=iter([None,'a',None,None,None,None,'b','c',None,None,None,None])
        items,count=collect_progress_batch(lambda:next(calls),3,2)
        self.assertEqual(items,['a','b','c']);self.assertEqual(count,12)
        with self.assertRaisesRegex(RuntimeError,'12 metadata candidates'):
            collect_progress_batch(lambda:None,3,2)

    def test_cross_trajectory_same_task_and_cursor_reproducibility(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);cfg=fixture(root);path=root/'manifest.json'
            value=freeze_manifest(cfg,path)
            # Isolate sampling from the hashed split; all fixture rows are train.
            for row in value['records']:row['split']='train'
            path.write_text(json.dumps(value));store=AstraTrajectoryStore(cfg,path)
            data=ICLBatchDataset(store,cfg,16,20,42)
            failure_seen=False;cross_seen=False
            with patch('numpy.load',side_effect=AssertionError('Sampling must not decode')):
                for i in range(20):
                    batch=data[i]
                    self.assertEqual(batch,data[i])
                    self.assertEqual(len(batch['samples']),16)
                    for s in batch['samples']:
                        a,q=s['trajectory'],s['query_trajectory'];selection=s['selection']
                        self.assertIn(a['outcome'],('success','suboptimal'))
                        self.assertEqual(a['group_id'],q['group_id'])
                        self.assertEqual(a['split'],q['split'])
                        self.assertTrue(0<=selection.query_progress<=1)
                        self.assertAlmostEqual(sum(p*z for p,z in zip(selection.target,selection.anchor_progress)),selection.query_progress)
                        failure_seen |= q['outcome']=='failure'; cross_seen |= a['id']!=q['id']
                self.assertEqual(data[9],ICLBatchDataset(store,cfg,16,20,42,offset=8)[1])
            self.assertTrue(failure_seen);self.assertTrue(cross_seen)

    def test_query_search_stops_at_five_rounds_without_media(self):
        cfg=load_config('4b').data;cfg.max_candidate_rounds=1
        ref=dict(id='r',num_frames=3,progress=(.5,.6,1),group_id='g')
        other=dict(id='q',num_frames=3,progress=(0,0,0),group_id='g')
        store=SimpleNamespace(indices={'train':{'toy':[0]}},datasets={'toy':[ref,other]},
                              task_rows={'train':{('toy','g'):[0,1]}})
        class Outside:
            query_draws=0
            def choice(self,*a,**kw):return 0
            def integers(self,high):
                if high==2:self.query_draws+=1;return 1
                return 0
        rng=Outside();data=ICLBatchDataset(store,cfg,1,1,42)
        with patch('robometer.icl_progress.targets.select_progress_keys',return_value=(0,1,2)):
            with self.assertRaises(RuntimeError):data._astra_batch(rng)
        self.assertEqual(rng.query_draws,2*5*8)

    def test_raw_flattened_and_encoded_npz(self):
        collator=object.__new__(ICLCollator)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'frames.npz';arr=np.zeros((3,16,16,3),dtype=np.uint8);arr[1]=123
            for flat in (False,True):
                np.savez(path,frames=arr.flatten() if flat else arr,shape=arr.shape)
                images=collator._load_images(path,[1,0],3)
                self.assertEqual(np.asarray(images[0])[0,0,0],123)
            import io
            from PIL import Image
            images=[]
            for frame in arr:
                b=io.BytesIO();Image.fromarray(frame).save(b,format='PNG');images.append(b.getvalue())
            np.savez(path,frames=np.asarray(images))
            self.assertEqual(np.asarray(collator._load_images(path,[1],3)[0])[0,0,0],123)
            with self.assertRaises(ValueError):collator._load_images(path,[1],4)

    def test_validation_mae_uses_actual_anchor_positions(self):
        from robometer.icl_progress.train import evaluate
        class Model:
            def eval(self):pass
            def train(self):pass
            def __call__(self,**batch):
                return dict(logits=torch.tensor([[-1000.,np.log(.25),np.log(.75)]]),loss=torch.tensor(1.))
        accelerator=SimpleNamespace(device=torch.device('cpu'),reduce=lambda x,reduction:x)
        batch=dict(anchor_mask=torch.ones(1,3,dtype=torch.bool),labels=torch.tensor([[0.,0.,1.]]),
                   anchor_progress=torch.tensor([[0.,.2,1.]]))
        metrics=evaluate(Model(),[batch],accelerator)
        self.assertAlmostEqual(metrics['eval/progress_mae'],.2,places=6)

    def test_recipes_and_keep_ablation(self):
        for model in ('4b','27b','27b_lora'):
            cfg=load_config(model)
            self.assertEqual(cfg.data.backend,'astra')
            self.assertEqual(cfg.data.min_keyframes,3)
            self.assertFalse(cfg.data.dataset_mix.ood)
            self.assertFalse(cfg.data.dataset_mix.roboreward_train)
            self.assertEqual(load_config(model,['data.plateau_policy=keep']).data.plateau_policy,'keep')
        for override in ('data.current_max_rounds=0','data.plateau_threshold=0','data.min_keyframes=2'):
            with self.assertRaises(ValueError):load_config('4b',[override])


if __name__=='__main__':unittest.main()
