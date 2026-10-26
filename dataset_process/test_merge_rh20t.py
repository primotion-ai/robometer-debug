"""Verify unequal human/robot pools retain all labels and standard cache layout and global task indices."""
import json
import shutil
from pathlib import Path
import tempfile
import unittest

from datasets import Dataset, disable_progress_bars
import numpy as np

from dataset_process.merge_rh20t import SOURCES, convert
from dataset_process.materialize_rh20t import materialize


def fixture(root, mismatch=False, bad_flag=False, multiple_tasks=False):
    for side, key in SOURCES.items():
        directory=root/key
        (directory/'frames').mkdir(parents=True)
        rows=[]
        for i in range(2 if side=='human' else 3):
            identifier=f'{side}-{i}'
            asset=directory/'frames'/f'{identifier}.npz'
            np.savez(asset, frames=np.zeros((6,2,2,3),dtype=np.uint8))
            rows.append(dict(id=identifier, task='other' if (mismatch and side=='robot') or (multiple_tasks and i==0) else 'same instruction',
                             quality_label='failure' if i==0 else 'successful',
                             is_robot=True if bad_flag else side=='robot', data_source=f'rh20t_{side}',
                             frames=str(asset), embeddings_path=None, lang_vector=[0.1],
                             frames_shape=[6,2,2,3],num_frames=6))
        Dataset.from_list(rows).save_to_disk(str(directory/'processed_dataset'))


class MergeRH20TTests(unittest.TestCase):
    def setUp(self):
        disable_progress_bars()

    def test_unequal_groups_preserve_all_rows_and_indices(self):
        for mode in ('symlink','copy'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)/'input';out=Path(tmp)/'output';fixture(root)
                summary=convert(root,out,mode)
                self.assertEqual(summary['retained_counts'],dict(human=2,robot=3,total=5,successful=3,failure=2,suboptimal=0))
                self.assertTrue((out/'processed_dataset').is_dir())
                self.assertEqual(list(out.glob('rh20t_task_*')),[])
                ds=Dataset.load_from_disk(str(out/'processed_dataset'))
                self.assertEqual(list(ds['is_robot']),[False,False,True,True,True])
                self.assertEqual(list(ds['source_group']),['human','human','robot','robot','robot'])
                self.assertEqual(list(ds['source_row_index']),[0,1,0,1,2])
                idx=json.loads((out/'index_mappings.json').read_text())
                self.assertEqual(idx['human_trajectories'],[0,1])
                self.assertEqual(idx['robot_trajectories'],[2,3,4])
                provenance=json.loads((out/'trajectory_sources.json').read_text())
                self.assertEqual(len(provenance),len(ds))
                for i, record in enumerate(provenance):
                    self.assertEqual(record,dict(row_index=i,id=ds[i]['id'],task=ds[i]['task'],
                        source_group=ds[i]['source_group'],source_dataset_key=ds[i]['source_dataset_key'],
                        source_row_index=ds[i]['source_row_index']))
                for group in ('human','robot'):
                    self.assertEqual([r['row_index'] for r in provenance if r['source_group']==group],
                                     idx[group+'_trajectories'])
                self.assertEqual(idx['suboptimal_by_task']['same instruction'],[0,2])
                info=json.loads((out/'dataset_info.json').read_text())
                self.assertEqual(info['dataset_path'],'local/rh20t_all')
                self.assertEqual(info['subset'],out.name)
                for row in ds:
                    path=out.parent/row['frames']
                    self.assertEqual(path.is_symlink(),mode=='symlink')
                    with np.load(path) as data:self.assertEqual(data['frames'].shape,(6,2,2,3))
                with self.assertRaises(FileExistsError):convert(root,out)

    def test_multiple_tasks_use_dataset_row_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'input';out=Path(tmp)/'rh20t_all'
            fixture(root,multiple_tasks=True)
            summary=convert(root,out)
            ds=Dataset.load_from_disk(str(out/'processed_dataset'))
            idx=json.loads((out/'index_mappings.json').read_text())
            sources=json.loads((out/'task_source_indices.json').read_text())
            self.assertEqual(summary['retained_tasks'],2)
            self.assertEqual(sources,{'other':{'human':[0],'robot':[1]},
                                     'same instruction':{'human':[2],'robot':[3,4]}})
            for task,groups in sources.items():
                self.assertEqual(sorted(groups['human']+groups['robot']),idx['task_indices'][task])
                for group,indices in groups.items():
                    for i in indices:
                        self.assertEqual(ds[i]['task'],task)
                        self.assertEqual(ds[i]['source_group'],group)
            self.assertEqual(sorted(i for groups in sources.values() for ids in groups.values() for i in ids),list(range(len(ds))))

    def test_portable_default_and_materialized_copy(self):
        for mode in ('default', 'materialized'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)/'input';out=Path(tmp)/'rh20t_all';fixture(root)
                if mode=='default':
                    convert(root,out)
                else:
                    convert(root,out,asset_mode='symlink')
                    report=materialize(out,workers=2)
                    self.assertEqual(report['files_materialized'],5)
                    self.assertEqual(report['symlinks_remaining'],0)
                self.assertEqual(json.loads((out/'manifest.json').read_text())['asset_mode'],'copy')
                self.assertFalse(any(p.is_symlink() for p in out.rglob('*')))
                # A new location and deleted sources must not affect frame loading.
                destination=Path(tmp)/'another_machine'
                destination.mkdir()
                out.rename(destination/'rh20t_all')
                shutil.rmtree(root)
                ds=Dataset.load_from_disk(str(destination/'rh20t_all/processed_dataset'))
                for row in ds:
                    with np.load(destination/row['frames']) as data:
                        self.assertEqual(data['frames'].shape,(6,2,2,3))

    def test_mismatched_tasks_or_flags_do_not_publish(self):
        for args in ({'mismatch':True},{'bad_flag':True}):
            with self.subTest(args=args),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)/'input';out=Path(tmp)/'output';fixture(root,**args)
                with self.assertRaises(ValueError):convert(root,out)
                self.assertFalse(out.exists())

    def test_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'input';out=Path(tmp)/'output';fixture(root)
            self.assertEqual(convert(root,out,dry_run=True)['retained_tasks'],1)
            self.assertFalse(out.exists())


if __name__=='__main__':unittest.main()
