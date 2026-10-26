"""Exercise grouping, rebased indices, portable paths, and fail-before-publish behavior."""
import json
from pathlib import Path
import tempfile
import unittest

from datasets import Dataset, disable_progress_bars
import numpy as np

from dataset_process.merge_libero import convert, source_keys, task_key


def fixture(root):
    for source, _ in source_keys(['10']):
        failure = 'failure' in source
        directory = root / source
        (directory / 'frames').mkdir(parents=True)
        rows = []
        tasks = ['shared instruction', 'failure only'] if failure else ['shared instruction', 'success only']
        for i, task in enumerate(tasks):
            identifier = f'{"failure" if failure else "success"}-{i}'
            asset = directory / 'frames' / f'{identifier}.npz'
            np.savez(asset, frames=np.zeros((6, 2, 2, 3), dtype=np.uint8))
            rows.append(dict(id=identifier, task=task, quality_label='failure' if failure else 'successful',
                             is_robot=True, data_source=source, lang_vector=[0.1, 0.2],
                             frames=f'./processed_datasets/{source}/frames/{asset.name}',
                             frames_shape=[6, 2, 2, 3], num_frames=6, embeddings_path=None))
        if failure:
            for row in rows: row['partial_success'] = None
        Dataset.from_list(rows).save_to_disk(str(directory / 'processed_dataset'))


class MergeLiberoTests(unittest.TestCase):
    def setUp(self):
        disable_progress_bars()

    def test_conversion_keeps_success_tasks_rebases_indices_and_preserves_labels(self):
        for mode in ('symlink', 'copy'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)/'input';output=Path(tmp)/'out';fixture(root)
                summary=convert(root,output,['10'],mode)
                self.assertEqual(summary['retained_counts'],dict(total=3,successful=2,failure=1,suboptimal=0))
                self.assertEqual(summary['retained_tasks'],2)
                self.assertEqual(summary['excluded_tasks'][0]['task'],'failure only')
                self.assertFalse((output/'libero_all').exists())
                self.assertEqual(len(list(output.glob('*/processed_dataset'))),2)
                cache=output/task_key('shared instruction')
                ds=Dataset.load_from_disk(str(cache/'processed_dataset'))
                self.assertEqual(list(ds['quality_label']),['successful','failure'])
                idx=json.loads((cache/'index_mappings.json').read_text())
                self.assertEqual(idx['task_indices'],{'shared instruction':[0,1]})
                self.assertEqual(idx['optimal_by_task'],{'shared instruction':[0]})
                self.assertEqual(idx['suboptimal_by_task'],{'shared instruction':[1]})
                self.assertEqual(list(ds['source_row_index']),[0,0])
                for row in ds:
                    asset=output/row['frames']
                    self.assertEqual(asset.is_symlink(),mode=='symlink')
                    with np.load(asset) as data:self.assertEqual(data['frames'].shape,(6,2,2,3))
                with self.assertRaises(FileExistsError):convert(root,output,['10'],mode)

    def test_dry_run_and_missing_asset_do_not_publish_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'input';output=Path(tmp)/'out';fixture(root)
            convert(root,output,['10'],dry_run=True)
            self.assertFalse(output.exists())
            source=next(source_keys(['10']))[0]
            (root/source/'frames/success-0.npz').unlink()
            with self.assertRaises(FileNotFoundError):convert(root,output,['10'])
            self.assertFalse(output.exists())


if __name__=='__main__':unittest.main()
