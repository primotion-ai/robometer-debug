"""End-to-end queue postprocessing without loading a GPU model."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from .core import load_benchmark, read_jsonl, prediction_row
from . import run_output_queue


class QueueScoringTests(unittest.TestCase):
    def test_two_completed_jobs_are_scored_and_summarized_by_task(self):
        root=Path(__file__).resolve().parents[1]
        benchmark=root/'eval_astra_bench/fixtures/ood_equal_keyframes_v1'
        info,rows=load_benchmark(benchmark)
        targets={r['trajectory_id']:r for r in read_jsonl(benchmark/'targets.jsonl')}
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)
            source=output/'oracle.jsonl'
            source.write_text(''.join(json.dumps(prediction_row(info,r,targets[r['trajectory_id']]['progress']))+'\n' for r in rows))
            jobs=[]
            for i in range(2):
                dest=output/f'test{i}'/'predictions.jsonl'
                code='from pathlib import Path; import shutil,sys; p=Path(sys.argv[2]); p.parent.mkdir(); shutil.copyfile(sys.argv[1],p)'
                jobs.append(dict(name=f'test{i}',batch_size=1,output=str(dest),
                                 command=[sys.executable,'-c',code,str(source),str(dest)]))
            plan=dict(workspace=str(root),output_root=str(output),benchmark=str(benchmark),
                      benchmark_id=info['benchmark_id'],tmux_session='test',gpus=[0,1],
                      source_sha256={},score_after_predict=True,jobs=jobs)
            path=output/'plan.json';path.write_text(json.dumps(plan))
            sleep=time.sleep
            with patch.object(sys,'argv',['queue','--plan',str(path)]), \
                    patch.object(run_output_queue.time,'sleep',side_effect=lambda _:sleep(.05)), \
                    contextlib.redirect_stdout(io.StringIO()):
                run_output_queue.main()
            result=json.loads((output/'summary.json').read_text())
            self.assertEqual(len(result['results']),2)
            self.assertTrue(all(r['within_accuracy']==r['cross_accuracy']==1 for r in result['results']))
            self.assertEqual(len(json.loads((output/'by_task/per_task.json').read_text())['rows']),80)
            self.assertTrue(all(r['state']=='complete' for r in json.loads((output/'status.json').read_text())['jobs'].values()))


if __name__=='__main__':unittest.main()
