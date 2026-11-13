"""Tests for the selection rules that determine imported trajectories."""
import unittest

from dataset_process.convert_robofac import select, task_identity


def group(domain, success, failure, camera='simulation', family='PickCube', instruction='Pick the cube.'):
    tid = task_identity(domain, family, instruction)
    return [dict(task_id=tid, domain=domain, task_family=family, instruction=instruction,
                 camera=camera, success=s, source_video=f'{domain}/{family}/{camera}/{s}_{i}.mp4')
            for s, count in ((True, success), (False, failure)) for i in range(count)]


class SelectionTests(unittest.TestCase):
    def test_simulation_thresholds_are_strict_and_quota_is_two_three(self):
        for successes, failures, expected in [(2, 10, 0), (10, 4, 0), (3, 5, 5)]:
            selected, _ = select(group('simulation', successes, failures), 42)
            self.assertEqual(len(selected), expected)
            if selected:
                self.assertEqual(sum(r['success'] for r in selected), 2)

    def test_realworld_above_only_and_episode_not_double_counted(self):
        records = group('realworld', 6, 18, 'above') + group('realworld', 6, 18, 'rightfront')
        selected, tasks = select(records, 42)
        self.assertEqual(len(selected), 20)
        self.assertEqual(sum(r['success'] for r in selected), 5)
        self.assertEqual({r['camera'] for r in selected}, {'above'})
        self.assertEqual(tasks[0]['available_failure'], 18)

    def test_order_independent_seeded_selection_and_domain_identity(self):
        records = group('realworld', 9, 30, 'above') + group('simulation', 9, 30)
        a, _ = select(records, 42)
        b, _ = select(list(reversed(records)), 42)
        c, _ = select(records, 43)
        self.assertEqual(a, b)
        self.assertNotEqual([r['id'] for r in a], [r['id'] for r in c])
        self.assertEqual(len({r['task_id'] for r in a}), 2)
        self.assertEqual(len({r['id'] for r in a}), 25)

    def test_tools_task_excluded_even_if_labels_change(self):
        selected, tasks = select(group('simulation', 9, 30, family='ToolsTask'), 42)
        self.assertEqual(selected, [])
        self.assertEqual(tasks, [])


if __name__ == '__main__':
    unittest.main()
