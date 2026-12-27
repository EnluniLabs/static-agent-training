import unittest

from static_agent_training.experimental.oriented_light_grid import (
    STATE_COUNT, ACTION_COUNT, SIZE, measurements, state, parts, transition,
    task_split, eligible_tasks, sample_tasks, random_success, difference_signal
)
from static_agent_training.experimental.light_sensor_grid import physical_action_codes


class OrientedWorldTests(unittest.TestCase):
    def test_turns_and_relative_movements(self):
        center = state(40, 0)
        self.assertEqual(parts(transition(center, 0)), (40, 3))
        self.assertEqual(parts(transition(center, 1)), (40, 1))
        self.assertEqual(parts(transition(center, 2)), (31, 0))
        self.assertEqual(parts(transition(center, 5)), (49, 0))
        self.assertEqual(parts(transition(center, 8)), (39, 0))
        self.assertEqual(parts(transition(center, 10)), (41, 0))

    def test_views_and_goals(self):
        views = measurements()
        self.assertEqual(len(views), STATE_COUNT)
        self.assertGreater(len(set(views)), 100)
        self.assertEqual(difference_signal(views[40], views[40]), 0)
        for start, goal in sample_tasks('test', 100, task_split()['assessment']):
            self.assertNotEqual(views[start], views[goal])
            self.assertLessEqual(abs(start % 81 % 9 - goal % 81 % 9)
                                 + abs(start % 81 // 9 - goal % 81 // 9), 3)

    def test_axis_specialists(self):
        split = task_split()
        for axis in ('horizontal', 'vertical'):
            tasks = sample_tasks('axis-test', 100, split['training'], axis)
            for start, goal in tasks:
                x0, y0 = (start % 81) % 9, (start % 81) // 9
                x1, y1 = (goal % 81) % 9, (goal % 81) // 9
                if axis == 'horizontal':
                    self.assertEqual(y0, y1)
                    self.assertNotEqual(x0, x1)
                else:
                    self.assertEqual(x0, x1)
                    self.assertNotEqual(y0, y1)

    def test_random_baseline(self):
        tasks = sample_tasks('baseline', 10, task_split()['assessment'])
        value = random_success(tasks)
        self.assertGreater(value, 0.0)
        self.assertLess(value, 1.0)


class OrientedGpuTests(unittest.TestCase):
    def test_motor_actions_and_view_goal(self):
        from static_agent_training.initialize import I, pair_id, term_id
        from static_agent_training.experimental.agent_s import AgentS
        from static_agent_training.experimental.agent_s_plus import AgentSPlus
        from static_agent_training.experimental.agent_s_plus_learning_gpu import scores
        views = measurements()
        start = state(40, 0)
        key = pair_id(I, I)
        term = term_id(I)
        order = physical_action_codes()
        for action in range(ACTION_COUNT):
            goal = transition(start, action)
            if views[goal] == views[start]:
                continue
            logits = [-1000.0] * ACTION_COUNT
            logits[order.index(action)] = 1000.0
            base = AgentS({key: (I, I)}, [[0.0]*25], [[0.0]*24],
                          [logits], [[1000.0]], terms={term: I},
                          width=24, regions=1, balanced_input=True,
                          action_count=ACTION_COUNT)
            row = scores([AgentSPlus(base)], [(start, goal)], seed=99,
                         environment='light-grid-oriented', learning=False,
                         round_limit=1, chains_per_region=1)[0]
            self.assertEqual(row['successes'], 1, f'action {action}')
            self.assertEqual(row['actions'], 1, f'action {action}')
        duplicate = next((a, b) for a in range(STATE_COUNT)
                         for b in range(a+1, STATE_COUNT)
                         if views[a] == views[b])
        base = AgentS({key: (I, I)}, [[0.0]*25], [[0.0]*24],
                      [[0.0]*ACTION_COUNT], [[1000.0]], terms={term: I},
                      width=24, regions=1, balanced_input=True,
                      action_count=ACTION_COUNT)
        row = scores([AgentSPlus(base)], [duplicate], seed=99,
                     environment='light-grid-oriented', learning=False,
                     round_limit=1, chains_per_region=1)[0]
        self.assertEqual(row['successes'], 1)
        self.assertEqual(row['actions'], 0)


if __name__ == '__main__':
    unittest.main()
