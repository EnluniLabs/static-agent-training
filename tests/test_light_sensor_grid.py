"""Light sensor interface checks for 24-bit S+ navigation."""
import unittest
from static_agent_training.experimental.light_sensor_grid import (
    SIZE, SENSORS, SCALE, brightness, measurements, observation,
    sample_tasks, task_split, eligible_tasks, MOVEMENT_VECTORS, move, physical_action_codes,
)


class LightSensorTests(unittest.TestCase):
    def test_fixed_width_and_distinguishable_goals(self):
        signals = measurements()
        self.assertEqual(len(SENSORS), 4)
        self.assertEqual(len(signals), SIZE * SIZE)
        self.assertTrue(all(0 <= signal < 1 << 12 for signal in signals))
        self.assertGreaterEqual(len(set(signals)), 70)
        for start, goal in sample_tasks(11, 100, task_split(11)['training']):
            self.assertNotEqual(signals[start], signals[goal])
            self.assertEqual(observation(start, goal, signals) & 0xfff, signals[goal])
            self.assertEqual(observation(start, goal, signals) >> 12, signals[start])

    def test_multiple_cardinal_step_sizes(self):
        self.assertEqual(len(MOVEMENT_VECTORS), 12)
        self.assertEqual(set(MOVEMENT_VECTORS),
                         {(distance * sign, 0) for distance in (1, 3, 5) for sign in (-1, 1)}
                         | {(0, distance * sign) for distance in (1, 3, 5) for sign in (-1, 1)})
        center = 4 * SIZE + 4
        self.assertEqual(move(center, 0), 4 * SIZE)
        self.assertEqual(move(center, 2), center - 1)
        self.assertEqual(move(center, 11), 4 * SIZE + 8)
        self.assertEqual(move(center, 8), 8 * SIZE + 4)
        self.assertEqual(move(0, 0), 0)
        self.assertEqual(move(0, 3), 0)
        self.assertEqual(sorted(physical_action_codes()), list(range(12)))

    def test_goals_have_measurable_light_influence(self):
        lamps = brightness()
        tasks = eligible_tasks(tuple(task_split(11)['training']))
        self.assertTrue(tasks)
        for start, goal in tasks:
            x, y = start % SIZE, start // SIZE
            gx, gy = goal % SIZE, goal // SIZE
            effect = False
            for ox, oy in SENSORS:
                sx, sy = x + ox, y + oy
                total = sum(lamps[yy * SIZE + xx] /
                            (1 + 2 * ((xx - sx) ** 2 + (yy - sy) ** 2))
                            for yy in range(SIZE) for xx in range(SIZE))
                contribution = lamps[goal] / (1 + 2 * ((gx - sx) ** 2 + (gy - sy) ** 2))
                effect |= round(total / SCALE) != round((total - contribution) / SCALE)
            self.assertTrue(effect)
