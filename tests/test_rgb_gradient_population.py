"""RGB888 task packing and exact population batching on CUDA."""

import random
import unittest
from unittest.mock import patch

import numpy as np

from static_agent_training.experimental.universal_grid import rgb_gradient, rgb_measurement


class RGBGradientPopulationTests(unittest.TestCase):
    def setUp(self):
        try:
            from static_agent_training.experimental import agent_s_plus_rgb332 as rgb
        except ImportError as exc:
            self.skipTest(str(exc))
        self.rgb = rgb

    def test_visible_goal_colour_is_packed_across_word_boundaries(self):
        with patch.object(self.rgb.cp, "asarray", np.asarray):
            tasks, scenes = self.rgb.tasks(11, 48, "rgb888-gradient")

        self.assertEqual(scenes.shape, (48, 100, 37))
        ground = rgb_gradient(10, 8)
        offsets = set()
        for (start, goal), scene in zip(tasks, scenes):
            dx, dy = int(goal % 10 - start % 10), int(goal // 10 - start // 10)
            self.assertTrue(0 < max(abs(dx), abs(dy)) <= 3)
            offset = (dy + 3) * 7 + dx + 3
            offsets.add((offset * 24) % 32)

            view = rgb_measurement(ground, 10, 7, int(start), 8)
            start_words = tuple(map(int, scene[start]))
            packed = sum(word << (32 * j) for j, word in enumerate(start_words))
            encoded = (packed >> (offset * 24)) & 0xffffff
            expected = int(f"{view[offset]:024b}"[::-1], 2)
            self.assertEqual(encoded, expected)
            self.assertNotEqual(view[offset], ground[goal])
        self.assertTrue({16, 24} <= offsets, "expected two kinds of cross-word goals")

    def _models(self, seed, regions):
        try:
            if not self.rgb.cp.cuda.runtime.getDeviceCount():
                self.skipTest("No CUDA device")
        except self.rgb.cp.cuda.runtime.CUDARuntimeError as exc:
            self.skipTest(str(exc))

        from static_agent_training.evolution import TrainingConfig
        from static_agent_training.experimental.agent_s_experiment import build
        from static_agent_training.initialize import generate_term

        config = TrainingConfig()
        rng = random.Random(seed)
        models = [
            build(
                [(generate_term(rng, config.mutation.generator),
                  generate_term(rng, config.mutation.generator))
                 for _ in range(config.initial_pairs)],
                [config.chain_budget] * config.initial_pairs,
                rng,
                config,
                sensory_width=1200,
                sensory_regions=regions,
            )[0]
            for _ in range(3)
        ]
        return models

    def test_four_region_population_replay(self):
        # First three candidates and first eight training tasks from the
        # seed-11 run, recorded with the original shared-memory solver.
        models = self._models(11, 4)
        field = self.rgb.tasks("rgb332:11:train:1", 8, "rgb888-gradient")
        replay = "rgb332:11:replay:1"
        progress = []
        values, winner = self.rgb.score_population(
            models, field, replay, 2, lambda _: None,
            on_progress=lambda done, episodes: progress.append((done, episodes)),
        )
        self.assertEqual(progress, [(0, 16), (2, 24)])
        np.testing.assert_array_equal(values, [
            [2, 35, 226, 82, 109, 0, 10, 0, 28, 0, 887, 58, 0],
            [2, 31, 206, 86, 98, 0, 14, 0, 11, 0, 554, 47, 0],
            [1, 37, 260, 92, 124, 0, 8, 0, 21, 0, 777, 55, 0],
        ])
        # The first candidate must win the tie, including its complete
        # covering. Exercise the no-cost-cache, single-warp path as well.
        reference, covering = self.rgb.scores(
            models[:1], field, replay, optimize_cover=False, retain=True
        )
        np.testing.assert_array_equal(values[:1], reference)
        for actual, expected in zip(winner, covering):
            self.rgb.cp.testing.assert_array_equal(actual, expected)

    def test_eight_region_chunking_matches_unbatched_learning(self):
        models = self._models(17, 8)
        field = self.rgb.tasks(23, 4, "rgb888-gradient")
        reference, reference_cover = self.rgb.scores(
            models, field, 17, retain=True, batch_size=3
        )
        batched, batched_cover = self.rgb.scores(
            models, field, 17, retain=True, batch_size=2, episode_chunk=2
        )
        np.testing.assert_array_equal(reference, batched)
        self.assertGreater(int(self.rgb.cp.asnumpy(reference_cover[2]).sum()), 0)
        for reference_part, batched_part in zip(reference_cover, batched_cover):
            self.rgb.cp.testing.assert_array_equal(reference_part, batched_part)
