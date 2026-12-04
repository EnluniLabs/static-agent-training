"""Native Bridge parity, isolation and boundary checks (no training campaign)."""
import math
import random
import unittest
from unittest.mock import patch

from static_agent_training.initialize import I, K
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.experimental.agent_z_environment import NumberLine
from static_agent_training.experimental.agent_bridge import AgentBridge, evaluate
from static_agent_training.experimental.agent_bridge_accelerated import NativeBridge


class NativeBridgeTests(unittest.TestCase):
    def model(self, width=24, balanced=True, variant='mode'):
        structure, _ = Structure.develop([(I, K)], max_transitions=3)
        rng = random.Random(33)
        parents = []
        for regions in (2, 3):
            kwargs = {}
            if variant != 'legacy':
                kwargs['action_logits'] = [[rng.gauss(0, 1) for _ in range(9)] for _ in structure.pairs]
            if variant == 'mode':
                kwargs['mode_logits'] = [[rng.gauss(0, 1)] for _ in structure.pairs]
            parents.append(AgentZPlus(structure,
                [[rng.gauss(0, 1) for _ in range(width+1)] for _ in structure.pairs],
                [[rng.gauss(0, 1) for _ in range(width)] for _ in structure.pairs],
                regions=regions, balanced_input=balanced, **kwargs))
        features = sum(len(parent.ids) for parent in parents)
        return AgentBridge(parents, structure,
            [[rng.gauss(0, 1) for _ in range(features+1)] for _ in structure.pairs],
            [[[rng.gauss(0, 1) for _ in range(features)] for _ in range(10)] for _ in structure.pairs])

    def assert_nested_equal(self, expected, actual):
        if isinstance(expected, dict):
            self.assertEqual(expected.keys(), actual.keys())
            for key in expected:
                self.assert_nested_equal(expected[key], actual[key])
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual))
            for a, b in zip(expected, actual):
                self.assert_nested_equal(a, b)
        elif isinstance(expected, float):
            self.assertTrue(math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12), (expected, actual))
        else:
            self.assertEqual(expected, actual)

    def test_full_lifetime_parity_across_interfaces_and_learning_modes(self):
        for width, balanced, variant in ((8, False, 'legacy'), (24, False, 'legacy'),
                (8, False, 'categorical'), (24, False, 'categorical'),
                (8, False, 'mode'), (24, False, 'mode'), (24, True, 'mode')):
            model = self.model(width, balanced, variant)
            native = AgentBridge.from_data(model.to_data(), kernels=NativeBridge())
            original = native.to_data()
            for mode in ('off', 'empirical', 'structural', 'both'):
                with self.subTest(width=width, balanced=balanced, variant=variant, learning=mode):
                    options = dict(seed=99, trace=True, return_weights=True, round_limit=24, learning=mode)
                    tasks = [(0, 7), (-20, 20), (20, -20), (0, 0)]
                    self.assert_nested_equal(evaluate(model, tasks, **options), evaluate(native, tasks, **options))
                    self.assertEqual(native.to_data(), original)

    def test_native_lifetime_has_no_python_agent_or_environment_callbacks(self):
        model = self.model()
        expected = evaluate(model, [(0, 7), (-20, 20)], seed=23, learning='both', trace=True, return_weights=True)
        model.kernels = NativeBridge()
        with (patch.object(AgentBridge, 'step', side_effect=AssertionError('Python bridge step')),
              patch.object(AgentBridge, 'activate', side_effect=AssertionError('Python bridge activation')),
              patch.object(AgentBridge, 'beliefs', side_effect=AssertionError('Python bridge beliefs')),
              patch.object(AgentZPlus, 'activate', side_effect=AssertionError('Python expert activation')),
              patch.object(NumberLine, 'interpret', side_effect=AssertionError('Python environment'))):
            actual = evaluate(model, [(0, 7), (-20, 20)], seed=23, learning='both', trace=True, return_weights=True)
        self.assert_nested_equal(expected, actual)

    def test_native_rejects_unsupported_region_count_and_malformed_parameters(self):
        model = self.model()
        model.parents[0].regions = 9
        with self.assertRaises(ValueError):
            NativeBridge().evaluate(model, [(0, 1)], seed=1)
        model = self.model()
        model.predictions[0][0].pop()
        with self.assertRaises(ValueError):
            NativeBridge().evaluate(model, [(0, 1)], seed=1)
        model = self.model()
        model.parents[1].action_logits[0].pop()
        with self.assertRaises(ValueError):
            NativeBridge().evaluate(model, [(0, 1)], seed=1)

    def test_saturated_finite_logits_and_zero_compatibility_fallback(self):
        model = self.model()
        # Put all embedding mass on a terminal anchor. Its alternative successor
        # compatibilities underflow to zero, so the policy must remain uniform.
        preferred = model.ids[-1]
        for key, row in zip(model.ids, model.embedding):
            row[:] = [1000. if key == preferred else -1000.] + [0.] * model.features
        for pair in model.predictions:
            for row in pair:
                for i in range(len(row)):
                    row[i] = 1000. if i % 2 else -1000.
        for key in model.ids:
            policy = model.policy(key, (0, 3, 9))
            self.assertTrue(all(math.isfinite(value) for value in policy))
            self.assertAlmostEqual(sum(policy), 1.)
        options = dict(seed=33, learning='both', trace=True, return_weights=True, round_limit=12)
        expected = evaluate(model, [(0, 7), (-20, 20)], **options)
        model.kernels = NativeBridge()
        actual = evaluate(model, [(0, 7), (-20, 20)], **options)
        self.assert_nested_equal(expected, actual)
        self.assertTrue(math.isfinite(actual['mean_empirical_error']))
        self.assertTrue(math.isfinite(actual['mean_structural_error']))

    def test_empty_tasks_and_already_solved_episode(self):
        model = self.model()
        model.kernels = NativeBridge()
        for tasks in ([], [(0, 0)]):
            result = evaluate(model, tasks, seed=1, trace=True, return_weights=True)
            self.assertEqual(result['rounds'], 0)
            self.assertEqual(result['successes'], len(tasks))
            self.assertEqual(result['embedding'], model.embedding)
            self.assertEqual(result['predictions'], model.predictions)
            self.assertEqual(result['trace'], [])
