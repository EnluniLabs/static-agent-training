"""GPU parity and state isolation for the light-grid learning bridge."""
import unittest

from static_agent_training.initialize import I, pair_id, term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_bridge import AgentSBridge


class LightBridgeLearningTests(unittest.TestCase):
    def test_frozen_parity_and_covering_updates(self):
        try:
            import cupy as cp
            if not cp.cuda.runtime.getDeviceCount():
                self.skipTest("No CUDA GPU")
        except ImportError:
            self.skipTest("CuPy unavailable")
        from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
        from static_agent_training.experimental.agent_s_plus_learning_light_bridge_gpu import scores_initial
        from static_agent_training.experimental.agent_s_plus_learning_bridge import materialize
        key = pair_id(I, I)
        pairs = {key: (I, I)}
        terms = {term_id(I): I}
        def specialist():
            return AgentS(pairs, [[0.0] * 25], [[0.0] * 24],
                          [[0.0] * 12], [[0.0]], terms=terms,
                          width=24, regions=6, balanced_input=True,
                          action_count=12)
        model = AgentSBridge([specialist(), specialist()], pairs, terms,
                             [[0.0] * 25], [[0.0] * 3], regions=1)
        before = model.to_data()
        tasks = [(40, 41), (40, 49), (40, 22), (40, 67)] * 2
        frozen = ResidentBridge([model], environment="light-grid").evaluate_serial_population(
            tasks, seed=31)["rows"][0]
        off = scores_initial([model], tasks, seed=31,
                             bridge_learning=False, specialist_learning=False)[0]
        for field in ("successes", "actions", "tested", "correct"):
            self.assertEqual(off[field], frozen[field], field)
        learned = scores_initial([model], tasks, seed=31,
                                 bridge_learning=True, specialist_learning=True)[0]
        state = learned["state"]
        self.assertEqual(model.to_data(), before)
        self.assertEqual(len(state["bank_covers"]), 2)
        self.assertTrue(all(c["permutation"][12:] == list(range(12, 24))
                            for c in [state, *state["bank_covers"]]))
        self.assertTrue(all(c.get("cross_region_cover") for c in state["bank_covers"]))
        adapted = materialize(state)
        self.assertEqual(adapted.core.action_count, 12)
        self.assertEqual(len(adapted.parents), 2)


    def test_two_region_controller_cover_remains_region_local(self):
        try:
            import cupy as cp
            if not cp.cuda.runtime.getDeviceCount():
                self.skipTest("No CUDA GPU")
        except ImportError:
            self.skipTest("CuPy unavailable")
        from static_agent_training.experimental.agent_s_plus_learning_light_bridge_gpu import scores_initial
        from static_agent_training.experimental.agent_s_plus_learning_bridge import materialize
        key = pair_id(I, I)
        pairs = {key: (I, I)}
        terms = {term_id(I): I}
        def specialist():
            return AgentS(pairs, [[0.0] * 25], [[0.0] * 24],
                          [[0.0] * 12], [[0.0]], terms=terms,
                          width=24, regions=6, balanced_input=True,
                          action_count=12)
        model = AgentSBridge([specialist(), specialist()], pairs, terms,
                             [[0.0] * 25], [[0.0] * 3], regions=2)
        tasks = [(40, 41), (40, 49), (40, 22), (40, 67)] * 4
        learned = scores_initial([model], tasks, seed=47,
                                 bridge_learning=True, specialist_learning=True)[0]
        self.assertGreater(learned["tested"], 0)
        permutation = learned["state"]["permutation"]
        self.assertTrue(all(i % 2 == j % 2 for j, i in enumerate(permutation)))
        self.assertEqual(permutation[12:], list(range(12, 24)))
        materialize(learned["state"])


if __name__ == "__main__":
    unittest.main()
