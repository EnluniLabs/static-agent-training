"""Light-grid bridge smoke checks without saved-run dependencies."""
import unittest

from static_agent_training.initialize import I, pair_id, term_id
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_bridge import AgentSBridge


class LightBridgeTests(unittest.TestCase):
    def test_twelve_action_specialists_and_six_regions(self):
        key = pair_id(I, I)
        terms = {term_id(I): I}
        pair = {key: (I, I)}
        def specialist():
            return AgentS(pair, [[0.0] * 25], [[0.0] * 24],
                          [[0.0] * 12], [[8.0]], terms=terms,
                          width=24, regions=6, balanced_input=True,
                          action_count=12)
        parents = [specialist(), specialist()]
        model = AgentSBridge(parents, pair, terms, [[0.0] * 25],
                             [[0.0] * 3], regions=1)
        self.assertEqual(model.core.action_count, 12)
        self.assertEqual(sum(p.regions for p in model.parents), 12)
        restored = AgentSBridge.from_data(model.to_data())
        self.assertEqual(restored.to_data(), model.to_data())
        try:
            import cupy as cp
            if not cp.cuda.runtime.getDeviceCount():
                self.skipTest("No CUDA GPU")
        except ImportError:
            self.skipTest("CuPy unavailable")
        from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
        before = model.to_data()
        result = ResidentBridge([model], environment="light-grid").evaluate_serial_population(
            [(40, 41), (40, 49)], seed=3)["rows"][0]
        self.assertEqual(result["episodes"], 2)
        self.assertEqual(model.to_data(), before)


if __name__ == "__main__":
    unittest.main()
