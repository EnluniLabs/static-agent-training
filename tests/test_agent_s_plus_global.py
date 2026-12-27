import unittest

from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.initialize import I, pair_id, term_id


class GlobalCoverTests(unittest.TestCase):
    def test_cross_region_cover_is_opt_in_and_serialized(self):
        terms = {term_id(I): I}
        pairs = {pair_id(I, I): (I, I)}
        base = AgentS(
            pairs, [[0.0] * 25], [[0.0] * 24], [[0.0] * 9], [[0.0]],
            terms=terms, width=24, balanced_input=True, regions=6,
        )
        permutation = list(range(24))
        permutation[0], permutation[1] = permutation[1], permutation[0]
        with self.assertRaisesRegex(ValueError, "preserve sensory regions"):
            AgentSPlus(base, permutation=permutation)
        global_model = AgentSPlus(base, permutation=permutation, cross_region_cover=True)
        restored = AgentSPlus.from_data(global_model.to_data())
        self.assertTrue(restored.cross_region_cover)
        self.assertEqual(restored.permutation, permutation)
        self.assertEqual(restored.base.to_data(), base.to_data())


if __name__ == "__main__":
    unittest.main()
