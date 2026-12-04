import random
import unittest

from static_agent_training.experimental.agent_neo import (
    AgentNEO, SPATIAL_ALPHABET, evaluate, make_world, spatial_payload, merge)
from static_agent_training.experimental.agent_neo_accelerated import evaluate as native
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.initialize import I, K


class SpatialNEOTests(unittest.TestCase):
    def model(self):
        graph, _ = Structure.develop([(I, K)], max_transitions=3)
        rng = random.Random(12)
        return AgentNEO(graph,
                        [[rng.gauss(0, .3) for _ in range(33)] for _ in graph.pairs],
                        [[rng.gauss(0, .3) for _ in SPATIAL_ALPHABET] for _ in graph.pairs],
                        regions=8, alphabet=SPATIAL_ALPHABET, spatial=True)

    def test_combined_observation_is_lossless_and_contains_neighbors(self):
        model = self.model()
        world = make_world(model, 'original')
        seen = set()
        for position in range(-20, 21):
            for goal in range(-20, 21):
                signal = world.reset((position, goal))
                seen.add(signal)
                payload = spatial_payload(model.symbol_index[signal])
                self.assertEqual((payload >> 24) & 255, position & 255)
                self.assertEqual((payload >> 16) & 255, (goal-position) & 255)
                cells = [(payload >> (2*(7-i))) & 3 for i in range(8)]
                self.assertEqual(cells, [
                    (2 if not -20 <= position+d <= 20 else int(position+d == goal)) if abs(d) <= 2 else 0
                    for d in (-4,-3,-2,-1,1,2,3,4)])
        self.assertEqual(len(seen), 1681)

    def test_feedback_preserves_one_chain_per_region(self):
        model = self.model()
        # Force expectation emissions and a new activation distinct from a self-loop.
        ids = model.ids
        graph = model.structure
        # Only use an identity self-loop when the first pair permits it.
        pair = next((k for k, v in model.structure.pairs.items() if v[0] == v[1]), None)
        if pair is None:
            from static_agent_training.initialize import pair_id
            pair = pair_id(I, I)
            graph = Structure({pair: (I, I), **dict(model.structure.pairs)}, {pair: pair})
            ids = tuple(graph.pairs)
        other = next(k for k in ids if k != pair)
        embedding = [[100. if key == other else -100.] + [0.]*32 for key in ids]
        continuation = [[100. if j == 256 else -100. for j in range(2048)] for _ in ids]
        model = AgentNEO(graph, embedding, continuation, regions=8,
                         alphabet=SPATIAL_ALPHABET, spatial=True)
        from static_agent_training.experimental.agent_z import Chain
        world = make_world(model, 'original')
        world.reset((0,10))
        chains, _, _ = model.step(tuple(Chain(r,pair) for r in range(8)),
                                    world, random.Random(3), learning='off')
        for r in range(8):
            self.assertEqual({c.pair for c in chains if c.region == r}, {pair})

    def test_native_parity_and_serialization(self):
        model = self.model()
        self.assertEqual(AgentNEO.from_data(model.to_data()).to_data(), model.to_data())
        self.assertEqual(merge(model,model).to_data(), model.to_data())
        original = model.to_data()
        for policy in ('batch','vote'):
            for mode in ('off','empirical','structural','both'):
                options = dict(seed=8, learning=mode, trace=True, return_weights=True,
                               round_limit=20, action_policy=policy)
                a = evaluate(model,[(-20,20),(19,17),(-1,3)], **options)
                b = native(model,[(-20,20),(19,17),(-1,3)], **options)
                for key in ('embedding','continuation'):
                    for x,y in zip(a.pop(key),b.pop(key)):
                        for v,w in zip(x,y):
                            self.assertAlmostEqual(v,w,places=12)
                for frames in (a['trace'], b['trace']):
                    for episode in frames:
                        for frame in episode:
                            for event in frame['emissions']:
                                event.pop('compatibility',None)
                self.assertEqual(a,b)
        self.assertEqual(model.to_data(),original)
