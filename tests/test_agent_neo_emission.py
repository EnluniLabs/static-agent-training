import math
import random
import unittest

from static_agent_training.experimental.agent_neo import (
    AgentNEO, SPATIAL_ALPHABET, evaluate, make_world, merge)
from static_agent_training.experimental.agent_neo_accelerated import evaluate as native
from static_agent_training.experimental.agent_z import Structure, Chain
from static_agent_training.initialize import I, K


class EmissionModeTests(unittest.TestCase):
    def model(self):
        graph, _ = Structure.develop([(I,K)], max_transitions=3)
        rng = random.Random(21)
        return AgentNEO(graph,
                        [[rng.gauss(0,.3) for _ in range(33)] for _ in graph.pairs],
                        [[rng.gauss(0,.3) for _ in range(2048)] + [0.]
                         for _ in graph.pairs],
                        regions=4, alphabet=SPATIAL_ALPHABET, spatial=True,
                        adaptive_emission=True)

    def test_joint_distribution_and_roundtrip(self):
        model = self.model()
        actions = {model.symbol_index[s] for s in make_world(model,'original').actions}
        probabilities = model.emission_distribution(0,actions)
        self.assertAlmostEqual(sum(probabilities),1.)
        self.assertAlmostEqual(sum(probabilities[j] for j in actions),.5)
        self.assertTrue(all(0 <= p <= 1 for p in probabilities))
        self.assertEqual(AgentNEO.from_data(model.to_data()).to_data(),model.to_data())
        self.assertEqual(merge(model,model).to_data(),model.to_data())

    def test_conditional_action_parameters_are_lifetime_frozen(self):
        model = self.model()
        original = model.to_data()
        actions = {model.symbol_index[s] for s in make_world(model,'original').actions}
        for mode in ('off','empirical','structural','both'):
            result = native(model,[(0,17),(-18,5)]*3,seed=17,learning=mode,
                            return_weights=True,round_limit=10)
            for before,after in zip(model.continuation,result['continuation']):
                for j in actions:
                    self.assertEqual(before[j],after[j])
                if mode in ('off','structural'):
                    self.assertEqual(before,after)
            if mode in ('empirical','both'):
                self.assertTrue(any(after[-1] > before[-1]
                                    for before,after in zip(model.continuation,result['continuation'])))
            if mode in ('off','empirical'):
                self.assertEqual(model.embedding,result['embedding'])
        self.assertEqual(model.to_data(),original)

    def test_single_expectation_joint_gradient(self):
        model = self.model()
        # Force an expectation with an observation whose index is outside the action alphabet.
        for row in model.continuation:
            row[:] = [-1000.]*2048 + [0.]
            row[256] = 1000.
        # The mode remains a fair coin. Select a deterministic seed with expectation outcome.
        world = make_world(model,'original')
        chain = Chain(0,model.ids[0])
        world.reset((0,10))
        before = model.continuation[0][:]
        class DrawExpectation:
            def choices(self, population, **kwargs):
                return [SPATIAL_ALPHABET[256]] if population[0].startswith('symbol-') else [population[0]]
        # Successor existence avoids needing another embedding activation.
        source = next(iter(model.structure.successors))
        chain = Chain(0,source)
        row = model.index[source]
        before = model.continuation[row][:]
        model.step((chain,),world,DrawExpectation(),learning='empirical')
        self.assertAlmostEqual(model.continuation[row][-1],.025)
        self.assertAlmostEqual(model.continuation[row][256],before[256]-.05)
        target = 256+(0+20)*41+10+20
        self.assertAlmostEqual(model.continuation[row][target],before[target]+.05)
        for j in range(112,121):
            self.assertEqual(model.continuation[row][j],before[j])

    def test_actions_produce_no_immediate_mode_update(self):
        model = self.model()
        world = make_world(model,'original');world.reset((0,20))
        symbol = next(iter(world.actions))
        class DrawAction:
            def choices(self,population,**kwargs):
                return [symbol]
        original = model.to_data()
        source = next(iter(model.structure.successors))
        model.step((Chain(0,source),),world,DrawAction(),learning='both')
        self.assertEqual(model.to_data(),original)

    def test_native_parity(self):
        model = self.model()
        for mode in ('off','empirical','structural','both'):
            for policy in ('batch','vote'):
                args = dict(seed=91,learning=mode,action_policy=policy,
                            trace=True,return_weights=True,round_limit=10)
                a=evaluate(model,[(-20,20),(3,-8)],**args)
                b=native(model,[(-20,20),(3,-8)],**args)
                for key in ('embedding','continuation'):
                    for left,right in zip(a.pop(key),b.pop(key)):
                        for x,y in zip(left,right):
                            self.assertAlmostEqual(x,y,places=12)
                for result in (a,b):
                    for episode in result['trace']:
                        for frame in episode:
                            for event in frame['emissions']:
                                event.pop('compatibility',None)
                self.assertEqual(a,b)
