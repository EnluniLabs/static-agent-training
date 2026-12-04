import copy
import json
import math
import random
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from static_agent_training.experimental.agent_bridge import (
    AgentBridge, BridgeState, MEASURE, evaluate, softmax,
)
from static_agent_training.experimental.agent_z import Chain, Structure, bits
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.initialize import I, K, pair_id


def parent_model(*, width=8, regions=1, kind='mode', balanced=False, seed=3,
                 physical=True, move=1):
    graph, _ = Structure.develop([(I, K)], max_transitions=1)
    rng = random.Random(seed)
    embedding = [[rng.uniform(-1, 1) for _ in range(width + 1)] for _ in graph.pairs]
    continuation = [[rng.uniform(-1, 1) for _ in range(width)] for _ in graph.pairs]
    actions = modes = None
    if kind != 'legacy':
        from static_agent_training.experimental.agent_z_environment import NumberLine
        world = NumberLine()
        actions = [[8. if world.actions[s] == move else -8. for s in sorted(world.actions)]
                   for _ in graph.pairs]
    if kind == 'mode':
        modes = [[1000. if physical else -1000.] for _ in graph.pairs]
    return AgentZPlus(graph, embedding, continuation, regions=regions,
                      action_logits=actions, mode_logits=modes, balanced_input=balanced)


def bridge_model(*, width=8, kind='mode', balanced=False, parent_regions=(1, 1),
                 physical=True, exploration=.05):
    parents = [parent_model(width=width, kind=kind, balanced=balanced,
                            regions=parent_regions[i], seed=3 + i,
                            physical=physical, move=1 if i == 0 else -1)
               for i in range(2)]
    graph, _ = Structure.develop([(I, K), (I, I)], max_transitions=1)
    rng = random.Random(21)
    features = sum(len(p.ids) for p in parents)
    return AgentBridge(parents, graph,
                       [[rng.uniform(-1, 1) for _ in range(features + 1)] for _ in graph.pairs],
                       [[[rng.uniform(-1, 1) for _ in range(features)] for _ in range(10)]
                        for _ in graph.pairs], exploration=exploration)


class Scripted:
    """Choose requested ranks while retaining the genuine proposal/sample ordering."""
    def __init__(self, ranks):
        self.ranks = iter(ranks)
        self.choices_count = 0
        self.random_count = 0

    def choices(self, options, *, weights):
        self.choices_count += 1
        return [options[next(self.ranks)]]

    def random(self):
        self.random_count += 1
        return .25


class AgentBridgeTests(unittest.TestCase):
    def assertNestedClose(self, left, right, path='root'):
        self.assertEqual(type(left), type(right), path)
        if isinstance(left, dict):
            self.assertEqual(set(left), set(right), path)
            for key in left:
                self.assertNestedClose(left[key], right[key], path + '.' + str(key))
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right), path)
            for i, (a, b) in enumerate(zip(left, right)):
                self.assertNestedClose(a, b, path + '.' + str(i))
        elif isinstance(left, float):
            self.assertTrue(math.isclose(left, right, rel_tol=1e-11, abs_tol=1e-12),
                            (path, left, right))
        else:
            self.assertEqual(left, right, path)

    def state(self, model, world, *, pair=None):
        observation = world.reset((0, 15))
        return BridgeState([[Chain(r, pair_id(I, K)) for r in range(p.regions)]
                            for p in model.parents], pair or pair_id(I, K), observation)

    def test_real_lambda_orientation_and_no_independent_routing_parameters(self):
        model = bridge_model()
        self.assertEqual(model.structure.successors[pair_id(I, K)], pair_id(K, I))
        self.assertEqual(model.structure.successors[pair_id(I, I)], pair_id(I, I))
        saved = model.to_data()
        self.assertNotIn('action_logits', saved)
        self.assertNotIn('mode_logits', saved)
        self.assertNotIn('routing_logits', saved)
        self.assertEqual(saved['schema_version'], 'crt-agent-bridge-v1')
        self.assertEqual(model.regions, 1)

    def test_exact_compatibility_normalization_and_exploration(self):
        model = bridge_model(exploration=.17)
        pair = pair_id(I, K)
        target = model.index[pair_id(K, I)]
        na, nb = model.sizes
        expected = []
        for action in range(10):
            pa, pb = model.prediction(pair, action)
            self.assertAlmostEqual(sum(pa), 1.)
            self.assertAlmostEqual(sum(pb), 1.)
            value = 0.
            for i in range(na):
                for j in range(nb):
                    features = [float(k == i) for k in range(na)] + [float(k == j) for k in range(nb)]
                    logits = [row[0] + sum(x*y for x, y in zip(row[1:], features)) for row in model.embedding]
                    weights = [math.exp(x - max(logits)) for x in logits]
                    compatibility = weights[target] / sum(weights)
                    value += pa[i] * pb[j] * compatibility
            expected.append(value)
        self.assertNestedClose(model.compatibilities(pair), expected)
        available = [7, 2, 7, 9]
        policy = model.policy(pair, available)
        self.assertAlmostEqual(sum(policy), 1.)
        for action in range(10):
            wanted = .83 * expected[action] / sum(expected[a] for a in (2, 7, 9)) + .17 / 3 if action in available else 0.
            self.assertAlmostEqual(policy[action], wanted)
        self.assertEqual(policy, model.policy(pair, [2, 7, 9]))
        uniform = model.copy()
        uniform.exploration = 1.
        self.assertEqual(uniform.policy(pair, [2, 7]), [0., 0., .5, 0., 0., 0., 0., .5, 0., 0.])

    def test_bridge_observes_both_frozen_parent_distributions(self):
        model = bridge_model(parent_regions=(1, 2))
        observation = model.world().reset((-4, 9))
        beliefs = model.beliefs(observation)
        for p, measured in zip(model.parents, beliefs):
            regional = [p._embedding(bits(observation, p.width), r) for r in range(p.regions)]
            expected = [sum(row[i] for row in regional)/p.regions for i in range(len(p.ids))]
            self.assertEqual(expected, measured)
            self.assertAlmostEqual(sum(measured), 1.)
        self.assertAlmostEqual(sum(model.embed(sum(beliefs, []))), 1.)
        first = model.prediction(pair_id(I, K), 0)
        model.predictions[model.index[pair_id(I, K)]][0][model.sizes[0]] += 2
        second = model.prediction(pair_id(I, K), 0)
        self.assertEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])

    def test_samples_precede_feedback_and_corrections_use_distinct_pre_update_targets(self):
        for mode in ('off', 'empirical', 'structural', 'both'):
            with self.subTest(mode=mode):
                model = bridge_model()
                world = model.world()
                state = self.state(model, world)
                original = model.to_data()
                # Force both experts to offer the +1 wire, then select origin A.
                action = next(i for i, s in enumerate(sorted(world.actions)) if world.actions[s] == 1)
                rng = Scripted([action, action, 0, 1, 0])
                interpret = world.interpret
                def executed(*args, **kwargs):
                    self.assertEqual(rng.choices_count, 5, 'expectations must be sampled before action feedback')
                    self.assertEqual(model.to_data(), original, 'both corrections must use pre-action parameters')
                    return interpret(*args, **kwargs)
                source = model.index[state.pair]
                successor = model.structure.successors[state.pair]
                target = model.index[successor]
                pa, pb = model.prediction(state.pair, action)
                features = model.relational_signal(1, 0)
                structural_probabilities = model.embed(features)
                with patch.object(world, 'interpret', side_effect=executed):
                    state, event = model.step(state, world, rng, learning=mode, empirical_rate=.2, structural_rate=.3)
                self.assertEqual(world.position, 1)
                self.assertEqual(event['action_index'], action)
                self.assertEqual(event['predicted_anchors'], [model.parents[0].ids[1], model.parents[1].ids[0]])
                self.assertEqual(event['observed_beliefs'], model.beliefs(world.measurement()))
                self.assertTrue(all(0 < p < 1 for p in sum(event['observed_beliefs'], [])))
                self.assertAlmostEqual(event['empirical_error'], -sum(t * math.log(p)
                    for t, p in zip(sum(event['observed_beliefs'], []), pa + pb)))
                self.assertAlmostEqual(event['structural_error'], -math.log(structural_probabilities[target]))
                self.assertAlmostEqual(event['compatibility'], structural_probabilities[target])
                expected_predictions = copy.deepcopy(original['predictions'])
                if mode in ('empirical', 'both'):
                    expected_predictions[source][action] = [z + .2*(t-p)
                        for z, t, p in zip(original['predictions'][source][action],
                                         sum(event['observed_beliefs'], []), pa + pb)]
                self.assertEqual(model.predictions, expected_predictions)
                expected_embedding = copy.deepcopy(original['embedding'])
                if mode in ('structural', 'both'):
                    for i in range(len(model.ids)):
                        delta = .3 * (int(i == target) - structural_probabilities[i])
                        for column in (0, 2, model.sizes[0] + 1):
                            expected_embedding[i][column] += delta
                self.assertNestedClose(model.embedding, expected_embedding)
                self.assertEqual(model.to_data()['parents'], original['parents'])
                self.assertEqual(dict(model.structure.successors), original['successors'])

    def test_only_executed_origin_advances_and_other_parent_pauses(self):
        model = bridge_model()
        world = model.world()
        state = self.state(model, world)
        action = next(i for i, s in enumerate(sorted(world.actions)) if world.actions[s] == 1)
        state, event = model.step(state, world, Scripted([action, action, 0, 0, 0]))
        self.assertEqual(event['origin'], dict(parent=0, region=0, pair=pair_id(I, K)))
        self.assertEqual(state.parents[0], [Chain(0, pair_id(K, I))])
        self.assertEqual(state.parents[1], [Chain(0, pair_id(I, K))])
        self.assertEqual(world.remaining, 11)
        self.assertEqual(state.pair, pair_id(K, I))

    def test_measurement_is_not_a_physical_action_and_refills_vacancies(self):
        model = bridge_model(physical=False)
        world = model.world()
        state = self.state(model, world)
        state.parents[0] = [Chain(0, pair_id(K, I))]
        state.parents[1] = []
        original = model.to_data()
        state, event = model.step(state, world, random.Random(12), learning='off')
        self.assertEqual(event['action_index'], MEASURE)
        self.assertIsNone(event['action'])
        self.assertEqual(world.remaining, 12)
        self.assertEqual(world.position, 0)
        self.assertEqual([len(x) for x in state.parents], [1, 1])
        self.assertEqual(model.to_data(), original)

    def test_terminal_bridge_has_empirical_only_emission_and_reactivation(self):
        model = bridge_model()
        world = model.world()
        state = self.state(model, world, pair=pair_id(K, I))
        before = model.to_data()
        state, event = model.step(state, world, random.Random(9), learning='both')
        self.assertIsNone(event['successor'])
        self.assertIsNone(event['structural_error'])
        self.assertIsNone(event['compatibility'])
        self.assertIsNone(state.pair)
        self.assertEqual(model.embedding, before['embedding'])
        self.assertNotEqual(model.predictions, before['predictions'])
        for i in (event['action_index'],):
            self.assertGreater(event['action_probabilities'][i], 0)
        state, following = model.step(state, world, random.Random(10))
        self.assertIn(following['chain']['pair'], model.ids)

    def test_both_tables_can_change_derived_policy(self):
        model = bridge_model()
        pair = pair_id(I, K)
        available = [0, 1, MEASURE]
        base = model.policy(pair, available)
        empirical = model.copy()
        empirical.predictions[empirical.index[pair]][0][0] += 4.
        self.assertNotEqual(base, empirical.policy(pair, available))
        structural = model.copy()
        structural.embedding[structural.index[pair_id(K, I)]][1] += 4.
        self.assertNotEqual(base, structural.policy(pair, available))

    def test_parent_snapshot_ownership_and_roundtrip_identity(self):
        model = bridge_model()
        data = json.loads(json.dumps(model.to_data()))
        restored = AgentBridge.from_data(data)
        self.assertEqual(model.to_data(), restored.to_data())
        source_parent = parent_model()
        constructed = AgentBridge([source_parent, source_parent], model.structure,
                                  model.embedding, model.predictions)
        before = constructed.to_data()
        source_parent.embedding[0][0] += 100
        self.assertEqual(constructed.to_data(), before)
        for field in ('parents', 'parent_ids', 'interface'):
            invalid = copy.deepcopy(data)
            if field == 'parents':
                invalid[field][0]['embedding'][0][0] += 1
            elif field == 'parent_ids':
                invalid[field][0] = 'not-the-original-parent'
            else:
                invalid[field]['protocol'] = 'different-protocol'
            with self.assertRaises(ValueError):
                AgentBridge.from_data(invalid)

    def test_evaluation_is_private_and_seeded_for_every_learning_mode(self):
        model = bridge_model()
        before = model.to_data()
        tasks = [(-3, 5), (4, -7), (0, 0)]
        for mode in ('off', 'empirical', 'structural', 'both'):
            opts = dict(seed=7, learning=mode, trace=True, return_weights=True, round_limit=6)
            result = evaluate(model, tasks, **opts)
            self.assertEqual(result, evaluate(model, tasks, **opts))
            self.assertEqual(model.to_data(), before)
            self.assertEqual(result['correct'], result['modal_representation_agreement'])
            self.assertEqual(result['embedding'] != before['embedding'], mode in ('structural', 'both'))
            self.assertEqual(result['predictions'] != before['predictions'], mode in ('empirical', 'both'))
        zero = evaluate(model, tasks, seed=7, learning='both', empirical_rate=0., structural_rate=0., return_weights=True)
        self.assertEqual(zero['embedding'], before['embedding'])
        self.assertEqual(zero['predictions'], before['predictions'])

    def test_degenerate_compatibility_and_extreme_probabilities_remain_valid(self):
        model = bridge_model()
        pair, target = pair_id(I, K), pair_id(K, I)
        model.embedding[model.index[target]][0] = -10000
        self.assertEqual(model.policy(pair, [0, 2]), [.5, 0., .5, 0., 0., 0., 0., 0., 0., 0.])
        model.predictions[model.index[pair]][0] = [10000., -10000., -10000., 10000.]
        for probabilities in model.prediction(pair, 0):
            self.assertTrue(all(math.isfinite(x) and 0 <= x <= 1 for x in probabilities))
            self.assertEqual(sum(probabilities), 1.)
        self.assertTrue(all(math.isfinite(x) for x in model.policy(pair, [0, 2])))

    def test_input_validation(self):
        model = bridge_model()
        for exploration in (-.1, 1.1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                AgentBridge(model.parents, model.structure, model.embedding, model.predictions, exploration=exploration)
        with self.assertRaises(ValueError):
            AgentBridge([parent_model(), parent_model(width=24)], model.structure, model.embedding, model.predictions)
        with self.assertRaises(ValueError):
            AgentBridge([parent_model(width=24), parent_model(width=24, balanced=True)],
                        model.structure, model.embedding, model.predictions)
        for mode in ('unknown', None):
            with self.assertRaises(ValueError):
                evaluate(model, [(0, 1)], seed=0, learning=mode)
        for options in (dict(round_limit=0), dict(empirical_rate=-1), dict(structural_rate=math.nan)):
            with self.assertRaises(ValueError):
                evaluate(model, [(0, 1)], seed=0, **options)
        for tasks in ([(0, 21)], [(-21, 0)], [(0, 1.5)]):
            with self.assertRaises(ValueError):
                evaluate(model, tasks, seed=0)

    def test_native_full_lifetime_parity_without_python_callbacks(self):
        from static_agent_training.experimental.agent_bridge_accelerated import NativeBridge
        for width, kind, balanced in ((8, 'legacy', False), (8, 'categorical', False),
                                      (8, 'mode', False), (24, 'mode', False), (24, 'mode', True)):
            model = bridge_model(width=width, kind=kind, balanced=balanced, parent_regions=(1, 2))
            original = model.to_data()
            for mode in ('off', 'empirical', 'structural', 'both'):
                with self.subTest(width=width, kind=kind, balanced=balanced, mode=mode):
                    opts = dict(seed=19, learning=mode, round_limit=8, trace=True, return_weights=True)
                    tasks = [(-4, 3), (6, -8), (0, 0)]
                    reference = evaluate(model, tasks, **opts)
                    native = AgentBridge.from_data(original, kernels=NativeBridge())
                    with (patch.object(AgentBridge, 'step', side_effect=AssertionError('Python round callback')),
                          patch.object(AgentBridge, 'activate', side_effect=AssertionError('Python activation callback')),
                          patch.object(AgentZPlus, 'activate', side_effect=AssertionError('Python expert callback'))):
                        result = evaluate(native, tasks, **opts)
                    self.assertNestedClose(result, reference)
                    self.assertEqual(native.to_data(), original)
                    self.assertEqual(model.to_data(), original)


    def test_native_evolution_resume_and_candidate_reuse_preserve_parents(self):
        from static_agent_training.experimental.agent_bridge_experiment import run
        from static_agent_training.experimental.agent_z_experiment import read_z_artifact
        parents = bridge_model().parents
        baseline = [p.to_data() for p in parents]
        for speciation in (False, True):
            with self.subTest(speciation=speciation), tempfile.TemporaryDirectory() as temp:
                opts = dict(parents=parents, backend='native', population=2, episodes=2,
                            generations=2, round_limit=3, seed=29, learning='off', speciation=speciation)
                full = run(**opts)
                directory = Path(temp) / 'split'
                first = run(**(opts | dict(generations=1, directory=directory)))
                checkpoint = read_z_artifact(directory/'checkpoint.json.gz')
                self.assertEqual(checkpoint['parents'], json.loads(json.dumps(baseline)))
                self.assertEqual(len(checkpoint['history']), 1)
                self.assertTrue(all('parents' not in row['individual'] for row in checkpoint['population']))
                resumed = run(**(opts | dict(directory=directory, resume=True)))
                self.assertEqual(json.loads(json.dumps(full['history'])), json.loads(json.dumps(resumed['history'])))
                self.assertEqual(full['champion'], resumed['champion'])
                self.assertEqual(first['history'], full['history'][:1])
                self.assertEqual(full['champion']['parents'], baseline)
                seeded = run(backend='native', population=2, episodes=2, generations=1,
                             round_limit=3, learning='off', initial_population=directory/'best-population.json.gz')
                self.assertEqual(seeded['champion']['parent_ids'], full['champion']['parent_ids'])
                assessment = run(backend='native', episodes=2, round_limit=3, candidate=full['champion'])
                self.assertEqual(assessment['assessment']['episodes'], 2)
                self.assertEqual([p.to_data() for p in parents], baseline)
                with self.assertRaises(ValueError):
                    run(**(opts | dict(directory=directory, resume=True, episodes=3, generations=3)))
                with self.assertRaises(ValueError):
                    run(**(opts | dict(directory=directory)))

    def test_evolution_python_native_matches(self):
        from static_agent_training.experimental.agent_bridge_experiment import run
        opts = dict(parents=bridge_model().parents, population=2, episodes=2,
                    generations=2, round_limit=3, seed=12, learning='off')
        reference = run(backend='python', **opts)
        native = run(backend='native', **opts)
        self.assertNestedClose(reference['history'], native['history'])
        self.assertNestedClose(reference['champion'], native['champion'])


if __name__ == '__main__':
    unittest.main()
