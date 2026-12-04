import random
import unittest

from static_agent_training.experimental.agent_neo import ALPHABET, AgentNEO, evaluate
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.initialize import I, K


class AgentNEOTests(unittest.TestCase):
    def setUp(self):
        graph, _ = Structure.develop([(I, K)], max_transitions=1)
        rng = random.Random(7)
        self.model = AgentNEO(
            graph, [[rng.gauss(0, .5) for _ in range(1024)] for _ in graph.pairs],
            [[2. if 112 <= i <= 120 else 0. for i in range(512)] for _ in graph.pairs])

    def test_transport_relabeling_preserves_trace_and_updates(self):
        renamed = list(ALPHABET)
        random.Random(23).shuffle(renamed)
        mapping = dict(zip(ALPHABET, renamed))
        other = AgentNEO.from_data(dict(self.model.to_data(), alphabet=renamed))
        original = self.model.to_data()
        opts = dict(seed=19, learning='both', trace=True, return_weights=True)
        for env, tasks in (('original', [(-15, 18), (17, -14)]),
                           ('lights-out-2x2', [(3, 0), (12, 0)]),
                           ('lights-out', [(256, 0), (511, 0)])):
            reference = evaluate(self.model, tasks, environment=env, **opts)
            actual = evaluate(other, tasks, environment=env, **opts)
            self.assertTrue(any(frame['actions'] for episode in reference['trace'] for frame in episode))
            self.assertNotEqual(reference['continuation'], original['continuation'])
            for episode in reference['trace']:
                for frame in episode:
                    for event in frame['emissions']:
                        event['signal'] = mapping[event['signal']]
                        if event['observation'] is not None:
                            event['observation'] = mapping[event['observation']]
            self.assertEqual(actual, reference)
        self.assertEqual(self.model.to_data(), original)

    def test_native_matches_reference(self):
        from static_agent_training.experimental.agent_neo_accelerated import evaluate as native

        for env, tasks in (('original', [(-15, 18), (17, -14), (0, 0)]),
                           ('lights-out-2x2', [(3, 0), (12, 0)]),
                           ('lights-out', [(256, 0), (511, 0)])):
            for policy in ('batch', 'vote'):
                for mode in ('off', 'empirical', 'structural', 'both'):
                    args = dict(seed=19, environment=env, learning=mode, trace=True, return_weights=True,
                                action_policy=policy)
                    reference = evaluate(self.model, tasks, **args)
                    compiled = native(self.model, tasks, **args)
                    for key in ('embedding', 'continuation'):
                        for expected, actual in zip(reference.pop(key), compiled.pop(key)):
                            for left, right in zip(expected, actual):
                                self.assertAlmostEqual(left, right, places=12)
                    for expected, actual in zip(reference['trace'], compiled['trace']):
                        for before, after in zip(expected, actual):
                            for x, y in zip(before['emissions'], after['emissions']):
                                if 'compatibility' in x:
                                    self.assertAlmostEqual(x.pop('compatibility'), y.pop('compatibility'), places=12)
                    self.assertEqual(reference, compiled)

    def test_vote_conflict_preserves_budget_and_returns_feedback(self):
        from static_agent_training.experimental.agent_neo import make_world

        adapter = make_world(self.model, 'original', 'vote')
        adapter.reset((0, 20))
        actions = {move: symbol for symbol, move in adapter.actions.items()}
        feedback = adapter.interpret((actions[-1], actions[1], ALPHABET[0]), round_index=0)
        self.assertEqual(adapter.world.remaining, 12)
        self.assertEqual(feedback.recipients, {2})
        self.assertEqual(feedback.observation, ALPHABET[20])
        adapter.interpret((actions[1], actions[1]), round_index=1)
        self.assertEqual((adapter.world.position, adapter.world.remaining), (1, 11))

    def test_frozen_keeps_parameters(self):
        result = evaluate(self.model, [(0, 7)], seed=9, learning='off', return_weights=True)
        self.assertEqual(result['embedding'], self.model.embedding)
        self.assertEqual(result['continuation'], self.model.continuation)

    def test_binary_resume_and_candidate_export(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from static_agent_training.experimental.agent_z_experiment import read_checkpoint, run
        from static_agent_training.workspace_agent_z import save_population

        with TemporaryDirectory() as directory:
            root = Path(directory)
            full, resumed = root / 'full', root / 'resumed'
            options = dict(family='agent-neo', population=8, episodes=6, learning='off',
                           speciation=True, merge_rate=1., merge_top_percent=25)
            run(**options, directory=full, generations=3)
            run(**options, directory=resumed, generations=1)
            run(**options, directory=resumed, generations=3, resume=True)
            saved = read_checkpoint(resumed, 'agent-neo')
            self.assertEqual(read_checkpoint(full, 'agent-neo'), saved)
            self.assertEqual(len(saved['population']), 8)
            self.assertGreater(saved['history'][1]['merged_offspring'], 0)
            latest = saved['history'][-1]
            self.assertEqual(saved['merge_births'].count(3), latest['merged_offspring'])
            birth = saved['merge_births'][saved['ranks'][0]]
            self.assertEqual(latest['champion_merged'], birth > 0)
            self.assertEqual(latest['champion_new_merge'], birth == 3)
            self.assertFalse((resumed / 'best-population.json.gz').exists())
            output = root / 'candidates.json.gz'
            result = save_population(resumed, output, count=2, name='Top NEO')
            from static_agent_training.populations import read_population
            members = read_population(output)['members']
            self.assertEqual(result['count'], 2)
            self.assertEqual([row['generation'] for row in members], [2, 2])
            self.assertGreaterEqual(members[0]['training_success'], members[1]['training_success'])
