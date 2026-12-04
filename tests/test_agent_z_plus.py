import random
import unittest

from static_agent_training.experimental.agent_z import AgentZ, Chain, Structure
from static_agent_training.experimental.agent_z_environment import NumberLine
from static_agent_training.experimental.agent_z_experiment import evaluate, sample_tasks
from static_agent_training.experimental.agent_z_kernels import NativeKernels
from static_agent_training.experimental.agent_z_plus import AgentZPlus
from static_agent_training.initialize import I, K, pair_id


class AgentZPlusTests(unittest.TestCase):
    def setUp(self):
        self.source, self.terminal = pair_id(I, K), pair_id(K, I)
        self.structure, _ = Structure.develop([(I, K)], max_transitions=1)
        self.model = AgentZPlus(self.structure, [[0.] * 9 for _ in range(2)],
                                [[-100.] * 8 for _ in range(2)])

    def test_feedback_refills_only_vacant_slot_using_observation(self):
        world = NumberLine()
        world.reset((0, 1))
        source = self.model.index[self.source]
        terminal = self.model.index[self.terminal]
        # Only region 1 sees the least-significant bit of the actual byte 01.
        self.model.embedding[source][8] = 100
        self.model.embedding[terminal][0] = 20
        chains = [Chain(0, self.source), Chain(1, self.terminal)]
        successors, feedback, emissions = self.model.step(chains, world, random.Random(7))
        self.assertEqual(feedback.observation, b"\x01")
        self.assertEqual([event.signal for event in emissions], [bytes(1)] * 2)
        self.assertEqual(successors, (Chain(0, self.terminal), Chain(1, self.source)))

    def test_right_only_training_sampler(self):
        goals = (-20, -10, 10, 20)
        tasks = sample_tasks(7, 500, goals, right_only=True)
        self.assertEqual(len(tasks), 500)
        self.assertTrue(all(-20 <= start < goal and goal in goals for start, goal in tasks))
        self.assertEqual(tasks, sample_tasks(7, 500, goals, right_only=True))
        self.assertTrue(any(start > goal for start, goal in sample_tasks(7, 500, goals)))
        with self.assertRaises(ValueError):
            sample_tasks(7, 1, (-20,), right_only=True)

    def test_action_only_does_not_restart_terminal_chain(self):
        world = NumberLine()
        world.reset((0, 20))
        action = next(signal[0] for signal, move in world.actions.items() if move == 1)
        self.model.continuation[self.model.index[self.terminal]] = [
            100. if action & (128 >> bit) else -100. for bit in range(8)]
        chains, feedback, _ = self.model.step([Chain(0, self.terminal)], world, random.Random(7))
        self.assertIsNone(feedback.observation)
        self.assertEqual(chains, ())

    def test_vote_ties_spend_no_action_and_still_return_feedback(self):
        world = NumberLine(action_policy="vote")
        world.reset((0, 20))
        wires = {move: signal for signal, move in world.actions.items()}
        right, left = wires[1], wires[-1]
        feedback = world.interpret((right, left, bytes(1)))
        self.assertEqual((world.position, world.remaining), (0, 12))
        self.assertEqual(feedback.observation, bytes([20]))
        self.assertEqual(feedback.recipients, {2})
        world.interpret((right, right, left))
        self.assertEqual((world.position, world.remaining), (1, 11))
        world.interpret((right, right))
        self.assertEqual((world.position, world.remaining), (2, 10))

    def test_native_vote_executes_one_move_per_round(self):
        signal = next(signal[0] for signal, move in NumberLine().actions.items() if move == 1)
        for row in self.model.continuation:
            row[:] = [100. if signal & (128 >> bit) else -100. for bit in range(8)]
        tasks = [(0, 2)]
        opts = dict(seed=7, round_limit=1, learning="off", trace=True)
        native = AgentZPlus.from_data(self.model.to_data(), kernels=NativeKernels())
        for policy, hits in (("batch", 1), ("vote", 0)):
            ref = evaluate(self.model, tasks, action_policy=policy, **opts)
            self.assertEqual(ref["successes"], hits)
            self.assertEqual(evaluate(native, tasks, action_policy=policy, **opts), ref)

    def test_native_matches_reference_and_artifacts_are_distinct(self):
        data = self.model.to_data()
        with self.assertRaises(ValueError):
            AgentZ.from_data(data)
        native = AgentZPlus.from_data(data, kernels=NativeKernels())
        tasks = [(0, 1), (2, -9)]
        for mode in ("off", "both"):
            options = dict(seed=4, round_limit=8, learning=mode, trace=True, return_weights=True)
            ref = evaluate(self.model, tasks, **options)
            fast = evaluate(native, tasks, **options)
            for key in ("successes", "rounds", "trace", "embedding", "continuation"):
                self.assertEqual(ref[key], fast[key])
            self.assertEqual(ref["rounds"], 16)


class AgentZPlusWorkspaceTests(unittest.TestCase):
    def test_puzzle_session_save_assess_play_and_extend(self):
        import tempfile
        import time
        from pathlib import Path

        from static_agent_training.workspace import Workspace

        def complete(workspace, job):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                state = workspace.sessions.get(job['id'])['state']
                if state not in ('running', 'stopping'):
                    self.assertEqual(state, 'completed', Path(job['log']).read_text())
                    return
                time.sleep(.02)
            self.fail(Path(job['log']).read_text())

        with tempfile.TemporaryDirectory() as directory:
            workspace = Workspace(Path(directory))
            settings = dict(generations=1, population=2, episodes=4, learning='off')
            source = workspace.post('/api/sessions', dict(kind='agent-z-plus-training', config=settings))
            complete(workspace, source)
            seed = workspace.post('/api/save-population', dict(run=source['run'], count=2))
            environment = 'lights-out-2x2'
            puzzle = workspace.post('/api/sessions', dict(kind='agent-z-plus-training', config=settings |
                                    dict(environment=environment, initial_population=seed['id'])))
            complete(workspace, puzzle)
            run = puzzle['run']
            self.assertEqual(workspace.detail(run)['config']['environment'], environment)
            self.assertIn(run, [row['run'] for row in workspace.runs() if row['model_family'] == 'agent-z-plus'])
            option, = workspace.models.snapshots(run, 'agent-z-plus')
            self.assertEqual(option['environment'], environment)
            self.assertFalse(workspace.models.snapshots(run, 'agent-z'))
            base = dict(snapshot=option['id'], lifetime_id='agent-z-plus-workspace-test')
            result = workspace.post('/api/attempt', dict(base, world=environment,
                                    start=5, goal=0, seed=7, learning=True, learning_mode='structural'))
            self.assertEqual(result['upper'], 15)
            self.assertEqual(result['learning']['empirical_updates'], 0)
            self.assertTrue(result['frames'][-1]['done'])
            self.assertEqual(workspace.post('/api/brain-scan', base)['source'], 'Current playground lifetime')
            candidates = workspace.post('/api/save-population', dict(run=run, count=2))
            assessment = workspace.post('/api/sessions', dict(kind='assessment',
                config=dict(populations=[candidates['id']], environment=environment, episodes=4)))
            complete(workspace, assessment)
            self.assertEqual(workspace.detail(assessment['run'])['report']['populations'][0]['model'],
                             'agent-z-plus')
            extension = workspace.post('/api/resume-run', dict(run=run, generations=2))
            complete(workspace, extension)
            self.assertEqual(len(workspace.detail(run)['series']), 2)
