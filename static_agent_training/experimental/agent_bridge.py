"""Relational composition of two frozen Z+ agents through a coherent bridge.

The only learned bridge tables are a relational embedding and conditional
predictions of both parents' post-emission representations. The execution policy
is derived from expected fixed-successor compatibility; it has no routing logits.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import random

from .agent_z import Structure, Chain, bits
from .agent_z_plus import AgentZPlus
from .agent_z_kernels import PythonKernels
from .agent_z_environment import NumberLine, NeighborNumberLine, BalancedNeighborNumberLine

MODES = {'off', 'empirical', 'structural', 'both'}
MEASURE = 9


def log_softmax(values):
    peak = max(values)
    shifted = [x - peak for x in values]
    normalizer = math.log(sum(math.exp(x) for x in shifted))
    return [x - normalizer for x in shifted]


def softmax(values):
    return [math.exp(x) for x in log_softmax(values)]


def identity(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass
class BridgeState:
    parents: list
    pair: str | None
    observation: bytes


class AgentBridge:
    schema = 'crt-agent-bridge-v1'
    regions = 1

    def __init__(self, parents, structure, embedding, predictions, *, exploration=.05, kernels=None):
        if len(parents) != 2 or not all(isinstance(p, AgentZPlus) for p in parents):
            raise ValueError('Bridge requires two Agent Z+ parents')
        # Private copies prevent training or external edits from changing a parent.
        self.parents = tuple(AgentZPlus.from_data(p.to_data(), kernels=PythonKernels()) for p in parents)
        a, b = self.parents
        if (a.width, a.balanced_input) != (b.width, b.balanced_input) or a.width not in (8, 24):
            raise ValueError('Parents must share the same 8/24-bit number-line interface')
        if any(not 1 <= p.regions <= 8 for p in self.parents):
            raise ValueError('Native parent region count must be 1-8')
        if not math.isfinite(exploration) or not 0 <= exploration <= 1:
            raise ValueError('Exploration must be finite and between zero and one')
        self.structure, self.ids = structure, tuple(structure.pairs)
        self.index = {key: i for i, key in enumerate(self.ids)}
        self.sizes = tuple(len(p.ids) for p in self.parents)
        self.features = sum(self.sizes)
        self.width = a.width
        self.exploration, self.kernels = exploration, kernels
        self.embedding = [list(row) for row in embedding]
        self.predictions = [[list(row) for row in pair] for pair in predictions]
        if (len(self.embedding) != len(self.ids) or
                any(len(row) != self.features + 1 or not all(map(math.isfinite, row)) for row in self.embedding) or
                len(self.predictions) != len(self.ids) or any(len(pair) != 10 or
                any(len(row) != self.features or not all(map(math.isfinite, row)) for row in pair)
                for pair in self.predictions)):
            raise ValueError('Invalid relational bridge parameter shape or value')
        self.parent_ids = tuple(identity(p.to_data()) for p in self.parents)
        self.interface = dict(environment='original', width=a.width, balanced_input=a.balanced_input,
                              action_signals=[s.hex() for s in sorted(self.world().actions)],
                              protocol='relational-proposals-v1')

    def world(self):
        parent = self.parents[0]
        cls = BalancedNeighborNumberLine if parent.balanced_input else NeighborNumberLine if parent.width == 24 else NumberLine
        return cls()

    def to_data(self):
        return dict(schema_version=self.schema, parents=[p.to_data() for p in self.parents],
                    parent_ids=list(self.parent_ids), interface=dict(self.interface),
                    pairs=dict(self.structure.pairs), successors=dict(self.structure.successors),
                    regions=1, exploration=self.exploration,
                    embedding=[r[:] for r in self.embedding],
                    predictions=[[r[:] for r in pair] for pair in self.predictions])

    @classmethod
    def from_data(cls, data, *, kernels=None):
        if data.get('schema_version') != cls.schema or data.get('regions', 1) != 1:
            raise ValueError('Expected a relational Agent Bridge artifact')
        model = cls([AgentZPlus.from_data(p) for p in data['parents']],
                    Structure(data['pairs'], data['successors']), data['embedding'], data['predictions'],
                    exploration=data['exploration'], kernels=kernels)
        if data.get('parent_ids') != list(model.parent_ids) or data.get('interface') != model.interface:
            raise ValueError('Parent identity or interface differs from saved Bridge manifest')
        return model

    def copy(self):
        return AgentBridge(self.parents, self.structure, self.embedding, self.predictions,
                           exploration=self.exploration, kernels=self.kernels)

    def beliefs(self, observation):
        signal = bits(observation, self.width)
        result = []
        for parent in self.parents:
            per_region = [parent._embedding(signal, r) for r in range(parent.regions)]
            result.append([sum(row[i] for row in per_region) / parent.regions for i in range(len(parent.ids))])
        return result

    def log_embedding(self, features):
        if len(features) != self.features:
            raise ValueError('Invalid relational feature width')
        return log_softmax([row[0] + sum(v * w for v, w in zip(features, row[1:])) for row in self.embedding])

    def embed(self, features):
        return [math.exp(v) for v in self.log_embedding(features)]

    def relational_signal(self, first, second):
        result = [0.] * self.features
        result[first] = result[self.sizes[0] + second] = 1.
        return result

    def prediction(self, pair, action):
        row = self.predictions[self.index[pair]][action]
        n = self.sizes[0]
        return softmax(row[:n]), softmax(row[n:])

    def compatibilities(self, pair):
        successor = self.structure.successors.get(pair)
        if successor is None:
            return [0.] * 10
        target = self.index[successor]
        na, nb = self.sizes
        table = [[self.embed(self.relational_signal(i, j))[target] for j in range(nb)] for i in range(na)]
        result = []
        for action in range(10):
            a, b = self.prediction(pair, action)
            result.append(sum(a[i] * b[j] * table[i][j] for i in range(na) for j in range(nb)))
        return result

    def policy(self, pair, available):
        available = sorted(set(available))
        if not available or any(type(a) is not int or not 0 <= a <= 9 for a in available):
            raise ValueError('Expected available opaque emission indices')
        k = self.compatibilities(pair)
        total = sum(k[a] for a in available)
        result = [0.] * 10
        for a in available:
            result[a] = ((1 - self.exploration) * k[a] / total + self.exploration / len(available)
                         if total > 0 else 1 / len(available))
        return result

    def activate(self, observation, rng):
        parents = [list(p.activate(observation, rng)) for p in self.parents]
        features = sum(self.beliefs(observation), [])
        return BridgeState(parents, rng.choices(self.ids, weights=self.embed(features))[0], observation)

    def proposals(self, state, world, rng):
        alphabet = sorted(world.actions)
        proposals = []
        for parent_index, (parent, chains) in enumerate(zip(self.parents, state.parents)):
            parent._emission_modes = []
            for chain in sorted(chains, key=lambda c: c.region):
                index = parent.index[chain.pair]
                p = parent.kernels.probabilities(parent.continuation[index])
                signal = parent._sample_signal(p, rng, world, index)
                wire = world._action_wire(signal)
                action = parent._emission_modes[-1] if parent.mode_logits is not None else wire in world.actions
                proposals.append(dict(parent=parent_index, region=chain.region, pair=chain.pair,
                                      signal=signal, action=alphabet.index(wire) if action else MEASURE))
        return proposals

    def step(self, state, world, rng, *, learning='off', empirical_rate=.05, structural_rate=.05):
        validate_learning(learning, empirical_rate, structural_rate)
        if not any(state.parents):
            state.parents = [list(p.activate(state.observation, rng)) for p in self.parents]
        if state.pair is None:
            state.pair = rng.choices(self.ids, weights=self.embed(sum(self.beliefs(state.observation), [])))[0]
        pair = state.pair
        successor = self.structure.successors.get(pair)
        source = self.index[pair]
        offered = self.proposals(state, world, rng)
        available = sorted({p['action'] for p in offered})
        policy = self.policy(pair, available)
        chosen = rng.choices(available, weights=[policy[i] for i in available])[0]
        origins = [p for p in offered if p['action'] == chosen]
        origin = origins[min(int(rng.random() * len(origins)), len(origins) - 1)]
        pa, pb = self.prediction(pair, chosen)
        samples = (rng.choices(range(self.sizes[0]), weights=pa)[0],
                   rng.choices(range(self.sizes[1]), weights=pb)[0])
        expected = self.relational_signal(*samples)
        structural_log = self.log_embedding(expected) if successor is not None else None
        # The environment interprets the selected proposal. The bridge always
        # observes the physical result; parents retain their asymmetric feedback.
        if chosen != MEASURE:
            wire = sorted(world.actions)[chosen]
            signal = bytes(self.width // 8 - len(wire)) + wire
            world.interpret((signal,), action_mask=(True,))
        observation = world.measurement()
        targets = self.beliefs(observation)
        row = self.predictions[source][chosen]
        na = self.sizes[0]
        logs = log_softmax(row[:na]) + log_softmax(row[na:])
        loss = -sum(t * p for t, p in zip(sum(targets, []), logs))
        compatibility = math.exp(structural_log[self.index[successor]]) if structural_log is not None else None
        structural_loss = -structural_log[self.index[successor]] if structural_log is not None else None
        parent_index, region = origin['parent'], origin['region']
        parent = self.parents[parent_index]
        following = parent.structure.successors.get(origin['pair'])
        state.parents[parent_index] = [c for c in state.parents[parent_index] if c.region != region]
        if following is not None:
            state.parents[parent_index].append(Chain(region, following))
        if chosen == MEASURE and not world.done:
            signal_bits = bits(observation, self.width)
            for index, parent in enumerate(self.parents):
                occupied = {c.region: c for c in state.parents[index]}
                for r in range(parent.regions):
                    if r not in occupied:
                        key = rng.choices(parent.ids, weights=parent._embedding(signal_bits, r))[0]
                        occupied[r] = Chain(r, key)
                state.parents[index] = [occupied[r] for r in sorted(occupied)]
        if learning in ('empirical', 'both'):
            for i, (target, probability) in enumerate(zip(sum(targets, []), pa + pb)):
                row[i] += empirical_rate * (target - probability)
        if learning in ('structural', 'both') and successor is not None:
            target = self.index[successor]
            for i, logp in enumerate(structural_log):
                delta = structural_rate * (int(i == target) - math.exp(logp))
                for column in (0, samples[0] + 1, na + samples[1] + 1):
                    self.embedding[i][column] += delta
        state.pair, state.observation = successor, observation
        event = dict(chain=dict(region=0, pair=pair), successor=successor,
                     action=sorted(world.actions)[chosen].hex() if chosen != MEASURE else None,
                     action_index=chosen, signal=[self.parents[i].ids[s] for i, s in enumerate(samples)],
                     predicted_anchors=[self.parents[i].ids[s] for i, s in enumerate(samples)],
                     observation=observation.hex(), observed_beliefs=targets,
                     empirical_error=loss, structural_error=structural_loss, compatibility=compatibility,
                     origin={k: origin[k] for k in ('parent', 'region', 'pair')},
                     proposed_signal=origin['signal'].hex(), action_probabilities=policy,
                     modal_representation_match=all(samples[i] == max(range(len(t)), key=t.__getitem__)
                                                    for i, t in enumerate(targets)))
        return state, event


def validate_learning(learning, empirical_rate, structural_rate):
    if learning not in MODES or any(not math.isfinite(x) or x < 0 for x in (empirical_rate, structural_rate)):
        raise ValueError('Invalid Bridge lifetime learning settings')


def evaluate(agent, tasks, *, seed, learning='off', round_limit=64, trace=False,
             return_weights=False, empirical_rate=.05, structural_rate=.05):
    validate_learning(learning, empirical_rate, structural_rate)
    tasks = tuple(tasks)
    if type(round_limit) is not int or not 1 <= round_limit <= 2**31 - 1:
        raise ValueError('Invalid Bridge round limit')
    if any(len(t) != 2 or any(type(v) is not int or not -20 <= v <= 20 for v in t) for t in tasks):
        raise ValueError('Bridge requires original number-line tasks')
    if agent.kernels is not None:
        return agent.kernels.evaluate(agent, tasks, seed=seed, learning=learning, round_limit=round_limit,
                                      trace=trace, return_weights=return_weights,
                                      empirical_rate=empirical_rate, structural_rate=structural_rate)
    model, rng = agent.copy(), random.Random(seed)
    world = model.world()
    successes = rounds = actions = matches = checks = 0
    empirical_sum = structural_sum = compatibility_sum = 0.
    records, frames = [], []
    for episode, task in enumerate(tasks):
        state = model.activate(world.reset(task), rng)
        for _ in range(round_limit):
            if world.done:
                break
            state, event = model.step(state, world, rng, learning=learning,
                                      empirical_rate=empirical_rate, structural_rate=structural_rate)
            rounds += 1
            matches += event['modal_representation_match']
            empirical_sum += event['empirical_error']
            if event['compatibility'] is not None:
                checks += 1
                structural_sum += event['structural_error']
                compatibility_sum += event['compatibility']
            if trace:
                event['episode'] = episode
                records.append([event])
                frames.append(dict(position=world.position, actions=12-world.remaining))
        successes += world.position == world.goal
        actions += 12-world.remaining
    result = dict(successes=successes, episodes=len(tasks), rounds=rounds, actions=actions,
                  tested=rounds, correct=matches, modal_representation_agreement=matches,
                  structural_checks=checks, mean_empirical_error=empirical_sum/max(1, rounds),
                  mean_structural_error=structural_sum/max(1, checks),
                  mean_compatibility=compatibility_sum/max(1, checks))
    if trace:
        result.update(trace=records, world_frames=frames)
    if return_weights:
        result.update(embedding=model.embedding, predictions=model.predictions)
    return result
