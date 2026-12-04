"""Full native CPU lifetimes for Agent Bridge, without Python loop callbacks."""
import ctypes as c
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import random
import subprocess
import tempfile


class Parent(c.Structure):
    _fields_ = [('pairs', c.c_int), ('regions', c.c_int),
                ('successors', c.POINTER(c.c_int)),
                ('embedding', c.POINTER(c.c_double)),
                ('continuation', c.POINTER(c.c_double)),
                ('actions', c.POINTER(c.c_double)),
                ('modes', c.POINTER(c.c_double)), ('transitions', c.POINTER(c.c_double))]


class Trace(c.Structure):
    _fields_ = [(name, c.c_int) for name in (
        'episode', 'round', 'source', 'successor', 'action', 'parent', 'region',
        'parent_pair', 'signal', 'sample_a', 'sample_b', 'observation', 'position', 'actions')]
    _fields_ += [(name, c.c_double) for name in ('empirical_error', 'structural_error', 'compatibility')]
    _fields_.append(('policy', c.c_double * 10))


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).resolve().parents[1] / 'native' / 'evaluate_agent_bridge.cpp'
    digest = hashlib.sha256(source.read_bytes() + source.with_name('evaluate_agent_z.cpp').read_bytes()).hexdigest()[:24]
    cache = Path.home() / '.cache' / 'static-agent-training'
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f'agent-bridge-{digest}.so'
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            target = Path(directory) / library.name
            try:
                subprocess.run(['g++', '-std=c++17', '-O3', '-ffp-contract=off', '-shared', '-fPIC',
                                str(source), '-o', str(target)], check=True, capture_output=True, text=True)
            except (OSError, subprocess.CalledProcessError) as error:
                raise ValueError(f'Agent Bridge native build failed: {getattr(error, "stderr", error)}') from error
            target.replace(library)
    call = c.CDLL(str(library)).bridge_evaluate
    ints, doubles = c.POINTER(c.c_int), c.POINTER(c.c_double)
    call.argtypes = ([c.c_int] * 5 + [c.POINTER(Parent), ints, ints, ints,
                     c.POINTER(c.c_uint32), doubles, doubles] + [c.c_double] * 3 +
                     [ints, doubles, c.POINTER(Trace), doubles])
    call.restype = c.c_int
    return call


def _flatten(rows):
    values = [value for row in rows for value in row]
    return (c.c_double * len(values))(*values)


class NativeBridge:
    """Accelerated evaluator; only bridge weights are mutable in the native call."""

    def evaluate(self, agent, tasks, *, seed, learning='off', round_limit=64,
                 trace=False, return_weights=False, empirical_rate=.05, structural_rate=.05):
        from .agent_z_environment import NumberLine

        tasks = tuple(tasks)
        if learning not in ('off', 'empirical', 'structural', 'both'):
            raise ValueError('invalid Agent Bridge learning mode')
        if (type(round_limit) is not int or not 1 <= round_limit <= 2**31-1 or
                any(not math.isfinite(rate) or rate < 0 for rate in (empirical_rate, structural_rate))):
            raise ValueError('invalid Agent Bridge lifetime settings')
        if any(len(task) != 2 or any(type(v) is not int or not -20 <= v <= 20 for v in task) for task in tasks):
            raise ValueError('Agent Bridge requires original number-line tasks')
        if len(agent.parents) != 2:
            raise ValueError('Agent Bridge requires exactly two parents')
        first, second = agent.parents
        bits = first.width
        if (bits not in (8, 24) or second.width != bits or first.balanced_input != second.balanced_input or
                any(type(p.regions) is not int or not 1 <= p.regions <= 8 for p in agent.parents)):
            raise ValueError('invalid or incompatible Agent Bridge native parent interface')
        n, na, nb = len(agent.ids), len(first.ids), len(second.ids)
        features = na + nb
        def valid_rows(rows, count, columns):
            return (len(rows) == count and all(len(row) == columns and
                    all(math.isfinite(value) for value in row) for row in rows))
        if (not valid_rows(agent.embedding, n, features+1) or len(agent.predictions) != n or
                any(not valid_rows(pair, 10, features) for pair in agent.predictions)):
            raise ValueError('invalid Agent Bridge native parameter shape or value')
        for parent in agent.parents:
            count = len(parent.ids)
            if (not valid_rows(parent.embedding, count, bits+1) or
                    not valid_rows(parent.continuation, count, bits) or
                    (parent.action_logits is not None and not valid_rows(parent.action_logits, count, 9)) or
                    (parent.mode_logits is not None and (parent.action_logits is None or
                     not valid_rows(parent.mode_logits, count, 1)))):
                raise ValueError('invalid Agent Bridge native parent parameter shape or value')
        capacity = len(tasks) * round_limit
        sizes = [n * (features+1), n * 10 * features, capacity, len(tasks)*2, na*nb]
        if trace:
            sizes.append(capacity * features)
        if max(sizes, default=0) > 2**31-1:
            raise ValueError('Agent Bridge evaluation exceeds native index limits')
        parent_arrays, definitions = [], []
        for parent in agent.parents:
            edges = (c.c_int * len(parent.ids))(*(
                parent.index.get(parent.structure.successors.get(pair), -1) for pair in parent.ids))
            embedding = _flatten(parent.embedding)
            continuation = _flatten(parent.continuation)
            actions = _flatten(parent.action_logits) if parent.action_logits is not None else None
            modes = _flatten(parent.mode_logits) if parent.mode_logits is not None else None
            parent_arrays.append((edges, embedding, continuation, actions, modes))
            definitions.append(Parent(len(parent.ids), parent.regions, edges, embedding, continuation, actions, modes))
        parents = (Parent * 2)(*definitions)
        successors = (c.c_int * n)(*(agent.index.get(agent.structure.successors.get(pair), -1) for pair in agent.ids))
        positions = (c.c_int * (len(tasks)*2))(*(v for task in tasks for v in task))
        world = NumberLine()
        alphabet = sorted(world.actions)
        moves = (c.c_int * len(alphabet))(*(world.actions[code] for code in alphabet))
        state = (c.c_uint32 * 625)(*random.Random(seed).getstate()[1])
        embedding = _flatten(agent.embedding)
        predictions = _flatten([row for pair in agent.predictions for row in pair])
        stats, totals = (c.c_int * 5)(), (c.c_double * 3)()
        records = (Trace * capacity)() if trace else None
        beliefs = (c.c_double * (capacity*features))() if trace else None
        result_code = _kernel()(n, bits, int(first.balanced_input), len(tasks), round_limit, parents,
            successors, positions, moves, state, embedding, predictions, agent.exploration,
            empirical_rate if learning in ('empirical', 'both') else 0.,
            structural_rate if learning in ('structural', 'both') else 0., stats, totals, records, beliefs)
        if result_code == 2:
            raise ValueError('Agent Bridge native evaluator rejected invalid parameters')
        if result_code:
            raise MemoryError('Agent Bridge native evaluator could not allocate lifetime buffers')
        successes, rounds, actions, correct, structural_checks = stats
        result = dict(successes=successes, episodes=len(tasks), rounds=rounds, actions=actions,
                      tested=rounds, correct=correct, modal_representation_agreement=correct, structural_checks=structural_checks,
                      mean_empirical_error=totals[0]/rounds if rounds else 0.,
                      mean_structural_error=totals[1]/structural_checks if structural_checks else 0.,
                      mean_compatibility=totals[2]/structural_checks if structural_checks else 0.)
        if trace:
            events, frames = [], []
            for record in records[:rounds]:
                parent = agent.parents[record.parent]
                sample = [first.ids[record.sample_a], second.ids[record.sample_b]]
                values = list(beliefs[record.round*features:(record.round+1)*features])
                events.append([dict(
                    episode=record.episode, chain=dict(region=0, pair=agent.ids[record.source]),
                    successor=agent.ids[record.successor] if record.successor >= 0 else None,
                    action=alphabet[record.action].hex() if record.action < 9 else None,
                    action_index=record.action, signal=sample, predicted_anchors=sample,
                    proposed_signal=record.signal.to_bytes(bits//8, 'big').hex(),
                    observation=record.observation.to_bytes(bits//8, 'big').hex(),
                    origin=dict(parent=record.parent, region=record.region, pair=parent.ids[record.parent_pair]),
                    observed_beliefs=[values[:na], values[na:]],
                    empirical_error=record.empirical_error,
                    structural_error=record.structural_error if record.successor >= 0 else None,
                    compatibility=record.compatibility if record.successor >= 0 else None,
                    action_probabilities=list(record.policy),
                    modal_representation_match=(record.sample_a == max(range(na), key=values[:na].__getitem__)
                                                and record.sample_b == max(range(nb), key=values[na:].__getitem__)))])
                frames.append(dict(position=record.position, actions=record.actions))
            result.update(trace=events, world_frames=frames)
        if return_weights:
            result.update(embedding=[list(embedding[i:i+features+1]) for i in range(0, len(embedding), features+1)],
                          predictions=[[list(predictions[(q*10+a)*features:(q*10+a+1)*features])
                                        for a in range(10)] for q in range(n)])
        return result
