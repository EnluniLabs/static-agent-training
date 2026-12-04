"""Native CPU lifetime evaluator for Agent NEO."""
import ctypes as c
from functools import lru_cache
import hashlib
from pathlib import Path
import random
import subprocess
import tempfile

from .agent_neo import MODES, make_world


class Trace(c.Structure):
    _fields_ = [(key, c.c_int) for key in
                ('episode', 'round', 'region', 'pair', 'successor', 'symbol',
                 'observation', 'position', 'actions')] + [('compatibility', c.c_double)]


@lru_cache(maxsize=1)
def _kernel():
    source = Path(__file__).resolve().parents[1] / 'native' / 'evaluate_agent_neo.cpp'
    digest = hashlib.sha256(source.read_bytes() + source.with_name(
        'evaluate_agent_z.cpp').read_bytes()).hexdigest()[:24]
    cache = Path.home() / '.cache/static-agent-training'
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f'agent-neo-{digest}.so'
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=cache) as directory:
            target = Path(directory) / library.name
            try:
                subprocess.run(['g++', '-std=c++17', '-O3', '-ffp-contract=off', '-shared', '-fPIC',
                                str(source), '-o', str(target)], check=True, capture_output=True, text=True)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise ValueError(f'NEO native build failed: {getattr(exc, "stderr", exc)}') from exc
            target.replace(library)
    func = c.CDLL(str(library)).neo_evaluate
    ints, doubles = c.POINTER(c.c_int), c.POINTER(c.c_double)
    func.argtypes = ([c.c_int] * 9 + [ints] * 3 + [c.POINTER(c.c_uint32)] +
                     [doubles] * 2 + [c.c_double] * 2 + [ints, c.POINTER(Trace)])
    func.restype = c.c_int
    return func


def evaluate(agent, tasks, *, seed, environment='original', learning='both', round_limit=64,
             trace=False, return_weights=False, action_policy="batch"):
    world = make_world(agent, environment, action_policy)
    tasks = tuple(tasks)
    for task in tasks:
        world.reset(task)
    pairs, symbols, regions = len(agent.ids), len(agent.alphabet), agent.regions
    if type(round_limit) is not int or not 0 <= round_limit < 2**31 or regions > 8:
        raise ValueError('Native NEO requires at most eight chain slots and a valid round limit')
    capacity = len(tasks) * round_limit * regions * (pairs if agent.spatial else 1)
    columns = 33 if agent.spatial else regions * symbols
    stride = symbols + int(agent.adaptive_emission)
    if max(capacity, pairs * columns, len(tasks) * 12) >= 2**31:
        raise ValueError('Native NEO evaluation exceeds the supported index range')
    edges = (c.c_int * pairs)(*(agent.index.get(agent.structure.successors.get(x), -1) for x in agent.ids))
    task_data = (c.c_int * (2 * len(tasks)))(*(v for task in tasks for v in task))
    moves = (c.c_int * symbols)(*(world.actions.get(x, 999) for x in agent.alphabet))
    rng = (c.c_uint32 * 625)(*random.Random(seed).getstate()[1])
    embedding = (c.c_double * (pairs * columns))(*(v for row in agent.embedding for v in row))
    continuation = (c.c_double * (pairs * stride))(*(v for row in agent.continuation for v in row))
    stats = (c.c_int * 6)()
    records = (Trace * capacity)() if trace else None
    if _kernel()(pairs, symbols, regions, len(tasks), round_limit, environment != 'original', action_policy == 'vote', agent.spatial, agent.adaptive_emission,
                 edges, task_data, moves, rng, embedding, continuation, *MODES[learning], stats, records):
        raise MemoryError('Native NEO could not allocate evaluation buffers')
    successes, rounds, actions, tested, correct, count = stats
    result = dict(successes=successes, episodes=len(tasks), rounds=rounds,
                  actions=actions, tested=tested, correct=correct)
    if trace:
        episodes = [[] for _ in tasks]
        for row in records[:count]:
            episode = episodes[row.episode]
            if len(episode) == row.round:
                episode.append(dict(position=row.position, actions=row.actions, emissions=[]))
            event = dict(region=row.region, pair=agent.ids[row.pair], signal=agent.alphabet[row.symbol],
                         successor=agent.ids[row.successor] if row.successor >= 0 else None,
                         observation=agent.alphabet[row.observation] if row.observation >= 0 else None)
            if row.compatibility >= 0:
                event['compatibility'] = row.compatibility
            episode[-1]['emissions'].append(event)
        result['trace'] = episodes
    if return_weights:
        result.update(embedding=[embedding[i:i + columns] for i in range(0, len(embedding), columns)],
                      continuation=[continuation[i:i + stride] for i in range(0, len(continuation), stride)])
    return result
