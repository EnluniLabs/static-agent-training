"""Evolve endogenous goal proposals around a frozen, pretrained S+ navigator."""
import argparse
import ctypes as c
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import random
from statistics import mean
import subprocess
import tempfile

from ..evolution import TrainingConfig
from ..experiment import write_json
from ..initialize import generate_term
from ..mutation import mutate_seed_pairs
from ..repertoire import freeze
from .agent_s import AgentS
from .agent_s_kernels import model_buffers
from .agent_s_plus import AgentSPlus, evaluate as navigate
from .agent_s_plus_training import build
from .agent_z_experiment import read_z_artifact
from .grid_2d_environment import Grid2D, sample_tasks, task_split

I = c.POINTER(c.c_int)
D = c.POINTER(c.c_double)
U = c.POINTER(c.c_uint32)
SCHEMA = 'crt-agent-s-plus-buddy-v6'


class Bank(c.Structure):
    _fields_ = [('pairs', c.c_int), ('terms', c.c_int), ('budget', c.c_int),
                ('plan', I), ('embedding', D), ('expectations', D),
                ('mode', D), ('motor', D)]


class Event(c.Structure):
    _fields_ = [(name, c.c_int) for name in (
        'tick', 'position', 'energy', 'food_eaten', 'goal_signal', 'goal_target',
        'food_sensor', 'overlay_result', 'actions', 'goal_draw')]


def doubles(values):
    data = tuple(values)
    return (c.c_double * len(data))(*data)


def matrix(rows):
    return doubles(value for row in rows for value in row)


@lru_cache(maxsize=1)
def library():
    root = Path(__file__).resolve().parents[1] / 'native'
    source = root / 'agent_s_plus_buddy.cpp'
    dependencies = [source, *(root / name for name in (
        'evaluate_agent_s_plus.cpp', 'evaluate_agent_s.cpp', 'evaluate_agent_z.cpp',
        'agent_s_grid_2d.hpp', 'agent_s_learning.hpp'))]
    digest = hashlib.sha256(b''.join(p.read_bytes() for p in dependencies)).hexdigest()[:24]
    cache = Path.home() / '.cache/static-agent-training'
    cache.mkdir(exist_ok=True, parents=True)
    target = cache / f'agent-s-plus-buddy-{digest}.so'
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path = Path(tmp) / target.name
            result = subprocess.run(['g++', '-std=c++17', '-O3', '-ffp-contract=off',
                                     '-fPIC', '-shared', str(source), '-o', str(path)],
                                    capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            path.replace(target)
    lib = c.CDLL(str(target))
    lib.s_prepare.argtypes = [c.c_int] * 3 + [I] * 3 + [U] + [c.c_int] * 2 + [I] * 4
    lib.s_prepare.restype = c.c_int
    lib.splus_buddy_lifetime.argtypes = [c.POINTER(Bank), c.POINTER(Bank), D, I, U, U,
                                        *([c.c_int] * 4), I, D, c.c_int, I, c.POINTER(Event)]
    lib.splus_buddy_lifetime.restype = c.c_int
    return lib


def bank(model, bound):
    nodes, ast, roots, pairs, states = model_buffers(model)
    count, terms = len(model.ids), len(model.term_ids)
    columns = [(c.c_int * count)() for _ in range(4)]
    status = library().s_prepare(nodes, terms, count, ast, roots, pairs, states,
                                 bound, model.max_nodes, *columns)
    if status:
        raise RuntimeError('Could not prepare fixed lambda transitions')
    plan = (c.c_int * (4 * count))(*(value for row in zip(*columns) for value in row))
    return Bank(count, terms, model.reduction_budget, plan,
                matrix(model.embedding), matrix(model.expectations),
                matrix(model.mode_logits), matrix(model.action_logits))


def random_state(seed):
    return (c.c_uint32 * 625)(*random.Random(seed).getstate()[1])


@dataclass(frozen=True)
class World:
    maximum: int = 240
    initial_energy: int = 18
    capacity: int = 48
    food_sources: int = 4

    def __post_init__(self):
        if (not 1 <= self.maximum <= 10000 or not 1 <= self.initial_energy <= self.capacity
            or not 1 <= self.capacity <= 10000 or not 1 <= self.food_sources <= 47):
            raise ValueError('Invalid buddy lifetime limits')


class Evaluator:
    def __init__(self, navigator, world):
        if (navigator.width, navigator.regions, navigator.cover_objective) != (24, 4, 'positive-support'):
            raise ValueError('Expected a four-region S+ navigator with positive-support covering')
        self.navigator = navigator
        self.world = world
        self.nav = bank(navigator.base, 16 * navigator.reduction_budget * (world.maximum + 1))
        self.permutation = (c.c_int * 24)(*navigator.permutation)
        self.evidence = matrix(navigator.evidence)
        grid = Grid2D()
        self.moves = (c.c_int * 9)(*(grid.actions[k] for k in sorted(grid.actions)))

    def evaluate(self, genes, seeds, *, trace=False):
        overlay = AgentS.from_data(genes['overlay']) if genes.get('overlay') else None
        goal_actions = None
        if overlay:
            rows = [genes['goal_actions'][term] for term in overlay.term_ids]
            if any(len(row)!=49 for row in rows):
                raise ValueError('Expected 49 goal logits per result term')
            goal_actions = matrix(rows)
        new_bank = bank(overlay, 16 * overlay.reduction_budget * (self.world.maximum + 1)) if overlay else None
        world = self.world
        results = []
        for seed in seeds:
            totals = (c.c_int * 31)()
            records = (Event * world.maximum)() if trace else None
            rc = library().splus_buddy_lifetime(
                c.byref(self.nav), c.byref(new_bank) if new_bank else None, goal_actions,
                self.moves, random_state(f'food:{seed}'), random_state(f'policy:{seed}'),
                world.maximum, world.initial_energy, world.capacity, world.food_sources,
                self.permutation, self.evidence,
                self.navigator.evidence_count, totals, records)
            if rc:
                raise RuntimeError('Native buddy evaluation failed')
            report = dict(zip(('survival', 'food', 'energy', 'goal_draws', 'cover_updates',
                               'actions', 'pooled'), totals[:7]))
            report.update(seed=seed, permutation=totals[7:])
            if trace:
                report['trace'] = [{k: getattr(row, k) for k, _ in Event._fields_}
                                   for row in records[:report['survival']]]
            results.append(report)
        return results


CONFIG = TrainingConfig()


def reproduce(genes, rng):
    seeds = [tuple(freeze(t) for t in pair) for pair in genes['seeds']]
    budgets = genes['budgets']
    if not seeds:
        if rng.random() >= .25:
            return dict(goal_actions={}, overlay=None, seeds=[], budgets=[])
        seeds = [(generate_term(rng, CONFIG.mutation.generator),
                  generate_term(rng, CONFIG.mutation.generator))]
        budgets = [CONFIG.chain_budget]
        parent = None
    else:
        old = AgentS.from_data(genes['overlay'])
        parent = AgentSPlus(old)
        mutation = CONFIG.mutation
        selected = dict(subtree=rng.random() < mutation.subtree_probability,
                        term=rng.random() < mutation.term_probability,
                        insert=len(seeds) < 16 and rng.random() < mutation.insertion_probability,
                        delete=rng.random() < mutation.deletion_probability)
        seeds, budgets, _ = mutate_seed_pairs(
            seeds, budgets, config=mutation, selected=selected,
            seeds={k: rng.getrandbits(64) for k in selected})
        if not seeds:
            return dict(goal_actions={}, overlay=None, seeds=[], budgets=[])
    model, _ = build(seeds, budgets, rng, CONFIG, parent=parent, sensory_regions=4)
    old_rows = genes.get('goal_actions', {})
    rows = {}
    for term in model.term_ids:
        if term in old_rows:
            rows[term] = [max(-12., min(12., v+rng.gauss(0,.1))) for v in old_rows[term]]
        else:
            rows[term] = [rng.gauss(0,.5) for _ in range(49)]
    return dict(goal_actions=rows, overlay=model.base.to_data(), seeds=seeds, budgets=budgets)


def retention(navigator, worlds):
    tasks = sample_tasks('buddy:nav:held', 500, task_split(11)['assessment'])
    permutations = [navigator.permutation, *(r['permutation'] for r in worlds)]
    values = []
    for p in permutations:
        model = AgentSPlus(navigator.base, permutation=p,
                           embedding=[[row[0]]+[row[j+1] for j in p] for row in navigator.base.embedding],
                           expectations=[[row[j] for j in p] for row in navigator.base.expectations])
        values.append(navigate(model, tasks, seed='buddy:nav:probe', chains_per_region=4,
                               environment='grid-2d')['successes']/len(tasks))
    return dict(baseline=values[0], after_lifetimes=values[1:], mean_after=mean(values[1:]))


def run(source, directory, *, generations, population, seeds_per_generation,
        heldout_count, seed, world, resume):
    if min(generations, population, seeds_per_generation, heldout_count) < 1:
        raise ValueError('Run sizes must be positive')
    directory.mkdir(exist_ok=True, parents=True)
    checkpoint = directory / 'checkpoint.json.gz'
    source_id = hashlib.sha256(source.read_bytes()).hexdigest()
    settings = dict(source=str(source.resolve()), sha256=source_id, seed=seed,
                    population=population, seeds_per_generation=seeds_per_generation,
                    heldout_count=heldout_count, world=asdict(world))
    navigator = AgentSPlus.from_data(read_z_artifact(source))
    evaluator = Evaluator(navigator, world)
    if resume:
        saved = read_z_artifact(checkpoint)
        if saved.get('schema') != SCHEMA or saved['settings'] != settings:
            raise ValueError('Resume settings differ from the checkpoint')
        members, history = saved['population'], saved['history']
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        init = random.Random(seed)
        members = []
        for _ in range(population):
            genes = dict(goal_actions={}, overlay=None, seeds=[], budgets=[])
            while genes['overlay'] is None:
                genes = reproduce(genes,init)
            members.append(genes)
        history = []
    held = [f'held:{seed}:{i}' for i in range(heldout_count)]
    status = 'running'
    write_json(directory/'status.json', dict(status=status, pid=os.getpid(), target=generations))
    for generation in range(len(history)+1, generations+1):
        if (directory/'STOP').exists():
            status = 'stopped'
            break
        common_seeds = [f'train:{seed}:{generation}:{i}' for i in range(seeds_per_generation)]
        results = [evaluator.evaluate(member, common_seeds) for member in members]
        fitness = [mean(r['survival'] for r in rows) for rows in results]
        ranks = sorted(range(population), key=lambda i: -fitness[i])
        best = ranks[0]
        champion = members[best]
        probes = evaluator.evaluate(champion, held, trace=True)
        row = dict(generation=generation, mean_survival=mean(fitness),
                   max_survival=max(r['survival'] for rows in results for r in rows),
                   champion_mean=fitness[best], heldout_mean=mean(r['survival'] for r in probes),
                   heldout_max=max(r['survival'] for r in probes),
                   champion_mean_food=mean(r['food'] for r in probes),
                   new_pairs=len(champion['overlay']['pairs']) if champion['overlay'] else 0)
        history.append(row)
        write_json(directory/'champion.json.gz', dict(schema=SCHEMA, generation=generation,
                                                       genes=champion, settings=settings))
        write_json(directory/'heldout-traces.json.gz', probes)
        if generation==1 or generation%10==0 or generation==generations:
            write_json(directory/f'navigation-{generation:05d}.json', retention(navigator, probes))
        pool = [members[i] for i in ranks[:max(1,population//4)]]
        rng = random.Random(f'offspring:{seed}:{generation}')
        members = [pool[0]] + [reproduce(rng.choice(pool), rng) for _ in range(population-1)]
        write_json(checkpoint, dict(schema=SCHEMA, settings=settings, population=members, history=history))
        write_json(directory/'history.json', history)
        print(row, flush=True)
    if status == 'running':
        status = 'completed'
    write_json(directory/'status.json', dict(status=status, pid=os.getpid(), target=generations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--navigator', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    for key, default in [('generations', 100), ('population', 64), ('seeds-per-generation', 8),
                         ('heldout-count', 8), ('seed', 11), ('maximum', 240),
                         ('initial-energy', 18), ('capacity', 48), ('food-sources', 4)]:
        parser.add_argument('--'+key, type=int, default=default)
    parser.add_argument('--resume', action='store_true')
    opts = vars(parser.parse_args())
    source = opts.pop('navigator')
    directory = opts.pop('directory')
    world = World(**{k: opts.pop(k) for k in World.__dataclass_fields__})
    run(source, directory, world=world, **opts)


if __name__ == '__main__':
    main()
