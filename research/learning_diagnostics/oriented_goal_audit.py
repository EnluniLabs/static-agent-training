"""Evaluate goal dependence on all eligible local views. Run as a module at repo root."""
from collections import defaultdict
from pathlib import Path
import json
import random

import numpy as np

from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_learning_gpu import scores
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.oriented_light_grid import (
    STATE_COUNT, transition, measurements, eligible_tasks, sample_tasks, task_split
)
from static_agent_training.experimental.view_race import view_race

VIEWS = np.asarray(measurements())
NEXT = np.array([[transition(s, a) for s in range(STATE_COUNT)] for a in range(12)])
NAMES = 'turnL turnR F1 F3 F5 B1 B3 B5 L1 L3 R1 R3'.split()
OPTS = dict(learning=False, environment='light-grid-oriented', chains_per_region=4, _continue_state=True)


def fixed_search(training):
    """Maximize newly hit training tasks at each step, ignoring all sensory input."""
    pose, goal = np.asarray(training).T
    pending = np.ones(len(pose), bool)
    plan = []
    for _ in range(12):
        possible = (VIEWS[NEXT[:, pose]] == VIEWS[goal]) & pending
        a = int(np.argmax(possible.sum(axis=1)))
        plan.append(a)
        pose = NEXT[a, pose]
        pending &= ~possible[a]
    return plan


def baseline(tasks, plan):
    pose, goal = np.asarray(tasks).T
    success = np.zeros(len(pose), bool)
    for a in plan:
        pose = NEXT[a, pose]
        success |= VIEWS[pose] == VIEWS[goal]
    return float(success.mean())


def audit(axis, runs, repeats=6):
    split = task_split(11)
    train = eligible_tasks(tuple(split['training']), axis)
    pool = eligible_tasks(tuple(split['assessment']), axis)
    held = sample_tasks('s:11:held', 500, split['assessment'], axis)
    by_start = defaultdict(list)
    for s, g in pool:
        by_start[s].append(g)
    rng = random.Random(20261220)
    tasks = list(pool) * repeats
    rng.shuffle(tasks)
    decoys = [rng.choice(by_start[s]) for s, g in tasks]
    plan = fixed_search(train)
    result = dict(episodes=len(tasks), unique_tasks=len(pool),
                  same_view_fraction=float(np.mean(VIEWS[decoys] == VIEWS[np.asarray(tasks)[:,1]])),
                  blind_plan=[NAMES[a] for a in plan], blind_train=baseline(train, plan),
                  blind_all=baseline(pool, plan), blind_500=baseline(held, plan), models={})
    models, labels, expected = [], [], []
    for run, gen in runs:
        path = Path('runs') / run
        saved = json.loads((path / 'history.json').read_text())[gen - 1]
        for sub, metric in [('snapshots', 'held_out_frozen'), ('adapted-champions', 'held_out_after_lifetime')]:
            models.append(AgentSPlus.from_data(read_z_artifact(path / sub / f'{gen:05d}.json.gz')))
            labels.append(f'{run}/{gen}/{sub}')
            expected.append(saved[metric])
    original = scores(models, held, seed='s:11:held:replay', **OPTS)
    assert [r['successes']/len(held) for r in original] == expected
    real = scores(models, tasks, seed=4321, view_trace=True, **OPTS)
    sham = scores(models, tasks, seed=4321, view_trace=True, presented_goals=decoys, **OPTS)
    paths = np.stack([r['view_trace'] for r in real])
    ranks = view_race(tasks, paths, split['assessment'], axis).mean(axis=1)
    for label, row, ctrl, path, replay, rank in zip(labels, real, sham, paths, expected, ranks):
        valid = path >= 0
        a = path[valid] % 100
        poses = path[valid] // 10000
        episode, step = np.nonzero(valid)
        starts, goals = np.asarray(tasks).T
        prior = np.where(step == 0, starts[episode], path[episode, step-1] // 10000)
        assert np.all(NEXT[a, prior] == poses)
        assert (VIEWS[poses] == VIEWS[goals[episode]]).sum() == row['successes']
        freq = np.bincount(a, minlength=12) / max(1, len(a))
        result['models'][label] = dict(saved_500=replay, real=row['successes']/len(tasks),
            independent_goal=ctrl['successes']/len(tasks), advantage=(row['successes']-ctrl['successes'])/len(tasks),
            actions_per_episode=len(a)/len(tasks), frequencies=dict(zip(NAMES, freq.tolist())),
            mean_ranking=float(rank))
    return result


def main():
    for axis in ['horizontal','vertical','mixed']:
        runs = [(f'splus-oriented-light-{axis}-20261220',1000)] if axis!='mixed' else [
            ('splus-oriented-light-merged-20261220',1000),
            ('splus-oriented-light-local-views-20261220',890),
            ('splus-oriented-light-local-views-20261220',80),
            ('splus-view-ranking-pilot-20261220',80)]
        result = audit(axis,runs)
        print(json.dumps({axis:result}),flush=True)


if __name__=='__main__':
    main()
