"""Pairwise view ranking. Only the evolutionary evaluator sees alternative goals."""
from functools import lru_cache

import numpy as np

from .oriented_light_grid import STATE_COUNT, eligible_tasks, measurements


@lru_cache(maxsize=8)
def _distribution(goals, axis):
    views = np.asarray(measurements())
    weights = np.zeros((STATE_COUNT, 4097))
    for start, goal in eligible_tasks(goals, axis):
        weights[start, views[goal]] += 1
    weights /= np.maximum(1, weights.sum(axis=1, keepdims=True))
    return weights


def view_race(tasks, paths, goals, axis="mixed"):
    """Return scores per agent and episode, integrating out the second target.

    Draw an independent alternative from the same start-conditioned distribution.
    +1 if the real view is reached first, -1 if the alternative is reached first,
    0 if neither or both simultaneously. Paths stop on the first true match.
    Each path contains packed GPU trace events with -1 padding.
    """
    starts, targets = np.asarray(tasks).T
    views = np.asarray(measurements())
    weights = _distribution(tuple(goals), axis)
    target = views[targets]
    mass = weights[starts, target]
    if not np.all(mass > 0):
        raise ValueError('Scored goals must come from the supplied task distribution')
    arrived = np.where(paths < 0, 4096, views[paths // 10000])
    hit = (arrived == target[:, None]).any(axis=-1)
    arrived.sort(axis=-1)
    # Count distinct competing views once even when visited repeatedly.
    prior = weights[starts[:, None], arrived]
    prior[..., 1:] *= arrived[..., 1:] != arrived[..., :-1]
    visited = prior.sum(axis=-1)
    return np.where(hit, 1 + mass - 2 * visited, -visited)
