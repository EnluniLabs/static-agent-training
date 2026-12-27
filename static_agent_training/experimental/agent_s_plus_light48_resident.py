"""Prepare immutable 48-bit S+ model buffers for resident CUDA lifetimes.

The old 24-bit frozen batch packer is intentionally untouched. Lambda reduction
uses the same native bounded reducer; only the sensory head packing differs.
"""
import math
import numpy as np
import cupy as cp

from .agent_s_frozen_resident import reduction_prefix


def sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    return np.where(values >= 0, 1 / (1 + np.exp(-np.abs(values))),
                    np.exp(-np.abs(values)) / (1 + np.exp(-np.abs(values))))


class ResidentLight48:
    def __init__(self, models, *, round_limit=64, budget_bounds=None):
        models = list(models)
        if not models:
            raise ValueError("Expected at least one model")
        width = models[0].width
        actions = models[0].base.action_count
        allowed = (6, 8) if width == 48 else range(1, 7)
        if width not in (36, 48) or any(m.width != width or m.regions not in allowed or
                                         m.base.action_count != actions for m in models):
            raise ValueError("Incompatible wide sensory layouts")
        self.models = models
        self.qmax = max(len(m.ids) for m in models)
        self.rmax = max(m.regions for m in models)
        self.tmax = max(len(m.term_ids) for m in models)
        if self.qmax > 256 or round_limit > 1024:
            raise ValueError("Resident reduction limits exceeded")
        n = len(models)
        plans = np.zeros((n, self.qmax, 4), dtype=np.int32)
        weights = np.zeros((n, self.qmax, width+1), dtype=np.float64)
        expectations = np.zeros((n, self.tmax, width), dtype=np.float64)
        logits = np.zeros_like(expectations)
        gates = np.zeros((n, self.tmax), dtype=np.float64)
        motor = np.zeros((n, self.tmax, actions), dtype=np.float64)
        for i, model in enumerate(models):
            base = model.base
            pairs, terms = len(model.ids), len(model.term_ids)
            bound = budget_bounds[i] if budget_bounds is not None else model.regions * base.reduction_budget * (round_limit + 1)
            plans[i, :pairs] = reduction_prefix(tuple(base.terms.values()), base.pair_terms,
                                                  base.reduction_seed, base.ids, bound, base.max_nodes)
            weights[i, :pairs] = model.embedding
            logits[i, :terms] = model.expectations
            expectations[i, :terms] = sigmoid(model.expectations)
            gates[i, :terms] = sigmoid(np.asarray(base.mode_logits, dtype=np.float64).reshape(terms))
            action = np.asarray(base.action_logits, dtype=np.float64)
            motor[i, :terms] = np.exp(action - action.max(axis=1, keepdims=True))
        self.gplans = cp.asarray(plans)
        self.weights = cp.asarray(weights)
        self.expectations = cp.asarray(expectations)
        self.logits = cp.asarray(logits)
        self.gates = cp.asarray(gates)
        self.motor = cp.asarray(motor)
        self.counts = cp.asarray([len(m.ids) for m in models], dtype=cp.int32)
        self.regions = cp.asarray([m.regions for m in models], dtype=cp.int32)
        self.budgets = cp.asarray([m.reduction_budget for m in models], dtype=cp.int32)
        self.moves = cp.arange(actions, dtype=cp.int32)
