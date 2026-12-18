"""Matched original, rewired and return measurements with no updates on tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time

from static_agent_training.experimental import agent_s_plus_learning_bridge as activation
from static_agent_training.experimental import agent_s_expectation_bridge as expectation
from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_plus_training import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact as read
from static_agent_training.experiment import write_json
from .alignment import Alignment, IDENTITY, interact, remap
from .merge_audit import REPLAYS, SIDES

MARKS = (0, 100, 500, 1000, 3000, 5000, 10000, 20000, 50000, 100000)
GOALS = tuple(range(-20,21))
TASKS = grid(GOALS)
SOURCES = json.loads(Path(__file__).with_name("sources.json").read_text())
DEFAULT = 20261204


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    data = read(path)
    if data["schema_version"] == AgentSBridge.schema:
        data = activation.create(AgentSBridge.from_data(data))
        return activation, data
    if data["schema_version"] == expectation.SCHEMA:
        return expectation, data
    if data["schema_version"] == AgentSPlus.schema:
        return None, data
    raise ValueError("Unsupported checkpoint")


def materialize(api, state):
    return api.materialize(state) if api else AgentSPlus.from_data(state)


def incumbent(api, state, tasks, seed, env):
    if api:
        options = dict(bridge_learning=True) if api is activation else dict(learning=True)
        return api.evaluate(state, tasks, seed=seed, environment=env or "original",
                            specialist_learning=True, **options)
    from static_agent_training.experimental.agent_s_plus_feedback_clock import library
    from static_agent_training.experimental.agent_s_plus_kernels import evaluate_native
    lib = library()
    lib.spc_setup(2, 1000., 10000.)
    return evaluate_native(AgentSPlus.from_data(state), tasks, seed=seed, learning="global",
                           rate=0., round_limit=64, trace=False, native_library=lib,
                           environment_permutation=env.permutation if env else IDENTITY)


def probe(model, env):
    d = {}
    for side in SIDES:
        tasks = grid(GOALS, side)
        wins = [interact(model, tasks, seed, env)[0]["successes"] for seed in REPLAYS]
        d[side] = sum(wins)/(len(tasks)*len(REPLAYS))
        d[side+"_wins"] = wins
    d["mixed"] = (d["left"] + d["right"])/2
    return d


def trial(out, name, arm, seed):
    source = Path(SOURCES[name])
    path = out / name / str(seed) / arm
    path.mkdir(parents=True, exist_ok=True)
    spec = RewiredNumberLine.create(seed)
    config = dict(source=str(source), sha256=sha(source), arm=arm, encoding=spec.to_data(),
                  checkpoints=MARKS, initial_reference_episodes=10000, probe_size=8200,
                  block=500, probe_seeds=REPLAYS, backend="native", task_domain="all mixed",
                  seed=seed, half_life_episodes=1000, production_half_life_feedback=10000)
    cfg = path / "config.json"
    if cfg.exists() and read(cfg) != json.loads(json.dumps(config)):
        raise ValueError("Configuration change")
    if (path/"summary.json").exists():
        return read(path/"summary.json")
    write_json(cfg, config)
    start = time.monotonic()
    api, state = load(source)
    original = materialize(api, state)
    candidate = original
    conventional = arm=="local-covers"
    # Calibration uses a separate task stream and the same starting candidate in
    # all arms. The production comparison discards its diagnostic observations.
    draw = random.Random(f"calibration:{seed}").choices(TASKS, k=10000)
    cal, reference = interact(original, draw, f"reference:{seed}")
    learner = Alignment(reference, motors=arm!="sensors-only", checked=arm=="checked")
    history, blocks, cache = [], [], {}
    def check(phase, n, truth, online):
        # Truth enters only this diagnostic. It is never supplied to the fit.
        key = ((tuple(state["permutation"]),) + tuple(tuple(b["permutation"])
               for b in state.get("bank_covers", []))) if conventional else (learner.permutation,)
        if key not in cache:
            cache[key] = dict(original=probe(candidate, None), rewired=probe(candidate, spec))
        row = dict(phase=phase, episodes=n, online=online, **cache[key])
        if not conventional:
            row["matches"] = sum(a==b for a,b in zip(learner.permutation, truth))
            row["cost"] = learner.cost
            row["rejected"] = learner.rejected
        history.append(row)
        write_json(path/f"{phase}-{n:06d}.json.gz", state if conventional else learner.to_data())
        write_json(path/"history.json", history)
        write_json(path/"blocks.json", blocks)
        if n in (0, 5000, 100000):
            print(name, arm, seed, phase, n, *(round(row[w]["mixed"]*100,2)
                  for w in ("original","rewired")), row.get("matches"), flush=True)

    for phase in ("exposure","return"):
        env = spec if phase=="exposure" and arm!="stationary" else None
        check(phase, 0, env.permutation if env else IDENTITY, None)
        tasks = random.Random(f"tasks:{seed}:{phase}").choices(TASKS, k=MARKS[-1])
        successes = done = 0
        for stop in MARKS[1:]:
            while done<stop:
                end = min(stop, (done//500+1)*500)
                batch = tasks[done:end]
                replay = f"interaction:{seed}:{phase}:{done}"
                if conventional:
                    r = incumbent(api, state, batch, replay, env)
                    state = r["state"]
                else:
                    r, block = interact(candidate, batch, replay, env)
                    before = learner.permutation
                    learner.observe(block)
                    if before != learner.permutation:
                        candidate = remap(original, learner.permutation)
                successes += r["successes"]
                blocks.append(dict(phase=phase, start=done, end=end, successes=r["successes"],
                                   tested=r["tested"], actions=r["actions"],
                                   permutation=state["permutation"] if conventional else learner.permutation))
                done = end
            if conventional:
                candidate = materialize(api, state)
            check(phase, stop, env.permutation if env else IDENTITY, successes/done)
        write_json(path/f"{phase}-candidate.json.gz",candidate.to_data())
    assert sha(source) == config["sha256"]
    assert read(path/"exposure-100000.json.gz")==read(path/"return-000000.json.gz")
    initial = history[0]["original"]["mixed"]
    def first(phase, world):
        return next((r["episodes"] for r in history
                     if r["phase"]==phase and r[world]["mixed"]>=initial-.01), None)
    summary = dict(candidate=name, arm=arm, seed=seed, reference_wins=cal["successes"],
                   baseline=history[0], exposure=history[len(MARKS)-1], final=history[-1],
                   adapted_within_pp=first("exposure","original" if arm=="stationary" else "rewired"),
                   returned_within_pp=first("return","original"), seconds=time.monotonic()-start,
                   source_unchanged=True, return_continuity=True)
    write_json(path/"summary.json",summary)
    return summary


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--sources",nargs="+",choices=tuple(SOURCES),default=["activation2"])
    p.add_argument("--arms",nargs="+",choices=("local-covers","joint","sensors-only","stationary","checked"),
                   default=["joint","local-covers","sensors-only","stationary"])
    p.add_argument("--seeds",nargs="+",type=int,default=[DEFAULT])
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs=[pool.submit(trial,args.out,s,arm,seed) for s in args.sources
              for seed in args.seeds for arm in args.arms]
        for job in jobs:
            job.result()
