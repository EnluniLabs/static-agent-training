"""Paired falsification checks on a preserved package, independent of the inverse."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import random
from pathlib import Path
from .alignment import Alignment, IDENTITY, interact, remap
from .run import load, materialize, probe, GOALS, TASKS, MARKS, SOURCES, REPLAYS, sha
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_plus import represent
from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine
from static_agent_training.experimental.agent_s_plus_training import grid
from static_agent_training.experiment import write_json

# Evaluation only. Reflect both signed values and reverse the four neighbor cells.
MIRROR = (2,1,0,3,4,5,6,7,10,9,8,11,12,13,14,15,22,23,20,21,18,19,16,17)


def reflection_check():
    world = BalancedNeighborNumberLine()
    def sensor(task):
        return int.from_bytes(world.reset(task),"big")
    assert all(represent(sensor((x,g)), MIRROR, 24) == sensor((-x,-g)) for x,g in TASKS)
    return len(TASKS)


def split():
    train, test = [], []
    for side in ("left","right"):
        cases = list(grid(GOALS,side))
        random.Random("held-pairs:"+side).shuffle(cases)
        test.append(cases[:164])
        train.extend(cases[164:])
    return train, test


def trial(output, kind, seed, checked=False, subsets=False, package="activation2", validation=False, protect=False, confirm=False, window=0):
    folder = output / ("subsets" if subsets else "checked-stress" if checked else "stress") / kind / str(seed)
    if validation:
        folder = output / "validation" / package / kind / str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    path = Path(SOURCES[package])
    initial_hash = sha(path)
    original = materialize(*load(path))
    train, test = split()
    unseen = kind=="unseen"
    calibration = random.Random(f"stress:ref:{seed}").choices(train if unseen else TASKS,k=10000)
    cal, ref = interact(original,calibration,f"stress:ref-replay:{seed}",calibrate=subsets)
    frame = Alignment(ref, checked=checked or subsets, conditional=cal.get("conditional_profiles"),protect=protect,confirm=confirm,window=window)
    model = original
    history = []
    cache = {}
    directional_rewiring = kind.startswith("rewired-")
    spec = RewiredNumberLine.create(seed) if unseen or directional_rewiring else None
    trace = []
    for phase in ("exposure","return"):
        domain = train if unseen else grid(GOALS, kind.removeprefix("rewired-")) if phase=="exposure" else TASKS
        env = spec if phase=="exposure" else None
        target = env.permutation if env else IDENTITY
        stream = random.Random(f"stress:{seed}:{phase}").choices(domain,k=100000)
        if unseen:
            assert not (set(calibration+stream) & set(test[0]+test[1]))
        done = 0
        for stop in MARKS:
            while done<stop:
                end = min((done//500+1)*500,stop)
                result, block = interact(model,stream[done:end],f"stress:replay:{seed}:{phase}:{done}",env)
                before = frame.permutation
                frame.observe(block)
                if frame.permutation != before:
                    model = remap(original,frame.permutation)
                trace.append(dict(phase=phase,end=end,permutation=frame.permutation,
                                  wins=result["successes"],n=end-done,cost=frame.cost))
                done = end
            if frame.permutation not in cache:
                cache[frame.permutation] = probe(model,None)
            row = dict(phase=phase,episodes=done,original=cache[frame.permutation],cost=frame.cost,rejected=frame.rejected,subset=frame.subset,
                       permutation=list(frame.permutation),
                       matches=sum(i==j for i,j in zip(frame.permutation,target)))
            if directional_rewiring:
                row["rewired"] = probe(model, spec)
            if unseen:
                scores = []
                for cases in test:
                    wins = sum(interact(model,cases,r,env)[0]["successes"] for r in REPLAYS)
                    scores.append(wins/(len(cases)*len(REPLAYS)))
                row["unseen"] = dict(left=scores[0],right=scores[1],mixed=sum(scores)/2)
            history.append(row)
            write_json(folder/"history.json",history)
        write_json(folder/(phase+".json.gz"),frame.to_data())
        write_json(folder/"blocks.json",trace)
        print(kind,seed,phase,history[-1]["original"]["mixed"],history[-1].get("unseen"),history[-1]["matches"],flush=True)
    if unseen:
        baseline = [sum(interact(original,cases,r)[0]["successes"] for r in REPLAYS)/
                    (len(cases)*len(REPLAYS)) for cases in test]
        write_json(folder/"unseen-baseline.json",dict(left=baseline[0],right=baseline[1],mixed=sum(baseline)/2))
        write_json(folder/"unseen-pairs.json",test)
    assert initial_hash==sha(path)
    write_json(folder/"complete.json",dict(seed=seed,kind=kind,source=str(path),sha256=initial_hash))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--checked",action="store_true")
    parser.add_argument("--new-seeds", action="store_true")
    parser.add_argument("--combined-shift", action="store_true")
    parser.add_argument("--subsets",action="store_true")
    parser.add_argument("--validate-directions", action="store_true")
    parser.add_argument("--protect",action="store_true")
    parser.add_argument("--confirm",action="store_true")
    parser.add_argument("--window",type=int,default=0)
    opts=parser.parse_args()
    if opts.window:
        opts.output=opts.output/f"window-{opts.window}"
    if opts.confirm:
        if opts.protect or not (opts.checked or opts.subsets or opts.validate_directions):
            parser.error("--confirm requires a checked fit and excludes --protect")
        opts.output=opts.output/"confirm"
    if opts.protect:
        if not (opts.checked or opts.subsets or opts.validate_directions):
            parser.error("--protect requires --checked, --subsets or --validate-directions")
        opts.output=opts.output/"fresh"
    print("Exhaustive reflection check:",reflection_check())
    if opts.validate_directions:
        with ProcessPoolExecutor(5) as pool:
            jobs = [pool.submit(trial,opts.output,kind,seed,True,True,package,True,opts.protect,opts.confirm,opts.window)
                    for seed in (901,902,903) for package in ("activation1","activation2")
                    for kind in ("rewired-left","rewired-right")]
            for job in jobs:
                job.result()
        raise SystemExit
    with ProcessPoolExecutor(3) as pool:
        cases = ([("rewired-left",20261219),("rewired-right",20261219)] if opts.combined_shift
                 else [("left",20261204),("right",20261204),("unseen",20261215),("unseen",20261216)])
        jobs = [pool.submit(trial,opts.output,kind,seed+(12 if opts.new_seeds else 0),opts.checked,opts.subsets,protect=opts.protect,confirm=opts.confirm,window=opts.window)
                for kind,seed in cases]
        for j in jobs:
            j.result()
