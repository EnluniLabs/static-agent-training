"""Frozen interventions to locate the cost of the S+ direct merge."""
from pathlib import Path
import argparse
import hashlib
import json
from itertools import product

from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus, evaluate
from static_agent_training.experimental.agent_s_plus_merge import merge_agents
from static_agent_training.experimental.agent_s_plus_training import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

SIDES = ("left", "right")
REPLAYS = [f"specialist-assessment:frozen:{i}" for i in range(5)]


def assess(model, side):
    tasks = grid(tuple(range(-20, 21)), side)
    runs = [evaluate(model, tasks, seed=seed) for seed in REPLAYS]
    return dict(success=sum(r["successes"] for r in runs) / (len(tasks)*len(runs)),
                wins=[r["successes"] for r in runs], tasks_per_replay=len(tasks))


def intervention(merged, parent, restrict, inputs, outputs, seed):
    """Counterfactual only. Retain union reductions and all available successors."""
    d = merged.base.to_data()
    if seed:
        d["reduction_seed"] = parent.reduction_seed
    for q, k in merged.index.items():
        if q in parent.index:
            if inputs:
                d["embedding"][k] = parent.embedding[parent.index[q]][:]
        elif restrict:
            d["embedding"][k] = [-1e6] + [0.0]*merged.width
    if outputs:
        for t, k in parent.output_index.items():
            for name in ("mode_logits", "action_logits", "expectations"):
                d[name][merged.output_index[t]] = getattr(parent, name)[k][:]
    return AgentSPlus(AgentS.from_data(d))


def run(merge_dir, output, generation):
    specialists = Path("builds/agent-s-plus/build-001/bridging/frozen-specialists")
    paths = [specialists / f"{side}-frozen.json.gz" for side in SIDES]
    paths += [merge_dir / "merged-candidate-original.json.gz",
              merge_dir / "adapted-champions" / f"{generation:05d}.json.gz"]
    digest = lambda: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    hashes = digest()
    parents = [AgentS.from_data(read_z_artifact(p)) for p in paths[:2]]
    merged = merge_agents(*parents)
    assert merged.to_data() == AgentSPlus.from_data(read_z_artifact(paths[2])).to_data()
    evolved = AgentSPlus.from_data(read_z_artifact(paths[3]))
    result = dict(sources=hashes, replays=REPLAYS, generation=generation,
                  common_pairs=len(set(parents[0].ids) & set(parents[1].ids)),
                  common_terms=len(set(parents[0].term_ids) & set(parents[1].term_ids)))
    for side, parent in zip(SIDES, parents):
        scores = {name: assess(m, side) for name, m in [
            ("parent", AgentSPlus(parent)), ("evolved_base", evolved.reset_covering()),
            ("evolved_adapted", evolved)]}
        for flags in product([False, True], repeat=4):
            label = "+".join(k for k, v in zip(("restrict", "inputs", "outputs", "seed"), flags) if v) or "merge"
            scores[label] = assess(intervention(merged, parent, *flags), side)
        result[side] = scores
        print(side, {k: round(v["success"]*100, 2) for k,v in scores.items()}, flush=True)
    assert digest() == hashes
    write_json(output, result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("merge_dir", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--generation", default=620, type=int)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("Choose an unused output path")
    run(**vars(args))
