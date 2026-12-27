"""Evolve an internal lambda bridge over two adapted light-grid specialists on CUDA."""
import argparse
import hashlib
import json
from pathlib import Path

from ..experiment import write_json
from .agent_z_experiment import read_z_artifact
from .agent_s_plus import AgentSPlus
from .agent_s_plus_merge import materialized_source
from .agent_s_bridge_experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--horizontal", type=Path, required=True)
    parser.add_argument("--vertical", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--population", type=int, default=1000)
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    paths = (args.horizontal.resolve(), args.vertical.resolve())
    sources = [dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
               for path in paths]
    parents = [materialized_source(AgentSPlus.from_data(read_z_artifact(path)))
               for path in paths]
    if any(parent.action_count != 12 or parent.regions != 6 for parent in parents):
        raise ValueError("Expected six-region light-grid specialists with twelve actions")
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    manifest = dict(protocol="splus-global-light-bridge-v1", sources=sources,
                    bridge="lambda-derived internal routing", parent_learning=True,
                    bridge_lifetime_learning=True, environment="light-grid",
                    action_sizes=[1, 3, 5], bank_chains_per_region=4,
                    population=args.population, generations=args.generations,
                    episodes=args.episodes, seed=args.seed, backend="GPU")
    path = directory / "bridge-manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        if {k:v for k,v in old.items() if k!="generations"} != {k:v for k,v in manifest.items() if k!="generations"}:
            raise ValueError("Bridge run settings or source candidates changed")
    write_json(path, manifest)
    def progress(row):
        print(f"Generation {row['generation']}/{args.generations} | "
              f"mean {row['mean']:.1%} | best {row['best']:.1%} | "
              f"held {row['held_out']:.1%} | "
              f"bridge pairs {row['repertoire']}", flush=True)
    result = run(directory=directory, parents=parents, seed=args.seed,
                 population=args.population, generations=args.generations,
                 episodes=args.episodes, learning="global-all", backend="gpu",
                 environment="light-grid", regions=1, resume=args.resume,
                 progress=progress)
    print(json.dumps(dict(status=result["status"], generations=len(result["history"]))))
if __name__ == "__main__":
    main()
