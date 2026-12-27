"""Ground a light-grid S+ specialist, transfer to the other axis, and measure return."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from ..experiment import write_json
from .agent_z_experiment import read_z_artifact
from .agent_s_plus import AgentSPlus
from .agent_s_plus_learning_gpu import adapted, scores
from .light_sensor_grid import sample_tasks, task_split

STAGES = (
    ("ground_horizontal", "horizontal", 10000, (0, 1000, 3000, 10000)),
    ("transfer_vertical", "vertical", 100000, (0, 100, 500, 1000, 3000, 10000, 30000, 100000)),
    ("return_horizontal", "horizontal", 100000, (0, 100, 500, 1000, 3000, 10000, 30000, 100000)),
)


def run(source, directory, *, seed=11, evaluation_episodes=10000, chunk=1000):
    source = Path(source).resolve()
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    config = dict(protocol="splus-global-light-grid-retention-v1", source=str(source),
                  source_sha256=source_sha, seed=seed, evaluation_episodes=evaluation_episodes,
                  chunk=chunk, stages=[dict(name=n, axis=a, episodes=e, checkpoints=list(c))
                                       for n, a, e, c in STAGES],
                  backend="native CUDA", regions=6, chains_per_region=4,
                  physical_actions="cardinal 1/3/5", learning="global covering",
                  goal_cover_frozen=True, cross_region_cover=True,
                  evolution=False, source_candidate_unchanged=True)
    config_file = directory / "config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError("Existing retention experiment has different settings")
    write_json(config_file, config)
    source_model = AgentSPlus.from_data(read_z_artifact(source))
    if source_model.base.action_count != 12 or source_model.regions != 6 or not source_model.cross_region_cover:
        raise ValueError("Expected a six-region, twelve-action S+ Global source")
    split = task_split(seed)
    probes = {axis: sample_tasks(f"retention:{seed}:frozen:{axis}", evaluation_episodes,
                                 split["assessment"], axis=axis)
              for axis in ("horizontal", "vertical")}
    checkpoint = directory / "checkpoint.json.gz"
    if checkpoint.exists():
        state = read_z_artifact(checkpoint)
        model = AgentSPlus.from_data(state["candidate"])
        stage_index, done, records = state["stage_index"], state["done"], state["records"]
    else:
        model = source_model
        stage_index, done, records = 0, 0, []
    source_base = source_model.base.to_data()

    def save():
        write_json(checkpoint, dict(candidate=model.to_data(), stage_index=stage_index,
                                    done=done, records=records))
        write_json(directory / "results.json", records)
        write_json(directory / "status.json", dict(status="running" if stage_index < len(STAGES)
                                                   else "completed", pid=os.getpid(),
                                                   stage=STAGES[stage_index][0] if stage_index < len(STAGES) else None,
                                                   adaptation_episodes=done,
                                                   completed_stages=stage_index))

    def frozen_scores():
        before = model.to_data()
        out = {}
        for axis, tasks in probes.items():
            successes = actions = predictions = 0
            for start in range(0, len(tasks), 1000):
                part = tasks[start:start + 1000]
                result = scores([model], part,
                                seed=f"retention:{seed}:frozen-replay:{axis}:{start}",
                                environment="light-grid", chains_per_region=4,
                                learning=False, freeze_goal_cover=True,
                                cross_region_cover=True, _continue_state=True)[0]
                successes += result["successes"]
                actions += result["actions"]
                predictions += result["tested"]
            out[axis] = dict(success=successes / len(tasks), successes=successes,
                             episodes=len(tasks), actions_per_episode=actions / len(tasks),
                             predictions=predictions)
        if model.to_data() != before:
            raise AssertionError("Frozen evaluation mutated the candidate")
        return out

    save()
    for i in range(stage_index, len(STAGES)):
        name, axis, length, milestones = STAGES[i]
        tasks = sample_tasks(f"retention:{seed}:adapt:{name}", length,
                             split["training"], axis=axis)
        stage_index = i
        if done == 0 and not any(r["stage"] == name and r["episodes"] == 0 for r in records):
            record = dict(stage=name, axis=axis, episodes=0, frozen=frozen_scores(),
                          cover_updates=0, tested=0)
            records.append(record)
            save()
            print(name, 0, record["frozen"], flush=True)
        while done < length:
            if (directory / "STOP").exists():
                save()
                write_json(directory / "status.json", dict(status="stopped", stage=name,
                                                            adaptation_episodes=done))
                return records
            next_mark = min(x for x in milestones if x > done)
            stop = min(done + chunk, next_mark)
            result = scores([model], tasks[done:stop],
                            seed=f"retention:{seed}:adapt-replay:{name}:{done}",
                            environment="light-grid", chains_per_region=4, learning=True,
                            freeze_goal_cover=True, cross_region_cover=True,
                            _continue_state=True)[0]
            model = adapted(model, result)
            done = stop
            if model.base.to_data() != source_base:
                raise AssertionError("Lifetime learning changed inherited parameters")
            if done in milestones:
                record = dict(stage=name, axis=axis, episodes=done,
                              frozen=frozen_scores(),
                              cover_updates=result["cover_updates"],
                              tested=result["tested"])
                records.append(record)
                write_json(directory / f"{name}-{done:06d}.json.gz", model.to_data())
                print(name, done, record["frozen"], flush=True)
            save()
        stage_index = i + 1
        done = 0
        save()
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha:
        raise AssertionError("Original candidate changed")
    write_json(directory / "final-candidate.json.gz", model.to_data())
    endpoints = {name: next(r for r in reversed(records) if r["stage"] == name)
                 for name, _, _, _ in STAGES}
    start = endpoints["ground_horizontal"]["frozen"]
    transferred = endpoints["transfer_vertical"]["frozen"]
    returned = endpoints["return_horizontal"]["frozen"]
    lines = [
        "# S+ Global horizontal-to-vertical retention",
        "",
        "A saved horizontal specialist was grounded for 10,000 horizontal episodes, "
        "adapted for 100,000 vertical episodes, then returned for 100,000 horizontal "
        "episodes. Lambda structure and inherited heads were fixed; only the global "
        "covering changed through lifetime feedback. Frozen tests used the same "
        "10,000 held-out tasks per axis at every checkpoint.",
        "",
        "| Checkpoint | Horizontal success | Vertical success |",
        "|---|---:|---:|",
    ]
    for label, values in (("After grounding", start),
                          ("After vertical adaptation", transferred),
                          ("After horizontal return", returned)):
        lines.append(f"| {label} | {values['horizontal']['success']:.2%} | "
                     f"{values['vertical']['success']:.2%} |")
    lines += ["", "## Interpretation",
              "",
              "Horizontal retention after vertical adaptation is measured against "
              "the grounded horizontal score. Recovery is measured after returning "
              "to horizontal episodes. Changes in either direction do not by themselves "
              "establish structural shielding. The source candidate and its lambda "
              "structure were unchanged; all lifetime changes were confined to the "
              "covering permutation and evidence.",
              "",
              "Full checkpoint histories are in results.json. The adapted candidate "
              "at each checkpoint and the final candidate are saved separately.",
              ""]
    (directory / "REPORT.md").write_text("\n".join(lines))
    write_json(directory / "status.json", dict(status="completed", stages=len(STAGES)))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--evaluation-episodes", type=int, default=10000)
    parser.add_argument("--chunk", type=int, default=1000)
    args = parser.parse_args()
    run(args.source, args.directory, seed=args.seed,
        evaluation_episodes=args.evaluation_episodes, chunk=args.chunk)


if __name__ == "__main__":
    main()
