"""Finish matched axis specialists, then union and train on mixed light-grid tasks.

This one-shot launcher is deliberately separate from the evolutionary runner so
the specialist checkpoints remain intact and the handoff is auditable.
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from static_agent_training.experimental.agent_s_plus_merge import merge_agents, population
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
HORIZONTAL = RUNS / "splus-light-grid-horizontal-24bit-500x500-20261218-155217"
VERTICAL = RUNS / "splus-light-grid-vertical-24bit-500x500-20261218-160656"
TARGET_GENERATION = 290
STATUS = RUNS / "SPLUS_LIGHT_GRID_COMBINE_STATUS.json"


def record(stage, **extra):
    write_json(STATUS, dict(stage=stage, updated=datetime.now().isoformat(), **extra))


def generation(directory):
    history = directory / "history.json"
    return len(json.loads(history.read_text())) if history.exists() else 0


def main():
    if not (HORIZONTAL / "best-population.json.gz").exists():
        raise RuntimeError("Missing horizontal champion")
    while generation(VERTICAL) < TARGET_GENERATION:
        state = json.loads((VERTICAL / "report.json").read_text())["status"]
        if state != "running":
            raise RuntimeError(f"Vertical specialist stopped at generation {generation(VERTICAL)}: {state}")
        record("training_vertical", vertical_generation=generation(VERTICAL), target=TARGET_GENERATION)
        time.sleep(20)

    (VERTICAL / "STOP").touch()
    record("stopping_vertical", vertical_generation=generation(VERTICAL))
    for _ in range(90):
        if json.loads((VERTICAL / "report.json").read_text())["status"] == "stopped":
            break
        time.sleep(2)
    else:
        raise RuntimeError("Vertical run did not acknowledge STOP")

    parents = []
    for directory in (HORIZONTAL, VERTICAL):
        saved = read_z_artifact(directory / "best-population.json.gz")
        parents.append(AgentSPlus.from_data(saved["members"][0]["individual"]))
    merged = merge_agents(*parents)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = RUNS / f"splus-light-grid-axis-merged-{stamp}"
    output.mkdir()
    seed_file = output / "initial-population.json.gz"
    data = population(merged, copies=500)
    data["sources"] = [str(HORIZONTAL / "best-population.json.gz"),
                       str(VERTICAL / "best-population.json.gz")]
    data["merge_method"] = "canonical-pair-and-term-union; shared rows averaged"
    write_json(seed_file, data)
    command = [sys.executable, "-u", "-m", "static_agent_training.experimental.agent_s_plus_training",
               "--workspace-directory", str(output), "--initial-population", str(seed_file),
               "--environment", "light-grid", "--direction", "mixed", "--backend", "gpu",
               "--learning", "global", "--evidence-clock", "local", "--sensory-regions", "4",
               "--chains-per-region", "4", "--population", "500", "--generations", "1000",
               "--episodes", "500", "--seed", "11"]
    log = (output / "console.log").open("wb")
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    (RUNS / "SPLUS_LIGHT_GRID_CURRENT_RUN.txt").write_text(str(output.relative_to(ROOT)) + "\n")
    record("training_combined", run=str(output.relative_to(ROOT)), pid=process.pid,
           horizontal_generation=generation(HORIZONTAL), vertical_generation=generation(VERTICAL),
           merged_pairs=len(merged.ids), merged_output_terms=len(merged.term_ids))


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        record("failed", error=repr(error))
        raise
