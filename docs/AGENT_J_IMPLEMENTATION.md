# Agent J usage

J executes full lifetimes in native C++ or the retained resident CUDA engine. Python is orchestration, not an agent reference runtime.

## Specialist training

    ./project agent-j --workspace-directory runs/my-j-left --backend gpu --learning off --direction left --population 1000 --generations 1000 --episodes 500 --seed 11 --speciation

This is a command example, not an experiment launched by implementation. --initial-pairs controls the independently generated anchor count. --link-mutation-rate controls per-link resampling (default 0.05). Baseline/exploratory profiles govern existing term/weight mutation. Both links and lambda terms evolve.

For full native lifetime learning, choose --backend native and --learning global or local. For 2D standalone evaluation/training use --environment grid-2d --backend native. GPU standalone currently supports learning-off original number line only and fails explicitly otherwise.

Resume/extend:

    ./project agent-j --resume runs/my-j-left --generations 2000

All saved settings, candidates, species and RNG state are retained. Candidate assessment:

    ./project agent-j --candidate runs/my-j-left/snapshots/01000.json.gz --episodes 1000 --learning off

## Compose independently trained J specialists

    ./project agent-j-bridge --workspace-directory runs/my-j-bridge --parent-a runs/my-j-left/best-population.json.gz --parent-b runs/my-j-right/best-population.json.gz --backend gpu --learning off --population 1000 --generations 1000 --episodes 500 --seed 11

The bridge cannot physically act. Banks remain frozen. Routing and the controller's own links/terms evolve. J bridge native CPU and GPU paths support the existing 2D world; --environment grid-2d chooses it for a new run. Resume preserves it. Native-to-GPU migration uses the existing --migrate-gpu checkpoint-backup mechanism.

## Workspace and artifacts

The workspace selector exposes J and J Bridge; sessions support stop/resume/extension, saved populations, brain graphs, and frozen assessments. J number-line playground attempts support isolated learning copies. The separate live S bridge animal application remains an S bridge tool; J live-animal sessions are not claimed here.

Every generation saves history, summaries, top candidates, and a complete next-generation checkpoint. Standalone history includes coherence diagnostics. J bridges preserve each specialist's original schema and identity. Do not treat their internal heads as physical actions.

## Implementation map

- experimental/agent_j.py: schema, explicit successor table, independent structural generation and coherence diagnostics.
- experimental/agent_j_kernels.py and native/evaluate_agent_j.cpp: native normal-form discovery, opt-in per-module link tables, complete CPU lifetimes.
- experimental/agent_j_experiment.py: evolutionary specialist runner.
- experimental/agent_j_bridge.py and agent_j_bridge_experiment.py: frozen-bank composition and bridge evolution.
- Existing resident GPU kernels: native-derived plans with J successor entries; no alternate J learning rule.
- workspace_agent_j.py: graphs and isolated playback.
- tests/test_agent_j.py: mathematical, mutation, serialization, native/GPU, evolutionary resume, frozen-bank and workspace checks.

Retained Z/Z+/S/S+ semantics are regression tested. Retired agent source snapshots are archived as recorded in RETIRED_AGENTS.md; historical training checkpoints/results remain untouched.
