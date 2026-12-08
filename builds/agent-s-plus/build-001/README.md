# Agent S+ — Full Build 01

First full-build track. The initial milestone preserves the independently evolved left and right specialists. This is not yet a completed bridged animal.

## Saved milestone

| Specialist | Generation | Population mean | Champion training | Frozen inherited | Frozen after lifetime adaptation |
|---|---:|---:|---:|---:|---:|
| Left | 1101 | 79.85% | 86.40% | 36.40% | 80.80% |
| Right | 1171 | 71.54% | 80.40% | 16.20% | 82.20% |

## Contents

- `specialists/left` and `specialists/right`: independent checkpoint copies, top-19 candidate lists, complete metric histories, run configurations and final adapted champions.
- `assessments/`: short/long breakdown from generations 1088 (left) and 1161 (right); these precede the stopped milestone.
- `implementation/`: source snapshot, including working-tree implementation changes.
- `manifest.json`: source provenance, configuration, metrics and SHA-256 hashes.
- `git-status.txt`: working-tree state when archived.

Both runs are stopped. Checkpoints retain population, RNG state and species state for continuation. Inherited candidates and lifetime-adapted candidates are stored separately. Source run directories remain in place so existing UI and resume paths continue to work.

## Build log

1. **Specialists archived:** left generation 1101, right generation 1171. GPU evolution, 1000 candidates, 500 episodes, speciation enabled; global lifetime covering learning with feedback-local evidence decay (half-life 10000).
2. **Next milestone:** bridge the specialists and assess mixed-direction competence. Not started by this archival step.
3. **Later milestones:** preserve each resulting package and its assessments before extending the 2D world.

## Original run location

/home/enluni/projects/static-agent-training/runs/splus-fresh-left-right-gpu-local-learning-20261206-135109

This archive is local; it has not been committed or pushed. Do not overwrite this milestone when continuing training.

## Bridge milestone started

[Condition 1: frozen specialists, learning bridge](bridging/README.md). The separate specialist evolution runs remain stopped.
