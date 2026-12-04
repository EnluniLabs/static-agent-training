# Using Agent Bridge

Agent Bridge is an experimental relational-composition family. It preserves two Z+ parents and learns predictions of how proposed emissions change both parents' sensory representations. The full model and learning equations are in [AGENT_BRIDGE_SPEC.md](AGENT_BRIDGE_SPEC.md).

The default execution backend is native CPU. Python provides a reference evaluator; it is not a silent fallback for native sessions. No performance advantage or successful explanatory composition is claimed by the implementation.

## Initialize without training

```sh
./project agent-bridge --create-only \
  --parent-a runs/left-candidates.json.gz --parent-a-index 1 \
  --parent-b runs/right-candidates.json.gz --parent-b-index 1 \
  --seed 7 --output runs/untrained-bridge.json.gz
```

This creates a fresh bridge around the selected saved parents. It does not run evolutionary generations or adapt either parent. Output files must not already exist.

## Create and train

Supply two compatible saved Z+ candidates or candidate populations. Candidate indices are one-based.

```sh
./project agent-bridge \
  --parent-a runs/left-candidates.json.gz --parent-a-index 1 \
  --parent-b runs/right-candidates.json.gz --parent-b-index 1 \
  --workspace-directory runs/my-bridge \
  --backend native --population 32 --generations 100 --episodes 500 \
  --regions 1 --seed 7 --structure-preset baseline \
  --learning off --speciation
```

This command is an example, not an experiment run as part of implementation. Choose a new run directory. Existing parent files and historical checkpoints must not be overwritten.

The bridge has one coherent chain; its two parents retain their own region counts. Parents must share an environmental observation encoding. In particular, balanced and unbalanced neighbor encodings cannot be combined merely because both use 24 bits.

Learning modes:

| Mode | Bridge prediction parameters | Bridge embedding parameters | Parent parameters |
|---|---|---|---|
| `off` | Frozen | Frozen | Frozen |
| `empirical` | Updated | Frozen | Frozen |
| `structural` | Frozen | Updated | Frozen |
| `both` | Updated | Updated | Frozen |

Evolution selects and mutates the bridge. The original parent models are preserved. Training evaluations can adapt a private bridge copy, but acquired lifetime weights are not inherited by offspring. Held-out evaluation always uses the inherited bridge parameters with learning off. External task success supplies evolutionary fitness; lifetime corrections use representation targets and fixed bridge successors without a fitness gradient.

## Resume and extend

```sh
./project agent-bridge --resume runs/my-bridge --generations 200
```

The generation argument is the total requested generation count. Saved configuration, parent candidates, current bridge population and random-number state determine the resumed run. A checkpoint is an evolution boundary; interrupted work inside a generation can be replayed from the last boundary.

The workspace session controls provide stop and resume. Stop is cooperative at safe checkpoint boundaries. Resume cannot silently replace the saved parents or encoding.

## Assess a saved candidate

```sh
./project agent-bridge --candidate runs/my-bridge/snapshots/00100.json.gz \
  --backend native --learning off --episodes 1000 --seed 7
```

For an exported Bridge population, add `--candidate-index N` to select a one-based member. The original number-line assessment goal partition is derived from the supplied seed. A frozen assessment does not save adapted weights over the input file.

## Artifacts and interpretation

A Bridge candidate uses its own `crt-agent-bridge-v1` schema. It stores both parent candidates, bridge lambda pairs and successors, relational embedding and prediction parameters, and exploration settings. It is not a Z+ merged population or a Z+ artifact with extra metadata.

Workspace runs follow the existing report, generation summary, champion snapshot and best-population conventions. Candidate export can seed a later Bridge session without reloading external parent files; the original parents are embedded in the candidate.

Frozen assessment evaluates a private model copy with both bridge learning rates disabled. Playground lifetime updates likewise operate on a separate live copy; they do not modify the saved candidate. Traces distinguish the selected parent, source region and pair, predicted parent anchors, observed soft representation distributions, empirical loss, structural loss, successor compatibility and derived action probabilities.

`modal_representation_agreement` measures whether sampled relational labels equal the modal post-feedback parent labels. It is not a count of correct physical-world predictions. Actual task success, empirical cross entropy and representation agreement are separate measurements.

The bridge selects one proposed emission per round. This preserves the original parameter tables but changes execution allocation. A specialist's standalone success is not guaranteed under shared arbitration and the common twelve-action budget.

## Backend and validation

Native execution samples parent proposals, computes exact relational compatibility, executes environmental actions, obtains observations, calculates corrections and advances chains inside C++. No Python callback is required per episode or round. Compilation is cached by source content. Python/native comparison tests check traces, aggregate outcomes and updated bridge parameters.

Recommended checks:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_agent_bridge*.py'
.venv/bin/python -m unittest discover -s tests -p 'test_agent_z*.py'
```

Run results and exact supported workspace operations are recorded in the implementation completion report. This document describes how to use the agent, not benchmark findings.

## Current limits

- The initial physical adapter is the existing number line. This is not a universal environment implementation.
- The relational prediction factorization cannot represent every correlation between the parents' future representations.
- Regional sensory distributions are averaged before entering the bridge, losing regional provenance at that boundary.
- The bridge receives a real observation after a physical action. This is an explicit Bridge protocol; standalone Z+ behavior is unchanged.
- Parent weights are frozen. The bridge cannot repair an uninformative parent embedding through lifetime training.
- Exact compatibility scales with the product of parent repertoire sizes. A native backend does not remove that inherent cost.
- New structures can be developed through evolution, but no within-lifetime structural invention is implemented.

Training held-out evaluations always use inherited bridge parameters with learning off. Training lifetimes adapt private copies; acquired bridge weights are not inherited. Playground learning persists across attempts only within its separate session.
