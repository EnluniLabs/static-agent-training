# Running Agent S+

All agent execution and covering fitting run on native CPU. The source Agent S implementation is preserved.

## Minimal pilot

```sh
./project agent-s-plus --source runs/agent-s-native-right-baseline-20261204-102440/result.json.gz --output runs/YOUR_NEW_SPLUS_PILOT --direction right --seed 7
```

Choose a fresh output directory. The pilot runs frozen, existing-local, global-covering, and small from-scratch evolutionary controls. The source is a standalone S specialist, not an S bridge. It also evaluates a different-dynamics Lights Out 2x2 control. This is a deliberately small one-source/one-seed diagnostic, not a substantial training campaign.

The first three conditions use 512 matched adaptation episodes in four 128-episode blocks. Frozen assessments use the same held-out goal contexts and replay seed after each block. From scratch uses eight fresh S candidates, four generations and 16 episodes per candidate (512 training episodes), top-quarter parent selection and one elite. This evolutionary baseline has a very small population and no speciation; do not generalize its score to stronger from-scratch training.

Outputs: config.json, results.json, per-condition histories and checkpoints, scratch and negative-control candidates, REPORT.md. The true sensory recoding is recorded for reproducibility and evaluation; it is not supplied to the native covering fitter. Original source bytes are checked unchanged.

## Native API

```python
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_plus import AgentSPlus, evaluate, retained
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
base = AgentS.from_data(read_z_artifact('runs/SOURCE/result.json.gz')['champion'])
model = AgentSPlus(base)
result = evaluate(model, [(0, 5)], learning='global', seed=7,
                  environment_permutation=list(range(24)), return_state=True)
adapted = retained(result)
frozen_result = evaluate(adapted, [(0, 5)], learning='off', seed=7)
original_covering = adapted.reset_covering()
```

The environment_permutation argument belongs to the external environment, not to the fitter. It can be replaced by a different observation-producing environment in a later interface extension. The current adapter supports existing number line and Lights Out 2x2 observations; the latter are 24-bit zero-padded board masks. Action meanings and ordering stay environmental.

`to_data`/`from_data` preserve source weights, a region-preserving permutation, cumulative evidence, its count and materialized current embedding tables in schema crt-agent-s-plus-global-cover-v2 (including an explicit cover_objective). Off performs frozen evaluation; local uses S's corrected input-only, evidence-gated update with frozen outputs; global fits the shared covering from positive prediction support. local-legacy/global-legacy retain the previous rules. Evidence and adapted state are copied, so explicit `retained(result)` is required to continue a lifetime. Evolution, when used as the scratch control, mutates original S seeds and weights through the existing native S infrastructure.

## Validation and boundaries

```sh
.venv/bin/python -m unittest tests.test_agent_s_plus tests.test_agent_s tests.test_agent_s_bridge tests.test_agent_s_experiment tests.test_agent_s_workspace tests.test_agent_z tests.test_agent_z_plus
```

Fixtures verify identity native parity, the unchanged local baseline, exact recovery of a known regional permutation from limited empirical predictive constraints, global updates to an unobserved output term, deterministic incremental fitting, noncollapse under ambiguous evidence, source preservation, serialization and explicit restoration. Synthetic fixture success is separate from real-agent pilot performance.

This implementation does not include a general dense/nonlinear transformation, physical-action remapping, composite-bridge wrapper, or workspace setup/playground wiring for S+. No claim of a fully general re-representation algorithm is made.

## Evidence-fix migration

New S+ global learning maximizes positive above-uninformative correspondence support. New local learning uses the corrected actual-origin input update and freezes outputs. These defaults do not reinterpret old artifacts: v1 NLL evidence is loaded as nll and nonempty old evidence requires explicit reset before new global fitting. Choose `global-legacy` or `local-legacy` only for old-rule reproduction. The training CLI defaults to corrected global learning; `--learning local` selects corrected input-only local learning. `--learning off` remains frozen. The deprecated `empirical` training alias explicitly selects local-legacy rather than silently changing historical runs.

A saved candidate can be reset with `model.reset_covering()` to recover the immutable original source. No new training or 100,000-episode comparison was started as part of this implementation change.
