# Does S+ steer toward the requested view?

20 December 2026 · Enluni Labs · Oriented light grid · Diagnostic report

## Finding

The high-scoring orientation runs can succeed by scanning views. Showing the merged champion the correct goal improved success by only 0.085 percentage points over showing it an independent local goal. Even a completely fixed sequence beat it. Evolution can raise the score without learning to steer. This explains why the score alone has been misleading. It leaves open whether other factors, including covering instability, contribute.

## Matched replays

All goals were locally reachable. I kept the 9×9 world, four headings, four light cones, 24-bit sensory differences, four regions with four slots each, physical batching and 12-action limit. Success always required the true requested measurement. The intervention substituted only the **presented** goal in initial and subsequent measurements. A decoy was drawn independently from eligible held-out poses with the same start and task family. It could match the true view by chance. Training and testing were split by target view, using split seed 11.

For each trained candidate I first reproduced the saved 500-episode scores exactly. I then replayed each eligible held-out task six times with the inherited or saved post-lifetime covering held fixed. The paired arms used the same initial replay seed. Different trajectories consume different numbers of random draws. These are repeated observations of single candidates, with 1,149 horizontal, 1,109 vertical and 3,536 mixed unique tasks. They are not independent training replications.

| Post-lifetime candidate | Correct goal | Independent goal | Change in percentage points | Fixed search |
|---|---:|---:|---:|---:|
| Horizontal 1000 | 21.53% | 22.95% | −1.42 | 40.30% |
| Vertical 1000 | 20.32% | 20.11% | +0.21 | 31.11% |
| Mixed from scratch 890 | 23.55% | 23.26% | +0.29 | 27.69% |
| Merged 1000 | 24.65% | 24.56% | +0.08 | 27.69% |

The inherited merged agent scored 24.49% versus 24.11%. The lack of a substantial goal advantage was already present before lifetime adaptation. Roughly 95% of the adapted merged agent’s physical actions were right turns or backing up one cell. The fixed comparator greedily chose one common 12-action sequence on each training pool using only additional successes. During testing it cannot see a single sensor or goal.

In the **older fixed-heading** 9×9 light world, two moves of −5 then eight moves of +1 along the tested axis visit all nine cells from every start because edge clipping puts the animal at the boundary first. I checked all 81 starts on each axis. A blind strategy can hit 100% there. This does not establish which strategy the historical champions used. In the oriented environment a horizontal target can require a change of heading, and a body-relative movement can change either world axis.

## Testing solutions

### Selection pressure alone

I added optional GPU action tracing and an opt-in `--view-ranking` training mode. An episode earns +1 if the true view comes before an independent eligible alternative, −1 in the reverse case, and zero on a tie or if neither occurs. The score integrates over all alternatives conditional on the start. If the true view occurs, the score is 1 + p(true) − 2p(visited). Otherwise it is −p(visited). Each distinct view counts once. For a blind trajectory the two targets are exchangeable, so the expectation is zero. Early stopping leaves the first arrival order known. This argument assumes a target-independent path up to termination. Repeated visits and multiple poses producing the same measurement are included.

A fixed sequence scored zero to numerical precision on the 13,882 training tasks. The traced and ordinary GPU paths produced identical statistics and learned covering states for three candidates under 500 episodes of learning. Nine focused tests passed.

The trial used the same mixed split, seed 11, 128 candidates, 500 learning episodes, speciation, local evidence decay and GPU run settings. Over generations 61–80, ordinary selection averaged 14.78% adapted held-out versus 13.96% with ranking. The ranking winner at generation 80 scored 15.24% with either goal on the larger replay. The average population ranking over those generations was −0.00041. I would leave this option off. Finite-sample noise can still win selection.

### What the signal can support

A separate diagnostic chose a single bit of the initial difference signal and two greedy 12-move lists using training tasks alone. This is an external feasibility check. It scored 36.82% mixed, versus 28.10% integrating over independent goals. The selected bit was a sign bit of the fourth sensor difference. No coordinates or intended movements were supplied in the input.

I then tested **actual S+** with two fixed coherent paths of twelve pairs each. Each starts with a sequence of nested lambda abstractions over a closed term. Reduction removes one outer abstraction and yields the next output term. The two paths end in I and K. Repeated activation of a pair pools normally. Four regional activations can therefore run one or both paths, interleaved by the native scheduler. There is no added runtime router.

In a constructive test I searched over a single input feature and action sequences on the full training pool in the deterministic, action-only limit. I encoded the result in ordinary S+ weights. The GPU reproduced the optimized training hit count exactly. The mixed model achieved **29.75% versus 25.70%** on the real and decoy replays. The gate logits suppress expectations here. This demonstrates capacity, without demonstrating a lifetime learning benefit.

### Evolution with learning active

The separate GPU probe seeded two such paths with random motor choices. Evolution mutated input connections, result-term action preferences and expectation gates. It kept the two paths fixed and selected the top 16 of 128 by ordinary task success, drawing mutated offspring from those survivors. Each generation ran 500 lifetime episodes and the final champion was chosen at generation 80. The expectation logits were initialized randomly. The starting gates strongly favored physical actions. These runs change several search choices together, so they cannot isolate the effect of path length or be treated as a controlled speed comparison.

| Adapted candidate | Correct | Independent | Goal benefit in points |
|---|---:|---:|---:|
| Horizontal, seed 11 | 37.26% | 34.60% | +2.67 |
| Vertical, seed 11 | 29.59% | 28.21% | +1.38 |
| Mixed, seed 11 | 27.55% | 27.78% | −0.24 |
| Mixed, single input connection, seed 11 | 27.89% | 25.96% | +1.93 |
| Mixed, single input connection, seed 23 | 25.46% | 23.52% | +1.94 |
| Mixed, single input connection, seed 37 | 29.31% | 27.82% | +1.49 |

The last three average 27.55% versus 25.77%, a modest 1.79-point signal. All share the same task split. This supports testing sparse initialization and preserving paths. It does not establish reliable navigation.

## What covering learning can undo

I held the constructed mixed model’s input and motor weights fixed and varied its gate logits. For each setting I ran three different 500-episode grounding sequences and tested the initial and adapted state on the same held-out tasks, twice each. The constructed agent has random expectation weights. The starting activation depends on input index zero, which is the first sensor's sign bit.

| Gate logit | Expectations in 500 episodes | Initial success | Post-learning mean | Final signal indices feeding that weight |
|---|---:|---:|---:|---|
| 40 | 0 | 29.75% | 29.75% | 0, 0, 0 |
| 8 | 0–4 | 29.71% | 29.34% | 8, 12, 0 |
| 6 | 10–16 | 29.52% | 25.52% | 4, 16, 16 |
| 4 | 87–108 | 28.05% | 25.26% | 20, 12, 12 |
| 2 | 768–818 | 22.70% | 20.62% | 16, 0, 4 |

Within a row the only material change to the frozen replay is the learned covering. Between rows, changing the gate also affects physical execution. This is a concrete way a useful association can be disrupted. It cannot explain the entire original plateau because the original inherited champion also had little goal sensitivity.

## Recommendation

Keep the current world and the ordinary survival-free navigation score. Seed some viable coherent chains with random motor mappings and initially sparse activation weights. Let those weights and structures subsequently evolve. Assess related candidates on common tasks both before and after lifetime adaptation. Keep a per-generation real-versus-decoy check on separate validation goals. Prefer candidates that sustain an advantage over decoys and beat the fixed search comparator. Reserve a new untouched test split for confirmation. The ranking trial showed that selecting on the noisy difference alone is risky. None of these probes establishes a robust solution to high-scoring general navigation.

## Reproduction

From the repo root use the CUDA virtual environment with PYTHONPATH=. and the scripts under research/learning_diagnostics. The audit needs the locally saved histories and candidate files. Back up existing diagnostic outputs or use a different output directory before rerunning. The probe scripts write to fixed names.

- oriented_goal_audit.py replays the original runs and pilot. collect_view_results.py writes goal-audit.json under the pilot.
- verify_view_trace.py checks exact parity with the uninstrumented GPU evaluator.
- one_bit_probe.py tests two unrestricted motor lists.
- splus_chain_probe.py runs the bounded GPU probe. sparse_test.py repeats the single-connection variant on three mixed seeds.
- path_capacity.py performs the two-chain discrete search and checks GPU agreement. activation_stability.py uses the resulting mixed candidate.
- The GPU pilot used the following command.

```
.venv/bin/python -u -m static_agent_training.experimental.agent_s_plus_training --workspace-directory runs/splus-view-ranking-pilot-20261220 --environment light-grid-oriented --backend gpu --learning global --evidence-clock local --population 128 --generations 80 --episodes 500 --sensory-regions 4 --chains-per-region 4 --seed 11 --direction mixed --structure-preset baseline --feedback-half-life 10000 --speciation --view-ranking
```
