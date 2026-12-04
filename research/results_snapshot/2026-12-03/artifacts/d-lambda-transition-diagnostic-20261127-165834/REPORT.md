# Why lambda is ahead of stochastic D at generation 79

## Scope and methods

Saved generation-79 champions from left/right D specialist runs and their original reflection-balanced lambda Z+ counterparts. No training process or original candidate was modified. Native frozen evaluations used all 820 starts/goals per direction with replay seeds 81200–81219: 16,400 episodes per condition. This grid includes training and held-out states and is not the training log's 500-episode held-out metric. Detailed tracing used the first five seeds (4,100 episodes per direction). Candidates are descendants of one seed-7 evolutionary run per condition, not independent evolutionary replications.

Files: `analyze.py`, `results.json`, `emissions.py`, and `emission-diagnostic.json` contain scripts, paths, seeds and raw results. D and lambda use the same physical moves, sensory encoding, action budget, task-side restriction and efficiency fitness. They differ in initial node distribution, transition parameterization, structural mutation and evolutionary history, so these diagnostics cannot establish a pure lambda-coherence advantage.

## Findings

| Frozen evaluation intervention | Left | Right |
|---|---:|---:|
| D intact |33.90%|33.16%|
| Lambda intact |39.48%|36.41%|
| D modal transitions |32.69%|31.60%|
| D transition logits multiplied by four |34.18%|33.40%|
| D termination disabled |34.20%|34.05%|
| D uniform next-state distribution |33.12%|32.99%|
| D forced self-loops |30.19%|34.07%|
| D all nodes use its own emission mixture |34.43%|32.71%|
| D all nodes use lambda emission mixture |39.20%|36.29%|
| Lambda all pairs use D emission mixture |34.50%|33.57%|

Transitions are intervened on in private candidate copies only. Modal, uniform and self-loop conditions still consume one next-state sampling draw per emission; they do not remove RNG calls. Changing termination/trajectories still changes later RNG consumption and activation behavior, so common seeds do not imply identical trajectories.

The left lambda champion contains one identity self-loop and spends 100% of emissions there. The right champion contains three pairs, with 95.20% of emissions in the identity self-loop and 4.05% in non-self successor positions. Complex coherent chains are therefore not required to explain these early directional champions' scores.

D does have diffuse transitions: the visited-state-weighted mean modal probability is 23.64% left and 24.11% right; effective next-outcome counts (exp(mean categorical entropy), including chain termination) are 7.97 and 10.08. Actual sampled chain termination occurs in 8.53% and 5.85% of emissions. These statistics support describing D as diffuse, but the interventions do not support attributing the performance gap primarily to transition noise or termination.

## Emissions

Action-proposal direction matches the trained task side 71.46% of the time for D-left versus 85.58% for lambda-left; 70.25% for D-right versus 85.86% for lambda-right. These are emitted action proposals, not necessarily executed actions: the batch adapter can stop before applying every proposed action. They are also task-side alignment, not measured per-step distance improvement after overshoot.

Left lambda proposes -2 for 49.85% of actions and -3 for 25.04%. Left D distributes more mass across -3 (34.04%), -5 (19.95%), opposite-direction moves and no-op. Right lambda proposes +3 for 71.66% of actions; right D is much more diffuse, with +5 at 32.06% and +3 at 15.24%. Left action/expectation emission rates are similar (D36.45%, lambda35.02%); right lambda emits physical actions more often (62.93% versus D52.98%). Step-size and mode-rate contributions were not isolated individually.

For emission-mixture interventions, collect state visit weights from frozen traces. Average action-mode probabilities with those weights, then average conditional action probabilities weighted by visits times action-mode probability. Install the resulting common gate probability and nine-action distribution into every state/pair, expressed as logits. Preserve input embedding, transitions, expectation distributions and all physical settings. This removes output state dependence; it does not copy or retrain transition structures. Output probabilities are averaged, not raw logits. The empirical mixture is estimated and assessed on overlapping task distributions, so these are mechanistic diagnostic interventions rather than independent generalization tests.

D with the lambda emission mixture reaches 39.20%/36.29%, nearly matching lambda's 39.48%/36.41%. The reverse replacement brings lambda to 34.50%/33.57%, near D's 33.90%/33.16%. This identifies the output distribution as a strong proximate explanation for the gap in these snapshots. Making D's own emissions state-independent barely changes its score, providing little evidence that D's current state-specific sequencing adds substantial useful behavior at this stage.

## Interpretation

The earlier explanation that lambda wins because reliable complex chains survive whereas D's stochastic traversal disrupts them was too strong. In these early champions, lambda mostly provides a compact persistent output source. Evolution has found a more useful direction/step-size/emission-mode distribution there than in D's larger stochastic repertoire. Stochastic transitions do not prevent D from matching those scores once the emission distribution is supplied.

One plausible evolutionary explanation is that a 1–3-pair repertoire exposes useful output changes more directly to selection, while D distributes numerical mutations across 9–13 states plus dense transition tables. This has not been causally isolated. A fixed-arbitrary-graph evolutionary control, matched parameter budgets, independent seeds and later-generation diagnostics would be needed to establish why those output distributions evolved faster.

This finding neither proves lambda coherence is irrelevant in larger tasks nor demonstrates a special lambda-coherence benefit. It identifies what explains the current score gap more directly than speculative chain arguments. Specialist training and the automatic bridge pipeline continued unchanged.
