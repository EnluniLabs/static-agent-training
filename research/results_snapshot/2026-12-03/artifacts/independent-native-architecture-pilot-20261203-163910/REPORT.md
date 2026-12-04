# Completed independent architecture comparison

**Result: this pilot does not establish a Z+ advantage.** The selected MLP and GRU systems substantially outperform Z+ on the supplied number-line interface under this declared experience/parameter-ceiling budget. This is a bounded full-system result, not a causal proof that lambda coherence is inferior.

| System | Frozen mixed mean ± SD | After adaptation | Mean used parameters |
|---|---:|---:|---:|
|Z+ off|19.49% ± 0.55 pp|19.49%|747|
|Z+ empirical|19.49% ± 0.55 pp|19.49%|747|
|Z+ both|19.39% ± 0.70 pp|19.13%|649|
|Anonymous both|19.45% ± 1.62 pp|18.94%|1888|
|MLP empirical|90.00% ± 4.94 pp|89.92%|1863|
|GRU empirical|80.65% ± 4.13 pp|78.31%|1774|

## What is settled and what is not

The independent controllers are implemented and the 18-cell pilot is complete. Neural forward/backward and environment lifetimes run in C++; finite-difference checks and Python/native parity pass. Z+ and anonymous controllers use the existing native local-learning kernels. All arms start from fresh genotypes.

The desired general positive architecture-separation theorem is NOT proved. The pilot cannot supply that theorem, and its direction does not support claiming a Z+ advantage. The exact fixed-graph neural equivalence argument still holds: supplying a neural controller the same developed graph eliminates a runtime/parameter-sharing distinction. The unresolved research claim is efficient DISCOVERY of useful explanation structure and interpretation.

## New exact operational result

In evolved-mode Z+, empirical-only lifetime learning cannot change its physical trajectory relative to off when structure/theta/action/gate and RNG are matched. Prediction bits do not control emission type, motor choice, fixed successors or actual-feedback reactivation. The source-level induction is in research/coherence_proof/ZPLUS_EMPIRICAL_INVARIANCE.md. Lean verifies the generic factorized-state erasure invariant; the entire floating-point production implementation is not fully verified in Lean.

All THREE paired evolutionary ancestries empirically satisfy the predicted corollary: inherited champions, goal curves and frozen scores are identical between Z+ off and empirical-only. Learned prediction heads differ. This is a nontrivial prediction about the ACTUAL model, not a new assumption of efficient learning.

## Learning versus task performance

Additional 1,000-episode adaptation improves conditional bit-prediction accuracy in the enabled systems but does not improve mean mixed goal success: Z+ both changes by -0.26 pp, anonymous by -0.51 pp, MLP by -0.08 pp and GRU by -2.34 pp. Empirical-only Z+ changes goal success by exactly zero. Thus even the neural navigation advantage must not be advertised as evidence that its lifetime prediction objective discovers explanatory laws. Its high frozen inherited success arises from the combined architecture/evolution/training process on an informative input interface.

## Why this is not an architecture-wide causal verdict

Important limits: only three evolutionary ancestries and one environment; 80 generations; global selection rather than the historical speciated campaigns; different structural mutation operators; parameter CEILINGS matched but actual Z+ usage lower; continuous neural versus discrete Z+ state; different initialization scaling; conventional online truncated-BPTT length one, not a broad neural optimizer search. The supplied displacement feature makes the number line relatively directly actionable by a feedforward model. These are documented design choices, not post-hoc exceptions.

The full-grid descriptive test includes training-goal states and is NOT wholly held out. Held-goal progress tests are separate. Left/right/long subsets use their own fixed replay seeds and therefore do not sum exactly to the stochastic mixed replay score. Prediction accuracy is conditional on policy-selected observation contexts and emission coverage.

## Statistical reporting

statistics.json records all paired Z+both-minus-baseline differences and exploratory candidate-ancestry bootstrap intervals. Three seeds are too few for a broad architecture claim; repeated episodes are not independent evolutionary replications. Per-seed results, all histories and source/candidate hashes remain available.

## Plots

![Training and held-goal progress](plots/learning-curves.png)

![Frozen/adapted and directional success](plots/frozen-and-adapted.png)

![Parameter use and prediction accuracy](plots/capacity-and-prediction.png)

## Detailed methods and individual results


# Independent native architecture-learning pilot

This is a bounded pilot of named complete learning systems on the existing number line. It is not a proof of explanatory universality, a universal neural separation, or a causal isolation of lambda coherence from all search-operator effects. All agents start fresh. All inference/lifetime updates run on native CPU.

Budget per cell: 48 candidates x 80 generations x 160 episodes. Seeds [101, 211, 307]. Parameter ceiling 1888; actual usage reported. Speciation and merging off in every arm; top-quarter parent pool, one elite. See PROTOCOL.md for deliberate restrictions and unequal parameter usage.

| Seed | Arm | Parameters | Frozen mixed | Left | Right | After adaptation |
|---:|---|---:|---:|---:|---:|---:|
|101|z_off|1239|20.12%|22.56%|20.49%|20.12%|
|101|z_empirical|1239|20.12%|22.56%|20.49%|20.12%|
|101|z_both|944|19.63%|13.54%|28.17%|19.15%|
|101|anonymous_both|1888|19.82%|16.10%|19.76%|19.27%|
|101|mlp_empirical|1863|88.35%|86.71%|91.34%|87.87%|
|101|gru_empirical|1774|82.56%|73.90%|91.95%|76.83%|
|211|z_off|590|19.21%|24.27%|14.76%|19.21%|
|211|z_empirical|590|19.21%|24.27%|14.76%|19.21%|
|211|z_both|236|18.60%|9.15%|30.73%|19.82%|
|211|anonymous_both|1888|17.68%|12.20%|25.24%|17.62%|
|211|mlp_empirical|1863|86.10%|75.73%|97.44%|86.22%|
|211|gru_empirical|1774|75.91%|71.34%|81.95%|77.26%|
|307|z_off|413|19.15%|31.59%|8.78%|19.15%|
|307|z_empirical|413|19.15%|31.59%|8.78%|19.15%|
|307|z_both|767|19.94%|26.59%|12.93%|18.41%|
|307|anonymous_both|1888|20.85%|26.71%|13.17%|19.94%|
|307|mlp_empirical|1863|95.55%|94.27%|95.49%|95.67%|
|307|gru_empirical|1774|83.48%|93.78%|72.56%|80.85%|

## Group results

| Arm | Seeds | Mean frozen mixed | SD | Mean adaptation change |
|---|---:|---:|---:|---:|
|z_off|3|19.49%|0.55 pp|+0.00 pp|
|z_empirical|3|19.49%|0.55 pp|+0.00 pp|
|z_both|3|19.39%|0.70 pp|-0.26 pp|
|anonymous_both|3|19.45%|1.62 pp|-0.51 pp|
|mlp_empirical|3|90.00%|4.94 pp|-0.08 pp|
|gru_empirical|3|80.65%|4.13 pp|-2.34 pp|

## Limits and interpretation

A shared resource ceiling is used, NOT exact parameter equality: lambda models can use fewer states than the cap. Anonymous graphs have their own local edge-mutation rule; neural controllers have numeric evolution and conventional online prediction gradients. These are complete-system comparisons. Z+ structural learning is an extra objective absent from neural models; z_empirical separates that objective. Conditional prediction accuracy depends on policy coverage and is not an environment-wide explanatory metric. The number-line observation contains displacement, so good scores need not imply explanatory inference.

A prespecified competence flag requires at least 20% frozen mixed success. Failure flags a weak-skill pilot, not a theoretical refutation. Actual cumulative training feedback/action counts were not retained in this pilot; equal episode counts and per-episode limits are equal exposure ceilings, not equal realized observation counts. Few paired seeds give exploratory bootstrap intervals only. Positive or negative pilot differences cannot establish general superiority over neural architectures.

Completed 18/18 cells. Full per-candidate checkpoints, inherited/adapted champions, histories and per-cell measurements are retained. Held-out results never select champions.

## Additional source-grounded feedback-access diagnostic

Z+ reactivation only fills empty chain slots. If a region's initial pair has a defined successor path through the whole episode horizon, fresh measurements cannot replace that occupied chain. For the three Z+both champions, averaging the intended initial embedding probabilities over the full grid gives probabilities 0.636, 1.000 and 0.541 that BOTH slots remain occupied throughout a potential 64-round execution (early environmental termination may shorten it). This is a static graph/activation diagnostic, not a measured causal attribution of the score gap. On those paths, newly returned measurements cannot change the active-pair sequence within that episode; the mode/action rows are fixed and only future activation can use embedding changes.

The MLP/GRU instead consume available returned feedback in their next hidden-state computation. They receive no automatic observation after an action-only round, but can use the feedback they do receive even when their state is occupied. That information-use difference is a concrete ablation target. It is not proof that lambda coherence is intrinsically inferior. Details: feedback-access-diagnostic.json.

## Suggested next research step

Prioritize a bounded feedback-access ablation with physical action/mode heads still evolution-only. Follow with used-parameter-matched sensitivity checks and multi-route transformation/composition tasks with opaque sensory remapping. Diagnose empirical consequence learning and cross-route compatibility independently. Do not introduce changes merely to force a preferred architectural ranking or claim a universal speedup from this one pilot.
