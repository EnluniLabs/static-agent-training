# Qualified composition: controlled bridge-substrate experiment

## What this comparison isolates

Every arm inherits exactly the same two competent, complementary frozen specialists. Only the newly initialized bridge substrate differs. Numerical mappings start fresh and paired by state index. No trained connector is rewired. All arms use deterministic transitions and identical trainable parameter counts; no stochastic-transition learning control is used.

This isolates the effect of sampled bridge graph substrates conditional on this specialist pair. It does not test acquisition of specialist competence, independent specialist ancestries, full structural mutation, unfamiliar worlds, or unique necessity of lambda calculus.

Budget per arm and seed: 256 candidates ×500 generations ×500 episodes. Seeds: [101, 211, 307, 401, 503]. Native CPU; fixed graphs, numerical evolution only; top-half survival and Gaussian0.1 mutation, no crossover/lifetime learning. Bridge physical budgets and specialist local coactivation are shared across arms. Final champions are selected only by training fitness.

Primary: additional mixed-task success beyond the stronger standalone specialist, normalized by the gap to a task-side specialist-selection reference. Secondary: worst-direction retention, long-range retention, full-grid success, untouched bridge-goal assessment, and graph/input/specialist intervention dependence. Reference is not a hard upper bound.

Specialist gates are fixed before training: at least60% success in its own direction,20% on long own-direction tasks, and at most10% on the opposite direction. Gate failure stops the experiment instead of matching everyone down to weak competence. Shared specialist identities eliminate between-arm competence matching and parent-selection confounds.

Independent units are bridge substrate/mapping ancestry seeds. All share one specialist evolutionary ancestry; neither episodes nor repeated models constitute new specialist replications. Topology controls have the same unlabeled graph and are expected to be equivalent in distribution under exchangeable mappings. Pure consistent relabeling must be exactly invariant.

## Completed cells

| Seed | Arm | Mixed success | Gain | Normalized additional gain | Worst-side retention |
|---:|---|---:|---:|---:|---:|
|101|lambda|30.70%|-10.54pp|-0.323|0.283|
|101|arbitrary_fixed|29.48%|-11.75pp|-0.361|0.212|
|101|degree_matched|27.84%|-13.39pp|-0.411|0.223|
|101|topology_matched|37.60%|-3.63pp|-0.111|0.293|
|211|lambda|32.27%|-8.96pp|-0.275|0.299|
|211|arbitrary_fixed|58.76%|+17.53pp|0.538|0.573|
|211|degree_matched|29.12%|-12.11pp|-0.372|0.221|
|211|topology_matched|51.87%|+10.64pp|0.327|0.562|
|307|lambda|28.87%|-12.36pp|-0.379|0.214|
|307|arbitrary_fixed|28.36%|-12.87pp|-0.395|0.241|
|307|degree_matched|34.11%|-7.12pp|-0.219|0.397|
|307|topology_matched|32.71%|-8.52pp|-0.262|0.307|
|401|lambda|28.49%|-12.74pp|-0.391|0.207|
|401|arbitrary_fixed|29.34%|-11.90pp|-0.365|0.256|
|401|degree_matched|28.40%|-12.83pp|-0.394|0.236|
|401|topology_matched|27.13%|-14.10pp|-0.433|0.217|
|503|lambda|36.10%|-5.13pp|-0.158|0.427|
|503|arbitrary_fixed|44.03%|+2.80pp|0.086|0.362|
|503|degree_matched|32.24%|-8.99pp|-0.276|0.323|
|503|topology_matched|34.20%|-7.03pp|-0.216|0.343|

## Interpretation gates

Do not call a low-skill null evidence against useful coherence. A composition interpretation requires combined success to exceed the common strongest-specialist reference and retain both directional skills. If no arm passes, the outcome is failure to establish useful composition under this bridge mechanism/budget. If lambda beats arbitrary graphs but not topology controls, attribute evidence to the sampled topology/generator bias, not hidden term semantics. A lambda-specific runtime effect cannot be distinguished from a consistently relabeled isomorphic graph. Interventions establish behavioral dependence, not the cause of differences between graph families.

Completed cells: 20/20. See status.json for execution status. All per-generation checkpoints and RNG states are retained. Final-test results never select champions or trigger hyperparameter changes. Budgets are fixed before execution; there is no hidden retry-until-success.
