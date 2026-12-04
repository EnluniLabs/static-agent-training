# Stricter coherence diagnostic: controlled deterministic successor interventions

## Method

The same saved generation-1000 lambda combined champion is used throughout. The frozen test uses all 1640 nontrivial number-line tasks, ten replay seeds, and ten independently rewired graphs: 16,400 episodes per condition. Edge-target permutation preserves each source’s outgoing-link presence, total nodes, edge count, and per-node indegree. Weights, action mappings, budgets, deterministic traversal, local coactivation and bridge activation rules are unchanged. It can change cycle topology. Input artifacts were not modified. Full lifetimes run in native C++.

A consistent renaming of the bridge’s node labels and internal addresses passed exact aggregate native equality. An additional intervention conjugates edges by a node permutation while leaving weights at their original nodes: it preserves exact unlabeled graph topology but disrupts graph–mapping alignment. This is different from a pure relabeling of both weights and graph.

## Frozen successor interventions

| Condition | Mixed | Left | Right |
|---|---:|---:|---:|
|intact|59.46%|79.37%|39.55%|
|bridge_shuffled|26.97%|17.02%|36.91%|
|parents_shuffled|30.93%|26.62%|35.23%|
|all_shuffled|23.13%|15.68%|30.57%|

## Exact-topology, mapping-alignment interventions

| Condition | Mixed |
|---|---:|
|all_topology_reassigned|27.62%|
|bridge_topology_reassigned|31.49%|
|parents_topology_reassigned|26.91%|

## Paired numerical bridge re-evolution pilot

64 bridge candidates × 50 generations × 200 training episodes, separately for intact, bridge-shuffled, parents-shuffled and all-shuffled conditions. Three paired numerical-evolution seeds: 131,271,419. Each seed starts with exactly matching parameter arrays, including the saved champion plus Gaussian perturbations. Frozen specialists remain fixed; graphs remain fixed; only bridge sensory and internal-address weights mutate. Both arms use identical elite-quarter selection, parameter mutation standard deviation0.1, no speciation, no structure mutation, lifetime learning off, 12 physical actions and64 rounds. Thus this pilot deliberately isolates numerical reoptimization on fixed substrates and is not a full1000-generation structural-evolution comparison.

Each checkpoint’s champion is selected by200 training episodes; held-out assessment uses2000 fixed disjoint-goal tasks per seed. Held-out scores never affect selection. Separate direction scores use the same held-out tasks partitioned by side. Test RNG seeds are unchanged across checkpoints/conditions, although changed trajectories consume random draws differently.

| Condition | Initial held-out mean | Generation50 held-out mean | Paired change |
|---|---:|---:|---:|
|intact|58.05%|58.62%|+0.57pp|
|bridge_shuffled|24.07%|26.15%|+2.08pp|
|parents_shuffled|25.20%|24.40%|-0.80pp|
|all_shuffled|24.00%|23.93%|-0.07pp|

## Per-seed endpoints

| Seed | Intact | Bridge shuffled | Parents shuffled | All shuffled |
|---:|---:|---:|---:|---:|
|131|58.10%|27.00%|22.30%|24.30%|
|271|58.95%|25.70%|25.05%|23.00%|
|419|58.80%|25.75%|25.85%|24.50%|

## Interpretation and limitations

The original connections clearly matter to the evolved behavior. But frozen rewiring damage is not sufficient evidence for mathematical coherence: an exactly isomorphic topology with reassigned weight alignment also loses competence. Stable node labels alone cannot supply a runtime lambda advantage because the evaluator sees precomputed successor indices.

The re-evolution pilot tests limited recovery of a previously coadapted system. It does not match starting performance, retrain specialist mappings, regenerate independent specialist populations, preserve all cycle statistics in the edge-target treatment, or evaluate lambda-derived graph ensembles from scratch. Lower recovery can reflect destroyed pretrained mappings and initial basin differences. Three adaptation seeds are not three independent evolutionary specialist replications. No claim of intrinsic lambda superiority is warranted.

A stronger causal architectural test requires independent capacity-matched specialist evolution with deterministic arbitrary graph generators (rather than stochastic D), identical operator/search budgets, fresh mappings, multiple independent graph/run seeds, and preregistered generalization evaluation. Report this completed test as evidence about graph–mapping dependence and interference, not proof of the broad coherence conjecture.

Machine-readable files: config.json, frozen.json, topology_control.json, histories.json, status.json. Reproduction: run experiment.py then topology_control.py and report.py from the repository using its virtualenv. All scripts and original source paths are preserved here.
