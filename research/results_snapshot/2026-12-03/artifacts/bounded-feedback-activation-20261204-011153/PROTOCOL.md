# Bounded feedback-activation ablation — prespecified pilot

This protocol is saved before evolution begins. Historical Z+ source and prior runs remain unchanged. Full lifetimes use native CPU, with an independent Python parity reference.

## Primary intervention

Three runtime settings, each with lifetime learning **off** and **both** (empirical/structural rates .05, threshold .1):

- Original: two sensory partitions, one chain each. Feedback only fills empty slots.
- Extra persistent: two slots per sensory partition, both initially sampled from that partition's embedding. Feedback fills empty slots. This controls for adding chains and a larger per-round action batch.
- Feedback refresh: the same four-slot initialization and hard limit. On an actual returned observation, fill empty primary slots and resample the auxiliary slot in each partition, even when occupied. Primary chains retain their coherent successor whenever present. Auxiliary refresh replaces that slot's continuation for the next round, without modifying the fixed successor graph.

Slots are ordered primary region 0, primary region 1, auxiliary region 0, auxiliary region 1. Every slot traverses its exact successor before feedback refresh. Sampling/gradient aggregation uses the slot's sensory region, not a new partition. Shared post-batch feedback and action-wire execution order remain production semantics. Every gradient and reactivation is computed from pre-update weights. A terminal environment receives no extra activation. No observations are added after action-only rounds. The auxiliary slot is an explicit bounded sensor-driven role, not an action priority or independently learned head.

All action/mode heads remain evolution-only. No lifetime fitness gradients. Both-learning adds exactly existing empirical and structural local corrections. Off retains environmental interaction and stochastic sampling.

## Evolution and capacity sensitivity

Seeds 101, 211, 307. Each cell: 48 candidates x 80 generations x 160 learning episodes. Three slot variants x two learning settings x three ancestry seeds = 18 primary cells. Same initialization/mutation RNG stream for all six Z variants, common tasks/replay seeds, baseline development, maximum 32 pairs. Common top-quarter selection/one elite, speciation/merging off. Structure mutation remains allowed subject to the previous pilot's cap. Lifetime weights are not inherited.

Six further cells train MLP/GRU empirical controllers at the actual numeric budgets used by the PREVIOUS Z+both champions for each ancestry, using only their recorded structural counts: seed101 944, seed211 236, seed307 767. Largest integer hidden width within that budget; report residual mismatch. These are a capacity sensitivity check, not a new exact match to the newly evolving Z populations. Neural settings/operators/learning rates and common tasks match the previous pilot. Baseline results at 1888 ceiling remain separately identified as historical pilot results. No post-hoc tuning or seed selection.

Total new exposure budget: 24 cells x 614400 = 14,745,600 training episodes. Two workers. Save actual training action counts, rounds, expectation counts, chain emissions, feedback counts when available, and used parameters. Equal episode caps do not imply equal realized interactions or arithmetic costs.

## Evaluation, reporting, and boundaries

Original balanced 24-bit -20..20 number line, 12 actions/64 rounds. Training excludes absolute goals3,7,12,17. Progress tests never select candidates. Final inherited champions: three common frozen replay seeds on mixed1640 tasks, left/right820 each and distance>12 subset. Report means, individual ancestry results, and paired differences. For every Z champion also evaluate all three runtime variants frozen; this separates changing execution from evolving for the variant. Keep those runtime-switch tests distinct from fresh-evolution contrasts.

A 1000-episode adaptation probe, on a fresh clone, followed by the same frozen tests, records prediction improvement and goal-score changes separately. Three ancestries support exploratory estimates only. No claim of lambda-specific causality or explanatory universality. An improvement in feedback refresh over original alone may be a chain-count effect; the same-slot persistent control is essential.

The number line directly supplies displacement and is not a decisive explanatory-composition test. A prespecified subsequent composition protocol is documented separately; this pilot does not silently relabel navigation success as explanatory learning. No extra long composition campaign is hidden in this run.
