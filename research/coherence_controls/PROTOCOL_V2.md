# Competent-specialist composition experiment (v2)

The previous pilot trained weak specialists. A null result there cannot distinguish poor skill acquisition from poor composition. This experiment isolates composition by giving every arm the exact same competent frozen specialist pair. It does not establish that no alternative anchoring scheme can work.

## Preregistered design

Four bridge graph substrates: lambda-derived, random deterministic with the same terminal mask, shuffled targets preserving per-node indegree and terminal mask, and an isomorphic graph permutation. All use the same native CPU runtime, node counts, trainable parameter counts, initialization arrays, mutation, tasks and replay seeds within each paired ancestry. Bridges start fresh. Frozen specialist weights and graphs never change. No lifetime learning, crossover, structural mutation, or performance-based graph selection.

Before training each specialist must score at least 60% on its own side and 20% on long-distance own-side tasks, and at most 10% on the other side. Failure stops execution. No matching down to weak competence.

Five bridge ancestry seeds: 101, 211, 307, 401, 503. Each arm: 256 candidates, 500 generations, 500 training episodes per candidate. Top-half survival, Gaussian numerical mutation SD 0.1, pure goal-success bridge fitness. Original -20..20 world, existing 12-action and 64-round budgets. Two worker processes. Full planned training budget: 1.28 billion episodes. No adaptive stopping or hyperparameter tuning from final tests.

Training excludes absolute goals 3, 7, 12, 17. These are unseen to the bridge training, not necessarily to the inherited specialists. Final champion is selected by last-generation training fitness only. Final assessment uses all 1,640 nontrivial start/goal pairs with ten replay seeds, plus 4,000 bridge-held-goal episodes. Assessment is frozen.

Primary endpoint: (combined mixed success minus stronger standalone specialist success) divided by (directional specialist-selection reference minus stronger standalone success). The reference is not a hard upper bound. Secondary endpoints: mixed success, weakest-direction retention, long-distance retention, held-goal success. Report paired seed differences and uncertainty; five bridge ancestries share ONE specialist ancestry and are not independent architectural replications.

Useful composition requires a positive gain over the stronger standalone specialist and preservation of both directional skills. If all arms fail, this bridge/budget has failed to establish composition; that is not evidence uniquely against coherence. Topology-isomorphic controls should be equivalent in distribution under exchangeable mappings. Any advantage over arbitrary graphs without an advantage over isomorphic controls concerns topology or graph-generation bias, not invisible lambda semantics.

Final interventions: remove bridge input, make activation uniform, disable left access, disable right access, and terminate bridge successors. Use two full-grid replay seeds each. These test dependence, not causal attribution to coherence. Pure consistent relabeling must leave native results invariant.

## Reproducibility and limitations

Each cell retains resumable population/RNG checkpoints, generation history, graph provenance, final evaluations and diagnostics. Configuration, parent hashes and source snapshots are saved in a new run directory. Original checkpoints remain untouched. No production agent semantics change.

This is a conditional bridge-substrate test, not a full lambda-versus-arbitrary acquisition experiment. All specialists are lambda-trained. Fixed substrates omit structural evolution and speciation. Establishing broader architectural superiority would require independently evolved specialist populations across multiple evolutionary seeds and matched acquisition budgets. No experiment can distinguish a graph from its consistently renamed isomorphic implementation.

Run: `.venv/bin/python -m research.coherence_controls.qualified_composition --output runs/NEW_DIRECTORY`
