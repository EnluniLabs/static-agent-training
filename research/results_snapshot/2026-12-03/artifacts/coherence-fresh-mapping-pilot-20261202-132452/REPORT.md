# Coherence controls: fresh-mapping deterministic-substrate pilot

## Status and scope

All specialist mappings and bridge mappings were initialized fresh in this experiment. No pretrained specialist was rewired. All arms run through the same native deterministic-transition runtime. This is a fixed-substrate, numerical-evolution pilot, not a full lambda-development-versus-arbitrary structural-mutation campaign.

## Matched design

Independent ancestries: [11, 29, 47]. Each arm trains two directional specialists and a fresh mixed-task bridge with 32 candidates × 40 generations × 150 training episodes. Lifetime learning is off. Each graph family shares node/parameter budgets and initial numerical arrays at matching state indices. Both specialists and bridge hold their substrate fixed during this phase. Half survive by training fitness, then numerical mutations refill the population. There is no crossover. Specialist fitness includes the original0.1 successful-move efficiency bonus; bridge fitness is raw goal success.

Arbitrary-fixed controls match node count and outgoing/terminal masks. Degree-matched controls additionally preserve per-node indegrees by shuffling target assignments. Topology-matched controls are isomorphic graphs with initial weight-index assignments independently rearranged relative to adjacency. They are expected to be equivalent in distribution under exchangeable initial mappings; a consistent renaming of graph, mappings and internal addresses passes a separate exact sanity check. Neither node names nor stored lambda syntax is visible to action selection.

## Competence matching

For each ancestry and direction, evaluate final specialist candidate populations on a separate calibration set. The target is the lowest arm-specific maximum, and each arm supplies its closest candidate. The tolerance is5percentage points. Selection uses calibration only, never the final assessment. The final test uses fresh tasks over disjoint assessment goals, identical across arms within ancestry. Matching on calibration does not guarantee identical final test competence; all constituent scores are retained.

| Seed | Arm | Calibration matched? | Left specialist, left tasks | Right specialist, right tasks | Combined mixed | Gain over strongest specialist |
|---:|---|---|---:|---:|---:|---:|
|11|lambda|True|19.98%|27.48%|19.15%|-2.60pp|
|11|arbitrary_fixed|True|29.05%|28.56%|18.90%|-1.50pp|
|11|degree_matched|True|26.10%|30.52%|18.50%|+0.25pp|
|11|topology_matched|True|25.38%|30.13%|16.85%|-1.85pp|
|29|lambda|True|28.47%|27.65%|19.20%|+0.65pp|
|29|arbitrary_fixed|True|27.75%|26.78%|20.25%|+0.80pp|
|29|degree_matched|True|30.42%|26.78%|18.85%|-1.70pp|
|29|topology_matched|True|26.72%|29.21%|18.20%|-1.85pp|
|47|lambda|True|22.95%|27.45%|17.90%|-0.80pp|
|47|arbitrary_fixed|True|26.45%|23.35%|17.70%|-1.10pp|
|47|degree_matched|True|26.65%|27.74%|18.80%|-1.05pp|
|47|topology_matched|True|24.15%|33.13%|19.35%|+0.85pp|

## Group means

| Arm | Combined success | Composition gain | Oracle-reference fraction |
|---|---:|---:|---:|
|lambda|18.75%|-0.92pp|0.733|
|arbitrary_fixed|18.95%|-0.60pp|0.703|
|degree_matched|18.72%|-0.83pp|0.668|
|topology_matched|18.13%|-0.95pp|0.644|

**Pilot finding:** no arm shows a positive mean gain over its strongest constituent. Combined performance remains low, and lambda has no clear advantage over these controls. Classify this pilot as inconclusive for useful coherent composition; do not call it evidence of unique necessity or treat a weak-training null as definitive disproof.

## Paired composition-gain contrasts

Positive favors lambda. Intervals are percentile bootstrap intervals over independent ancestry-level paired differences, not episodes or related candidates. Three ancestries provide only exploratory uncertainty estimates; these intervals are not a confirmatory significance test, and multiple controls are compared.

| Contrast | Mean difference | Exploratory95% interval |
|---|---:|---:|
|lambda − arbitrary_fixed|-0.32pp|[-1.10, +0.30]pp|
|lambda − degree_matched|-0.08pp|[-2.85, +2.35]pp|
|lambda − topology_matched|+0.03pp|[-1.65, +2.50]pp|

## Validation and interpretation

Calibration matching failures: none. Original artifacts were not used as learned initialization. All transition tables were asserted unchanged throughout numerical evolution. Exact label-renaming checks passed for specialists and bridges. The experiment stores configuration/source hashes, lambda development metadata, every arm graph and statistics, per-generation histories, resumable model/RNG checkpoints, selected parent indices, calibration scores, all final per-candidate metrics and short/long direction breakdowns.

No result can establish that no other anchoring scheme works. This pilot estimates whether the sampled lambda-generated fixed substrates help fresh mappings and composition relative to these deterministic controls. It does not test full structural search operators, unfamiliar physical environments, lifetime learning, a unique explanatory mechanism, or autonomous creation of explanations. Arbitrary and degree-matched controls can change cycle topology; topology-matched controls separate this issue but are theoretically equivalent in distribution under unconstrained mappings. A degenerate small graph can coincide with its controls; inspect changed-edge counts and graph statistics before attributing effects.

Oracle reference is a task-side specialist selector using actual test-side proportions; it is not an absolute upper bound and not a learned policy. The primary gain metric compares combined success with the stronger constituent on the exact same mixed task set/replay seed. It does not by itself isolate graph coherence if final constituent competences differ.

The confirmatory phase should increase independent ancestries and run budgets based on this pilot, retain a preregistered outcome family, include additional transformation environments, and separate fixed-substrate mapping effects from structural-generation/mutation effects. No architecture superiority claim is made solely from the intended hypothesis.

## Reproduce

Run `python -m research.coherence_controls.run --output <new-directory>` from the repo virtualenv. The same command resumes matching checkpoints. Inspect `config.json` for the exact pilot budget and source hashes. `results.json` retains unrounded measurements.
