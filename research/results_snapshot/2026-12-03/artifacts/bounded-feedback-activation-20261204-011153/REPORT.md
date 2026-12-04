# Bounded feedback activation and capacity sensitivity

This completed native-CPU pilot tests feedback access, not explanatory universality or a lambda-specific causal advantage. Historical Z+ and prior checkpoints were not modified. See PROTOCOL.md for choices recorded before launch.

## Implementation and verification

Research-only native evaluator plus independent Python reference. Original2 slots; persistent4 slots; feedback-refresh4 slots. Region-wise embeddings, coherent successor graph and all existing correction equations are retained. Auxiliary chains are resampled from actual shared feedback before applying round updates; occupied primary chains retain their successors. No automatic post-action observations, new learned heads, lifetime motor/mode corrections, speciation or merging.

24 completed cells: 3 ancestry seeds × (6 Z+ settings + smaller MLP + smaller GRU), each48 ×80 ×160 training episodes, totaling14,745,600. Final inherited tests use three identical frozen replay seeds and the full1640-task mixed grid plus directional/distance subsets. This full grid includes trainable goals; the progress held-goal evaluations are separately recorded. A1000-episode fresh-copy adaptation probe follows. Equal episode budgets are not equal realized observations or compute.

33 targeted tests passed, including native/reference parity for every learning mode/slot variant, original production parity, frozen-weight checks, empirical erasure, bounded-chain behavior, serialization via existing models, seeded initialization, checkpoint resume and historical Z/Z+ regressions. The test count includes reused graph-control checks. This is not the entire repository suite.

Previous original off/both champion hashes reproduced: 6/6. Current source matches the run manifest: True.

## Direct observations

With lifetime learning off, mean frozen success is 19.50% original, 21.27% with four persistent slots and 24.25% with feedback refresh. Refresh exceeds the four-slot control by +2.98 percentage points on average, with individual ancestry differences +11.22, -3.96, +1.69. This is a variable gain, not a robust across-seed result.

With both corrections enabled, original/extra-persistent/refresh means are 20.05%, 18.98%, 21.12%. Refresh is lower than original in two of three ancestries and higher in the third. The extra1000-episode probe changes refresh success by -2.28 percentage points on average.

Smaller MLP/GRU means are 86.33% and 59.85%. GRU is particularly capacity sensitive: the146-parameter seed211 model scores 23.05%. These checks qualify the previous shared-ceiling comparison, while smaller MLPs still achieve much higher goal success in this pilot.

## Interpretation

Feedback access can matter for some evolved candidates: for example, the seed101 refresh/off champion scores30.04% in refresh,25.57% in persistent-four and20.89% in original execution without changing its inherited parameters. But feedback access does not close the neural gap here, and the same-slot control differences are inconsistent across ancestries. This does not identify a general fix, prove that feedback access explains the earlier gap, or establish a coherence benefit.

Capacity affects the neural controllers substantially and unequally. The strongest smaller MLP result also shows that matching a shared ceiling alone was not the entire explanation for the gap. Actual parameter counts, discrete versus continuous state processing, initialization, evolutionary mutation and learning objectives still differ. A direct comparison among these complete systems cannot isolate lambda coherence.

Keep this intervention isolated for further analysis. There is insufficient evidence to replace the production Z+ default. The next explanatory test must settle the route-query/readout contract described in COMPOSITION_PROTOCOL.md; another navigation-success table cannot resolve the desired explanatory-universality or efficient-discovery theorem.

## Frozen inherited results

| Arm | Mean mixed | Ancestry SD | Mean left | Mean right | Mean >12 distance | Mean parameters |
|---|---:|---:|---:|---:|---:|---:|
|Original / off|19.50%|0.41 pp|25.80%|14.04%|6.70%|747.3|
|Original / both|20.05%|0.45 pp|17.71%|22.06%|8.51%|649.0|
|4 persistent / off|21.27%|2.31 pp|20.46%|21.56%|6.69%|885.0|
|4 persistent / both|18.98%|0.39 pp|13.62%|25.28%|5.98%|452.3|
|Feedback refresh / off|24.25%|5.36 pp|30.50%|17.87%|8.47%|747.3|
|Feedback refresh / both|21.12%|4.49 pp|20.47%|21.42%|5.43%|1081.7|
|Smaller MLP|86.33%|11.65 pp|92.82%|79.82%|74.41%|624.0|
|Smaller GRU|59.85%|31.89 pp|62.11%|58.43%|42.86%|581.3|

Left/right subsets use their own identical-across-arms replay streams. Their rates need not average exactly to the separately replayed mixed grid. Each entry averages three stochastic replay results, then three ancestries.

## Paired feedback contrasts

Differences below compare separately evolved champions; they are not same-genome interventions. Bootstrap intervals resample only the three ancestry differences and are exploratory.

| Contrast | Mean change | Individual ancestry changes | Exploratory95% interval |
|---|---:|---|---|
|refresh_minus_original_off|+4.75 pp|+10.91, +0.02, +3.31 pp|[+0.02, +10.91] pp|
|refresh_minus_extra_persistent_off|+2.98 pp|+11.22, -3.96, +1.69 pp|[-3.96, +11.22] pp|
|refresh_minus_original_both|+1.06 pp|-1.93, -1.24, +6.36 pp|[-1.93, +6.36] pp|
|refresh_minus_extra_persistent_both|+2.13 pp|-0.04, -0.45, +6.89 pp|[-0.45, +6.89] pp|

## Per-ancestry results

| Seed | Arm | Parameters | Mixed before | Mixed after probe | Change |
|---:|---|---:|---:|---:|---:|
|101|Original / off|1239|19.13%|19.13%|+0.00 pp|
|101|Original / both|944|20.55%|19.57%|-0.98 pp|
|101|4 persistent / off|1475|18.82%|18.82%|+0.00 pp|
|101|4 persistent / both|177|18.66%|18.98%|+0.33 pp|
|101|Feedback refresh / off|885|30.04%|30.04%|+0.00 pp|
|101|Feedback refresh / both|944|18.62%|17.72%|-0.89 pp|
|101|Smaller MLP|919|94.13%|95.65%|+1.52 pp|
|101|Smaller GRU|944|77.26%|77.62%|+0.37 pp|
|211|Original / off|590|19.43%|19.43%|+0.00 pp|
|211|Original / both|236|19.67%|18.23%|-1.44 pp|
|211|4 persistent / off|708|23.41%|23.41%|+0.00 pp|
|211|4 persistent / both|413|18.88%|18.21%|-0.67 pp|
|211|Feedback refresh / off|944|19.45%|19.45%|+0.00 pp|
|211|Feedback refresh / both|1888|18.43%|18.66%|+0.22 pp|
|211|Smaller MLP|211|72.95%|73.11%|+0.16 pp|
|211|Smaller GRU|146|23.05%|23.09%|+0.04 pp|
|307|Original / off|413|19.94%|19.94%|+0.00 pp|
|307|Original / both|767|19.94%|19.15%|-0.79 pp|
|307|4 persistent / off|472|21.57%|21.57%|+0.00 pp|
|307|4 persistent / both|767|19.41%|18.78%|-0.63 pp|
|307|Feedback refresh / off|413|23.25%|23.25%|+0.00 pp|
|307|Feedback refresh / both|413|26.30%|20.14%|-6.16 pp|
|307|Smaller MLP|742|91.93%|70.71%|-21.22 pp|
|307|Smaller GRU|654|79.25%|80.10%|+0.85 pp|

## Used-capacity sensitivity

The previous Z+both champions used944,236,767 parameters for seeds101,211,307. Smaller neural runs fit those per-ancestry budgets to the nearest available hidden width from below. This is explicitly a sensitivity analysis against the previous Z+ parameter counts, not exact matching to each new evolved Z+ champion or throughout its search. New/old neural champions below are evaluated with identical new frozen replay streams; their earlier frozen scores are not mixed into this table.

| Seed | Model | Smaller count | Smaller success | Previous count | Previous champion rescored |
|---:|---|---:|---:|---:|---:|
|101|MLP|919|94.13%|1863|88.72%|
|101|GRU|944|77.26%|1774|82.28%|
|211|MLP|211|72.95%|1863|86.73%|
|211|GRU|146|23.05%|1774|77.46%|
|307|MLP|742|91.93%|1863|95.35%|
|307|GRU|654|79.25%|1774|83.48%|

## Actual interaction costs

Cumulative training counts include every evaluated candidate lifetime. Feedback-round and chain-emission counters are available for the new Z+ runtime. Neural counts absent from the old native API are null, not inferred from another quantity. Expectation counts count chain-specific prediction events, which may share one measurement.

| Arm | Mean actions | Mean rounds | Mean expectation events | Mean chain emissions | Mean feedback rounds |
|---|---:|---:|---:|---:|---:|
|Original / off|6,620,431|6,656,851|6,420,276|13,200,129|4,557,382|
|Original / both|6,638,605|7,211,360|7,564,367|14,349,900|5,235,596|
|4 persistent / off|6,650,449|3,434,069|6,549,444|13,695,879|2,634,041|
|4 persistent / both|6,669,598|3,964,403|8,727,072|15,817,017|3,222,970|
|Feedback refresh / off|6,624,863|3,462,381|6,617,277|13,722,589|2,657,647|
|Feedback refresh / both|6,668,016|3,532,258|6,939,960|14,085,123|2,750,441|
|Smaller MLP|5,325,565|9,046,231|12,703,815|unrecorded|unrecorded|
|Smaller GRU|5,775,365|13,214,342|20,586,913|unrecorded|unrecorded|

## Scope and remaining test

Fresh feedback activation is a sensor-access intervention with explicit bounded auxiliary scheduling. A positive result would not alone establish that coherent lambda relations, rather than a generic graph/controller, confer the gain. A negative result would only reject this concrete intervention at the declared budget. The persistent4-slot control helps isolate chain count, but continuous neural hidden-state processing and discrete anchor reactivation still differ. Capacity, initialization, graph mutation and losses are not all equal. No hyperparameter search was performed.

The learned action/mode heads still evolve only. Better empirical bit predictions alone cannot change physical behavior when structural learning is off; the empirical-erasure invariant continues to hold for every slot variant. Structural updates may affect future activation, including auxiliary refresh, while the successor graph remains fixed.

An explanatory-composition benchmark requires a common route-query/readout contract that current unconditioned Z+ expectations do not provide. COMPOSITION_PROTOCOL.md records the concrete next test and this unresolved contract. It has not been silently claimed as executed. Navigation supplies displacement and cannot establish a universal explanatory-efficiency theorem.

## Artifacts

- Machine-readable config/results/statistics, paired contrasts and validation.
- Every population/RNG checkpoint and inherited/adapted champion, plus training-cost histories.
- Frozen cross-runtime evaluations for each Z champion, separate from fresh-evolution comparisons.
- Source snapshots/hashes and the prespecified protocol.
- Plots: learning-curves.png, frozen-success.png, capacity-sensitivity.png, runtime-switch.png.

Three evolutionary ancestries give limited uncertainty estimates. The candidates within each ancestry are correlated descendants. No general architecture superiority, universal learning-complexity bound or causal coherence conclusion follows from this pilot.
