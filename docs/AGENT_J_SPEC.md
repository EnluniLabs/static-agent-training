# Agent J: confluent lambda computation without required chain coherence

Agent J is the experimental control for S/S+. It retains real lambda terms, native beta reduction, regional input embeddings, canonical-result output sharing, action/expectation gates, physical action heads, expectation feedback, coactivation, and pair-junction budget pooling. It replaces the mandatory coherent successor recurrence with an inherited explicit successor table.

## Computation and transitions

For an ordered anchor q=(B,A), compute C=NF(B A) using exactly S's native reducer, redex RNG seed, beta budget and maximum AST size. On a successful mapped reduction, interpret C using its shared output parameters, and advance to L(q), an independently evolved pair or an explicit terminal value. L(q) need not equal (C,B). Failed or budget-exhausted reductions do not bypass the failure by following L.

Ordinary beta reduction remains confluent. This does not guarantee termination or that finite-budget runs under different redex orders agree. The arbitrary successor table is not claimed to satisfy an additional Church–Rosser theorem. J removes the coherence recurrence; it does not replace lambda computation with arbitrary IDs. Every executing pair still performs its actual reduction.

## Hypothesis generation and evolution

The pair registry is formed directly from independently generated seed pairs, not coherent chain development. Pair insertion/deletion and lambda-term mutations use the existing seed mutation operators. Native normal-form discovery adds result terms to the output registry but never adds their coherent successor pairs. Result terms are canonical and shared across all pairs reducing to the same C.

Initial links are drawn uniformly from existing anchors plus a terminal choice. Existing valid links are inherited. Each edge is independently resampled with configurable probability (default 0.05); missing targets are repaired by the same unbiased draw. There is no preference for self-loops, coherence, direction, or goal semantics. Link draws can retain the previous target by chance. Deleted source anchors lose their links.

Initial-pairs default follows the existing baseline profile (four seeds). J does not automatically expand them into S's larger developed repertoire. --initial-pairs allows explicitly matched starting sizes in future experiments. This difference must be reported; an untouched S/J default comparison is not automatically capacity matched. Per-seed budget fields remain in the common evolutionary artifact format for compatibility; they do not cause coherent development in J. Runtime reduction_budget is enforced normally.

Structural speciation fingerprints both pair IDs and explicit links. It does not use S's coherent fingerprint. No crossover or coherence bonus is added. Goal fitness, optional expectation metrics, rank-based selection and reproduction retain established experimental conventions. Learned lifetime coverings are not inherited automatically.

## Mappings and lifetime learning

J uses the S+ representation layer: immutable base covering plus a recoverable region-preserving coordinate permutation, with existing local input-only and explicitly requested legacy modes. Input embedding E(q|s), result-term Bernoulli expectations O(s|C), evolved action/expectation gates and nine categorical motor outputs retain S semantics. Global covering learning changes the joint input/output coordinate interpretation; it does not change lambda structure or L. Local learning modes are the existing rules, not a new J learning objective. Goal success is never a lifetime gradient.

Complete native CPU evaluation supports original number line and the existing 2D grid, including learning. Resident GPU evaluation supports frozen number-line specialist lifetimes and frozen number-line/2D bridge lifetimes. Unsupported standalone GPU learning/2D combinations are rejected, not silently evaluated in Python. Python performs orchestration, mutation and serialization; there is no Python reference evaluator for J.

## Composition

Agent J Bridge retains independently trained J specialist banks, separate embeddings, local feedback coactivation and budget pooling. Only the controller receives the initial environmental observation. The controller is itself a J computational structure with evolved links and a categorical internal target head. It cannot emit physical actions. Its successful result terms route to bank anchors or controller anchors. The internal controller schema, crt-agent-j-internal-v1, contains no learned expectation, gate or physical-action heads; native buffers for those unused fields are zero constants. Specialist banks remain frozen during bridge evolution. This is the same composition convention as the retained S bridge.

## Coherence diagnostics

Record the fraction of normally reducible source pairs whose explicit successor is the actual coherent target (NF(B A),B), the number of eligible targets present in the registry, non-self coherent links, and the expectation under uniform choice among N+1 link choices. An optional execution-weighted fraction uses actual successful trace events. This uniform reference is an initialization reference, not a degree/topology-matched statistical test after selection. Low coherence may simply reflect absence of eligible targets. Self-loops and identity-heavy solutions must be separated from substantial coherent chains in any emergence claim. No diagnostics influence selection.

## Serialization and invariants

Schemas are crt-agent-j-free-links-v1 and crt-agent-j-bridge-v1, with separate population/checkpoint schemas. All source and target identities are validated; S/Z loaders reject J schemas. Successor maps are immutable during evaluation. Native link tables are scoped per thread and per module and cleared after J calls. S/Z default behavior uses no override. GPU plans preserve actual result/status/reduction cost while replacing only successful successor entries.

## Limits of the experiment

No claim is made that J and S have equal search spaces, that coherence improves efficiency, or that evolved coherence is inevitable. J explicitly adds link degrees of freedom; initial pair counts, capacity, beta costs, available coherent targets and ancestry require control in comparisons. One experiment cannot establish uniqueness of coherence. No J campaign or comparative performance study was run as part of implementation.
