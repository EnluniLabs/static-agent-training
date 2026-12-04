# Does coherence reduce the search for explanations?

This is the relevant research question. Runtime overhead of the simulator is a separate issue and does not establish a search advantage.

## 1. Precise finite-search formulation

Fix a target environment, an explanation-size/parameter budget, an interpretation class and an acceptance test. Let H be the finite candidate set before a coherence constraint, and C subset H those candidates meeting it. Define successful candidates G subset H, with

    N=|H|, M=|C|, g_H=|G|, g_C=|G intersection C|.

This comparison is meaningful only with the same externally fixed acceptance test. Acceptance must not merely mean “satisfies coherence”, which would assume the desired conclusion.

If candidates are evaluated in uniformly random order without replacement and at least one succeeds, expected evaluations until the first success are

    E_H=(N+1)/(g_H+1),
    E_C=(M+1)/(g_C+1).

Proof: randomly ordering g successful and N-g unsuccessful candidates yields g+1 gaps around the successful positions. The expected count of unsuccessful candidates in the first gap is (N-g)/(g+1), by symmetry of gap positions. Add the first successful evaluation to obtain (N+1)/(g+1). Apply this argument to each set. QED.

Consequently coherence improves this search model exactly when

    (M+1)/(g_C+1) < (N+1)/(g_H+1).

If every successful candidate is retained, g_C=g_H>0, reducing the candidate count necessarily improves expected query count. If coherent pruning also removes successful explanations, candidate reduction alone is insufficient. If g_C=0, constrained search cannot succeed. This model measures evaluation queries, not wall-clock time and not the behavior of the actual evolutionary algorithm.

For independent sampling with replacement, the corresponding condition is higher hit probability: g_C/M > g_H/N (when these quantities are defined and positive). No claim that evolution samples independently is made.

## 2. What the sequence proof already gives

With a fixed vocabulary of m terms and length L>=2, unrestricted term sequences number m^L. The recurrence t_(n+2)=NF(t_(n+1)t_n) permits at most m^2 sequences of that length, because the first two terms determine the rest when it exists. Thus coherence removes independent per-step choices.

However any deterministic recurrence t_(n+2)=G(t_(n+1),t_n) has the same upper bound. This establishes a restriction relative to unconstrained sequences, NOT a lambda-specific advantage over arbitrary deterministic controls. It is also only a term-sequence count, not the count of learned embeddings, emission distributions or complete explanations.

## 3. Structural search with fixed term labels

For fixed Q containing N ordered term-pair anchors, a maximal coherent successor graph is uniquely determined by normalization: each source has its required successor if it normalizes and the target is in Q. The corresponding unrestricted total functional-graph class has N^N choices. If undefined/terminal choices are admitted freely, the arbitrary class has (N+1)^N choices. The coherent graph may be partial, so compare domains explicitly rather than treating a partial graph as a member of the total-graph class.

This conditional graph uniqueness does not make overall structural search trivial. The learner still chooses the terms, seed pairs, repertoire/development budget and mappings. If optional development truncation is allowed, there may also be many partial subgraphs of the maximal coherent graph. A separately fixed arbitrary graph likewise removes graph-edge search. The research comparison must count all free choices and use consistent budgets.

## 4. Mapping and representation budgets

If a matched numerical mapping has P parameters quantized to r possible values each, it contributes r^P candidate assignments regardless of how adjacency is constrained. Removing edge choices does not automatically remove this mapping factor. Continuous parameters need a metric/precision budget or statistical complexity measure; raw cardinality is not a useful comparison.

A b-bit deterministic graph generator has at most 2^b outputs for fixed-length seeds. This applies both to lambda development and arbitrary procedural generators with the same seed budget. Any advantage then concerns WHICH structures the generator concentrates on, not merely fewer seed strings.

An unbounded universality construction says that a representation exists somewhere. It does NOT show that useful coherent representations occur within the SAME finite search/description budget or with greater probability. The compiled construction's potentially large code expansion is relevant to that budget, even though runtime costs are a separate question.

## 5. The stronger theorem actually wanted

For an explicitly stated family of environments and matched bounded explanation classes, prove both:

(A) coverage: coherent explanations retain the target family within a quantified description/mapping budget;
(B) selectivity: coherence removes unsuccessful candidates faster than successful ones, in a specified enumeration/sampling/search model.

Then derive a query-complexity advantage from section 1, or prove an appropriate bound for the actual evolutionary operator. Neither claim follows from universality alone. A claim over every arbitrary target environment would need additional assumptions; restricting the class can exclude a target's good candidates.

The lambda-specific junction and beta-equivalent-seed results identify relationships that constrain candidates. They do not yet establish that those relationships align with a specified physical environment often enough to improve g_C/M against matched deterministic alternatives.

## Current conclusion

Coherence reduces independent structural choices relative to an unconstrained search. We have not yet proved that it reduces the search needed to find USEFUL explanations relative to a matched deterministic control. The missing result is bounded useful coverage plus an improved distribution of successful candidates, not computational universality or constant simulation overhead.
