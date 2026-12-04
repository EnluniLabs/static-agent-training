# A verified limit: coherence alone does not guarantee efficient environment learning

Status: explicit counterexample family; core exact-identification statement verified in Lean 4.19.0. This is not a proof that coherence never helps. It rejects an unconditional learning-efficiency claim when the representation can contain independent input assignments.

## 1. One fixed genuinely coherent graph

Let I=lambda x.x and F=lambda u v.v. Use precisely THREE anchors:

    Z=(I,I), A=(I,F), B=(F,I).

Under S(C,D)=(NF(C D),C):

    Z -> Z,    A -> B,    B -> A.

Proof: I I -> I, I F -> F, F I -> I. All targets are full normal forms. This is proved by explicit reduction witnesses in `LearningLimit.graph_coherent`, not by assuming confluence or labeling an arbitrary graph coherent.

Define a common output interpretation: Z means 0; A and B mean 1. Both orbits retain their output forever.

## 2. Put uncertainty in the learned representation

For N possible sensory contexts, any Boolean environment f:Fin N->Bool can be represented on that SAME graph by

    e_f(x) = A if f(x)=1, otherwise Z.

Following any number of coherent successor steps from e_f(x) continues to represent f(x). `arbitrary_lookup_represented` proves this for every f, input x and number of steps. All functions on a finite domain are computable. Interpreted physically, each trial presents a context and requests its deterministic response, with trials reinitialized at a context's represented anchor.

Thus, with a freely assigned input representation, coherence has not excluded ANY of the 2^N Boolean lookup environments. The graph has only three nodes, yet the complete explanation family retains N independently unknown bits in its input mapping. A small coherent graph need not mean a small class of complete predictive hypotheses.

This is an abstract representational counterexample. It does not assert that every such lookup table is implementable at arbitrary N by the current fixed-width linear sensory embedding, or that the deployed agent literally uses this common bit readout. Its relevance is that a theorem based ONLY on coherence and an otherwise unrestricted learned mapping cannot exclude it. A more restrictive mapping architecture needs a separate capacity/learnability analysis, with the control subject to the same restriction.

## 3. Exact-learning lower bound

Suppose an input j has not been observed. Two environments remain possible:

    f0(x)=0 for all x,
    f1(x)=1 exactly when x=j.

They produce identical observations on every sampled input, but demand opposite predictions at j. Both are represented by the SAME coherent graph above, differing only in the input mapping. No learner given that transcript can guarantee the correct prediction for both.

This indistinguishability is proved in Lean by `indistinguishable_samples` and `no_uniform_exact_learning_from_missing_input`. The theorem quantifies over ANY deterministic transcript-to-predictor function, not only a particular training implementation. It does not merely assume the learner is weak.

For adaptive exact-identification queries, follow the all-zero answer history. Before all N inputs have been queried, some j is missing and the alternative f1 produces the same history. A learner promising exact correctness on every environment therefore cannot stop before covering all N inputs on that history. Querying all N and recording the answers suffices. Worst-case exact observational query complexity is N.

The Lean theorem handles arbitrary given transcripts with an omitted input; the adaptive-history argument and the tight N-query conclusion here are written mathematical consequences, not separately formalized Lean statements.

## 4. Comparison with an anonymous control

An anonymous three-node graph 0->0, 1->2, 2->1, with the same output interpretation and input-mapping parameterization, represents the exact same lookup class and admits the same N-query lower and upper bounds. It has no lambda programs or normalization in its implementation. This is an isomorphic control, not a claim that this unlabeled topology is inherently non-realizable by lambda terms.

The comparison shows that lambda derivation by itself does not guarantee a STRICT learning advantage over every matched anonymous alternative. It does not answer whether lambda development biases search toward useful graphs more often under a particular physical task distribution, mutation mechanism or representation restriction.

## 5. Approximate learning also has a limit

For n adaptive queries and a domain of 2n inputs, choose all labels as independent fair bits. At least n inputs remain unseen; each remains unpredictable with expected error 1/2. Under a uniform test distribution, expected error is at least 1/4. Averaging over the finitely many labelings gives a particular computable environment attaining at least that expected error. The argument also covers randomized learners by conditioning on their observed history and internal randomness.

This statistical argument is proved in writing, NOT in the present Lean module. It is stated to distinguish exact identification from low average error and avoid overinterpreting the exact theorem.

## 6. What remains possible to prove

Coherence can improve learning for an explicitly structured environment family if the representation and learning procedure exploit shared constraints. To obtain that result we must specify a task family, input/intervention protocol, representation budget and actual learner. We then need a bound showing useful sharing or improved sample/search complexity against a matched control. The present counterexample says those premises are indispensable; universality and a short graph do not supply them.

No historical agent, task interface, learning rule or training run was modified for this result. No project axiom or proof placeholder is used in the Lean counterexample. Standard `propext` appears in the kernel dependency audit.

## Files and reproduction

    cd research/coherence_proof/lean
    lake build

Source: `Coherence/LearningLimit.lean`. The exact-lookup impossibility theorem requires neither Church-Rosser as a hypothesis nor a universality assumption.
