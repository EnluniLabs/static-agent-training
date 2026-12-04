# Efficiency of learning an environment: the actual target

Status: proved elementary learning-theoretic statements below, with explicit conditions. No learning-rate/convergence guarantee for the current agent has been established. This replaces simulation runtime as the main research question.

## 1. What efficiency means

Measure separately:

- Sample complexity: how many environmental observations/interventions are sufficient to predict new consequences to error epsilon with confidence 1-delta?
- Search/computation: how much work is required to find such an explanation from those observations?

Learning does not mean identifying the exact hidden physical microstate or unique internal ontology. Start with predictive error on a specified distribution of observable contexts and interventions. Context may include history when the environment is partially observed. Task success, successor compatibility and prediction error are different observables.

## 2. A precise positive theorem

Fix a deterministic environment whose observable response is f:Z->Y, a fixed sampling distribution D on contexts/interventions Z, and a finite hypothesis class H of complete explanations h:Z->Y. Both structure AND representational/emission mappings belong to the explanation. Suppose:

1. realizability: f is represented by at least one h_star in H;
2. observations (z_i,f(z_i)) are independent samples with z_i drawn from the SAME D;
3. the learner returns a hypothesis agreeing with every observed response (a consistent learner).

Then with probability at least 1-delta, every consistent returned hypothesis has predictive error at most epsilon whenever

    n >= ceil((ln |H| + ln(1/delta))/epsilon).

Proof. A fixed hypothesis with error greater than epsilon agrees with all n independent observations with probability at most (1-epsilon)^n <= exp(-n epsilon). A union bound over the finite hypotheses bounds the probability that ANY bad hypothesis remains consistent by |H| exp(-n epsilon). Solving for n proves the claim. Realizability ensures a consistent hypothesis exists. QED.

This is a sufficient upper bound, not an exact number of samples needed and not a lower bound. It does not show that one system's actual learning curve is faster simply because its bound is smaller.

## 3. Conditional coherence advantage

Let H_free and H_coherent be explicitly budgeted complete explanation classes, with the same sensory/action interface, sampling distribution and correctness criterion. Suppose both retain a correct explanation and both learners find a consistent member. Then the theorem gives sufficient bounds differing, before integer rounding, by

    [ln |H_free| - ln |H_coherent|] / epsilon.

Thus coherence can improve the sample-complexity UPPER BOUND if it restricts effective candidate explanations without excluding the environment. This statement concerns complete predictive hypotheses, not merely graph paths. A fixed arbitrary deterministic graph can also restrict a class; lambda coherence has no automatic special advantage from this theorem.

If explanations have descriptions in exactly b bits, |H| <= 2^b, giving

    n >= ceil((b ln 2 + ln(1/delta))/epsilon).

For variable descriptions of length AT MOST b with no prefix condition, use |H| <= 2^(b+1)-1 instead. Do not silently switch conventions or confuse raw AST size with shortest description length.

## 4. Where structural savings could enter

For fixed N anchors, an unrestricted total successor table costs roughly N log_2 N bits. A deterministic coherent generator can instead be specified by b_seed bits plus its fixed generator and explicit development-budget settings. With P mapping parameters quantized to r values, their description contributes P log_2 r bits in EITHER architecture.

A potential comparison is therefore

    L_free <= ceil(N log_2 N) + P ceil(log_2 r) + administrative bits,
    L_coherent <= b_seed + b_budget + P ceil(log_2 r) + administrative bits.

These are descriptions of specified parameterizations, not proved minimal complexities. A reduction requires the coherent seed budget really to suffice for a useful explanation at the same precision. If mappings dominate, structural savings may be small. If coherence needs more anchors or longer seeds, savings may disappear. An equally short arbitrary procedural generator must be counted fairly.

Unbounded universality gives no bound on b_seed or P for a given environment and no learning algorithm that locates them. The exact simulation construction therefore cannot alone establish this learning advantage.

## 5. Why no uniform efficiency guarantee follows from universality

For any observation budget n>=1 and any learner allowed n adaptive input queries, consider an environment that answers a Boolean labeling of a domain of 2n points. Choose its labels as independent fair bits. At least n inputs remain unqueried, and their labels remain fair bits even after the adaptive query history. Expected prediction error under the uniform input distribution is at least

    (n / (2n)) * (1/2) = 1/4.

Averaging over labelings implies there exists a particular labeling with learner's expected error at least 1/4. Every labeling on a finite domain is computable. Randomization by the learner does not remove the argument because unobserved labels remain independent of its predictions. QED.

Hence no finite n guarantees arbitrarily low prediction error uniformly over ALL computable environments without a complexity/structure/distribution restriction. Universality is compatible with very hard learning. This is not a counterexample to representational universality; it is an obstruction to a distribution-free, complexity-independent learning-efficiency claim.

## 6. Actual evolutionary/lifetime learning is not a consistent learner by definition

The current agent's local empirical and structural updates have NOT been proved to find a hypothesis consistent with all observations, to preserve consistency, or to minimize predictive error globally. Evolution ranks task fitness, which also need not identify a correct predictive model. The standard finite-class theorem does not automatically apply to either mechanism.

Three obligations remain for an agent-specific theorem:

A. Budgeted useful coverage: the intended environment has a sufficiently small coherent explanation, including its learned representation.
B. Data/identifiability: the actual exploration protocol supplies enough informative contexts and interventions. Never visiting a branch cannot teach its consequences. Correlated trajectories cannot be counted as independent observations without a justified extension.
C. Algorithmic progress: the actual update/selection rule reaches a low-error explanation within a bounded number of observations and computational steps, or a weaker precisely stated guarantee is proved.

The desired conclusion is a bound n_coherent(environment,epsilon,delta) with a justified advantage over a matched arbitrary-structure learner. At present A-C are not discharged. No architectural modification is introduced to make them true silently.

## 7. Computational effort and long-horizon behavior

Even for a finite class with total predictions, enumerating all candidates to find a consistent one can require O(n |H| B) prediction work if B bounds evaluating a candidate on one context. Logarithmic dependence on |H| in the observation bound does not make this enumeration computationally efficient.

A predictive error bound under D is not a bound on goal success, performance after a distribution shift, or all future action sequences. Converting one-step error to long-horizon error requires additional coverage/conditional-error assumptions. Single-trajectory composition and quantum outcome statistics require appropriately defined tests/losses; the noiseless deterministic theorem above does not silently cover them.

## 8. Most defensible next theorem

Choose a NONTRIVIAL specified family of environments whose transformation relationships admit compact coherent explanations. Prove a quantitative budgeted representation theorem for that family, then prove that a specified learner exploits the shared constraints to eliminate or downweight wrong explanations from observations. Compare against a capacity-matched noncoherent learner, counting its possible procedural compression as well.

This is the route from coherence to learning efficiency. Fewer allowed sequences, universal capacity, and eight extra beta reductions do not separately establish it.

## Primary background

Finite-class consistent learning bound and its distinction from computational search: Princeton COS511 notes, https://www.cs.princeton.edu/courses/archive/spring14/cos511/scribe_notes/0211.pdf . The derivations above restate standard arguments; their application to the repository is conditional, not an established result about the agents.
