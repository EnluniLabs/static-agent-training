# Coherent structure and compositional explanation: proofs and limits

Date: 2026-12-03. Status: mathematical arguments, not a machine-checked proof in a proof assistant. Accompanying exhaustive finite checks validate examples and counterexamples; they do not prove the general theorems. No architecture or learning rule is changed.

## 1. The claim we can establish

An explanation consists of a physical transition system, an internal structure, and a representational correspondence. **If the correspondence preserves every admissible primitive transition, then it preserves every finite admissible composition.** If it also preserves and distinguishes relevant measurements, those internal compositions predict the corresponding physical observations.

This is a conditional compositional-correctness theorem. Below we prove it, specialize it to the lambda-pair successor, give necessary obstructions and counterexamples, and identify the missing learning claim. It is not a proof of faster learning, shielding, discovery of the correct explanation, or uniqueness of lambda calculus.

## 2. Definitions and domains

Let X be physical states and A physical action signals. For each a in A let T_a be a partial deterministic map X -> X. Partiality includes environmental termination and unavailable transformations. An action word w=a_1...a_n is admissible at x when all its successive transitions exist. Let o:X -> O be the environmental measurement.

Let Q be internal anchors. An action-indexed structural realization has partial maps F_a:Q -> Q. Define e:X -> Q and a measurement readout d:Q -> O. These are mathematical semantic maps, not automatically the agent's learned probabilistic embedding. Require, on the relevant domain:

(C1) e(T_a(x)) = F_a(e(x)) for every admissible primitive transition.
(C2) d(e(x)) = o(x).
(C3) the corresponding internal transitions are defined wherever the considered physical word is admissible.

Composition acts right-to-left: T_w = T_{a_n} o ... o T_{a_1}, and likewise F_w. Here 'o' between functions denotes composition, not the measurement function.

## 3. Theorem 1: compositional correctness

For every x and every finite admissible word w,

    e(T_w(x)) = F_w(e(x)).

If C2 holds, also

    o(T_w(x)) = d(F_w(e(x))).

**Proof.** For the empty word both transition compositions are identity maps, so the first equality is immediate. Suppose the equality holds for a length-n prefix v. If va is admissible, C1 at T_v(x), the induction hypothesis, and C3 give

    e(T_a(T_v(x)))
      = F_a(e(T_v(x)))
      = F_a(F_v(e(x)))
      = F_{va}(e(x)).

This proves the first assertion by induction. Apply d and then C2 at T_w(x) to obtain the second. QED.

**Scope.** This holds for arbitrary finite lengths only while all relevant maps are defined and C1 remains true. A finite development budget cannot license traversal through missing edges. No bound on learning time or claim of automatic generalization from sampled data follows.

## 4. Proposition 2: faithful representations and state collapse

If d exists with C2, then e(x)=e(y) implies o(x)=o(y). If C1 holds, e(x)=e(y) also implies equal represented outcomes under every word admissible at both states. Therefore, if the environment has a common action word v with o(T_v(x)) != o(T_v(y)), a representation satisfying C1-C2 cannot merge x and y.

**Proof.** The first statement follows by applying d. For the second, apply Theorem 1 to x and y, starting from the same internal anchor. Apply d to obtain the final contradiction when the future observations differ. QED.

If e is injective and C1 holds, it gives a faithful copy of physical transitions on its image. Injectivity is stronger than needed: behaviorally indistinguishable states may legitimately share an anchor. Distinguish preserving meaningful observations from memorizing every physical state.

## 5. Lemma 3: what lambda coherence itself guarantees

Use closed untyped lambda terms modulo alpha equivalence, with beta normal forms where they exist. Fix the repository's function-first orientation:

    q=(B,A),       S(q)=(NF(B A),B).

On anchors for which NF(B A) exists, S is a well-defined partial mathematical function. Existing normal forms are unique up to alpha equivalence. This standard normalization property is the only external lambda-calculus fact used here; it is NOT a claim that every closed application normalizes. The repository chooses canonical terms and finite resource bounds.

For an admissible chain define t_0=A, t_1=B and

    t_{k+2}=NF(t_{k+1} t_k).

Then

    S^k(B,A)=(t_{k+1},t_k).

**Proof.** At k=0 the identity is the definition. Given the formula at k, applying S yields (NF(t_{k+1}t_k),t_{k+1})=(t_{k+2},t_{k+1}). Induction completes the proof. Uniqueness of an existing normal form makes every defined step unambiguous. QED.

This is a genuine recurrence constraint shared by adjacent anchors. It guarantees internal chain coherence. It supplies NO physical interpretation by itself. Normalization timeout, finite-budget omission and proven absence of a normal form are distinct implementation cases; do not infer divergence merely from a missing edge.

## 6. Corollary 4: a coherent chain is a physical explanation only with correspondence

For a deterministic physical evolution T:X -> X, suppose

    e(T(x)) = S(e(x))

on all considered states, with S defined there. Then

    e(T^n(x)) = S^n(e(x)).

If d(e(x))=o(x), then d(S^n(e(x)))=o(T^n(x)).

**Proof.** Apply Theorem 1 with a singleton action alphabet and F=S. QED.

This connects the actual lambda recurrence to a physical system. The unsolved step is constructing or learning e and d that meet these equations for the intended domain. Arbitrary action outcomes do not become lambda application merely because the next anchor was obtained by normalization.

## 7. Proposition 5: the single-successor/action branching obstruction

Agent Z's structural successor S(q) does not depend on the emitted action. To apply the action-indexed theorem directly to a deterministic encoding e using that SAME successor for every available action at q, one must require

    e(T_a(x)) = S(e(x)) = e(T_b(x))

for any two admissible actions a,b at x.

If o(T_a(x)) != o(T_b(x)), no readout d satisfying C2 can coexist with this requirement. If e is injective, even distinct physical outcomes with identical immediate observations violate it.

**Proof.** Both primitive correspondence equations have the same right-hand side. Their left-hand sides must be equal. Proposition 2 gives the observation obstruction; injectivity gives the state obstruction. QED.

Example: at physical position 0, left and right produce -1 and +1. If the measurement distinguishes those outcomes, a single anchor and one action-independent successor cannot faithfully encode BOTH one-step outcomes under C1-C2. This is not a proof that Agent Z cannot navigate: its anchor may represent a context, conjecture, history or a particular chain rather than the full physical state. It is a proof that the simple state-level theorem does not automatically describe its stochastic multi-action execution.

Ways to formulate a different valid theorem include action-conditioned context encodings, a relation instead of a function, or full joint chain/environment configurations. They require explicit definitions and a new proof; none is silently inserted into the agent here.

## 8. Theorem 6: relational version for conjectural chains

Let R be a relation between X and Q. Suppose each considered internal transition q -> q' and physical action a is admissible under a specified joint selection rule G(x,q,a,q'), and:

(R1) if x R q and G(x,q,a,q'), then T_a(x) R q'.
(R2) if x R q, then d(q)=o(x).

Then every finite execution satisfying G and starting with x_0 R q_0 remains in R and predicts its observed states through d.

**Proof.** R holds initially. Apply R1 to the first joint step, and repeatedly to each later joint step. Induction gives x_k R q_k for all executed k. R2 gives the observations. QED.

This permits many anchors per physical state. However, it is not a free escape from Proposition 5: if the same q' must relate to two distinguishable outcomes, R2 fails. Nor may G merely exclude every difficult action after observing failure. To describe the actual agent, R1 must cover the real support of its selection rule, or the guarantee must explicitly state the probability of leaving R.

## 9. Theorem 7: approximate stochastic chain guarantee

Let a fixed joint execution rule induce a distribution over physical/internal transitions. Suppose the initial pair is related. Conditional on ANY related history through step k, the chance of leaving R at the next step is at most delta_k. Suppose R2 is exact. Then for a horizon n:

    P(all n steps remain related) >= product_{k=0}^{n-1}(1-delta_k)
                                >= 1-sum_{k=0}^{n-1}delta_k.

On this event the predicted observation at every step is correct.

**Proof.** Repeated conditional probability gives the product bound; independence is not required because the bound is conditional on each valid history. The second inequality follows inductively from (1-u)(1-v)>=1-u-v for u,v in [0,1]. Apply R2 on the event. QED.

A negative lower bound from the sum is vacuous and may be clipped to zero. Low average training error does not establish a uniform conditional bound delta_k on unseen histories. Estimate such error separately; do not substitute embedding compatibility or fitness for this premise.

## 10. Counterexamples that delimit the result

**Internal coherence alone is insufficient.** Let I=lambda x.x and q=(I,I). Then S(q)=q. Let the physical world toggle x in {0,1}, with o(x)=x. The internal chain is coherent forever. An injective encoding into the singleton {q}, or a readout predicting both physical observations from q, is impossible. A constant encoding does preserve the transition equation, but discards the physical distinction and fails C2. Thus internal coherence plus a collapsed mapping is not an explanatory guarantee.

**Coherence is not necessary for compositional correctness in general.** Let a finite physical system X have deterministic transformations T_a. Construct Q as a disjoint renamed copy of X and F_a as the corresponding copied transitions. The bijection e and inverse observation readout satisfy C1-C2. The construction need not mention lambda terms. Theorem 1 applies. Thus universal superiority or unique necessity of lambda structure is not implied by compositional correctness.

**Testing finite prefixes is insufficient for unlimited horizons.** Two transition systems can agree on all states reached within a training horizon and diverge at a later reachable state. Unless C1 is proved globally or on a forward-invariant domain, finite data cannot establish Theorem 1's premise for arbitrary words.

## 11. Connection to the actual learned distributions

The implementation learns E_theta(q|s) and continuation/emission distributions. A softmax embedding is neither the deterministic semantic map e nor the readout d. A sampled expectation with high E_theta(S(q)|s) establishes an internal compatibility score, not e(T_a(x))=S(e(x)). Structural correction can make this score high even if the expectation is empirically false. Empirical correction supplies additional observational pressure but the two local objectives do not constitute a proof that C1, C2, R1 or R2 is reached or preserved.

For an actual-agent theorem we must specify whether anchors encode physical state, observable equivalence classes, conjectural context or histories; specify the joint state including concurrent chains and action ordering; and prove an invariant relating that state to observations. Deterministic round scheduling ensures reproducibility, not semantic correspondence. Sensory aliasing may require a history-based state space. Frozen execution and parameter updates require separate invariants: a proof for one fixed mapping does not apply after arbitrary learning updates.

## 12. Proven statements versus open obligations

PROVEN here: primitive correspondence entails finite compositional correctness; observation-faithful maps cannot collapse distinguishable futures; lambda successors enforce the stated recurrence; one action-independent successor imposes a branching obstruction on direct state encodings; relational and conditional-error extensions hold; internal coherence alone is insufficient and arbitrary structures can also realize exact physical explanations.

OPEN for this architecture: existence of a noncollapsed physical interpretation over the target task family; a valid correspondence for its actual sampled multi-chain execution; discovery by evolution/local updates; preservation under updates; any better sample efficiency or retention than matched alternatives. These are not conclusions of the conditional theorem.

## 13. Consequence for the research program

The defensible mathematical claim is **coherent internal composition plus a faithful, transition-preserving representation yields correct physical composition**. Lambda development supplies an exact internal recurrence, but the representational premise carries essential physical content. The productive next theorem concerns conditions under which the actual empirical/structural objectives establish or preserve that premise. If those conditions cannot be met for the existing single-successor branching architecture, that is a precise limitation to resolve, not a reason to weaken the premise silently.

## 14. Structural exclusion is not yet structural shielding

For a finite deterministic physical cycle with m distinct states and a faithful injective encoding e satisfying e(T(x))=S(e(x)), the image must be an internal cycle of exactly length m.

**Proof.** For a state x on the cycle, Theorem 1 gives S^m(e(x))=e(T^m(x))=e(x). If the internal period were k<m, then e(T^k(x))=e(x), contradicting injectivity because the physical period is m. Thus the internal period is exactly m. QED.

Consequently a fixed graph without an m-cycle excludes a faithful state-level encoding of that m-cycle, even if its numerical mapping is allowed to change. This is a precise structural restriction on possible explanations. It does not imply that learning on an incompatible environment preserves an OLD mapping: updates can still destroy the old mapping while failing to fit the new one. A shielding theorem needs an additional update invariant or bound. Current compatibility corrections have not been shown to possess one.

## Sources and verification

The induction arguments, obstructions and examples above are derived here; they are not claimed as novel general mathematical results. The standard normal-form uniqueness premise is documented in [Alfred Aho, Lambda Calculus II](https://www.cs.columbia.edu/~aho/cs3261/Lectures/L24-Lambda_Calculus_II.html). Background: [Peter Selinger, Lecture notes on the lambda calculus](https://arxiv.org/abs/0804.3434).

Run finite example checks from the repository root:

    .venv/bin/python -m unittest research.coherence_proof.test_proof -v

Validation: six checks pass, including the actual repository lambda identity self-loop, a faithful arbitrary-graph realization, collapsed mapping, branching obstruction, missing transitions and a finite-prefix counterexample. These are finite witnesses and implementation sanity checks, not machine verification of the general proofs.
