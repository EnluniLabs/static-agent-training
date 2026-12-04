# Stronger constraints specific to the lambda-pair recurrence

## Setting

Use S(B,A)=(NF(B A),B), on closed lambda terms modulo alpha equivalence, where required beta normal forms exist. Statements concern mathematical normalization; finite engine budgets may truncate otherwise valid successors. The starting terms need not themselves be in normal form.

## Theorem A: application-respecting junctions

If two anchors have the same successor,

    S(B,A)=S(D,C),

then B=D (up to alpha equivalence) and NF(B A)=NF(B C). Conversely those two conditions imply the same successor whenever both normal forms exist.

Proof. Equality of the ordered successor pairs gives equality of their second components B=D, and equality of their first components. Substitution yields the claimed equalities. Conversely insert those equalities in the definition of S. QED.

Thus arbitrary edges cannot be added between a fixed set of term-labeled anchors. A source (B,A) can point only to a target whose second term is B, AND whose first term is the normal form of that specific application. Many-to-one merging expresses that the SAME function B maps different arguments to the SAME normal form. It is not an unconstrained collision of anonymous state IDs.

For a finite labeled repertoire Q, define sources_B={(B,A) in Q} and targets_B={(C,B) in Q}. Candidate edges before checking application are contained in the union over B of sources_B x targets_B. The number of candidate edges is therefore at most sum_B |sources_B| |targets_B|. After enforcing normalization each source has at most one target. This is a constraint with labels held fixed; it does not prove a graph cannot be realized by SOME other assignment of lambda terms.

## Theorem B: beta-equivalent seeds synchronize after at most two steps

Let B be beta-convertible to B' and A beta-convertible to A'. If two successor steps exist, then

    S^2(B,A)=S^2(B',A')

up to alpha equivalence, and their entire subsequent maximal mathematical suffixes coincide.

Proof. Beta convertibility is a congruence for application, so B A is beta-convertible to B' A'. By confluence, their existing normal forms coincide; call the common canonical normal form C. After one step the anchors are (C,B) and (C,B'). Applying congruence again, C B is beta-convertible to C B', so their existing normal forms coincide; call it D. After two steps BOTH anchors are exactly (D,C). Deterministic continuation now gives identical suffixes. QED.

Existence qualifications are important. If the common first application has no normal form, there is no first successor to compare. If the second application has no normal form, the two-step claim is not defined. Mathematical normalizability is invariant under beta convertibility, but random finite-budget reductions can stop at different points or exhaust different resources.

**Substantive consequence.** The recurrence washes out beta-equivalent differences in initial term syntax within two structural steps. This is not a generic property of arbitrary deterministic ID graphs: such graphs can assign distinct incompatible futures to two externally designated equivalent inputs. It is a representation-invariance constraint inherited from lambda computation itself, not just the fact that the next edge is deterministic.

**Boundary.** Structural synchronization does not imply equal emitted signals if separately stored numerical parameters differ. Nor does it imply learning recognizes beta equivalence or merges the two sets of weights. In the current implementation equivalent-but-syntactically-different seeds may occupy distinct IDs until their developed successor pairs literally coincide. A behavioral invariance claim would additionally require aligned numerical mappings and corresponding execution/RNG state.

## Theorem C: different arguments need not be identified, and may be

Let I=lambda x.x and K=lambda x.lambda y.x. For distinct closed normal forms A and C:

    S(I,A)=(A,I),     S(I,C)=(C,I).

These immediate successors differ. In contrast, for every closed A for which the application is normalized,

    S(K I,A)=(I,K I).

Proof. I A beta-reduces to A, whereas (K I) A beta-reduces to I. Substitute these normal forms into S. QED.

The recurrence therefore supports both discrimination and convergence according to computational behavior. Shared first terms alone do not force a junction; equality of the applications' normal forms is essential. These statements do not promise preservation of all distinctions at later steps.

## Concrete checkable predictions and a control

1. Develop beta-equivalent but syntactically different seed pairs. Where two transitions complete, verify identical second successor IDs and common subsequent graph paths.
2. Construct the I and K I examples to test discrimination versus shared-successor convergence.
3. An arbitrary deterministic graph over the SAME term-labeled anchors can violate the application constraint or beta-equivalent-seed synchronization. Produce explicit violations, rather than reporting only its navigation score.
4. A consistently relabeled copy of the coherent graph preserves these relationships when labels/interpretation are transformed consistently. It is a negative control, not evidence that syntactic names are causal.
5. To test usefulness, separately evaluate whether preserving these relationships improves transfer/composition with matched mappings and budgets. The mathematical constraint itself does not prove a performance advantage.

## Source premise and verification status

The general proofs above use beta congruence and Church-Rosser normal-form uniqueness. See [Aho, Lambda Calculus II](https://www.cs.columbia.edu/~aho/cs3261/Lectures/L24-Lambda_Calculus_II.html). These arguments are written for mathematical review, not formally verified in a proof assistant. Executable finite witnesses are in test_lambda_constraints.py; they validate the repository examples, not the universal theorem.
