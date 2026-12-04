# Constructive exact-step realization by normal-form program packets

Date: 2026-12-03.

## Status, carefully separated

This document gives a constructive mathematical argument for exact-step realization of every total lambda-definable finite-word transformation, using standard SK bracket abstraction and beta confluence. The coherent execution mechanism, full-normal-form output invariant conditional on a correct program code, and fixed-field readout are kernel-checked in Lean. The general bracket-abstraction compiler and its computability/quotation adequacy are not yet proved in this Lean project. Therefore `UniformExactRealization` is NOT yet a proved Lean theorem. No experimental score or finite test substitutes for those remaining formal obligations.

## 1. Goal and data

Let F:Word->Word be represented by a finite closed lambda program M, with

    M enc(x) ->* enc(F(x))

for every finite bit word x. Here enc is the fixed closed normal-form bit-list encoding already used in Realization.lean. The existence of such programs for computable finite-word functions is the usual representability result for ordinary lambda calculus; the novel obligation here is realizing their iteration under the specific coherent successor rule.

We will construct finite closed normal terms t_x such that, for ALL predecessor states z,

    NF(t_x t_z) = t_F(x).

The state can be read from a fixed syntactic field of t_x. Thus the predecessor parameter is carried according to the exact required pair recurrence, but its old state need not control the next computation. This is permitted by the recurrence; it is not a proof that all of its two-term expressiveness is necessary for universality.

## 2. Ordinary programs as normal-form code

Let S=lambda a b c. a c (b c) and K=lambda a b. a. Both are closed beta normal forms. Any finite closed lambda program M can be translated effectively to an SK expression E_M with

    E_M[S,K] =_beta M.

Use fresh variables s,k and define

    P_M = lambda s k. E_M[s,k].

E_M[s,k] contains only variable leaves s,k and application nodes, so P_M is a CLOSED FULL BETA NORMAL FORM. Its application to the basis satisfies

    P_M S K =_beta M.

The compiler does not evaluate M. It performs finite syntax transformations; even divergent programs have normal-form codes. Program evaluation is postponed until P_M is applied to S,K and actual input data.

### Bracket abstraction lemma and proof

For an abstraction-free expression E with variables and basis symbols define:

    [v]v = S K K,
    [v]E = K E                         if v is not free in E,
    [v](E1 E2) = S ([v]E1) ([v]E2)     otherwise.

Basis symbols are a separate syntactic namespace from variables; alpha-rename source binders when implementing with names. Translate inner abstractions before outer ones.

Claim: interpreting the basis as the lambda terms above gives [v]E =_beta lambda v.E.

Proof by induction on the abstraction-free expression. For v itself, S K K reduces to identity. If v is absent, K E reduces to lambda v.E with a fresh binder. In the application case, S U V reduces to lambda w.U w (V w). Applying the induction hypotheses U=_beta lambda v.E1 and V=_beta lambda v.E2 yields lambda w.E1[w/v] E2[w/v], alpha-equivalent to lambda v.E1 E2. No eta conversion is needed. Structural induction over the source lambda syntax now proves E_M[S,K]=_beta M. The construction is finite and effective. QED.

By confluence and the normality of enc(F(x)), the beta-convertibility above ensures that P_M S K enc(x) reduces to that same full normal form. This is the `CorrectCode` obligation used by the Lean simulation theorem. It must still be ported as a general compiler theorem in Lean; it is not silently supplied as an axiom.

## 3. One fixed reusable handler

Write a normal data pair as

    <a,b> = lambda r. r a b,

with capture-avoiding substitution and fresh r. Let

    U = lambda p x. <p, p S K x>,
    H = lambda h old data k. k h (data U).

After expanding the pair notation, these are full normal forms:

    U = lambda p x r. r p (p S K x),
    H = lambda h old data k. k h
          (data (lambda p x r. r p (p S K x))).

Every application in the bodies is headed by a bound variable; the embedded S and K are themselves normal. There is no hidden Y combinator, no evaluator reducing under an unselected closed branch, and no beta redex inside H. H is fixed once and for all, independent of M, F and x.

Define

    D_x = <P_M, enc(x)>,
    t_x = <H, D_x>.

All t_x are finite closed full normal forms.

## 4. Key calculation: one coherent application performs one environment step

For any previous state z and current state x:

    t_x t_z
      = (<H,D_x>) (<H,D_z>)
      -> (<H,D_z>) H D_x
      -> H H D_z D_x
      -> lambda k. k H (D_x U)
      ->* lambda k. k H (U P_M enc(x))
      ->* lambda k. k H <P_M, P_M S K enc(x)>
      ->* lambda k. k H <P_M, enc(F(x))>
      = t_F(x).

The right side is a FULL beta normal form, not only weak-head normal form. Since an actual finite reduction to it exists, the successor required by NF exists and equals it by normal-form uniqueness. No assumption that every possible lambda term normalizes is used. Only the program's termination on the actual encoded state is needed.

This calculation is mechanized as `compiled_transition` in Coherence/Simulator.lean, assuming a concrete reduction witness for the code's input/output behavior. The handler's full normality, closedness and beta steps are proved there using the explicit De Bruijn terms.

## 5. Infinite coherent realization

Let x_n=F^n(x_0). Define

    q_0=(t_x0,t_x0),
    q_n=(t_xn,t_x(n-1))   for n>=1.

By the calculation above,

    S(q_n)=(NF(t_xn t_x(n-1)),t_xn)
          =(t_x(n+1),t_xn)=q_(n+1).

At n=0 the duplicated initial packet serves as the predecessor and the same calculation applies. Induction constructs the entire infinite coherent chain. Totality of F ensures each required state computation terminates; no uniform time bound is asserted.

The fixed readout follows `body/right/body/right` in the first component of q_n and obtains enc(x_n). It does not reduce a term, run M, use n as an index into a precomputed trace, or invoke an environment simulator. `coded_trajectory_reads` verifies this fixed-field property in Lean, and `coded_trajectory_chain` verifies coherent traversal for every index given a correct code and an environment trajectory.

## 6. Effective uniform compiler

Construct C(M,x_0) by:

1. finite hygienic bracket abstraction of M into E_M;
2. abstraction of its two basis symbols into the normal code P_M;
3. construction of the normal word enc(x_0);
4. insertion into the fixed packet template t_x0;
5. output of the ordered pair (t_x0,t_x0).

This is a total effective syntax transformation independent of whether M is total. Totality is required only to guarantee infinite execution. The initial terms do not store an infinite trajectory. The readout path and H are common across all programs. Ordinary lambda representability of total effective syntax transformations supplies the compiler witness required by the mathematical `CompilerComputable` specification; that quotation/representability adequacy step remains a formal Lean obligation.

Thus, using the standard effectiveness and confluence facts, this supplies the exact-step construction requested by the mathematical conjecture for lambda-definable word functions; standard computable-function representability extends the interpretation to computable finite-word transformations.

## 7. Limits and interpretation

- One COHERENT transition corresponds to one F transition, but may consume arbitrarily many beta contractions. This is exact-step simulation, not constant-time physical simulation.
- The normal program packet can be much larger than M, and the evolving data may grow without bound. A fixed finite repertoire cannot supply this unrestricted simulation.
- Only one prescribed deterministic evolution is realized. Interactive branching, arbitrary quantum processes and physically possible constructor tasks need separate interfaces and claims.
- This is an existence/capacity construction. Evolution is not proved to discover it. Learned embeddings, efficient merging and forgetting protection are not consequences.
- The old packet's state is ignored by H. The construction shows the recurrence ALLOWS universal computation, not that the coherence restriction is uniquely useful or that its entire structure is exploited by this simulator.
- No novelty claim is made. The normal-form coding technique builds on ordinary combinatory logic; the specific packet construction and its relationship to the recurrence require review.

## 8. Evidence and remaining formal work

Lean checks: explicit H is closed and normal; packet application reductions; normalization of one compiled transition; coherent trajectory construction conditional on code correctness; fixed readout; closedness of every constructed anchor. No confluence hypothesis is needed for the existence of these explicit reductions; uniqueness of the mathematical NF uses the separate confluence result.

Finite executable checks: growing word, two-state toggle, and recursively defined binary increment, each run through the actual recurrence and checked against independent direct program evaluation. The binary example uses a non-normal recursive source program but a normal compiled code and normal chain outputs. These finite checks are not a proof of the compiler theorem.

Remaining Lean obligations: correctness/normality/effectiveness of the general SK compiler; quotation/encoding adequacy for the compiler-computability witness. Existence of trajectories and conditional top-level assembly are now proved by `environmentStates_step` and `uniform_exact_of_code_compiler`. The general confluence theorem is still not proved in the project. No `sorry` or custom axiom hides these obligations.

## References for standard ingredients

- Cornell CS4110 notes, bracket abstraction and SK simulation: https://www.cs.cornell.edu/courses/cs4110/2025fa/lectures/lecture23.pdf
- Aho, Church-Rosser and normal-form uniqueness: https://www.cs.columbia.edu/~aho/cs3261/Lectures/L24-Lambda_Calculus_II.html
- Existing formalization of bracket abstraction (different proof assistant): https://twelf.org/wiki/bracket-abstraction/
