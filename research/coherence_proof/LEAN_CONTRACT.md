# Lean formalization contract: coherent-chain realization

> Construction update: see [EXACT_CONSTRUCTION.md](EXACT_CONSTRUCTION.md). A normal-form SK-code packet gives a constructive exact-step simulation argument. The execution kernel is Lean-verified; general compiler correctness and compiler-effectiveness obligations are not yet end-to-end verified in Lean. The specification below is retained as the original target.


Status: proposed mathematical specification, 2026-12-03. The equations and type signatures below are specification pseudocode, NOT compiled Lean. The central existence statement is OPEN. No theorem may be discharged by declaring the same existence statement as an axiom or by using `sorry` and then reporting completion.

## 1. Separate three claims

LAYER A — mathematical coherence: precise lambda syntax, reduction and admissible chains. No environmental interpretation is involved.

LAYER B — realization: there exist an initial pair and a restricted representation that model a specified transformation system or trajectory. This is the open target.

LAYER C — discovery/physics: an agent learns a representation, or a represented task is physically possible. Neither follows merely from A or B. Quantum theory and constructor theory supply separately stated physical semantics; they are not axioms proving the lambda construction universal.

The minimum first target is classical computable trajectory realization. A full operational branching/quantum realization is a distinct stronger interface, not interchangeable wording.

## 2. Lambda objects: no opaque successor oracle

Use finite De Bruijn syntax:

    Term := Var(index:Nat) | Lam(body:Term) | App(fn:Term,arg:Term).

Define WellScoped(depth,t) recursively: Var(i) requires i<depth; Lam increases depth by one; App requires both children scoped at the same depth. Closed(t) means WellScoped(0,t). Define ClosedTerm as a term together with its closedness proof.

Define capture-avoiding lifting and substitution with explicit binder-depth conventions. Beta(t,u) is the ONE-STEP FULL CONTEXTUAL closure of

    App(Lam(body),arg) -> substituteTop(arg,body),

including reductions under Lam and in either application child. BetaStar is its reflexive transitive closure. Normal(u) means there exists no v with Beta(u,v). Define

    NormalizesTo(t,u) := BetaStar(t,u) AND Normal(u).

Do not replace full normal form by weak-head normal form. Canonical De Bruijn syntax removes alpha-renaming ambiguity. Prove closedness preservation, confluence and uniqueness of a normal form, or explicitly import theorems for EXACTLY this reduction relation from an audited formalization.

The repository's finite random reduction engine is not a decision procedure for NormalizesTo: timeout gives no proof that a normal form does not exist. Engine correspondence is a separate refinement theorem.

## 3. Coherence is a relation before it is a function

    Pair := { functionTerm : ClosedTerm, argumentTerm : ClosedTerm }.

Define

    CoherentStep(q,r) :=
      r.argumentTerm = q.functionTerm AND
      NormalizesTo(App(q.functionTerm,q.argumentTerm), r.functionTerm).

This is exactly (B,A)->(NF(B A),B), including application orientation. Prove that CoherentStep is right-unique: two successors of the same pair are equal. Do not assume every pair has a successor.

An infinite coherent chain is

    Chain := { q : Nat -> Pair // forall n, CoherentStep(q n,q(n+1)) }.

A finite chain is a length-indexed vector with this relation at each adjacent index. Do not use an arbitrary `next : Pair -> Pair` whose behavior was never tied back to NormalizesTo. Work relationally so nontermination is represented by lack of a successor, not an invented terminal term.

## 4. Environmental transformations: proposed initial domain

    Word := finite lists of bits.

Fix one explicit effective programming language with a deterministic evaluation relation Eval(p,x,y) on finite program codes p and words x,y. It must have an independent operational definition. Prove evaluation functionality. Define

    TotalProgram(p) := forall x, exists y, Eval(p,x,y).

Programs are syntactic data; totality is a proposition supplied by the theorem's premise, not something the compiler must decide. Choose a conventional universal machine/register-machine formalization when porting this contract; freeze its encoding before proving the compiler.

An environment trajectory for p and x0 is

    Trajectory(p,x0,x) := x(0)=x0 AND forall n, Eval(p,x(n),x(n+1)).

Functionality plus totality gives existence and uniqueness of x. This defines a closed deterministic evolution. To describe a prescribed sequence of different transformations, include time, action labels and an effective action-generating rule in the encoded state. This does not describe arbitrary fresh external inputs or every counterfactual branch simultaneously.

“Comprehensible” is provisionally identified with this effective finite-description class. That is a modeling choice, not a theorem about all physically possible processes.

## 5. The representation must be defined syntactically

Fix a canonical bit-list-to-closed-normal-term encoding Enc. For concreteness a Scott-style encoding can use:

    nil = lambda n. lambda c. n,
    cons(b,tail) = lambda n. lambda c. c bit_b tail,
    bit_0 = lambda u. lambda v. u,
    bit_1 = lambda u. lambda v. v.

Generate the corresponding well-scoped De Bruijn ASTs, not raw named substitutions. Prove Enc(w) is closed and normal, Enc is injective, and a syntactic parser Parse satisfies Parse(Enc(w))=Some(w).

Fix ONE finite AST path rho independent of the program, initial state and time. Let SubtermAt be purely syntactic traversal with failure on invalid paths. Define

    Read_rho(q) := Parse(SubtermAt(q.functionTerm,rho)).

Read is an Option Word. It never beta-reduces or runs the environment program. The exact path is a witness that a construction must supply once for the entire environment class. Keeping rho fixed is a deliberately strong, non-vacuous representation requirement; it is not the current agent's learned sensory embedding.

A different readout class requires a NEW named conjecture and an explicit comparison. Do not prove a version with arbitrary computable decoding and present it as this one.

## 6. Main statement: uniform exact-step realization

Let C be a total computable compiler from program code and an initial word to a pair of finite closed terms. Its computability must refer to the same independently defined effective machine model (with fixed effective encodings of Pair); existence of a mere set-theoretic function is insufficient.

The target statement is:

    exists rho, exists C,
      TotalComputable(C) AND
      forall p, TotalProgram(p) ->
      forall x0,
        exists q : Nat -> Pair, exists x : Nat -> Word,
          q(0) = C(p,x0) AND
          Trajectory(p,x0,x) AND
          (forall n, CoherentStep(q(n),q(n+1))) AND
          (forall n, Read_rho(q(n)) = Some(x(n))).

Quantifier order matters. Enc/Parse and the machine semantics are fixed before this statement. rho and C must be common to ALL programs and initial states. The chain may depend on p,x0, but every edge is constrained by beta normalization and right-uniqueness. C receives only p and x0, not a supplied infinite trajectory or an oracle.

This statement entails all required applications normalize; that is part of what must be proved, not a global assumption that all lambda applications terminate. It includes n=0, so initialization must already expose x0 in the agreed field.

A computability premise on C does not imply an efficiency bound. A finite compiled term cannot simply contain an arbitrary infinite output trace. A proof that C exists must give a construction or a separately justified effective existence argument.

## 7. Exact versus macro-step variants

The main statement requires one CoherentStep per environmental transition. If the construction requires multiple steps, define a separately named MacroRealization with a fixed syntactic event marker and an increasing event index tau enumerating ALL marked anchors. Require tau(0)=0, every gap finite, and Read(q(tau(n)))=Some(x(n)). Specify the marker's syntax; it cannot calculate desired outputs to select a subsequence after the fact.

Prove ExactRealization implies the macro version if using a marker that accepts every anchor. Do not assume the converse. A bounded-overhead version additionally quantifies a stated gap bound and proves it.

## 8. What counts as completion in Lean

Suggested modules:

1. Syntax: scoped terms, substitution, closed pairs.
2. Reduction: Beta/BetaStar, normalization and imported/proved confluence.
3. Coherence: CoherentStep, right-uniqueness, finite/infinite chains.
4. Environment: chosen machine syntax, evaluation, functionality and totality.
5. Representation: Enc/Parse, fixed structural readout, computability encodings.
6. Realization: exact and macro predicates and carefully scoped implications.
7. Construction: explicit compiler, reachable-pair invariant, normalization and readout proofs — THIS is the unresolved central module.
8. FiniteBoundary: no fixed finite repertoire can realize every unbounded distinct-state trajectory through a time-independent readout.

Statements of predicates are not proofs of realization. Generic composition lemmas must not substitute for Construction. List imported axioms and audit dependencies. Distinguish Lean kernel verification from consistency of chosen physical premises. Current Python checks are illustrative witnesses, not Lean proofs.

## 9. Physical extension contracts, kept separate

A quantum version requires fixed finite-dimensional input/output systems, effective channel/instrument descriptions, an action/input interface, an operational error metric, a finite horizon, and a uniform tolerance parameter. Modeling a channel description differs from sampling an actual outcome or executing a physical quantum transformation. The fixed one-successor chain does not automatically implement an input-responsive process.

A constructor-theoretic version requires substrates, attributes, tasks, admissible serial/parallel composition, and a separately justified possibility predicate. A task specification is not an implementation. Defining Possible(task) to mean “there exists a coherent representation” would assume the very connection being researched. Constructor-theoretic possibility must be grounded independently in a subsidiary physical theory and its accuracy/repeatability conditions.

Do not introduce an opaque `Physics` interface with axioms asserting that all its tasks have coherent representations, and then label a downstream theorem a proof of universality.

## 10. Open decisions and proof obligations

The following choices are explicit proposals rather than silently settled facts:

- computable finite-description processes as the initial meaning of comprehensible;
- full beta normalization and exact-step trajectory realization as the primary claim;
- the Scott-style bit-list encoding and fixed syntactic field as the non-simulating readout class;
- a particular independently defined universal machine encoding, still to be selected for the Lean implementation;
- a distinct later interactive/physical-process formulation.

The largest unresolved mathematical question is whether ANY compiler meets the fixed-field exact-step specification for this recurrence. The contract does not assert the answer is yes. A refutation would be valuable and must not be hidden by changing the decoder, allowing extra steps or adding action-conditioned successors without naming the changed statement.
