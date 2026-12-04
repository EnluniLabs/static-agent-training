# Uniform coherent-chain universality

> Construction update: see [EXACT_CONSTRUCTION.md](EXACT_CONSTRUCTION.md). A normal-form SK-code packet gives a constructive exact-step simulation argument. The execution kernel is Lean-verified; general compiler correctness and compiler-effectiveness obligations are not yet end-to-end verified in Lean. The specification below is retained as the original target.


Date: 2026-12-03.
Status: **formalized conjecture, not a proved theorem**. This is the proposed stronger research target. No architecture, normalization rule or learning algorithm is changed.

## 1. Intended claim

Every environmental transformation sequence computable from a finite description can be represented by a coherent lambda-pair chain. The initial pair must be constructible from that description, and the evolving chain must carry the represented state. A separate interpreter must not generate the trajectory while ignoring the chain.

“Computable” is a proposed precise meaning of “comprehensible”; it is not an assertion that all conceivable physical processes are computable.

## 2. Formal objects

Let W={0,1}* be the finite binary words. Environmental states and transformation labels have fixed effective finite encodings in W. Let p be a finite program describing a deterministic transition function

    F_p : W -> W.

The primary conjecture quantifies over programs p for which F_p is total. Define the physical trajectory from x_0 by x_n=F_p^n(x_0). Time, memory, the current physical action label, or an action-generating program may be included in x when the intended process needs them. Transition labels must be included explicitly if the claim is about the transformation trace and not merely its resulting states.

Let Lambda_0 be the closed untyped lambda terms, canonically represented modulo alpha equivalence. Define the partial coherent successor on ordered pairs:

    Q = Lambda_0 x Lambda_0,
    S(B,A) = (NF(B A), B).

NF denotes the full beta normal form, when it exists. A mathematical coherent chain is q_n=S^n(q_0), defined only while each required normal form exists. A missing finite-budget implementation edge is not proof that the mathematical successor is undefined.

## 3. Fix the representational contract before proving universality

We seek ONE total computable compiler

    C : ProgramCode x W -> Q,

and ONE fixed structural readout D, chosen before p and x_0. Compiler output must be a finite pair of closed terms. C may contain p as finite executable code; it may not consult an oracle or an infinite future trajectory. C need not decide which programs compute total functions.

To prevent a vacuous decoder, use the following explicit proposed representation class:

1. Fix an injective finite syntax encoding enc:W -> Lambda_0. Its images are closed normal-form data terms with a decidable grammar and a purely structural inverse. For example, use a fixed Scott encoding of bit lists.
2. Fix a finite AST path rho in the first component B of q=(B,A), independent of p, x_0 and n.
3. D(B,A)=x exactly when the subterm at path rho is enc(x). If the path/data is absent, D is undefined.
4. Reading D traverses syntax and parses data only; it does not beta-reduce, execute p, simulate F_p, or use the step number to calculate x.

The particular enc and rho are witnesses to be supplied by a constructive proof, but must be fixed uniformly for the entire class, not chosen per environment. They are a proposed strong formalization of “models”, not a feature already implemented by the agents.

An equivalent implementation could use a fixed syntactic record field rather than an AST path, provided the extraction grammar is defined first and carries the same no-execution restriction. General-purpose computable decoding alone is deliberately NOT the primary target: it could simulate the environment from a program and a counter.

## 4. Primary conjecture U_exact: exact-step uniform universality

There exist enc, rho, a compiler C and its structural readout D as above such that

    for every program p computing a total F_p:W->W,
    for every x_0 in W,
    for every n in N:

        q_0 = C(p,x_0),
        q_n = S^n(q_0) is defined,
        D(q_n) = F_p^n(x_0).

Equivalently, one coherent successor represents one environmental transition, and the structural readout gives the entire encoded environmental state at EVERY step.

Quantifier order is essential:

    exists (enc,rho,C,D), forall p, forall x_0, forall n.

The recurrence S is fixed in advance; it is not among the quantities a proof may redesign. No learned table may choose its successor differently for different emitted actions. The initial terms may depend on p and x_0; the successor law and readout do not.

The theorem would concern existence and effective construction of coherent representations. It would not assert that the current evolutionary algorithm finds C(p,x_0), that existing sensory embeddings implement D, or that compiled chains are small or efficient.

## 5. Clearly weaker alternative U_macro: observed-step universality

If U_exact is false or unavailable, a different conjecture permits internal computation between represented physical steps. Fix enc/rho/D as above and a syntactically decidable event marker M on pair terms, all uniform across environments. The compiler must produce an infinite coherent chain with an infinite sequence of event indices

    tau(0)=0 < tau(1) < tau(2) < ...,

where tau enumerates ALL marked anchors in that chain, and

    D(q_tau(n)) = F_p^n(x_0).

Intermediate unmarked anchors are computational states, not extra physical steps. Event detection cannot execute p, calculate desired states or pick a favorable subsequence retrospectively. Every interval between successive events must be finite. A claim of bounded slowdown must separately supply a bound; none is assumed here.

U_exact implies this event-sampled version by marking every anchor. The converse is not established. A macro-step construction MUST NOT be reported as a proof of U_exact. Neither version permits hiding environmental simulation in the readout; simulation must occur through the actual repeated S rule.

## 6. Why the computable-sequence formulation is covered

Let g:N->W be any total computable prescribed sequence. The augmented environment has states (n,g(n)) and transition

    F(n,z)=(n+1,g(n+1)).

This is a total computable transition on valid encoded states; extend it by a specified default rule on malformed words to obtain a total function on W. Start at (0,g(0)). If U_exact holds, its structural readout produces (n,g(n)) at every successor step; a fixed record projection extracts g(n).

Thus U_exact would imply representation of every computable prescribed sequence, including encoded transformation labels when those are included in g. This reduction does NOT prove U_exact: the missing ingredient is its compiler/representation construction for the recurrence S.

## 7. What this does not claim about branching environments

An environment with actions T_a has many possible trajectories. A prescribed computable policy pi can be included in the augmented state, reducing the resulting one trajectory to F_p. This is covered by the conjecture.

A single autonomous deterministic chain cannot choose among arbitrary fresh external action inputs that were not encoded in its initial condition. Universal simulation of INTERACTIVE branching processes would require a separately specified input mechanism or a family of chains. Do not confuse realization of every prescribed computable trajectory with one chain simultaneously representing all counterfactual action branches.

## 8. Necessary boundary: fixed finite repertoires are insufficient

Proposition. U_exact cannot hold if the allowed repertoire has a fixed finite N anchors and D is a time-independent function of the current anchor. Likewise U_macro cannot represent all trajectories with such a finite repertoire and a fixed event marker.

Proof. Deterministic traversal of a finite repertoire either terminates or eventually repeats a pair, after which its anchor sequence is periodic. In the exact case a fixed D gives an eventually periodic state sequence. In the macro case, if infinitely many events occur on the eventual cycle, the marked-anchor subsequence and its decoded states are eventually periodic as well. Consider F(x)=x+1 on canonical binary natural-number encodings (with a total extension on other words): its trajectory visits infinitely many distinct states and is not eventually periodic. Contradiction. QED.

Therefore a universality theorem must permit unbounded term/repertoire growth or supply an explicit bounded-horizon/resource-qualified version. The current finite developed agents are not claimed to instantiate an unbounded universality construction.

## 9. Constructive proof obligations

A successful proof must provide all of:

1. Concrete enc and rho (and a marker if using U_macro), with an unambiguous structural decoder.
2. Explicit finite closed lambda terms C(p,x), built effectively from arbitrary p and x.
3. A representation invariant describing reachable pair shapes, stored state and machine/program data.
4. A beta-reduction derivation showing that applying B_n to A_n, followed by full normalization, creates exactly the next required pair shape.
5. A proof that every required application has a finite full normal form for every total F_p and valid initial state. Merely exhibiting a head-normal form or weak-head closure is insufficient.
6. Initialization and induction establishing the invariant for every finite n.
7. Verification that no decoder, uncharged external transition table or extra scheduler is carrying out the simulation.
8. An honest accounting of any intermediate structural steps and resource growth; no unproved efficiency guarantee.

Lambda-calculus computational universality alone does not discharge items 3-5. Here the application arguments are coupled by the exact second-order recurrence and each step must yield a full normal form. Embedding an ordinary interpreter in a term does not automatically satisfy that discipline.

## 10. Refutation and weaker outcomes

A refutation of U_exact must find an invariant of ALL S-trajectories incompatible with some total computable environment under the specified readout class, or otherwise show no uniform compiler/readout witnesses can meet the quantifiers. Failure of finite evolution, a normalization timeout or one poor encoding is not a refutation.

A proof for finite-state environments alone, a proof permitting a decoder that simulates p, or a macro-step simulation is a different result and must be named accordingly. Finite examples and tests can catch construction errors but cannot prove the quantified existence statement.

## 11. Current status

The target is now explicit. U_exact and U_macro remain OPEN here. The previous two-term determination, beta-equivalent-seed synchronization and finite-repertoire results do not prove them. No claim of universality, unique necessity, learning convergence or physical explanatory adequacy has been added to the historical agents.
