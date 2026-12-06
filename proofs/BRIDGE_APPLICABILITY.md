# Coherent bridges: compression of applicability mappings

2026-12-06. Companion to [coherence universality](README.md). Written mathematical arguments, not Lean-verified or a claim of empirical learning superiority.

## 1. Connection to actual Agent S+

Agent S reduces q=(B,A) to C(q)=NF(B A), with natural successor S(q)=(C(q),B) when registered and budget-admissible. The S bridge maps canonical RESULT TERMS to categorical internal activation distributions, and ordered pairs to sensory embeddings. A target addresses a bank/pair or controller/pair. A controller address can override the natural successor; bank activations can replace or pool active chains. Feedback can reactivate vacant slots. These mechanisms do not rewrite the natural coherent successor.

The S+ lambda bridge wraps two frozen coverings of one source structure. The banks are materialized separately; its controller is evolved and the wrapper evaluates with learning off. Its dense routing table includes every registered controller term and every target address.

Sources: [S model](../static_agent_training/experimental/agent_s.py), [S bridge](../static_agent_training/experimental/agent_s_bridge.py), [native execution](../static_agent_training/native/evaluate_agent_s_bridge.cpp), [S+ lambda bridge](../docs/AGENT_S_PLUS_LAMBDA_COVER_BRIDGE.md).

## 2. Routing factorization

Let Q be N successful controller anchors and C(Q) contain k distinct result terms. Let T be M possible targets. A desired routing policy P:Q->Delta(T) factors through the result-term map, P(q)=rho(C(q)), if and only if

    C(q)=C(q') implies P(q)=P(q').

Necessity follows by substitution. Sufficiency follows by defining rho(c)=P(q) for any q yielding c, which is well-defined by the assumption.

Independent pair-indexed routing has NM logits versus kM for used results, or N(M-1) versus k(M-1) probability degrees of freedom. Native allocation is uM for u registered terms, which may exceed k. For L distinguishable row choices the corresponding mapping spaces have sizes L^N and L^k. Thus this is a conditional factorization theorem, not a claim that every desired policy admits such tying.

Equal results can have different coherent successors: (c,B) and (c,B') need not coincide. Hence distinct contexts can share a routing meaning without collapsing their continuation.

## 3. Binary normal-form packet construction

Lemma: for every total computable binary operation f on a finite effectively encoded alphabet V, there are distinct closed full beta-normal terms U(s), s in V, with

    NF(U(s) U(p)) = U(f(s,p)).

Choose an injective closed normal encoding e(s), and a closed lambda program F such that F e(s) e(p) ->* e(f(s,p)) by lambda representability. Use the normal-form quotation from README.md: for fresh a, translate E_a(x)=x, E_a(lambda x.M)=lambda x.E_a(M), E_a(M N)=a E_a(M) E_a(N). Set Q=lambda a.E_a(F), I=lambda z.z. Q is closed and normal, and Q I ->* F.

Define

    H = lambda k q t r s x. x k q (q I s t)
    U(s) = lambda x. x H Q e(s).

H and U(s) are closed and full beta-normal. The parameter r is unused; the predecessor data t is used. By capture-avoiding reduction,

    U(s) U(p)
    -> U(p) H Q e(s)
    -> H H Q e(p) Q e(s)
    ->* lambda x. x H Q (Q I e(s) e(p))
    ->* lambda x. x H Q (F e(s) e(p))
    ->* U(f(s,p)).

The last term is normal, unique by confluence. The data fields make the packets distinct. QED.

There is an explicit schedule adding 8+a(F) contractions per simulated transition, where a(F) counts original application nodes: seven wrapper contractions, one quotation abstraction contraction, and one identity contraction per original application. This is a logical beta-step overhead relative to the chosen original reduction schedule, not a wall-clock, term-size or stochastic-strategy bound.

## 4. A coherent cycle with quadratic context sharing

Theorem: for every k>=2 there is a coherent repertoire of k distinct closed beta-normal terms and k^2 distinct ordered pairs, all visited by one coherent cycle. Exactly k result terms occur, each k times per period.

Proof: the complete directed graph on k vertices, including self-loops, is strongly connected with equal in/out degree k. It therefore has an Euler circuit visiting all k^2 directed edges exactly once. Write its cyclic vertex sequence v_i, with indices modulo k^2. Define f(v_(i+1),v_i)=v_(i+2). Each ordered edge occurs exactly once, so f is well-defined and computable. Apply the binary packet lemma. The coherent successor of (U(v_(i+1)),U(v_i)) is (U(v_(i+2)),U(v_(i+1))), the next edge. Thus all k^2 pairs occur exactly once per period. Each result occurs k times. QED.

For k=2 use f(s,p)=1-p:

    (0,0) -> (1,0) -> (1,1) -> (0,1) -> (0,0).

Result sequence: 1,1,0,0,... . These can route to Left,Left,Right,Right,... using two rows for four pair contexts. For a concrete program use Boolean codes T=lambda a b.a, F0=lambda a b.b, and F=lambda s p. p F0 T in the lemma.

The k^2 contexts have only k routing rows. For a matched target set M this is a k-fold routing-table gain. The explicitly materialized input table still has k^2(d+1) logits for d sensory bits. Because native controller addresses are included in M, M>=k^2; with fixed inherited target count, routing allocations are Theta(k^3) instead of Theta(k^4). This is not a quadratic reduction in total network memory, nor a proof that term syntax stays small. The Euler circuit can be generated algorithmically from k; its binary law is encoded into the packets rather than supplied as a separately selectable successor.

The graph construction was computationally checked for k=2 through 32 by enumerating Euler circuits and their pair transitions. That check is not a beta-reduction test or a native runtime test.

## 5. A finite environment family with indefinitely many sequences

Consider the k^2 phases of the cycle as physical states. At each phase i, let a nonempty action set A_c depend only on result c=v_(i+2). Every allowed action advances to the next phase. The environment can be stochastic in its choice of action while the applicability-phase successor remains deterministic.

If reusable specialists faithfully realize these actions and the routing distribution at c has support exactly A_c, the ideal bridge generates precisely the allowed action sequences from the initial phase: induction uses the correct support at each phase and the coherent successor. Each allowed finite sequence has positive probability if all allowed actions have positive probability. The same k rows describe applicability at arbitrarily many visits. If every A_c has m>=2 choices then there are exactly m^n distinct action sequences of length n from the initial phase, represented by one fixed network. No new routing mappings or lambda terms are needed as n grows.

This is a restricted environment family, not every finite transition system. It demonstrates compression of the space of permissible sequences, not compression of each arbitrary realized sequence (which may require n log2(m) bits). It also does not establish that the network is the smallest possible representation, or that arbitrary environments have result-factorable applicability.

For finite-logit softmax, exact support restrictions on a proper subset of targets are generally unavailable mathematically. A masked or ideal zero-support mapping is an additional assumption. Alternatively one can approximate the target policy for a finite horizon: if the conditional probability of an incorrect routing choice at each correct prefix is at most epsilon, the union bound gives probability at most n epsilon of any incorrect choice in n rounds. This does not guarantee exact correctness over an unbounded horizon. Moreover the actual target alphabet includes internal redirects and specialist anchors; faithful emissions, no disruptive redirects/refills, and sufficient reduction budgets must be established separately. The native finite resource limits are not removed by the theorem.

## 6. What remains open

The new proven result is that a fixed coherent law can support quadratically many distinguishable pair contexts using linearly many result identities, with an exact routing-factorization criterion. Combined with compositional reuse, a fixed ideal network can cover exponentially many sequences for the specified periodic environment family. This extends the single-chain counting result without claiming arbitrary physical universality, exact native routing, or an unconditional learning advantage.

Future work: identify nontrivial real environments whose applicability policies admit shared result terms; compare matched pair-indexed and result-indexed routing; quantify lambda packet size and native budget overhead; establish exact-support or calibrated applicability criteria; prove a wider finite-network realization theorem with explicit input/feedback semantics. No runtime code changed.
