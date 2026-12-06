# Coherent bridge context, exact sharing and its limits

2026-12-06. Companion to [BRIDGE_APPLICABILITY.md](BRIDGE_APPLICABILITY.md). Written mathematical proofs for uninterrupted natural coherent traversal; not a claim of learning performance or a native test.

## 1. Two-result synchronization

For q=(B,A), define c=C(q)=NF(B A) and S(q)=(c,B), where the normal form exists. Consider two chains with the same next two result terms c,e. After those two reductions both have pair (e,c), regardless of their preceding pairs. By normal-form uniqueness, all subsequent natural successors and result terms agree wherever they exist. The result-term routing rows therefore also agree.

A shared single result c does not force this: the successor pairs (c,B) and (c,B') can differ. This is a contextual memory mechanism with an exact synchronization condition. It concerns mathematical successors, not the entire native execution state. Distinct remaining budgets, specialist states, feedback, sampled self/controller redirects, and later reactivations can change observed trajectories; identical pairs need not imply identical full-network runtime.

## 2. Exact criterion for one result identity per applicability distribution

Let V be a finite set of distinct desired routing distributions over a fixed target alphabet. Let L be a family of one-sided infinite sequences of symbols in V, interpreted as desired applicability-distribution streams along uninterrupted controller chains. The first two symbols are supplied as seed terms, and the subsequent symbols are the emitted results. This convention does not assert emission of the two initial symbols.

Theorem: there is an abstract coherent representation of all streams in L with a single distinct closed normal-form term U(v) per symbol v, and a fixed result readout rho(U(v))=v, if and only if every ordered adjacent symbol pair has at most one next symbol across all occurrences in L. Equivalently, any two occurrences of the same consecutive pair must have identical future symbol tails.

Necessity: if v,w appear consecutively, their representations are the same ordered pair (U(w),U(v)) at each occurrence. The normal form of their application is unique, so the following symbol is unique. Induction yields equality of entire future tails.

Sufficiency: define a binary operation f(w,v) to be the uniquely required following symbol wherever such a pair occurs. Complete the finite table arbitrarily elsewhere. This is a total computable operation on a finite alphabet. Apply the binary normal-form packet lemma in BRIDGE_APPLICABILITY.md to obtain NF(U(w) U(v))=U(f(w,v)) with distinct closed normal terms. Choose the first two terms of each stream as its seed. Induction gives every subsequent symbol. Use the fixed readout mapping each packet to its prescribed distribution. QED.

This is an existence theorem over unrestricted lambda syntax, not a statement about discovery under term-size and reduction caps. It does not require exact physical routing: distributions are specified objects, and actual native activation is sampled. If the prescribed distribution has exact zero support, finite-logit softmax cannot in general express it exactly.

## 3. Necessary number of representational distinctions

Allow several term identities to carry the same routing distribution. For each symbol v, let m_v be the number of distinct terms mapped to v. Let D_(v,w) be the number of distinct future symbol tails following occurrences of consecutive output symbols v,w in a target family. Count only successful natural continuation streams.

Then

    D_(v,w) <= m_v m_w.

Proof: after the two outputs the current pair is (term_for_w,term_for_v). There are at most m_w*m_v possible pairs, each of which determines at most one future routing-distribution stream. Distinct tails must therefore use distinct pairs. QED.

In particular, m_v >= ceil(sqrt(D_(v,v))). Also the number of distinguishable future tails across all pair contexts is at most (sum_v m_v)^2. These are necessary lower bounds on identity multiplicities, not sufficient conditions for a globally consistent assignment of terms.

Example: the periodic distribution stream L,L,L,R,L,L,L,R,... cannot use one term for L and one for R, because L,L is followed by both L and R. At least two distinct L terms are necessary. Two L terms and one R term suffice: use the cycle L1,L2,L1,R, whose four adjacent ordered pairs are distinct, define f from that cycle, and apply the binary packet construction. Both L1 and L2 may map to numerically identical routing distributions, but the current implementation allocates distinct result rows for distinct term identities. Thus exact sharing across all L contexts is incompatible with this desired uninterrupted dynamics.

## 4. Exact cost of inappropriate routing sharing

Fix any finite set of contexts q, a desired target probability distribution P_q for each, and positive context weights w_q summing to one. Let C(q) be the actual normal-form result identity. Consider fitting one categorical routing distribution rho_c per result, using expected excess log loss relative to independently optimized context rows:

    L(rho) = sum_q w_q KL(P_q || rho_(C(q))).

For each used result c, put W_c=sum_(q:C(q)=c) w_q and

    Pbar_c = (1/W_c) sum_(q:C(q)=c) w_q P_q.

For arbitrary distributions with the usual KL conventions, the exact decomposition is

    L(rho) = sum_q w_q KL(P_q || Pbar_(C(q)))
             + sum_c W_c KL(Pbar_c || rho_c).

Proof: expand log(P_q(t)/rho_c(t)) into log(P_q(t)/Pbar_c(t)) plus log(Pbar_c(t)/rho_c(t)) and sum with the weights, using the definition of Pbar. Nonnegativity of KL establishes the minimum at rho_c=Pbar_c. Terms with zero mixture mass contribute zero; if rho omits positive mixture mass the corresponding loss is infinite. QED.

Thus the best possible tied-row excess log loss equals the weighted within-result divergence from the mixture. Equivalently, if Q is the random context and T a target drawn from P_Q, it is the conditional mutual information I(T;Q|C). It is zero precisely when all positive-weight contexts sharing a result have identical target distributions.

Example: two equally weighted contexts sharing a result require deterministically opposite specialists. The optimum shared row chooses each with probability 1/2, incurs log(2) nats of excess log loss, and can achieve at most 1/2 correct target selection under those equal weights. A split into two result identities could remove this incompatibility if structurally realizable.

For strictly positive mixture probabilities the optimum is attainable by finite logits; otherwise softmax can approach it but not exactly attain the boundary in the mathematical model. This is an oracle characterization of representational capacity under a specified target-distribution objective. S+ currently evolves bridge routing from task success; it does not observe P_q labels or optimize this KL objective directly. No empirical or evolutionary learning bound follows from the identity.

## 5. Research implication

Coherence can preserve distinct pair contexts while forcing reuse of result semantics, but useful reuse is conditional: shared result terms must support compatible desired routing distributions. The synchronization theorem constrains which applicability streams can have maximal sharing. The multiplicity bound measures when additional term identities are unavoidable. The KL identity quantifies the cost of incorrect sharing, independent of the algorithm used to fit the rows.

Together with the earlier k^2 cycle construction, these give upper and lower bounds rather than an unconditional advantage. A concrete experiment can compare result-indexed against pair-indexed routing with identical structures, measure conditional context conflicts and the empirical frequency of useful term collisions. Estimating target distributions requires an independent definition of appropriate activation, rather than treating the current policy's sampled actions as ground truth.

No native code changed, no Lean verification or training run performed.
