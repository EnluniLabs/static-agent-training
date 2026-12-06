# Comparative continuation laws: structural context and generalization

2026-12-06. Companion to [BRIDGE_APPLICABILITY.md](BRIDGE_APPLICABILITY.md), [BRIDGE_CONTEXT_AND_SHARING.md](BRIDGE_CONTEXT_AND_SHARING.md), and [BRIDGE_SAMPLE_COMPLEXITY.md](BRIDGE_SAMPLE_COMPLEXITY.md). Written proofs, not Lean-verified or native experiments.

## 1. Matched comparison

Compare uninterrupted natural trajectories of closed beta-normal terms under:

* Coherence: T_(i+1)=NF(T_i T_(i-1)).
* Fixed anchor: T_(i+1)=NF(T_i A), with one immutable closed anchor A for the entire trajectory (the initial earlier term).
* Self-application: T_(i+1)=NF(T_i T_i).

Each has a fixed result readout rho(T) into an alphabet of routing distributions. Count distinct emitted term identities, not syntax nodes, beta contractions, or all storage. The anchor can be one of the emitted terms or an additional term. Compare single uninterrupted trajectories with no input-driven reactivation, routing overrides, time-indexed external decoding, adaptive anchors, or external state. The readout and target alphabet are held fixed during a trajectory. As usual, all required normal forms must exist. These restrictions isolate the continuation law rather than every possible architecture built with it.

## 2. Exact classes at one term per meaning

Let V be a finite alphabet of k distinct prescribed readout values. A family of infinite symbol streams has a coherent representation using one term per symbol iff each observed adjacent symbol pair has a unique following symbol across the family (proved in BRIDGE_CONTEXT_AND_SHARING.md, with the first two symbols treated as seed terms).

For a fixed common anchor or self-application, the analogous condition is that each observed current symbol has a unique following symbol. Necessity: NF(U(v) A) or NF(U(v) U(v)) has at most one normal form. Sufficiency: complete the observed first-order function g:V->V arbitrarily on unobserved inputs. Apply the binary packet lemma in BRIDGE_APPLICABILITY.md with f(s,p)=g(s); choose a common anchor U(a) for any a in V, or self-apply. Seed with the first symbol and induction gives the remaining symbols. The initial first symbol is counted as seed, not an emitted reduction result. An anchor that varies between independent trajectories can distinguish such trajectories, but cannot alter the first-order condition within any individual trajectory.

Thus for a single stream at a fixed one-to-one term/readout representation, first-order continuation is a strict subset of coherent continuation. Any first-order transition table can be represented coherently; the stream L,L,R,R repeated cannot be represented by either first-order law with only one term for L and one for R.

This is an existence comparison across allowed term constructions, not a claim that a given fixed collection of lambda terms behaves identically under all laws.

## 3. Sharp separation for periodic streams

Theorem: if an infinite readout stream has least period P, every uninterrupted fixed-anchor or self-application realization requires at least P distinct emitted terms. Every coherent realization with K distinct emitted terms has P<=K^2. For each k>=2 there is a stream with k distinct readout values and least period P=k^2 that has a coherent realization with exactly k distinct emitted terms, whereas either first-order law needs exactly k^2.

Proof of first-order lower bound: within any block of P consecutive emitted terms, if the same term occurs twice at distance 0<d<P, the first-order natural successors are equal at all subsequent steps by induction and normal-form uniqueness. The readout tail is then d-periodic. For a purely P-periodic infinite stream this makes the whole stream d-periodic (translate any index by a sufficiently large multiple of P to reach that tail), contradicting minimality. So all P terms in the block are distinct.

Proof of coherent lower bound: after the first two emissions, the state is the ordered pair of consecutive emitted terms. There are at most K^2 pairs. If any repeats within P successive pair positions, the same argument implies a smaller period. Hence P<=K^2.

Upper bounds: for any purely periodic readout stream of period P, use P distinct phase terms U(i), i mod P. The binary packet lemma with f(i,j)=i+1 mod P produces that cycle under all three laws; assign each phase term its prescribed readout. For the sharp separation, choose the order-two de Bruijn cycle on k symbols from BRIDGE_APPLICABILITY.md. Every ordered adjacent pair occurs exactly once, so its least period is k^2 (a smaller period would repeat a pair). The binary operation defined by its next-symbol rule gives the coherent realization with k emitted terms. Since the readout has k distinct values, fewer cannot suffice. The first-order lower and upper bounds coincide at P=k^2. QED.

Corollary: coherent context memory permits exactly the maximal k-fold separation in emitted identity count for this family: k versus k^2. More generally the minimal identity count for any purely periodic stream lies between max(number of distinct readout values,ceil(sqrt(P))) and P under coherence, while the first-order minimum is P. The lower bound need not be attained for arbitrary streams.

The abstract result does not show that a coherent term has smaller syntax. The phase and binary laws are encoded in the normal-form packets, and native reduction/registration costs are separate. In a finite native runtime, budget exhaustion can stop even a mathematically periodic chain.

## 4. Matched statistical separation

Consider a phase environment with P=k^2 known phases following the above de Bruijn cycle, regardless of which allowed actions are chosen. Let the correct routing distribution at phase i be p_(v_i), with k distinct distributions, each occurring in k phases. The deterministic phase progression and the desired distributions are separate: the former is specified by the structural law; the latter are to be estimated.

Compare minimal coherent and first-order realizations of this same readout stream, with the same target alphabet, known phase alignment, and the same result-indexed empirical frequency learner (one independently fitted row per distinct emitted term). Hold structural identities fixed. Suppose b independent oracle target labels are collected per phase, independently across phases, exactly as in BRIDGE_SAMPLE_COMPLEXITY.md.

Write V_j=1-||p_j||^2. The average expected squared estimation errors are

    R_coherent = (1/(k^2*b)) sum_j V_j,
    R_first_order = (1/(k*b)) sum_j V_j.

Proof: coherence pools k*b draws per symbol; first-order continuation cannot reuse the same result term at two phases within the period and the minimal realization therefore has one independently fitted row per phase. Average the sample mean variance over the uniform phases. QED.

Thus for nonzero total variance the ratio is exactly k. With equal desired precision, the corresponding matched balanced row-sampling allocation can use k times fewer observations under the coherent realization (ignoring rounding and coverage issues). If the distributions are deterministic point masses both risks vanish after every row has been observed, but coherence requires only k distinct rows to be observed versus k^2 in the minimal first-order realization. For a held-out phase whose coherent result is already calibrated, that phase inherits the calibrated distribution directly; its distinct first-order result row has no observations. The last statement requires known phase/context alignment and unchanged true distributions, not learned sensory activation.

This separates the continuation laws for a concrete class of tasks rather than merely comparing arbitrary tying against untying on a fixed graph. The point is that the same result-indexed sharing rule and same readout stream force different minimum term counts under the different laws.

It is NOT an information-theoretic lower bound on every possible first-order learner on these environments. A first-order learner with an extra shared readout parameterization, access to the phase-to-symbol map, or another successful transfer mechanism can pool across its distinct term identities. All learners supplied the true grouping can exploit the k unknown distributions. The proven separation concerns sharing mediated exclusively by exact result identity, with independently fitted result rows. It compares row counts, not total native storage. In particular controller targets, input embeddings, AST sizes, and reduction costs can differ.

## 5. Limits and falsifiable prediction

General historical selection permitting the immediate predecessor contains coherence as a special case; there is no strict expressiveness advantage over that superclass. Its extra choices may allow independent encodings or adaptation, and a computable selector itself can store information. A fair comparison must count the selector and any additional state or parameter tying. Likewise a different lag rule can preserve context; the theorem does not establish uniqueness among all fixed recurrence laws.

Nor is there a universal statistical dominance claim: first-order readout streams already admit maximal sharing with first-order continuation. Without a structural prior and an environmental distribution there is no probability that coherence discovers useful collisions preferentially. The explicit family here establishes a sharp architectural advantage under a stated condition, and explains what environmental structure makes that advantage possible.

Prediction: with fixed, verified phase-aligned structures and result-only sharing, on the order-two periodic environment, coherent bridges should retain calibrated routing on unobserved phases more readily than matched first-order bridges. Test by holding out phases but exposing every readout symbol in training; compare direct oracle target fitting first, then task-reward-driven native learning. Use matched readout and target semantics, report context activation errors separately, and track resource bounds and any feedback/reactivation that breaks the uninterrupted-chain model. If an alternative adds explicit parameter tying or phase-state access, report that as a separate control. Test first-order environments as a negative control.

The native S+ controller has result-indexed routing and pair-indexed sensory embeddings, but its actual stochastic redirects, feedback and finite budgets are outside the uninterrupted theorem. The current reward-driven evolutionary training does not supply oracle target labels. No runtime code changed, no training or Lean verification performed.
