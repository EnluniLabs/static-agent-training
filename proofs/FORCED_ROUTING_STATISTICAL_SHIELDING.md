# Forced routing and statistical shielding against irrelevant feedback

2026-12-06. Companion to [LIFETIME_SHIELDING_MARGIN.md](LIFETIME_SHIELDING_MARGIN.md) and [SPLUS_COVER_TRANSFER.md](SPLUS_COVER_TRANSFER.md). The bridge may be forced to choose a bank even when no inherited explanation is adequate. We do not add an abstention detector or a negative correction mechanism. The question is when the current positive-support objective, if integrated into bank-local lifetime learning, limits damage.

## 1. Exact expected assignment contrast

Fix an immutable bank source, fixed regions, and its finite region-preserving permutation family G. For a tested event t, let p_ti be the sigmoid of source result logit i, and Y_tj be the measured bit. Condition on pre-feedback history H_t, including the actually selected result row p_t. Write mu_tj=E[Y_tj|H_t]. Selection must be predictable, or conditional means must be defined on the actual selected record; no iid assumption is needed for the contrast.

Put L=ln 2, a(p)=max(0,ln(2p)), b(p)=max(0,ln(2(1-p))), g(p)=a(p)-b(p). The native support is s(p,y)=b(p)+yg(p), so g takes values in [-L,L]. Let V_t be the support matrix and F_V(P)=sum_j V[P(j),j]. For any two admissible permutations P,Q,

    E[F_Vt(P)-F_Vt(Q)|H_t]
      = sum_j mu_tj [g(p_t,P(j))-g(p_t,Q(j))].

Proof: the b terms cancel because P,Q are bijections; take the conditional expectation of the remaining terms. Since both permutations preserve regions, the coefficient differences also sum to zero separately in each region. Thus subtracting any region-constant baseline mu_t,r from each mu_tj leaves the contrast unchanged. QED.

This identity isolates the association that drives a covering update. It does not depend on overall prediction accuracy. A nonzero total support score can contain no information about which covering is better.

## 2. Null feedback and approximate null feedback

Suppose for every actual feedback event credited to an inappropriate bank, the conditional means mu_tj are equal within each region. They may vary by region, result, time and history. This is a sufficient mathematical model of non-discriminating feedback, not the definition of every inappropriate explanation.

Then every expected assignment contrast is zero, even when the bank predicts highly unequal probabilities, and every pairwise accumulated score difference is a martingale. Coordinate independence is not needed. In particular, for any previously learned covering P0, incorrect activations of this kind do not systematically favor a different covering.

More generally, suppose for each region there is a predictable number mu_t,r with |mu_tj-mu_t,r|<=eta_t on all its coordinates. If m(P,Q) is the number of differing assignments, the exact contrast gives

    |E[F_Vt(P)-F_Vt(Q)|H_t]| <= 2 L m(P,Q) eta_t.

Proof: center mu by its region baseline, drop all equal assignments, and use |g(p)-g(q)|<=2L. Choose the midpoint of the maximum and minimum conditional mean in a region for the tightest uniform such eta_t, or take the maximum over regions. QED.

This bound permits adaptive routing and arbitrary dependence within an observation vector. Uniform marginal means alone without conditioning on selected results and prior history are insufficient.

A path-level alternative: for a block of l tested emissions, suppose its total conditional expected assignment contrast, given history before the block, is zero for every candidate pair. The block score differences then form a martingale even if individual steps favor competing coverings. For example, in one two-coordinate region, a block with source profiles (u,v) then (v,u), and identical conditional feedback means (x,y) at the two steps, has zero net expected contrast by the identity. This is cancellation of conflicting correspondences across a sequence, not a theorem that arbitrary coherent paths have this property. If blocks have length at most B and are predictably grouped or defined with a valid block conditional expectation, block increments are bounded in [-mBL,mBL]; concentration can be applied at block endpoints. Within-block changes still require separate control.

## 3. Finite-lifetime robustness under forced routing

Let U_0 be old evidence, P0 its strict optimum, and

    a = min_(P!=P0) [F_U0(P0)-F_U0(P)]/m(P0,P) > 0.

Count T tested feedback opportunities credited to this bank (including all-zero events if present). There may also be inactive opportunities with zero contribution. For a fixed competing P, write m=m(P0,P), X_t=F_Vt(P0)-F_Vt(P). Then X_t lies in [-mL,mL]. The conditional expected X_t is at least -2mL eta_t by section 2. Conditional Hoeffding's lemma and the exponential supermartingale maximal inequality give

    Pr(min_(1<=t<=T) sum_(u<=t)(X_u-E[X_u|H_u]) <= -m h)
       <= exp(-h^2/(2 T L^2)).

For clarity: the conditional range of X_t has length at most 2mL, so E[exp(-lambda(X_t-E X_t)/m)|H_t] <= exp(lambda^2 L^2/2). The product of the exponentials divided by this bound is a nonnegative supermartingale of initial value 1. At a downward crossing of -h its value is at least exp(lambda h-T lambda^2 L^2/2). Apply the maximal inequality and optimize lambda=h/(T L^2). This proof assumes the feedback sequence is defined through T opportunities, allowing zero increments if it ends earlier.

Union bound over |G|-1 competitors. With probability at least 1-delta, every prefix retains the old covering as unique raw-score optimum whenever

    a > 2 L sum_(t<=T) eta_t
          + L sqrt(2 T ln((|G|-1)/delta)).

If eta_t are random predictable bounds, this is a joint high-probability implication on the common concentration event, not a conditional probability given the inequality. If |G|=1 retention is trivial. A strict raw-score advantage over all alternatives also favors an unchanged incumbent under the native tie penalty in exact arithmetic. Numerical precision is not analyzed.

In the exact null model eta_t=0, the sufficient horizon scales as a^2/[2 L^2 ln((|G|-1)/delta)]. Specifically, for fixed T and a>0, the probability of a raw-score tie or defeat at any prefix is at most min(1,(|G|-1)exp(-a^2/(2TL^2))). Under arbitrary adversarial feedback, the deterministic sufficient horizon from LIFETIME_SHIELDING_MARGIN.md instead scales linearly as a/L. These are sufficient guarantees, not exact lifetimes or a claim about the typical native feedback distribution.

For a bank with calibrated feedback under a true covering, the prior positive-support identification theorem gives a positive expected score advantage whenever predictive profiles separate the alternatives. Hence informative compatible evidence can grow linearly in the number of separating events, while null feedback has no directional drift and bounded stochastic deviations scale as sqrt(T) at fixed confidence. This comparison requires that separation and calibration persist; it does not show that beta reduction itself causes null feedback when a structure is wrong.

## 4. Why positive-only support helps and what it cannot do

Each feedback contribution is bounded by L per matched coordinate irrespective of how confidently the source predicts. For ordinary negative log-likelihood minimization, the score difference between candidate permutations can grow with the magnitude of source logit differences. For a fixed finite source, NLL is also bounded by a source-dependent constant; it is not uniformly bounded across all finite sources. Positive support supplies the uniform bound used in section 3. NLL can also have zero expected assignment drift under region-constant feedback means, so cancellation is not exclusive to positive-only support. A comparison of actual adaptation accuracy and retention must measure both objectives under the same histories.

Zero drift is not exact indefinite shielding. Example: one two-coordinate region, p=(.9,.1), old P0=identity, and independent fair feedback bits in each event. The identity-minus-swap score increment is +2 ln(1.8) for (1,0), -2 ln(1.8) for (0,1), and zero otherwise. This is a lazy symmetric random walk. With indefinitely many iid events and finite initial margin, it eventually goes below zero almost surely (the nonzero increments form a recurrent symmetric simple random walk). This is a raw-score statement; numerical hysteresis in the actual solver is a separate consideration. Thus accidental support can accumulate even under a perfectly non-discriminating process. No claim of permanent protection follows from lack of drift.

Moreover, absence of a correct covering does not imply zero drift. Use the same source p=(.9,.1), but true conditional feedback means (.3,.7) on each event. Neither identity nor swap matches the true means. Nevertheless identity-minus-swap expected support is (.3-.7)*2 ln(1.8)<0. The wrong environment systematically favors the swap. Under iid sampling its cumulative advantage grows linearly by the strong law; any finite raw-score reserve is eventually defeated. Thus an inappropriate structure can receive consistently misleading evidence, even when no exact covering is adequate. Coherence and positive support do not exclude this.

The useful distinction is therefore not correct structure versus wrong structure alone. It is compatible informative evidence versus nondiscriminating feedback versus systematically conflicting or misleading feedback. Across a fixed coherent sequence, the exact contrast can be summed or averaged to test which case occurs. This makes a falsifiable prediction rather than assuming coherent paths automatically filter every false positive.

## 5. Experiment and scope

Evolve fixed repertoire and bridge with lifetime learning off; then enable independently stored covering evidence for each bank. Current [S+ lambda bridge wrapper](../static_agent_training/experimental/agent_s_plus_lambda_bridge.py) still evaluates with learning='off'; the generic bridge does not yet integrate the bank-local global fitter. The theorem concerns that proposed integration, using [existing positive support](../static_agent_training/native/evaluate_agent_s_plus.cpp), not a claim of currently working continual re-representation.

Test A: establish an old covering with a positive margin. Route the bank through non-discriminating synthetic feedback with controlled conditional means, measuring raw-score contrasts and time-to-first-covering change. Test B: use incompatible biased feedback to test the negative-drift counterexample. Test C: use actual new environments with forced routing and no appropriate bank; estimate assignment contrasts over actual tested coherent paths, with independent evaluation or predictable selection and explicit handling of correlated trajectories. Compare positive support and NLL on matched records, then in closed-loop runs. Record per-bank evidence reserve, actual feedback credit counts, prediction calibration/separation, covering retention and old-task performance. A preserved bank covering does not imply preservation of a mutable bridge or whole-agent task behavior.

No runtime code changed, no training/experiments, no Lean verification. The mathematical results are conditional and do not establish that incorrect explanations generally satisfy the null model or that coherence uniquely produces cancellation. No new rejection mechanism is required for the bounded-influence theorem.
