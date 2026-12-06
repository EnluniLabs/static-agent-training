# Empirical efficiency of coherent bridge sharing

2026-12-06. Companion to [BRIDGE_APPLICABILITY.md](BRIDGE_APPLICABILITY.md) and [BRIDGE_CONTEXT_AND_SHARING.md](BRIDGE_CONTEXT_AND_SHARING.md). These are conditional statistical learning theorems for fixed or finitely searched structural maps, not empirical training results.

## 1. Observation model

Let Q be N contexts, C:Q->V the known result map induced by successful normal-form reduction, and k=|C(Q)|. Let r_c=|C^-1(c)|, so sum_c r_c=N. Let targets form an alphabet of M>=2 categories. Each context q supplies b>=1 independent categorical target labels with true distribution p_q. Labels are independent across contexts as well. These are oracle observations of appropriate targets, NOT sampled actions from the agent's current routing policy. S+ does not supply such labels directly.

The compatible case is p_q=p_c for all q sharing c=C(q). Compare separately fitted empirical frequency rows with a single pooled empirical frequency row per result. Both use the same observations. Evaluate uniform-context expected squared Euclidean error for the estimated target distribution.

## 2. Exact variance and sample efficiency

For h independent categorical draws with distribution p, each one-hot draw Z has mean p and covariance diag(p)-pp^T. Its sample mean has squared-error expectation trace(cov(Z))/h=(1-||p||_2^2)/h. This proves

    R_ind = (1/(Nb)) sum_c r_c (1-||p_c||^2)
    R_tied = (1/(Nb)) sum_c (1-||p_c||^2).

Indeed the pooled row for c uses b*r_c draws; multiplying its variance by the context weight r_c/N cancels r_c.

For equal class sizes r=N/k, R_ind=r*R_tied exactly. The error ratio is r whenever the variance is nonzero; if all distributions are point masses both risks vanish. With balanced sampling and compatible rows, the sample count needed for a fixed average squared error scales proportionally to the number of independent rows (up to integer allocation and minimum coverage). For the k^2 coherent cycle with k results in the companion proof, the ratio is k.

For unequal class sizes the ratio is a variance-weighted mean of r_c, not necessarily N/k. The risks are bounded by N/T and k/T respectively, for total T=Nb samples. For equal class sizes and the same distributions one can equivalently compare independent b observations per pair to pooled b observations per result with identical average error and a factor r fewer observations.

## 3. Lower bound: the row-count dependence is not just an upper bound

In the equal-size, balanced-sampling model, take binary targets and h=T/d independent labels per row, for d independently unknown rows (d=N or d=k as appropriate). The minimax uniform-context squared error is Omega(d/T) as well as O(d/T). For a proof, put an independent equal prior on the two possible first-category probabilities 1/2+a and 1/2-a for each row, with a=1/(8 sqrt(h)). The KL divergence between the two Bernoulli laws is at most (2a)^2/[q(1-q)] <= 32a^2, using log x<=x-1 and q in [3/8,5/8]. Independence yields total row KL <=1/2. By Pinsker's inequality the row-sample total variation is <=1/2, so the equal-prior probability of wrongly deciding the sign is >=1/4. The other rows' observations have the same independent marginal distribution under either sign and cannot improve this test. Any first-coordinate estimator induces a sign decision by thresholding at 1/2; a wrong sign implies squared error >=a^2. Thus Bayes risk per row is >=1/(256h), which lower-bounds the minimax risk. The empirical-frequency upper bound is <=1/h. For M>2 the binary subclass gives the same worst-case lower bound on the full simplex.

Hence under balanced observation allocation and the indicated unknown-row models, minimax risks scale as Theta(N/T) versus Theta(k/T). A pair-indexed model permitted to exploit the known equality constraint could also pool and attain the same k-row bound: the advantage is the correct structural restriction, not the mere choice of storage format. No bound on the number of evolutionary generations follows.

## 4. Exact cost-benefit trade-off if sharing is wrong

Drop compatibility and put pbar_c=(1/r_c) sum_(q:C(q)=c) p_q and V_q=1-||p_q||^2. The pooled empirical row is unbiased for pbar_c, not p_q. Independence gives its variance trace as (1/(b*r_c^2)) sum_(q:C(q)=c) V_q.

Therefore

    R_tied = B + (1/(Nb)) sum_q V_q/r_(C(q)),
    B = (1/N) sum_q ||p_q-pbar_(C(q))||^2,
    R_ind = (1/(Nb)) sum_q V_q.

The cross term vanishes by unbiasedness for the mixture. Pooling is strictly better iff

    B < (1/(Nb)) sum_q V_q (1-1/r_(C(q))).

Wrong sharing can help with few samples by reducing variance, but incurs irreducible asymptotic bias. This complements the earlier conditional-mutual-information log-loss characterization.

A context with no target observations can inherit a known result row's applicability without fitting its own routing parameters, if the structural result is known and compatible. This does not assert the input embedding can locate that context without evidence.

## 5. A reward-only extension closer to S+

Suppose each result class has one common best target a_c with expected reward gap at least Delta>0 relative to every alternative in every context sharing that result. Rewards are bounded in [0,1], independently sampled under controlled target interventions. To estimate a target's mean reward within a class, use b independent trials with the SAME fixed context distribution for all compared targets (or the same deterministic context allocation). Then the pooled mean gap is still >=Delta by averaging. Hoeffding's inequality, including its independent nonidentically distributed version, gives

    Pr(|estimated mean - mean| >= Delta/2) <= 2 exp(-b Delta^2/2).

A union bound over k*M row-target estimates shows choosing the empirical best for every class is correct with probability >=1-delta when

    b >= (2/Delta^2) ln(2 k M/delta).

Thus k*M*ceil((2/Delta^2) ln(2 k M/delta)) trials suffice. The same independent-context procedure instead has N in place of k. This is a sufficient sample bound for that procedure, not a lower bound on arbitrary reward-learning algorithms. Shared optimal targets, rather than identical full reward functions, suffice. Nonidentical or action-dependent context sampling can invalidate the pooled gap.

The actual S+ bridge gets task success from a stochastic multi-round execution, not independent labeled targets or controlled counterfactual reward trials. Routing can redirect the bridge, alter bank state, and change future observation distributions. A common optimum may not exist at the result level. The theorem cannot be applied to real S+ without demonstrating these credit-assignment and sampling conditions, or supplying another valid statistical model.

## 6. Paying for structural discovery

Previous results assume C known. For a finite family H of candidate coherent result maps on a common context domain, each with at most k results, and M deterministic target choices, there are at most |H| M^k composite target predictors. Given T iid labeled contexts, assume a consistent predictor exists (zero population target error, hence zero training error almost surely). For any fixed predictor with true error >epsilon, the probability of zero training errors is <=(1-epsilon)^T<=exp(-epsilon*T). Union bound yields

    Pr(any consistent predictor has error >epsilon)
      <= |H| M^k exp(-epsilon*T).

Therefore it suffices that

    T >= [ln|H| + k ln M + ln(1/delta)]/epsilon.

For arbitrary deterministic target assignments on N contexts the matched sufficient bound is [N ln M+ln(1/delta)]/epsilon. Thus the coherent family has a smaller sufficient bound when

    ln|H| < (N-k) ln M.

For nonrealizable 0-1 risk, a uniform Hoeffding bound gives sup|empirical risk-true risk|<=sqrt((ln(2|H|/delta)+k ln M)/(2T)) with probability >=1-delta; empirical minimization is within twice this quantity of the best candidate's risk. This counts statistical hypothesis complexity, not computation to search H. It requires a fixed finite class (or a valid complexity accounting), common evaluable contexts, iid observations, and deterministic label predictors; it is not an analysis of native evolutionary search. Actual structural development may induce a different context domain, in which case this counting argument needs an explicitly defined shared input domain and predictor.

## 7. Interpretation

Correct result sharing allows evidence from different coherent contexts to constrain the same routing relationship. It can reduce sample requirements in a matched observation model, and the benefit is provably conditional on compatibility. Coherence supplies a mechanism for the context-to-result factorization; it does not guarantee that useful factorizations are discovered or that all environments admit them. The strongest next experimental test is to hold the coherent structure fixed, compare tied and untied routing under matched informative feedback, and measure how observations, target conflicts and task performance change. Then isolate the additional cost of discovering structure.

Sources for implementation: [native S bridge](../static_agent_training/native/evaluate_agent_s_bridge.cpp), [S bridge model](../static_agent_training/experimental/agent_s_bridge.py), [S+ wrapper specification](../docs/AGENT_S_PLUS_LAMBDA_COVER_BRIDGE.md).

No runtime code changed; no native experiments or Lean verification performed.
