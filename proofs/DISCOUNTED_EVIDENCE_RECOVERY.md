# Discounted evidence: recovery, interference and structural shielding

2026-12-06. Companion to [LIFETIME_SHIELDING_MARGIN.md](LIFETIME_SHIELDING_MARGIN.md), [FORCED_ROUTING_STATISTICAL_SHIELDING.md](FORCED_ROUTING_STATISTICAL_SHIELDING.md) and [SPLUS_COVER_TRANSFER.md](SPLUS_COVER_TRANSFER.md). Written conditional mathematics; not a new empirical result.

## 1. Actual implementation and model

[agent_s_plus_recent_cover.py](../static_agent_training/experimental/agent_s_plus_recent_cover.py) discounts the stored positive-support matrix by alpha=2^(-batch_episodes/half_life), rounds the effective evidence count for normalization, and runs the unchanged standalone native S+ learner. The covering fit remains per feedback round; discounting is per batch or per episode, not per tested result. The [autonomous recovery pilot](../research/re_representation/autonomous_cover_recovery.py) compares no discount against half-lives 100 and 1000 episodes, with repeated original/rewired switches and stationary controls. [Discount timing pilot](../research/re_representation/discount_timing_diagnostic.py) compares 100-episode versus per-episode discount with the same episode seeds. Experiment scripts and report generators are present; numerical output artifacts were not located in the repository tree during this audit. The existing lambda bridge still runs with learning off and does not integrate independent online bank-local covering fitting or discount.

Fix a bank, immutable source and admissible region-preserving permutation family G. Let F_U(P)=sum_j U[P(j),j]. Let V_t be the accumulated support matrix during one discount interval. For fixed alpha in (0,1),

    U_t = alpha U_(t-1)+V_t
        = alpha^t U_0 + sum_(i=1)^t alpha^(t-i) V_i.

Each tested event contributes entries in [0,L], L=ln 2. If at most B tested events occur per interval, entries of V_t lie in [0,BL]. This B must count recipients, not merely episodes, because an episode can contain multiple feedback events. For a fixed interval of ell episodes and half-life h episodes, alpha=2^(-ell/h). These formulas describe interval endpoints; native fitting inside an interval uses undiscounted intra-interval accumulation. Theorems below concern raw assignment scores, not exact floating-point behavior, numerical tie penalties or success rates.

## 2. Exact deterministic switch time

For two coverings P_old,P_new, write D_t=F_Ut(P_old)-F_Ut(P_new). If each new interval contributes an advantage b>0 to P_new, then

    D_t=alpha^t D_0-b(1-alpha^t)/(1-alpha).

For D_0>0, P_new strictly defeats P_old iff

    t > ln(1+(1-alpha)D_0/b)/(-ln alpha).

If the contribution is at least b, this is a sufficient bound instead. With no discount, the corresponding sufficient time is t>D_0/b. If old support was a constant opposite advantage b_old for arbitrarily many intervals, starting from zero evidence, then D_0 approaches b_old/(1-alpha), giving a limiting switch time

    t > log_(1/alpha)(1+b_old/b).

In the equal-strength equilibrium case this is precisely t>h/ell. For a finite old training phase starting with zero evidence, D_0 is smaller, so the strict crossing can occur sooner. Discrete steps, competing permutations, noise and actual numerical tie preference can affect observed crossing time.

## 3. Age-independent upper bound for a whole covering family

Suppose the correct new covering P* has a guaranteed per-interval raw-score advantage >=m(P*,P) b over every competitor P, with b>0 and m the number of differing coordinate assignments. Let

    A_0=max(0,max_(P!=P*) [F_U0(P)-F_U0(P*)]/m(P*,P)).

By linearity and the geometric sum, the new covering is strictly optimal for t>log_(1/alpha)(1+(1-alpha)A_0/b). Starting from zero evidence, bounded nonnegative support implies every U_0 entry is <=BL/(1-alpha), so A_0<=BL/(1-alpha). Consequently a sufficient horizon is

    t > log_(1/alpha)(1+BL/b).

This bound does not grow with the duration of prior experience. Arbitrary initial evidence requires its own bound. The premise is a deterministic advantage for each interval, much stronger than population calibration. It does not imply actual S+ always has such an advantage, especially for uninformative rows or incompatible environments.

## 4. Stochastic recovery and effective sample size

For each competitor P, normalize its per-interval new-cover score advantage by m(P*,P), writing X_i in [-BL,BL]. Suppose E[X_i|past]>=b>0 for every interval, for the same fixed true P*. This conditional drift may be motivated by the calibrated positive-support theorem but must be justified for actual adaptively selected feedback; it is not a consequence of coherence. For a fixed t, weighted conditional Hoeffding gives, simultaneously over the |G|-1 competitors with probability at least 1-delta,

    [F_Ut(P*)-F_Ut(P)]/m >=
      -alpha^t A_0 + b W_t - BL sqrt(2 H_t ln((|G|-1)/delta)),

where W_t=(1-alpha^t)/(1-alpha) and H_t=(1-alpha^(2t))/(1-alpha^2). Proof: each centered weighted increment has conditional range length at most 2BL alpha^(t-i); apply Hoeffding's lemma iteratively, optimize the exponent, and union over competitors. A strictly positive right side guarantees raw-score recovery. A finite horizon can be union bounded over endpoints; no eventual permanent recovery guarantee follows at fixed alpha.

For iid equal-variance scalar observations, variance of the normalized exponentially weighted average is sigma^2 H_t/W_t^2. Define effective sample size W_t^2/H_t, tending to (1+alpha)/(1-alpha). This exact variance interpretation requires independence and equal variance. It is not a count of actual native tested expectations. A shorter half-life speeds removal of historical bias but reduces the effective evidence sample and can increase susceptibility to stochastic fluctuations.

## 5. Discounted shielding under arbitrary leakage

Suppose an old covering P0 has normalized minimum positive margin a. If T subsequent intervals have at most B_t arbitrary feedback events, possibly zero, then for every competitor the normalized old-cover advantage is at least

    alpha^T a - L sum_(t=1)^T alpha^(T-t) B_t.

Positive lower bound implies exact retention at that endpoint. If the condition holds at every prefix it implies no endpoint crossing. For constant B>0, a sufficient condition is

    T < log_(1/alpha)(1+(1-alpha)a/(BL)).

If B=0, uniform scaling of U by any positive alpha does not change the mathematical maximizer; there is no spontaneous covering change from discount alone. But the raw evidence margin becomes alpha^T a. Thus inactivity under a global clock weakens resistance to later irrelevant feedback, even when current distributions are unchanged. Finite precision and effective-count normalization can alter near-tie behavior. Under the native normalized incumbent penalty 1e-12 per changed coordinate, a raw strict optimum need not immediately defeat a different incumbent unless the normalized gap per changed coordinate exceeds this penalty; the proofs do not bound numerical roundoff.

For non-discriminating feedback with conditional expected score differences zero as in FORCED_ROUTING_STATISTICAL_SHIELDING.md, the normalized old-cover gap at a fixed T is, simultaneously with probability >=1-delta,

    >= alpha^T a - BL sqrt(2 H_T ln((|G|-1)/delta)),

assuming <=B events per interval and zero conditional expected contrast for each whole interval. This follows by the same weighted martingale argument. The retained old advantage decays to zero, while the noise bound approaches a positive constant; unlike permanent evidence accumulation, the old margin cannot guarantee arbitrarily long finite-horizon shielding. The failure of a lower bound is not itself proof of a switch.

## 6. Bank-local evidence clocks

Proposed alternative to global episode-clock discount in the bridged lifetime implementation: count only intervals in which a bank receives a tested feedback update (including zero-support feedback if specified), or count actual local tested events. Leave inactive bank evidence and effective count unchanged. This is an architectural choice about the clock, not a new objective, learned rejection mechanism or change to coherence.

If a bank receives K local clock ticks, its evidence is

    U_K = alpha^K U_0 + sum_(i=1)^K alpha^(K-i) V_i.

Insert arbitrarily many episodes with no ticks and no bank updates: by induction the same sequence of local matrices and incumbent fits is obtained, so old fixed-context distributions and the evidence reserve are unchanged throughout inactivity. This gives stronger protection than global-clock discount of all banks, which preserves only the maximizer in exact arithmetic during zero-credit inactivity and reduces the raw reserve.

If a bank receives a single later arbitrary event, the local-clock reserve is alpha a versus alpha^(T+1) a after T inactive global intervals (same discount per tick/interval for this example). Thus the sufficient resistance to leakage can depend on bank usage instead of the age of the animal. Once a bank is genuinely active in a changed environment, local ticks permit the same recovery theorem. The physical-episode recovery bound then depends on the availability of informative local ticks. If only irrelevant ticks occur indefinitely, neither clock guarantees protection; fixed routing can still leak. A clock per tested event differs from the existing episode-based half-life and should be matched by informative-feedback volume, not silently treated as the same hyperparameter.

## 7. Interpretation and experiment

Discount and shielding address distinct aspects of adaptation. Discount removes stale evidence within a learning domain; bridge localization controls which domain receives new feedback. A local clock could preserve both the current representation and the evidence supporting it in unused banks, while allowing active banks to recover. This conclusion assumes separate evidence state and no other mutations, shared mapping updates or bridge interference. It does not assert that learned bridge input mappings are protected, nor that old task performance is restored merely by retaining specialist parameters.

Compare permanent evidence, global episode-clock decay, and bank-local feedback-clock decay in fixed-repertoire bridged lifetime runs. Match effective half-lives during active periods, log actual tested feedback per bank, raw margins, covering switches, return-task success and stationary controls. Evaluate both incompatible forced routing and relevant environment switches. No environment labels or resets should enter learning unless explicitly used as controls. The current standalone discount rule provides a tested implementation component; bank-local integration and clocks are proposed, not implemented by this proof.

No runtime changes, new experiments or Lean verification. Numerical recovery data from previous runs were not found in the tracked tree. Results prove conditional bounds and an exact local-clock invariance, not the empirical magnitude of the earlier recovery-rate improvement.
