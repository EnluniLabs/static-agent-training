# Goal-relative value of reusable coherent explanations

2026-12-06. Research continuation of [BRIDGE_SAMPLE_COMPLEXITY.md](BRIDGE_SAMPLE_COMPLEXITY.md) and [COHERENCE_COMPARATIVE_GENERALIZATION.md](COHERENCE_COMPARATIVE_GENERALIZATION.md). Motivation: the recurrent left/right number-line specialists may be useful reusable structures despite poor mixed-direction fitness. This is a proposed operational definition and conditional mathematical results, not a measured result for the native agents.

## 1. Value of a library

Let G be a fixed distribution over future goals. Fix a learning protocol, initial information, a per-task success threshold, execution-cost threshold, and the definition of empirical cost (e.g. environment episodes or physical interactions). Define L(g|S) as the expected cost of satisfying the thresholds for g given access to a frozen library S, with the cost of acquiring S accounted for separately. Use finite costs (or a stated finite capped budget and report failure probabilities separately). Compare otherwise matched initial resources and algorithms; do not count goal reward alone as learning cost.

Define

    V_G(S) = E_g [ L(g|empty) - L(g|S) ].

This quantity is task-distribution-relative and algorithm-relative. It measures transfer usefulness, not prediction accuracy. If L is optimized over learning procedures with the same resources, and access to S can be ignored without overhead, L(g|S) <= L(g|empty), hence V_G(S)>=0. An actual architecture or search algorithm need not meet this monotonicity: larger libraries can add routing/search overhead or distract evolution.

For an additional module s, define marginal value

    V_G(s|S) = E_g [ L(g|S) - L(g|S union {s}) ].

This need not equal standalone value. It allows complementary modules whose joint benefit exceeds their separate benefits. For example, consider a task requiring two distinguishable transformations in sequence and a learner that can cheaply compose already executable routines but otherwise must learn each missing routine; adding a module may unlock a successful composition only in conjunction with another module. No general submodularity or monotonicity is asserted for native S+.

## 2. Amortization theorem

Suppose acquisition of S costs A empirical interactions. Future goals g_1,...,g_n are drawn from G with the same marginal distribution, and each fresh-goal learning run starts from the corresponding fixed baseline or library (no accumulating transfer between runs unless explicitly modeled). By linearity of expectation,

    E[cost_from_scratch - cost_with_library] = n V_G(S) - A.

Independence is not necessary for this identity if the per-goal conditional cost models remain as stipulated. The library is beneficial in total empirical cost precisely when n V_G(S)>A. When V_G(S)>0, break-even requires n>A/V_G(S).

This is bookkeeping, not a proof that a library has positive empirical value. It distinguishes a reusable explanation's acquisition cost from the future benefits. Any cost of discovering/learning bridges, selecting relevant specialists, stopping them, and correcting failed transfer must be included in L(g|S). If the baseline also accumulates knowledge, compare against that baseline rather than repeatedly resetting it. Wall time, AST size and physical execution effort may be separate resource dimensions.

## 3. Coherent directional-loop theorem

Consider the ideal integer number line with x,g in a finite interval of integers. Suppose the library provides two verified executable recurrent specialists L and R. While active, L decreases x by exactly 1 per physical move and R increases x by exactly 1. Assume the goal is observable, x=g is recognized, the correct direction can be selected or supplied to the bridge, and execution terminates immediately at x=g. The environment is stationary and every intermediate integer between x and g is traversable. No disruptive actions or redirects occur during a selected loop.

The policy is: if x>g activate L, if x<g activate R, and if x=g terminate. By induction, after t steps the distance to g is |x-g|-t until it reaches zero. Hence every start-goal pair is solved in exactly |x-g| physical moves, which is optimal under the unit-step action restriction (each action can reduce distance by at most one). There is at most one initial specialist selection, plus goal termination. The selection rule is independent of distance and environment interval size.

This is a conditional example of task-family generalization: a structure learned on a subset of distances can, once verified to have the stated effects, be reused at all distances without learning a distance-specific routing relationship. It does not require an accurate prediction of irrelevant sensory variables. It neither proves the empirical left/right champions implement unit-step loops nor says that native S+ automatically maintains control or stops correctly. In the actual implementation a bridge may emit repeatedly and banks may replace/pool activations, and the number-line moves include larger strides. Larger strides, boundaries, overshoot and reversal must be handled explicitly. If each move strictly decreases the nonnegative integer distance by at least one, a weaker bound of at most |x-g| moves follows, but optimality no longer follows.

A recurrent specialist compresses the prescription of repeated actions, not the number of physical moves. A direct monolithic policy can also implement the sign rule and optimal behavior. This theorem does not prove that bridging is necessary or that its evolution is faster.

## 4. Prediction accuracy cannot order goal utility in general

For any integer d>=1, augment the ideal line with d independent fair bits refreshed on each step, irrelevant to transitions, goal success and costs. A controller implementing the direction rule has zero task failure and optimal movement cost regardless of its forecasts of the nuisance bits. If scored on predicting their next realizations, no predictor can exceed expected 1/2 accuracy per nuisance bit. By making d large, mean bit accuracy can be dominated by irreducibly unpredictable features, while task performance remains perfect.

Conversely, add d deterministic observable nuisance bits (e.g. fixed constants) and use a controller that predicts those bits perfectly while always moving left. For a balanced distribution of distinct left and right goals, its success is 1/2 under monotone left movement and an episode rule that terminates at a boundary or budget. Even with zero accuracy on the remaining m scored bits, its aggregate expected bit accuracy is >=d/(d+m), arbitrarily close to 1 as d grows at fixed m.

Together these constructions show that overall bit expectation accuracy neither necessitates nor suffices for goal success. They use different nuisance distributions to demonstrate the absence of a universal ordering. For a single environment, forecasts and actions can also be separated by holding the action policy fixed and changing only predictions in a model where predictions do not affect control or feedback scheduling; that extra independence cannot simply be assumed for native S+.

The claim is not that expectations are useless: calibrated predictions of relevant transitions can constrain explanation mappings and aid transfer. It is that indiscriminate expectation maximization is not by itself a sufficient objective for explanatory usefulness.

## 5. Conditional bridge-learning bound

Let a fixed library S make B distinct candidate bridge policies available for a target goal distribution. Assume each candidate can be evaluated on independent episodes from that distribution, with reward in [0,1], and the library remains frozen. Write J(b) for expected reward. Evaluating each candidate on m independent episodes and choosing the highest empirical mean yields, by Hoeffding plus a union bound,

    Pr(J(best)-J(selected)>epsilon) <= 2 B exp(-m epsilon^2/2).

Indeed, on the event that all empirical means differ from their true means by at most epsilon/2, the selected candidate is within epsilon of the best candidate. It suffices to use

    B ceil[(2/epsilon^2) ln(2B/delta)]

total evaluation episodes for probability >=1-delta. If execution efficiency is part of the objective, use an explicitly bounded reward incorporating it, or constrain the candidate set to policies satisfying the required cost bound. If the best available bridge is eta below the globally optimal policy, the resulting global reward gap is at most eta+epsilon.

Thus a useful library must both retain high-quality solutions (small approximation gap eta) and permit their discovery at manageable cost (small effective candidate class or an effective search procedure). A library of perfect predictors is not necessarily useful under either criterion. If a matched from-scratch enumeration has H candidates, the analogous sufficient evaluation budget replaces B by H. This is a comparison of sufficient bounds for exhaustive evaluation, not a lower bound on from-scratch learning or a guarantee for evolutionary search. H and B must be defined at matched resource limits; a small library can still induce a huge bridge space. The theorem does not require expectation labels and is directly stated in terms of goal rewards, though real native episodes and adaptive evolution must be checked against the independence and fixed-class assumptions.

## 6. Recommended experiment

Keep the actual left and right recurrent specialists fixed; test multiple new goal families and distances using the same sensory/action interface. Compare (i) scratch agents, (ii) frozen directional library plus evolved bridge, (iii) frozen expectation-trained library plus bridge, and (iv) random or behaviorally matched library control. Match total physical interactions, success criterion, and movement efficiency; report time-to-threshold, failures at the cap, learning curve, retention of source abilities, and execution steps. Include library acquisition separately and amortize over the number of future goals. Test held-out goal types rather than just new random samples of the original objective. A bridge that can switch specialists must not be given privileged goal information unavailable to the scratch control.

A further diagnostic is ablation: remove individual specialists and compare the learning-cost frontier with and without each module. This estimates marginal value, which may depend strongly on other available structures. Native S+ routing is sampled and term effects are not certified; the ideal loop theorem is a hypothesis to verify using actual trace data, not a substitute for doing so.

No native code changed, no new experiments, no Lean verification. The definition of value is a research choice; the cost identities and conditional bounds are mathematical consequences of the stated models.
