# Fixed-repertoire lifetime shielding: robustness of cumulative covering evidence

2026-12-06. Companion to [STRUCTURAL_SHIELDING.md](STRUCTURAL_SHIELDING.md) and [SPLUS_COVER_TRANSFER.md](SPLUS_COVER_TRANSFER.md). Conditional mathematical results, not a native training result.

## 1. Model and scope

Assume the evolved animal inherits a fixed repertoire of coherent modules, source mappings, and bridge. Assume the repertoire contains suitable modules for the environments under consideration (a research conjecture, not proved by the single-sequence universality theorem). Lifetime adaptation changes coverings and evidence, not lambda terms or inherited source tables. A coherent bank may be useful in more than one environment. Distinct environment languages need not induce disjoint modules.

Consider independently stored S+ coverings per bank with local empirical credit. This is a proposed composition of existing components, not current end-to-end functionality. The actual [standalone fitter](../static_agent_training/native/evaluate_agent_s_plus.cpp) stores a cumulative evidence matrix, maximizes region-preserving assignment support, and materializes the common permutation over the bank's original input and output rows. The [S+ lambda bridge wrapper](../static_agent_training/experimental/agent_s_plus_lambda_bridge.py) already stores two separate coverings of the same source, but executes with learning='off'. Its existing generic native bridge does not implement bank-local global-cover updates. Generalizing to independent S+ specialist banks and integrating bank-local covering fits with actual feedback is necessary before the theorems can describe an online implementation. No changes to coherence itself are required by this proposed composition.

Fix a bank. Let G be its finite set of admissible permutations, with fixed regional layout. Let U be its accumulated positive-support evidence matrix. For a permutation pi define the raw assignment score

    F_U(pi) = sum_j U[pi(j),j].

A tested event with base predictive probabilities p_i and observed bits y_j contributes

    V[i,j] = s(p_i,y_j) = max(0, ln(2)-NLL(p_i,y_j)),

on compatible edges. Each entry lies in [0,L], where L=ln(2). The cumulative evidence update is U <- U+V. All-zero support events leave evidence unchanged. The native solver normalizes by evidence count (which does not change the maximizer) and has a small incumbent-favoring numerical penalty; the exact mathematical claims below concern maximization of the raw scores. A positive margin favoring the current incumbent also favors it under that tie preference in exact arithmetic. Numerical roundoff/overflow remain implementation concerns.

## 2. Exact shielding with zero local credit

If a bank receives no update events, its evidence and covering remain unchanged, provided no global mutation, reset, shared parameter update or other side effect changes them. The absence of events leaves the incumbent unchanged, even if its evidence has ties. Every fixed-context input and expectation distribution materialized from its immutable source is therefore retained.

All banks may remain plastic: bank-local updates are enough. No permanent parameter freeze or old-environment replay is needed for this conditional statement. The theorem assumes actual isolation of feedback, not merely relevance of a mathematical path. It protects the bank's distributions, not the bridge's selection behavior.

## 3. Deterministic robustness of a learned covering

Suppose the bank currently has a strictly optimal learned covering pi0. For any pi != pi0 define m(pi)=|{j:pi(j)!=pi0(j)}| and define its normalized evidence margin

    a = min_(pi!=pi0) [F_U(pi0)-F_U(pi)]/m(pi) > 0.

If only one covering is admissible it is trivially invariant. For every arbitrary new feedback event V,

    F_V(pi0)-F_V(pi)
      = sum_(j:pi(j)!=pi0(j)) [V[pi0(j),j]-V[pi(j),j]]
      >= -m(pi)L.

After b arbitrary events the new margin against each candidate is at least m(pi)(a-bL). Hence if

    b ln(2) < a,

pi0 remains the unique optimum, and all materialized mappings are exactly unchanged even though the evidence has changed. The bound also holds at every earlier prefix of those b events. This is a deterministic shielding theorem against imperfect credit routing, with no distributional or independence assumption. A weaker bound replaces bL by the sum of each event's maximum adverse gap per changed coordinate. It may be conservative. It is sufficient, not necessary, and not a guarantee against indefinite leakage.

The margin is a measurable property of acquired evidence rather than a permanent plasticity coefficient. Accurate initial mappings alone do not imply a large a: inherited initial permutations with zero evidence have zero reserve. Evolution with lifetime learning disabled can supply the source, but lifetime evidence must accumulate before this robustness bound is nontrivial.

## 4. Continued correct feedback can replenish shielding

For an adaptive sequence of T possible local feedback events, distinguish clean events compatible with pi0 from arbitrary contaminated events. For this theorem, clean status and the source result row p_t are measurable before the observation is drawn. The clean conditional marginal means given all previous history and that row are

    E[Y_tj | pre-observation history] = p_t,pi0(j).

Within-event coordinates may be dependent; events need not be iid. Contamination can be arbitrary and adaptive. If routing or feedback selection depends on the observed outcome, the stated conditional calibration must be checked for the selected records or the theorem does not apply. Assume source rows, bank identity, pi0 and the region layout remain fixed; the initial evidence margin a is known at the start.

Let b be the number of contaminated events and define the cumulative clean separation

    A_T = min_(i!=i', compatible region) sum_(t clean) (p_ti-p_ti')^2.

A_T may be random and is a realized sum of predictable quantities. By the pointwise positive-support population inequality in SPLUS_COVER_TRANSFER.md, summing conditional expected clean score gaps gives at least m(pi) A_T/2 for every competing permutation. Each contaminated event reduces the actual gap by at most m(pi)L.

To control clean noise, for each of D=sum_r d_r^2 compatible edges take the sum of the clean edge scores minus their conditional expectations, using zero increments on contaminated opportunities. These are martingale differences with conditional range of length at most L (or zero). Conditional Hoeffding's lemma and iteration of the exponential bound give

    Pr(|edge noise sum| >= e) <= 2 exp(-2e^2/(T L^2)).

A union bound over D edges gives simultaneous |noise| <= e_T with probability >=1-delta, for

    e_T = L sqrt((T/2) ln(2D/delta)).

At most 2m(pi) edge noise sums appear in a candidate-vs-incumbent difference. Thus on that event, simultaneously for all candidates,

    F_Unew(pi0)-F_Unew(pi)
      >= m(pi)[a + A_T/2 - b L - 2 e_T].

In particular, on the high-probability concentration event, whenever the realized condition

    a + A_T/2 > b L + 2 e_T

holds, the original covering is still the unique optimum. This is a joint high-probability implication, not a conditional probability claim given the random inequality. For a specified finite horizon H, use delta/H in each prefix bound and union over prefixes; if the inequality holds at every prefix, it guarantees uninterrupted retention with probability at least 1-delta on the corresponding joint event. Initial no-event prefixes need no concentration bound.

This improves the earlier iid analysis by allowing adaptive selection of result rows under predictable selection and conditional calibration. If clean separation satisfies A_T >= n_good gamma for a uniform positive separation gamma, a sufficient asymptotic rate condition (assuming such bounds persist and noise/T -> 0) is

    (1-alpha) gamma/2 > alpha ln(2),

where alpha bounds the asymptotic contaminated fraction. Equivalently alpha < gamma/(gamma+2 ln(2)). This gives eventual recovery/retention at large horizons, not a guarantee against an early temporary switch. If the bank is completely irrelevant to the current environment, no new clean separation may accumulate, so persistent incompatible leakage can exhaust a finite reserve.

## 5. Counterexample to unlimited shielding

Use two coordinates in one region, one fixed source result with p=(0.9,0.1), and identity covering pi0. For each old record y=(1,0), identity gains 2 ln(1.8) and swap gains zero. For each incompatible new record y=(0,1), swap gains 2 ln(1.8) and identity gains zero. After n old records and b incompatible records, the identity-minus-swap gap is

    2(n-b) ln(1.8).

When b>n the cumulative assignment selects swap, with all other structures unchanged. At b=n there is an exact raw-score tie (incumbent preference can retain identity if it is still incumbent). Thus cumulative positive evidence provides inertia, not guaranteed immunity to indefinite conflicting feedback. A shared covering for incompatible interpretations cannot be made permanently correct merely by having the appropriate lambda syntax available. This example is an admissible evidence record, not a claim about the probability of those records in the calibrated model or about task success.

## 6. Necessary condition for autonomous bridge shielding

The fixed-repertoire assumption supplies candidate structures, not the information needed to select them. Suppose two environments require distinct bank choices at a given decision and are equally likely. Let P1 and P2 be the laws of all information available to the fixed or adapting bridge before that decision (including internal state and lifetime history). Any randomized bridge selecting the correct bank has average probability of error at least

    (1 - TV(P1,P2))/2.

Indeed, for the probability r(h) in [0,1] of selecting bank 1 given history h, success is at most (1+E_P1 r-E_P2 r)/2 <= (1+TV(P1,P2))/2. This is the binary testing bound and is sharp with an unconstrained optimal selector; a coherent bridge need not attain it. If histories are indistinguishable it cannot do better than chance under these assumptions, regardless of repertoire size. If both banks are appropriate the distinct-choice premise fails and this bound is not applicable. Correct routing alone is also not enough if bank-local feedback credit leaks or if the bridge's own lifetime mapping forgets.

Combining these results: repertoire adequacy, distinguishability/routing, compatible sharing and bounded incompatible feedback are separate conditions for autonomous shielding. No external environment label is required in principle if sufficient distinguishing information exists, but its availability and learnability must be demonstrated.

## 7. Evolution versus lifetime adaptation

There is no need to enable lifetime learning during evolutionary training in order to state or prove the shielding results. Their premises concern the fixed inherited structure and initial source/bridge mappings, plus lifetime evidence and credit. One can first evolve with learning off, then freeze inherited structural identities and enable localized plasticity.

Noninheritance of acquired parameters does not establish evolutionary equivalence, however. Let J0(theta) be an inherited animal's expected frozen-policy fitness and JL(theta) its expected fitness under a specified lifetime update schedule. The maximizers can differ; e.g. one genotype might have J0=.6 and JL=.6, another J0=.5 and JL=.9. These numbers illustrate possible rankings, not measured S+ values. Selection can favor inherited capacity to learn even when acquired mappings themselves are reset each generation. The no-learning evolutionary run is a clean experimental choice, not a theorem that selection for plasticity is unnecessary.

## 8. Experiment and limitations

Evolve or reuse a fixed bridge and source structures with lifetime learning off. Preserve inherited source tables. Implement independent mutable bank coverings/evidence; use actual result IDs and actual tested feedback local to each bank, without giving the router environment labels. Distinguish bridge routing from bridge lifetime learning, which is not implemented as global covering learning in the current wrapper. Test sequential environments with no replay; log local evidence, score margins, wrong-bank credit counts, profile separation, covering changes and old-task behavior on return. Evaluate old behavior with fixed seeds or sufficient repeated trials and report any changes in bridge selection separately. For an isolation control, train with explicitly routed bank-local feedback; then remove that oracle to test autonomous selection. Use the actual current native positive-support fitter, with appropriate numerical tolerances and count limits.

No runtime code was changed, no experiments were run, and no Lean verification was performed. The new result is a deterministic evidence-margin shielding bound and an adaptive-feedback extension, conditional on a proposed online integration of existing bank-local covering mechanics. Neither universal avoidance of catastrophic forgetting nor useful evolution of bridge routing follows.
