# S+ cross-environment transfer and positive-support identification

2026-12-06. Companion to [BRIDGE_SAMPLE_COMPLEXITY.md](BRIDGE_SAMPLE_COMPLEXITY.md), [COHERENCE_COMPARATIVE_GENERALIZATION.md](COHERENCE_COMPARATIVE_GENERALIZATION.md), and the [S+ specification](../docs/AGENT_S_PLUS_SPEC.md). Written mathematical proof for a calibrated, matched-feedback model, not a native training result.

## 1. Model and scope

Fix a learned source coherent structure with N pair anchors, k registered result terms and d sensory bits. Source input weights and output logits are immutable. Write p_ci=sigmoid(z_ci), assumed strictly between zero and one (finite source logits). Let G be the group of region-preserving coordinate permutations, with region sizes d_1,...,d_r. The true target covering pi* lies in G, using the implementation convention that new coordinate j corresponds to old coordinate pi*(j).

A tested feedback event consists of the actual result c and observation vector y. Assume conditional calibration in the target environment:

    E[Y_j | C=c] = p_c,pi*(j).

This is an empirical assumption, not a consequence of normal-form equality. For population analysis C has distribution mu on successful tested results. Coordinates within an observation need not be independent for the expected-score theorem. For the finite-sample bound assume n independent identically distributed events (C,Y) with fixed mu and the stated conditional means. An adaptive native on-policy history need not satisfy this assumption.

For a correct covering the S+ input and output tables transform jointly by the same permutation; region preservation and unchanged gate/motor rows give the established conjugacy under matched environmental rewiring. The present proof studies identification of that covering using the actual positive-support objective, not ordinary NLL.

## 2. Structural transfer description length

There are |G|=product_l (d_l!) possible coverings. A choice within this known finite family can be specified by ceil(log2 |G|) bits using an enumerative code, plus the fixed source and coding convention. It determines all Nd input-coordinate weights and kd expectation logits simultaneously (input bias, gate and motor unchanged).

Consequently the additional covering description length is independent of N and k at fixed d and region layout. This is not the total storage cost: current materialization still stores tables and an evidence matrix. Nor is it an unconditional bit-count comparison against real-valued independent parameters, which require an explicit precision and hypothesis class. It is a conditional transfer statement about a known reusable source and a known family of transformations.

For uniform unknown pi* and an experiment whose chosen result identities are fixed independently of pi* (or selected only from previous observations using independent randomization), n full d-bit feedback vectors transmit at most nd bits about pi*. Thus Fano's inequality gives nd >= (1-delta) log2|G| - h_2(delta) for probability of identification error <=delta, assuming uniform pi*, no additional side information, |G|>=2, and 0<=delta<=1/2. Here h_2 is binary entropy. If the native execution trace itself conveys information about pi*, it must be accounted for separately. This lower bound does not imply that each observation is fully informative.

## 3. Positive-support population identification theorem

The S+ support for matching old coordinate i to new coordinate j is

    s(p,y)=max(0, ln 2 - NLL(p,y))
          = y max(0,ln(2p))+(1-y)max(0,ln(2(1-p))).

Define

    a(p)=max(0,ln(2p)),
    b(p)=max(0,ln(2(1-p))),
    g(p)=a(p)-b(p).

For Y with mean x, expected support is b(p)+x g(p). The function g is strictly increasing on (0,1), with

    g(p)=-ln(2(1-p)) for p<=1/2,
    g(p)= ln(2p) for p>=1/2.

It is continuously differentiable and g'(p)>=1: below 1/2 the derivative is 1/(1-p), above 1/2 it is 1/p, and both one-sided values at 1/2 are 2.

Let G0 be an antiderivative of g (unrelated to the permutation group G). G0 is 1-strongly convex. Thus for any x,z in (0,1),

    D(x,z)=G0(x)-G0(z)-g(z)(x-z) >= (x-z)^2/2.

For any candidate pi in G define the expected total score S(pi)=E[sum_j s(p_C,pi(j), Y_j)]. At a fixed result c, write x_j=p_c,pi*(j), z_j=p_c,pi(j). The vectors x and z are permutations of the same source probabilities, so sums of b(x_j), b(z_j), G0(x_j), G0(z_j), and x_j g(x_j), z_j g(z_j) match.

The expected correct score minus candidate score at c is exactly

    sum_j [b(x_j)+x_j g(x_j)-b(z_j)-x_j g(z_j)]
      = sum_j D(x_j,z_j)
      >= (1/2) sum_j (x_j-z_j)^2.

The equality uses cancellation of the permutation-invariant sums. Averaging over C proves

    S(pi*)-S(pi)
      >= (1/2) E_C sum_j (p_C,pi*(j)-p_C,pi(j))^2 >= 0.

Thus the true permutation is a global population optimum of the CURRENT positive-support objective under conditional calibration. It is unique iff each distinct pair of source coordinates in the same region has distinct predictive profiles on a positive-mu set of tested results. If two such profiles agree mu-almost surely, swapping them leaves expected scores unchanged; conversely equality in the bound forces every matched profile to agree. QED.

This resolves a narrower question left open by the S+ specification and grounded-cover note: the clipped positive-support objective, not just NLL, is consistent at the population level in this matched calibrated model. It is not a proper scoring rule over arbitrary freely variable probability rows; the proof relies on comparing permutations of fixed source rows. It gives no calibration guarantee and does not assume successful tasks imply calibrated expectations.

All-zero support events can be included with zero scores: discarding them in the native update changes neither summed evidence nor maximum-score assignment. The bound below counts all tested feedback events, not only events with nonzero support. Tie retention is harmless once a strict empirical optimum is obtained.

## 4. Finite-sample recovery

Assume at least one region has two or more coordinates; otherwise G contains only identity and no recovery is necessary. Define the minimum squared separation

    gamma = min_{i!=i', same region} E_C (p_Ci-p_Ci')^2.

Assume gamma>0. A candidate differing from pi* at m coordinates has population score deficit at least m*gamma/2. Let the normalized empirical edge scores be

    Uhat_ij = (1/n) sum_t s(p_Ct,i, Y_tj).

Each summand is in [0,ln 2]. For any region-compatible edge (i,j), Hoeffding's inequality gives

    Pr(|Uhat_ij-E Uhat_ij| >= gamma/8)
      <= 2 exp[-n gamma^2/(32 (ln 2)^2)].

There are D=sum_l d_l^2 compatible edges, at most d^2. Union bound gives uniform edge error below gamma/8 with probability >=1-delta provided

    n >= [32 (ln 2)^2/gamma^2] ln(2D/delta).

At most 2m edge contributions differ in the true and candidate assignments. On the uniform event their empirical score gap is at least m gamma/2 - 2m gamma/8 = m gamma/4 >0. Therefore the Hungarian maximum-support assignment recovers the unique true covering with probability at least 1-delta. QED.

This sufficient bound is independent of N and k except through gamma and the distribution/availability of informative tested results. It bounds number of independent feedback events, not evolutionary generations, environment actions, or wall time. Numerical precision and implementation tolerances require a sufficiently large empirical gap in a real execution. If gamma=0, the score identifies only equivalent coordinate profiles. The theorem does not assume that recovery is necessary for task success.

## 5. Exact remaining ambiguity and informative structure

Partition coordinates within each region into classes of identical profiles on the tested-result support. Let class sizes be h_l,a. The set of population-optimal coverings has cardinality

    product_{l,a} h_l,a!

and consists precisely of pi* composed on the old-coordinate side with permutations within those classes. The proof follows from the equality condition in section 3 and the fact that a candidate is a bijection. This is ambiguity of the positive-support objective; it is also observational indistinguishability if conditional observations are independent Bernoulli bits with the given means and the tested result identities provide no additional permutation information. Joint bit dependencies or trace information could distinguish equal marginal profiles.

If a tested result with positive weight gives different predictive probabilities to two previously identical coordinates, it refines the profile partition and reduces or preserves the size of the ambiguity group. For a newly added result row, the old classes split by that row's probabilities; factorial multiplicities cannot increase. Repeated visits to the same calibrated result may reduce sampling noise but do not add new population profile distinctions.

Consequently structural coverage, not merely total feedback volume, matters. A small set of distinct informative result terms can identify a global covering affecting arbitrarily many other terms and pair contexts. In a noiseless illustrative model with binary distinct coordinate signatures, t tested rows can distinguish at most 2^t profiles per region and ceil(log2 max_l d_l) rows are sufficient if their profiles are chosen as distinct binary codes within each region. Actual S+ finite logits, stochastic feedback, and constraints on which rows can be encountered do not supply such signatures automatically.

## 6. Implications and limitations

Once a correct covering is identified, every source pair embedding and expectation row is reinterpreted, including rows that were never visited during adaptation. Exact transfer applies only if the source representation and physical rewiring really satisfy the common-permutation model, the needed source rows are already correct, and physical actions/gates and regional observation access are preserved. Coherence preserves the structural recurrence through this transformation. It is not by itself the reason a coordinate permutation is identifiable: any fixed latent system with a calibrated shared covering can exploit the same theorem.

This provides a mathematical transfer mechanism complementary to the earlier comparative recurrence-law separation. It does not prove that arbitrary environments sharing abstract structure must have globally permuted coverings, or that coherence is uniquely capable of transfer. The central experimental question is whether the learned source terms are calibrated, their tested conditional profiles stay stable across the rewiring, and native adaptive execution visits a separating collection of terms. Task reward alone does not imply these properties. A sequential/martingale version would need explicit conditional calibration under adaptive selection plus persistent separation; the iid bound is not applied to that setting here.

Suggested diagnostic: record actual tested result IDs and feedback for a frozen source and known target rewiring, estimate calibration error independently, inspect coordinate-profile distances and cumulative separating coverage, compare support-score gaps and permutation recovery on fixed matched records, then test adaptive on-policy execution separately. Do not use the ground-truth permutation to fit the covering.

No native code changed, no empirical training or Lean verification performed.
