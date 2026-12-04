# A concrete learning-efficiency theorem for Z+'s shared expectation rows

Status: local learning result, not an end-to-end universality/learning-efficiency theorem. The sharing/counting identities are verified in Lean. The real-valued sigmoid rate proof below is a written mathematical proof; it is NOT yet formalized in Lean or proved for arbitrary IEEE floating-point states. Two bounded deterministic checks exercise the actual AgentZPlus implementation.

## 1. Precise setting, without assuming the desired speedup

Fix the developed Agent Z+ structure during a lifetime and an originating PAIR q. Suppose m distinguishable route histories reach that SAME ordered pair q and then produce empirical expectation feedback. Equality of only the first/state term is insufficient: Z+ stores rows by full pair ID. No assumption that all routes reaching a term already share a row is permitted.

Fix one sensory bit j. On the considered feedback events its actual observed value is always the same y in {0,1}. This is a condition on the environment/experimental domain: for example, distinct routes reaching the same physical state under a faithful interpretation and deterministic measurement. It is not inferred merely from high internal embedding compatibility. Other bits may be analyzed separately.

The empirical rate eta is positive. Other pairs' rows are not identified with q. Emission heads, gate logits and structure retain their actual Z+ semantics. Structural updates may occur but do not directly modify phi; any effects on which future observations occur must be handled separately. We condition on the actual q feedback events rather than assume a guarantee of visiting q.

Let z=phi[q,j]. If a round has b_t expectation chains at q, all receive the same shared observation and compute from pre-update values. The exact real-valued equation corresponding to the code is

    z_(t+1)=z_t + eta*b_t*(y-sigmoid(z_t)).

This is the implementation's deterministic aggregate, not b_t serial SGD steps with intermediate probability recomputation.

## 2. Theorem A: deterministic rate for a stable bit

Let a_t be the model's probability of the CORRECT bit:

    a_t = sigmoid((2y-1)z_t).

For finite real z_0, a_0>0. Define v_0=exp((2y-1)z_0) and n_T=sum_(t<T)b_t, the total number of q empirical-feedback contributions. Then

    1-a_T <= 1/(1+v_0+eta*a_0*n_T).

Consequently an error probability at most epsilon is obtained once

    n_T >= ceil(max(0, (1/epsilon-1-v_0)/(eta*a_0))).

For z_0=0, this simplifies to

    1-a_T <= 1/(2+eta*n_T/2).

At eta=0.05 the sufficient bound becomes 1/(2+0.025*n_T). This is a sufficient bound, not an exact measured learning curve or a prediction of task success.

### Proof

Set s_t=(2y-1)z_t and v_t=exp(s_t). For either binary target, the update becomes

    s_(t+1)=s_t + eta*b_t*(1-a_t).

Thus s_t and a_t are nondecreasing. Since 1-a_t=1/(1+v_t), and exp(u)>=1+u for u>=0,

    v_(t+1)
      =v_t*exp(eta*b_t/(1+v_t))
      >=v_t+eta*b_t*v_t/(1+v_t)
      =v_t+eta*b_t*a_t
      >=v_t+eta*b_t*a_0.

Sum over rounds to obtain v_T>=v_0+eta*a_0*n_T. The identity 1-a_T=1/(1+v_T) gives the result. Solving for n_T gives the sufficient threshold. QED.

This proof needs no statistical independence because the target bit is deterministic. It does need the stated stable-target condition. Contradictory or noisy observations require a different theorem. Exact-arithmetic analysis is not automatically an IEEE rounding guarantee: arbitrary huge logits can make small updates round away. A numerical refinement theorem needs explicit parameter/range/error conditions. The executable tests use ordinary bounded values and are evidence for the implementation correspondence, not the general analysis proof.

## 3. Theorem B: exact sharing gain against an untied-context learner

For this comparison take one empirical contribution at a time, the same initial logit and learning rate, and stable target y. Let K_epsilon be the FIRST number of updates at which the scalar recurrence's correct-bit error is at most epsilon. Theorem A guarantees K_epsilon is finite for finite real initial logit. Assume epsilon is smaller than the initial error so K_epsilon>=1.

Shared Z+ row: all routes use phi[q,j]. After K_epsilon TOTAL feedback events, every route's next use of q uses the learned logit. They do not each need K_epsilon observations.

Untied baseline: route i has its own logit, updated only when that route receives feedback. Each route independently requires K_epsilon feedback events to meet the same threshold. For ALL m routes to meet it requires at least m*K_epsilon events; this is sufficient when every route has received K_epsilon. The pooling advantage is therefore exactly a factor m in update-bearing observations for that specified all-context threshold and baseline.

Proof. Both models use the identical scalar update U(z)=z+eta*(y-sigmoid(z)). The shared row has value U^n(z_0) after any n route-tagged observations; a local row i has value U^(n_i)(z_0), where n_i counts only that route. By minimality of K_epsilon, each local count must reach it; summing yields the baseline lower bound. Sharing needs only the total count to reach it. QED.

`SharedLearning.shared_pools_every_visit`, `untied_uses_only_local_visits` and `shared_route_irrelevance` verify the fold/counting identities in Lean for ANY deterministic update function U. They do not independently formalize the sigmoid analysis or prove the actual Z+ program refines those definitions.

For a batch with b_t>1, Theorem A still applies using total contributions. The exact U^n identity applies only to the serial one-contribution comparison; do not equate a pre-update batch to the same number of serial SGD updates.

## 4. What makes this relevant to coherence, and what it does NOT prove

Coherent development and exact pair identity can make genuinely shared junctions use the same numerical row, so observations from multiple routes are pooled by the existing implementation. No new global solver or architecture is introduced for the theorem.

But this result is not unique to lambda calculus. Any correctly tied statistical model or isomorphic anonymous graph can obtain the same benefit. An untied baseline has m separate active heads instead of one shared head, so this is NOT a proof of superiority over every capacity-matched D control. It isolates the sample-reuse mechanism; proving coherence identifies useful sharing MORE RELIABLY than another generator is a separate result.

Also, the paper's condition about two routes ending in the same explanatory STATE does not automatically identify the whole ordered pair in Z+. This theorem applies only where actual parameter sharing occurs. It does not establish that all paper-level route constraints are implemented or propagated by Z+.

## 5. What is still missing for the requested full theorem

This proves learning of one stable consequence AFTER the relevant shared pair has been found and visited. It does not bound:

- generations needed to discover that structure and its valid physical interpretation;
- observations needed to select the right embedding/action heads;
- waiting time for the policy to visit the informative pair and request feedback;
- behavior when different contexts at a shared pair require different observations;
- global theory compatibility, new-trajectory accuracy or goal success.

Those are essential components of efficient explanatory learning. A bound conditioned on n_T feedback contributions cannot be advertised as a bound on total environmental interactions unless a visitation/feedback-rate guarantee is separately proved. The evolved gate and local coactivation do not automatically supply such a guarantee.

A universal positive learning-efficiency claim therefore remains unproved. The earlier verified counterexample still rules out deriving one from coherence ALONE. This local theorem is genuine progress toward a restricted sharing-based learning bound, not a replacement for the requested global result.

## 6. Actual-code validation

`test_zplus_learning.py` constructs an actual coherent identity self-loop with the current balanced-input evolved-mode AgentZPlus class and the existing BalancedNeighborNumberLine adapter. A prediction-only inherited gate keeps the observation stable; empirical updates are enabled without altering the production class. Tests verify the exact update equation and the error bound numerically for both one and two regions, including simultaneous shared-row aggregation. They also check gate/action/embedding weights remain unchanged in that case. A second test compares the same scalar update with pooled versus independently routed heads.

These are deterministic implementation checks, not training campaigns or evidence of whole-environment learning superiority.
