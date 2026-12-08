# Structural shielding under coherent bridging

2026-12-06. Companion to [BRIDGE_CONTEXT_AND_SHARING.md](BRIDGE_CONTEXT_AND_SHARING.md), [SPLUS_COVER_TRANSFER.md](SPLUS_COVER_TRANSFER.md), and [EXPLANATORY_TRANSFER_VALUE.md](EXPLANATORY_TRANSFER_VALUE.md). Conditional mathematical results and source audit; no native experiment or Lean verification.

## 1. Environmental interpretation

Let L(E) be the permissible effectively specified transformation sequences in environment E (finite sequences, or computable infinite sequences where defined). For an explanatory covering, let S(E) be the collection of coherent paths/modules that represent these sequences. This is relative to the chosen grounded interpretation, not a canonical set determined by L(E) alone. Representability does not imply the learner already knows the mapping, that each allowed sequence is compressed, that distinct environments have disjoint term repertoires, or that prohibited environmental transitions are incomputable.

To discuss learning interference, associate to a structure the actual stored parameter identities and all parameters on which its distributions depend. Separate syntax, parameter identity, normalization/selection domain, and runtime state. Two different paths may share a result row; conversely two copies of the same lambda syntax may have bank-qualified independent rows.

## 2. Exact shielding

Let W_t be the vector of learned parameters. Write W_(t+1)=W_t+Delta_t; the support of Delta_t includes all nonlocal effects of the update, not just the selected anchor. Let P be the dependency set of an old structure's fixed-context distributions. If the graph, readout conventions and target/normalization domains of those distributions are unchanged and Delta_t restricted to P is identically zero for every new-environment update, then W_T restricted to P equals W_0 restricted to P by induction. Its fixed-context distributions are identical for all T.

Sufficient condition: new-environment feedback credit and every resulting update remain within a separately parameterized, closed module set disjoint from P; no shared covering, optimizer, mutation, normalization-domain change or other side effect modifies P. This is a write-isolation theorem, not the assertion that semantic separation guarantees credit separation.

More specifically, local result-indexed expectation learning writes only rows of actual tested result terms, so an untested result row is invariant if no alias/shared/global update writes it. Under uninterrupted traversal of disjoint result sets, this yields exact expectation-row shielding. Merely disjoint pair sets do NOT suffice because their results can coincide. A bridge can prevent updates to an entire inactive independent bank if no feedback credit enters it. With frozen banks, exact protection follows even when a bank is activated incorrectly. That is imposed immutability, not emergent environmental recognition.

## 3. Source audit: the scope of current S/S+ shielding

Sources: [native bridge](../static_agent_training/native/evaluate_agent_s_bridge.cpp), [input learning](../static_agent_training/native/agent_s_learning.hpp), [native Python bindings](../static_agent_training/experimental/agent_s_bridge_kernels.py), [bridge model](../static_agent_training/experimental/agent_s_bridge.py), [S+ bridge spec](../docs/AGENT_S_PLUS_LAMBDA_COVER_BRIDGE.md).

- The S+ covering bridge currently evolves the controller over two frozen bank instances. Identical source ASTs have independent representational tables. The wrapper runs with learning off; specialist parameter retention is guaranteed by freezing, regardless of routing accuracy.
- In the generic S bridge, the native runtime supports input/empirical lifetime learning on copies of bank embeddings; empirical mode also updates tested expectation rows. retain_lifetime can preserve those adapted copies. Thus generic bank learning is not universally frozen. An expectation row is updated only when a tested emission references it; feedback input credit follows stored origins/lineage (which can be pooled).
- InputLearning.correct explicitly iterates every pair q within the credited table, including unselected pairs, with coefficient proportional to (1[q=selected]-probability[q]), on the bias and active sensory coordinates. Finite-logit softmax assigns positive mathematical probability to every candidate, so an unselected, semantically unrelated pair in the same table can change. The positive-support rule suppresses zero-support events, not this competitive coupling on a supported event. Entire uncredited bank tables can remain unchanged; individual unselected rows within a credited table cannot generally be guaranteed unchanged.
- Bridge routing rows have finite logits over every bank/pair and controller/pair target; natural successors can be overridden by internal routing. Thus structural separation alone does not enforce zero cross-bank activation probability. Bank-local feedback can refill slots. Routing logits are fixed during the native lifetime in this implementation, but can change across evolutionary controller training. Controller sensory embeddings may change in generic lifetime modes. Source bank protection does not imply old controller protection.
- A global S+ covering intentionally changes every input/output interpretation in the associated bank, including unseen rows. Its immutable source is recoverable, but the currently materialized distributions need not remain unchanged. Separate retained coverings can isolate incompatible interpretations; the bridge must still select the correct one.

## 4. Shared terms: exact limitation

Suppose two paths reduce to a common result c, and old and new environments require target distributions p and q for that result in the same parameter namespace. If p!=q, no single context-free result row rho can be exactly correct in both. By the triangle inequality,

    max(TV(p,rho),TV(q,rho)) >= TV(p,q)/2.

If exact old protection imposes rho=p, new-environment error is TV(p,q). This is not a defect of beta reduction; it is the necessary cost of incompatible shared empirical semantics. Separate result identities or environment-qualified coverings (or an additional conditioning mechanism) are required for exact simultaneous fit. Compatible semantics permit transfer; finite stochastic updates still need not preserve exact old parameters. The analogous statement applies to expectation output distributions.

This exposes a tension: result sharing is the mechanism of generalization, but it is also a potential route for interference. Structural shielding needs to cut incompatible parameter sharing, not all sharing. In particular, new environments with overlapping abstract coherent structures need not overwrite old coverings.

## 5. Probabilistic shielding and finite-horizon retention

Let A_t be the event at update opportunity t that any write reaches protected dependencies or a routing/normalization change compromises their fixed-context distributions. Include bank feedback and credit, not merely bridge activations. Suppose conditional on the past and on no previous compromise, Pr(A_t | history)<=epsilon_t for deterministic bounds epsilon_t in [0,1]. Then by conditioning,

    Pr(no compromise through T) >= product_(t=1)^T (1-epsilon_t)
                                  >= 1-sum_(t=1)^T epsilon_t.

On that event the theorem in section 2 applies. No independence assumption is needed. A small leakage probability bounds finite-horizon risk, not permanent protection. This is a sufficient guarantee; a write need not actually harm behavior. If a persistent positive lower bound on conditional leakage exists, the probability of avoiding leakage forever is zero (iterate the complementary upper bound); that does not imply eventual catastrophic forgetting.

For a fixed Bernoulli expectation logit z with per-update absolute drift <=eta, after m writes the change in sigmoid(z) is <=min(1, m*eta/4), because sigmoid has derivative at most 1/4. The native empirical update contains terms eta*(y-p); if multiple contributions accumulate, count individual contributions or otherwise bound their combined magnitude. This is an illustrative drift bound, not a statement that native leakage rates or write magnitudes have been measured.

## 6. Full behavioral retention is a stronger property

Freeze old specialist parameters AND their old bridge input/routing distributions, old target identities and normalization domains, relevant structure/scheduler/budgets and environment dynamics. If new modules cannot enter execution of the old policy, then returning to the old environment gives the identical stochastic trajectory law, by coupling executions with the same initial state and random draws and inducting over steps. If the old bridge is changed or newly accessible targets renormalize its softmax, this conclusion need not hold even when every old bank is byte-identical. Appending finite-logit targets to an existing softmax generally changes the old normalized probabilities.

More generally, if the old and adapted full transition kernels (including internal execution state) have total variation distance at most epsilon_t on every reachable common history at step t and start with the same distribution, sequential maximal coupling gives trajectory-TV at most 1-product_t(1-epsilon_t)<=sum_t epsilon_t. Any binary task success probability differs by no more than this bound. This is a conditional retention bound, not an estimate of native controller drift.

## 7. Research implication and test

A coherent bridge provides an architectural place to direct both activation and empirical credit. An ideal environmental partition with closed learning domains yields shielding, while common result identities can still support transfer across compatible paths. Coherence alone cannot identify the correct partition; nor is isolation unique to coherence. The distinctive research question is whether coherent structure and empirical criticism can discover the appropriate partition without external environment labels or hard-coded tasks.

Test three levels separately after sequential E1 -> E2 -> E1 training (no replay unless reported): (i) result-row retention and bank/table parameter drift, (ii) old activation/routing distributions on fixed probes, (iii) old task success and execution cost. Compare frozen banks, trainable banks with unrestricted routing, and a separately specified context-qualified credit/covering condition. Use actual bank/pair/result/feedback traces, test cross-bank leakage and shared-result conflicts, distinguish immutable-source recovery from automatic old-context selection. Compare within-bank input-row changes against the theoretical softmax coupling. Include compatible and incompatible environment pairs; a context label used only for evaluation must not be supplied to the agent.

No runtime changes, no training or Lean verification. The formal result is conditional write isolation and a limitation on incompatible sharing, not a proof that native S+ autonomously avoids catastrophic forgetting.
