# Agent S+ input-only bridge lifetime learning

This condition composes the archived Full Build 01 specialists. Their final adapted coverings are materialized as fixed Agent S banks. Bridge lambda structure, routing heads and input source weights evolve under the existing bridge evolutionary algorithm. During each candidate lifetime only a shared input coordinate permutation changes. The bridge never emits a physical action directly.

## Correction and invariants

For each actually tested specialist expectation with frozen logits z_i and actual post-batch observation o_j, accumulate the existing S+ positive-support score:

    rho(i,j) = max(0, log(2) - BernoulliNLL(z_i, o_j))
    U <- 2^(-1/h) U + rho

Here h=10000 tested expectations. Decay advances once per tested specialist expectation, including unsupported tests, rather than per episode or global wall clock. Evidence count uses the existing S+ discounted integer-count convention. Multiple simultaneous specialist tests are accumulated in bank/region order, then the permutation is fitted once at the end of the round using exact Hungarian assignment, including the established tiny stay-on-current-coordinate tie preference. This bridge has one input region; its bijection covers all 24 sensory coordinates. Specialist region partitions remain unchanged.

    p = argmax_permutation sum_j U[p[j], j]
    theta_effective[q, j+1] = theta_source[q, p[j]+1]

The source bias is unchanged. Only the bridge input is materialized through p. Specialist input embeddings, expectation logits, mode gates, motor heads, reduction relationships, and bridge internal target logits remain unchanged during a lifetime. No reward, goal-success score, or movement-efficiency target enters this correction. All tested downstream specialist expectations contribute; there is no counterfactual specialist rollout or evaluation of an unexecuted action. This is a coordinate-alignment correction, not a gradient training the bridge's routing head.

As in the established S+ round convention, this round's reactivations use the pre-update operator; accumulated support is applied at round end. Coactivation, pooling, reduction budgets, physical batch execution and environment termination use existing bridge semantics.

## Evolution and assessments

Each training lifetime begins with identity p and empty evidence on the inherited bridge. Adaptation persists across its 500 training episodes but is not inherited through reproduction. The selected champion's inherited and post-lifetime states are evaluated separately with learning disabled. Directional held-out metrics refer to the post-lifetime state. Adapted states are saved independently under adapted-champions; the evolutionary candidate lists retain inherited parameters. Frozen specialist files are preserved separately with hashes.

The comparison condition with specialist lifetime learning enabled is not part of this run and has not been started.

## Native execution

- `agent_s_plus_input_bridge.py` / `evaluate_agent_s_plus_input_bridge.cpp`: complete native CPU lifetime and serialized operator state.
- `agent_s_plus_input_bridge_gpu.py` / `agent_s_plus_input_bridge.cu`: complete CUDA candidate lifetimes, serial episodes per candidate and native-compatible RNG stream. The production path uses 32 cooperating threads per candidate, cached Bernoulli support values, and the existing exact S+ cooperative assignment solver. The original scalar kernel remains available only as a parity reference. CPU performs exact cached lambda reduction preparation and evolution; CUDA executes interactions, feedback accumulation and assignment.
- Existing `agent_s_bridge_experiment.py --learning global-input --backend gpu`: resumable evolutionary run. `--learning off` retains the previous evaluator and behavior.

Validation covers disabled-learning identity, specialist/source immutability, fixed internal heads and structures, bijective operator, CPU/CUDA stats and evidence agreement, duplicated-candidate isolation and continued-state parity. An 8-candidate/2-generation smoke test checks evolution, serialization and post-lifetime assessment.

## Scope

This is the user-selected input-only bridge extension of S+ coordinate covering learning. The bridge has no sensory expectation output of its own. Downstream frozen predictions provide coordinate evidence; their own covering is not transformed by the bridge operator. Neither task competence nor useful bridge adaptation is guaranteed. Evidence from correlated or poorly calibrated specialist predictions can favor an unhelpful input operator; the inherited-versus-adapted held-out comparison makes this measurable.

## Full Build 01 comparison conditions

The runner now supports three explicit learning conditions:

| Mode | Bridge input operator | Specialist input/expectation coverings |
|---|---|---|
| `global-input` | learns | frozen |
| `global-all` | learns | learns independently per bank |
| `global-banks` | frozen | learns independently per bank |

The second condition uses `agent_s_plus_learning_bridge.py` and its native CPU/CUDA evaluators. Each bank owns a separate source covering, region-preserving permutation, evidence matrix and feedback-local clock. Tested bank expectations update their own covering using original source logits. The same actual feedback supplies the bridge's input evidence using that bank's current pre-update prediction logits. This preserves actual empirical attribution while avoiding a new reward or routing-gradient rule. Every operator is fitted at round end. All source weights, lambda relationships, motor heads, mode gates and bridge target heads remain unchanged during a lifetime.

The combined CUDA evaluator reuses the cooperative exact assignment solver and cached support values. Immutable Bernoulli support constants are computed once through native scalar arithmetic and uploaded; a CPU/CUDA transcendental discrepancy of around 1e-16 was sufficient to break tied bank assignments in combined updates. This setup calculation is not an agent execution fallback: full candidate lifetimes, interactions and operator updates execute on CUDA. Four-mode CPU/CUDA checks include operator/evidence agreement and continuation from adapted state.

Evolution starts every candidate evaluation from its inherited source bridge and identity operators over the archived specialist coverings. Lifetime changes are not inherited. Adapted package snapshots include all bank covering states and can be frozen for later evaluation. Mixed and directional held-out assessments remain frozen. The third mode has been validated but its evolutionary comparison has not yet been launched.

## Exact execution optimizations

The all-learning GPU path retains a reference kernel for parity. Assignment minima use warp reduction with the same smallest-column tie rule; one-warp barriers replace full-block barriers. Sensory activations compute each anchor score once per warp in shared scratch storage, retaining feature-addition order, sequential probability sums, and seeded sampling. No reduction, observation or interaction budget changes.

` scores_initial ` is the evolutionary setup API: it accepts the already validated bridge objects from reproduction and verifies fresh-state equality before upload. It avoids decoding and revalidating specialist lambda ASTs repeatedly. General restored/adapted states still use the full validator. Identical immutable source covering serialization is constructed directly from validated specialist objects. Full-population comparison at generation 55 (1000 candidates, 500 episodes) matched all counts and learned permutations exactly; evidence agreed to 1e-13. Source and pre-optimization checkpoints are preserved in the run directory.
