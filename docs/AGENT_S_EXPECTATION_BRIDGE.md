# S+ expectation-capable bridge over frozen specialists

## Architecture

This independent variant adds sensory expectations to the coherent bridge. For q=(B,A), reduction supplies C=NF(BA) and the natural successor (C,B), subject to unchanged native reduction and size budgets. Canonical C has:

- An evolved mode logit g_C: P(internal activation)=sigmoid(g_C); otherwise emit an expectation.
- An evolved categorical distribution over the existing internal pair targets.
- An evolved 24-bit factorized Bernoulli expectation readout z_C.

There is no physical motor output in the bridge interface. Dummy motor arrays required by the existing native descriptor are never sampled. Expectation bit patterns are always observations to test, including values numerically equal to a motor address. Only specialist emissions can move the environment.

The mode gate and internal target distributions evolve but do not receive lifetime updates. Initial mode logits are zero-centered Gaussian, as are readout logits. No fitness/reward gradient is introduced. External goal success remains evolutionary fitness.

## Lifetime covering

The bridge owns an immutable source input table theta0 and source expectation logits z0, plus a shared bijective 24-coordinate permutation p and evidence U. Its effective input and output columns are:

    theta[q,j+1] = theta0[q,p[j]+1]
    z[C,j] = z0[C,p[j]]

Biases, mode gates and target heads are unchanged by p. For an actually tested bridge expectation with result C and actual post-batch observation o:

    rho(i,j) = max(0, log(2) - BernoulliNLL(z0[C,i], o[j]))
    U <- 2^(-1/10000) U + rho
    p <- argmax_bijection sum_j U[p[j],j]

This is the established S+ positive-support covering rule, with exact assignment and the same numerical tie preference. Decay advances only on the bridge's own tested expectations. Specialist expectations do not update this operator. Internal activations receive no immediate empirical correction. The sampled expectation is recorded for prediction accuracy; coordinate evidence uses its originating result's source Bernoulli logits, as in ordinary S+.

A round samples the bridge mode and its expectation/target first, executes active specialist chains, applies their physical action batch, and tests all requested expectations against the resulting observation. Bridge-only requests obtain the same environment measurement without adding a motor slot or changing action order. Specialist local coactivation and coherent bridge traversal retain prior execution semantics. End-of-round fitting updates the bridge covering after this round's reactivations; all predictions and feedback use the pre-update state.

## Evolution and artifacts

The specialists are the same archived Full Build 01 final adapted left/right candidates, materialized and frozen. Evolution changes only bridge seeds, input weights, expectation readouts, mode logits and internal target heads. Each candidate training lifetime starts with identity covering and empty evidence; learned operators are not inherited. Champion assessments before and after adaptation are frozen, including left/right metrics.

- Agent schema: `crt-agent-s-expectation-bridge-v1`.
- Lifetime state schema: `crt-splus-expectation-bridge-state-v1`.
- Dedicated population/checkpoint schemas and runner prevent accidental mixing with historical internal-only bridges.
- `agent_s_expectation_bridge_experiment` supports saved candidates, STOP, resume and generation extension.

## Native CPU and GPU

`evaluate_agent_s_expectation_bridge.cpp` executes full native CPU lifetimes. `agent_s_expectation_bridge.cu` executes full CUDA lifetimes with cached native support constants, cooperative assignment and shared activation computations preserving ordered sums. Evolution and exact reduction-prefix preparation remain CPU orchestration, as in production S+. Initial validated objects avoid repeated AST reconstruction; restored/adapted states are fully validated.

Validation covers CPU/CUDA scores, operator/evidence and continuation parity; multiple-candidate result counts; frozen source/specialist preservation; no physical bridge emissions; explicit motor-address-valued expectations; no downstream-only learning; empirical evidence reconstruction from own traces; serialization and evolved head inheritance. Small GPU evolution and checkpoint resume smoke tests completed. Previous bridge tests continue to pass.

The first run uses the original mixed-direction number line. This is an experimental variant, not a claim of better performance or a new theoretical guarantee. The bridge can evolve to avoid either emission type; logs separately expose its expectation tests, correctness, internal activations and covering updates.

## Optional all-learning assessment

The CPU and CUDA APIs accept `specialist_learning=True` as an explicit opt-in. Each specialist then retains its own region-preserving covering and feedback-local evidence clock, learned from its own tested expectations. The bridge continues to learn solely from its own expectations. Source weights, lambda structure and evolved gates/target heads remain fixed. Adapted bank coverings serialize in `bank_covers` and materialize for frozen tests. Defaults and the active evolutionary training runner still freeze specialists. Native/CUDA continuation and switch-isolation tests cover this opt-in; 37 selected tests passed.


## Two-region expectation bridge (December 8)

New training sessions default to two bridge sensory regions (`--regions 2`, configurable 1–8), matching specialist regional execution. Historical serialized controllers retain their saved region count and old one-region execution. Initial feedback activates one chain per bridge region; later feedback fills vacant bridge slots while other bridge chains continue. Equal active junction pairs pool their remaining reduction budgets and execute once. Each owner independently emits either an internal activation or a sensory expectation; direct physical bridge actions remain forbidden.

Every bridge expectation in a round receives the same post-specialist-batch physical measurement, including a requested measurement when no specialist emits an expectation. Feedback is assigned to each actual emitting bridge term. Canonical bridge expectation logits provide evidence for its own global covering; feedback from specialist expectations does not update that covering. Evidence is accumulated in deterministic region order from the pre-update mappings, and one covering solve is applied after round execution. Bridge permutations preserve sensory regions. Specialist coverings remain independent and are updated only when specialist learning is explicitly enabled.

The C++ native evaluator and CUDA complete-lifetime kernel support the multi-region behavior. CPU/GPU tests cover learning off/on, opt-in specialist learning, state serialization and continuation, own-feedback evidence, pooling, no direct motors, and a small GPU evolution/resume check. The historical one-region cases remain tested.

The next composition experiment evolves a fresh two-region expectation bridge over the existing grounded left/right specialists. Specialist lifetime learning is disabled during evolution; bridge learning is enabled. Both bridge and specialists must be enabled for the planned whole-system rewired adaptation assessment, with compatible rewiring, return recovery and incompatible-exposure shielding reported separately. No claim of reliable composition plus shielding is established by implementing this combination.
