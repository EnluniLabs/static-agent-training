# Agent Bridge: relational composition of frozen Z+ agents

Agent Bridge is an experimental agent that learns relationships between two preserved subagents' representations. Its learned relational predictions participate in choosing which proposed emission is executed. The parent agents are not averaged, rewired, or trained by Bridge lifetime learning.

This specification defines an implementation hypothesis. It does not establish that the bridge has learned explanations, that lambda-derived structures outperform arbitrary structures, or that coordinated performance preserves standalone performance.

## Components and invariant boundaries

Each parent is an Agent Z+ candidate with its own lambda graph, embedding, continuation distribution, and optional categorical action and emission-mode parameters. Parent parameters and successors remain fixed during bridge adaptation and evolution. Parent chain state is runtime state, not a parameter update.

The bridge has its own developed lambda pairs. For an ordered pair `q=(B,A)`, its fixed successor is `q'=(NF(B A),B)` whenever development recorded that normal form. The bridge does not splice arbitrary edges into either parent.

Initially supported physical interface: the existing original number line with compatible 8-bit or 24-bit Z+ parent encodings, including the balanced 24-bit variant. Both parents must use the same sensory protocol. Parent sensory regions remain intact; the bridge has one active coherent chain.

## Relational representation

For parent `i`, let its frozen regional sensory embedding be `E_i(k | o, r)`. The bridge's observation of that parent's representation is

```
x_i(k | o) = (1 / R_i) sum_r E_i(k | o, r).
```

This is a soft distribution over the parent's anchors obtained from actual environmental observation `o`. It contains no externally supplied reward, goal-side label, movement-correctness signal, or fitness target.

For bridge anchor `q`, define learned input logits

```
h_q(x_A,x_B) = b_q + w_qA . x_A + w_qB . x_B
E_bridge(q | x_A,x_B) = softmax_q h_q(x_A,x_B).
```

The two parent anchor spaces remain distinct even when they share a lambda-pair ID. Relational learning can associate them without erasing either original representation.

Averaging across a parent's sensory regions is an explicit simplifying assumption. The bridge does not retain which region contributed a particular sensory probability.

## Relational predictions and derived emission choice

The bridge's continuation model predicts both parent representations after an emission:

```
P(k,l | q,a) = P_A(k | q,a) P_B(l | q,a).
```

Each factor is a categorical softmax with its own logits. The conditioning alphabet contains the nine existing physical action signals and one measurement request. The measurement request is an existing expectation interaction, not an added physical no-op. The genuine physical no-op remains one of the nine physical transformations and consumes an action.

The independence of the two predicted anchor labels conditional on `(q,a)` is an experimental factorization, not a theoretical necessity. It cannot express every joint correlation.

For a recorded successor `q'`, calculate exact compatibility over the Cartesian product of parent anchor spaces:

```
K_q(a) = sum_k sum_l P_A(k | q,a) P_B(l | q,a)
                        E_bridge(q' | one_hot(k), one_hot(l)).
```

Only signals actually proposed by active parent chains are eligible. Duplicate proposals do not multiply a signal's policy mass. Normalize compatibility across eligible distinct signals and apply uniform exploration:

```
pi(a | q) = K_q(a) / sum_b K_q(b)
pi_epsilon(a | q) = (1-epsilon) pi(a | q) + epsilon / eligible_count.
```

The default exploration mixture is 0.05. Zero total compatibility uses a uniform distribution. A bridge anchor with no recorded successor has no structural target and uses uniform choice for its final empirical-only emission.

There are no separately learned routing logits. Changes in empirical relational predictions and bridge embeddings change the derived emission probabilities. This does not remove the need to test whether coherence provides useful coordination.

## Deterministic execution and attribution

At episode start, activate parent A's regions, then parent B's regions, then the bridge, all from the initial observation. At each round:

1. If every parent chain is inactive, start a fresh invocation of both parents from the current observation. If the bridge chain has terminated, reactivate it from the current joint representation.
2. Sample one proposal for every active parent chain in parent A/parent B and ascending-region order. Use each parent's original Z+ emission sampler, including its explicit mode gate when present.
3. Build the sorted set of distinct offered physical signals and measurement requests. Compute the bridge's derived policy and sample a signal.
4. Uniformly choose one originating proposal among proposals of that type; this consumes a draw even when only one proposal matches.
5. Sample the predicted parent A and parent B anchors, in that order, from the selected bridge prediction row.
6. Execute one physical action or request one measurement. The bridge always obtains the resulting actual environmental observation, including after a physical action.
7. Calculate both local corrections from pre-update values. Advance only the selected parent chain to its fixed successor; unselected parent chains remain paused. Advance the bridge to its fixed successor, or mark it vacant after a terminal emission.
8. A selected measurement request refills vacant parent regions using actual feedback, in A/B and region order. An action does not refill parent slots. No further activations occur after environmental termination.
9. Apply the bridge corrections; parent parameter tables never receive corrections.

The bridge's physical feedback is a new interface layer, not a modification to standalone Z+'s asymmetric learning semantics. Parent expectation bytes are still sampled, but the bridge groups expectation requests into one measurement operation. The parent byte itself is not used as the bridge's relational prediction or empirical target.

Unselected proposals consume sampling draws but have no physical effect and do not advance their origin chains. Traces retain the chosen parent, region and anchor, making action consequences attributable. The action budget is shared and unchanged: twelve physical transformations, with a separate round limit. Measurement requests consume rounds but do not consume physical actions.

## Lifetime corrections

For the selected signal `a`, draw relational expectation labels `(k_hat,l_hat)` before physical execution or environmental observation. Execute the selected physical transformation, or request a measurement. Read the actual resulting environmental observation `o_next` and calculate the two frozen-parent distributions `x_A(.|o_next)` and `x_B(.|o_next)`.

Empirical loss is the cross entropy of these observed soft representation targets under the two predicted distributions:

```
L_emp = -sum_k x_A(k|o_next) log P_A(k|q,a)
        -sum_l x_B(l|o_next) log P_B(l|q,a).
```

For each prediction logit, the update is `eta_emp * (observed_probability - predicted_probability)`. Only the selected `(q,a)` prediction row changes. Actual observations are used to measure consequences through the frozen parent embeddings; they are never treated as action targets.

Structural loss is

```
L_struct = -log E_bridge(q' | one_hot(k_hat), one_hot(l_hat)).
```

The embedding update is the softmax cross-entropy correction toward the fixed successor. Its input is the exact sampled relational expectation, even when that expectation disagrees with the post-action representation. It does not substitute the actual observation for the sampled expectation.

Both losses and corrections use the same pre-update parameter state. Corrections are then applied to their separate parameter groups. No success or fitness gradient enters lifetime learning. The structural correction uses continuous cross entropy, without Z's absolute 0.1 compatibility trigger; this is an explicit new-agent choice.

Modes: `off` changes neither group; `empirical` changes relational prediction logits; `structural` changes bridge embedding parameters; `both` enables both. Default rates are independently configurable 0.05. Parent parameters remain unchanged in every mode.

## Interpretation and limitations

The observable claim is that predictions about the joint representations become empirically better and constrain behavior. Agreement with a parent's modal embedding anchor is not equivalent to a correct physical-world prediction. Cross entropy and actual task outcomes must be reported separately.

Frozen parent weights preserve stored capabilities, but arbitration changes execution and the shared physical budget. Consequently the combined agent is not guaranteed to retain either parent's standalone task score. Unselected proposals may be paused; they are not automatically executed in parallel.

A parent with a collapsed or uninformative embedding gives the bridge little useful representational evidence. Small empirical loss can therefore reflect easy or collapsed targets. Monitor sensory discrimination and compare against frozen or structurally randomized controls before claiming explanatory composition.

The bridge learns mappings and relation predictions during a lifetime. Its own candidate coherent structure is developed and can be evolved between lifetimes. This implementation does not autonomously invent new lambda structure within a lifetime.

The exact Cartesian compatibility calculation costs at least the product of the parent repertoire sizes. Full native CPU execution removes Python calls from the lifetime loop but does not eliminate that scaling. No Monte Carlo replacement or approximate compatibility rule is silently used.

## Reproducibility and acceptance

Python is the reference semantics; native C++ executes complete lifetimes. Serialization records both complete original parents and the bridge parameters under a distinct Bridge schema. Frozen evaluations adapt only private copies, do not change the saved candidate, and use seeded sampling. Evolution and held-out evaluation remain separate from local corrections.

Required tests cover exact compatibility, normalization, independently configurable corrections, sampled structural versus observed empirical targets, pre-update calculation, immutable parent parameters and all three successor graphs, proposal provenance, terminal handling, seeded determinism, round-trip serialization, Python/native parity without Python callbacks, and resumable evolution. Workspace tests cover launch, candidate export, assessment and playback where implemented.
