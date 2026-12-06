# Agent S lifetime-learning implementation audit

The required behavior is empirical expectation-error correction of input embeddings as well as term-level output interpretations. The output-only implementation at discovery did not meet that requirement.

## Confirmed defect at discovery

`native/evaluate_agent_s.cpp` accepts input embedding weights through a const pointer. The only accumulated lifetime gradients update term-level expectation logits. The bindings return adapted expectation rows but no adapted input embedding rows. Workspace playback likewise retains only expectation rows. The S bridge rejects lifetime learning entirely. These are implementation gaps, not evidence that the representation is resistant to forgetting.

The previous S and S-bridge training runs used lifetime learning off. Their frozen navigation results remain measurements of that configuration. No Lights Out adaptation was run after discovering this defect.

## Credit-assignment decision

The requirement that empirical errors update input embeddings is settled. A unique gradient does not follow from that requirement alone. Two possible mechanisms have different meanings:

- Latent posterior responsibilities: for hypotheses compatible with the actual executed interaction history, form a prior w, use the feedback likelihood under each result-term decoder, and normalize r_q proportional to w_q O(o|C_q). A conditional mixture likelihood yields input-softmax direction r-w and responsibility-weighted output corrections. This must not grade an alternative action with feedback produced by a different action. Traversal and pooling must retain enough provenance to identify compatible hypotheses.
- Sampled-activation credit: use the tested expectation's error to correct its originating input selection. This requires an explicit stochastic credit-assignment objective, sign, scale and eligibility lifetime. It is not equivalent to the mixture gradient.

Selecting an arbitrary one while calling it mathematically necessary would introduce an unagreed learning rule. Both require immutable reduction relationships, independently preserved bank mappings, pre-update gradients, deterministic shared-parameter aggregation, and persisted adapted weights. Neither guarantees learning or retention.

The user selected correction of only the activation that produced the tested expectation. The native implementation now tracks and corrects those actual activations. See AGENT_S_SPEC.md for the explicit loss, sign, magnitude, provenance, aggregation, and limits. The posterior approach remains deferred.
