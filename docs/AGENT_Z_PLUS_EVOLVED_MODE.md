# Z+ evolution-only emission mode

Enable **Evolution-only act/expect gate** in the Z+ session menu, or pass
--evolved-mode to the CLI. The option also enables independent categorical
action probabilities. Existing running sessions and historical artifacts retain
their previous behavior. This variant supports the number-line environment.

Each pair has one mode logit g and nine categorical action logits u.

P(action | q) = sigmoid(g_q)
P(action a | action, q) = softmax(u_q)_a

The original factorized Bernoulli continuation parameters now exclusively
describe sensory expectations. An explicit gate draw occurs first. In action
mode, the categorical action head selects a fixed environmental transformation.
In expectation mode, all sensory bits are sampled from the prediction model.

The environment receives the explicit emission mode. An expectation whose
bytes happen to match a physical action code remains an expectation. A physical
action emission executes its chosen transformation and has no immediate error
target, preserving Z's asymmetric feedback convention.

Empirical corrections update the expectation Bernoulli parameters toward the
actual observation. Structural corrections use the sampled expectation and
fixed coherent successor to update the sensory embedding, with the existing
compatibility threshold. Neither correction updates the mode logit or physical
action head. Consequently a prediction update toward empty neighboring cells
cannot turn off physical actions through shared motor bits.

Evolution initializes, mutates, inherits and selects all three parameter groups.
The mode and action logits remain fixed within each lifetime. Merge averages
shared pair parameters independently for expectations, embedding, mode and
action heads, preserving unique rows. Different head/gate variants cannot merge.

Python and native CPU implement the same draw order, explicit feedback
classification, shared round observation, and local learning. Both batch and
vote action policies are supported. Neighbor input and the historical byte
input both have native entry points. The default chain-slot limits remain.

The schema is crt-agent-z-plus-evolved-mode-v3. JSON candidates and training
checkpoints store mode_logits, action_logits, and evolved_mode settings.
Native evolution, merge, save/load and resume have a deterministic smoke check.
Unit tests cover native parity across all learning modes and policies, fixed
lifetime mode/action parameters, explicit prediction/action classification,
and physical actions remaining possible when predictions favor all-zero bits.

This change addresses an identified pathway for action suppression. It does
not establish that the remaining structural/empirical objective preserves
competence or improves performance. Those claims require new experiments.
