# Independent evolved Z+ action probabilities

Enable the Z+ setup checkbox **Independent evolved action probabilities**, or
pass --categorical-actions to the Z+ CLI. This is an opt-in variant.
Existing runs and historical candidates retain their original behavior.

Each lambda pair has nine categorical physical-action logits, ordered by the
adapter's fixed physical signal alphabet. Their meanings remain environmental.
The action head softmax is independent of the Bernoulli output-bit parameters.

Sampling first draws the original output bits. The original environment mapping
determines whether this is an action opportunity. If so, one extra seeded draw
selects a fixed action signal from the categorical head, replacing the motor
byte. The remaining sampled bytes are retained. If the sampled byte is an
expectation, the head is bypassed and the expectation is retained.

Let B be the original Bernoulli signal distribution, and A its action subset.
The existing action opportunity probability is alpha = sum over s in A of B(s).
Conditional action probabilities are softmax(u)_a, so

P(action a) = alpha softmax(u)_a.

Each expectation retains its original emission probability. The gate can still
change through evolution and the existing expectation-only empirical bit
updates. Lifetime updates never modify u. Physical action meanings and their
relative opportunity budget are unchanged.

Evolution initializes, mutates, inherits, and selects u alongside the existing
weights. Shared pair action-head logits are averaged by the existing merge
tool. Distinct head presence is treated as incompatible for merging.
JSON artifacts use crt-agent-z-plus-categorical-actions-v2. Checkpoints preserve
the categorical_actions setting. Python/native CPU follow the same sampling
order and conditional probabilities, including batch and vote policies.

Only number-line sessions currently support this variant. The combined
four-neighbor input and original distance-only input both have native paths.
Existing neighbor observations and chain limits are preserved.

Tests cover Python/native parity, frozen action-head parameters across lifetime
learning modes, selecting each five-step action independently, serialization,
and merge preservation. A small native evolutionary smoke run verifies
checkpoint and resume. No performance improvement is claimed before training.
