# NEO evolved actions and adaptive emission type

New spatial NEO populations use schema `crt-agent-neo-emission-v3`.
Historical opaque-v1 and spatial-v2 candidates retain their emission semantics.
The currently running process keeps its existing candidate schema.

## Three distributions per pair

Let g be a mode logit and p = sigmoid(g) the expectation probability.
Let a be a softmax over the adapter's fixed physical-action signals.
Let e be a softmax over all remaining representational signals.

The joint probabilities are P(action,j) = (1-p) a(j) and
P(expectation,j) = p e(j). The implementation samples the equivalent combined
categorical distribution with one seeded random draw. Initial mode logits are
zero, giving a 50 percent expectation probability independently of alphabet sizes.

The environment retains its existing physical signal mappings. Evolution
mutates and selects action logits, mode logits, expectation logits, embeddings,
and lambda development seeds. Lifetime learning never modifies action logits.
Thus lifetime corrections can change whether an action occurs but cannot change
the conditional probabilities of which physical action is chosen at that pair.

## Explicit experimental mode rule

Only expectation emissions receive immediate observation feedback, as in Z.
For an actual observation o following an expectation emission, the empirical
joint likelihood loss is

L = -log p - log e(o).

With empirical rate eta, the updates calculated from the pre-update snapshot are

g <- g + eta (1-p)

v_j <- v_j + eta (1[j=o] - e(j)) for expectation logits only.

No action logit is updated. No immediate update occurs after an action emission.

This rule reinforces expectation emission whenever expectation feedback occurs.
Its magnitude is not scaled by whether the sampled prediction was correct.
It does not establish that expecting was preferable to acting, and it can drive
expectation probability upward with repeated feedback. This is a declared
experimental assumption, not a mathematical solution to choosing useful
emission types. Evolution can change inherited mode preferences between
generations. There is no reward gradient or invented action error.

Structural learning retains the existing sampled-expectation successor loss and
embedding correction, including its compatibility threshold. It modifies
embedding parameters only and supplies no additional mode gradient.

Empirical mode enables both the expectation and mode updates. Structural mode
enables embedding updates only. Both enables all of these corrections. Off
retains frozen lifetime parameters. Independent chains use their own origin,
sample, and successor with shared post-batch feedback and deterministic
aggregation from pre-update parameters.

## Integration

The existing NEO CLI and workspace fresh number-line sessions create this
schema. Python and native CPU evaluators implement the same conditional
softmaxes, mode update, sampling, and learning modes. The existing four-neighbor
combined signal, four default partitions, and one-chain-per-partition limit
remain the spatial setup.

The continuation table stores one logit per symbol followed by the mode logit.
Separate normalizations define the physical and representational distributions.
Binary checkpoints, JSON candidates, evolution, merge, and resume preserve the
schema and adaptive_emission flag. Merging candidates with different emission
schemas is rejected. Old schemas remain loadable and reproducible.

Run a new native session with
`python -m static_agent_training.experimental.agent_neo_experiment --backend native --regions 4 --learning both --workspace-directory runs/CHOOSE_NEW_DIRECTORY`.

No training campaign or performance claim accompanies this implementation.
