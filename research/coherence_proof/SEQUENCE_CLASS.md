# The class of sequences permitted by the lambda coherence condition

## Definition and scope

Use the actual function-first pair condition:

    t_{k+2} = NF(t_{k+1} t_k).

Terms are closed lambda terms modulo alpha equivalence, represented canonically. NF is partial: a sequence is admissible only as far as the required normal forms exist. This document concerns sequences of lambda terms linked by this condition, not a separately imposed physical isomorphism. No action semantics or learning premise is assumed.

Let C_L(U) be the class of length-L sequences (t_0,...,t_{L-1}) whose first two terms belong to U and that satisfy the recurrence at every available index. Unless stated otherwise, later terms need not lie in U. Take L>=2.

## Theorem 1: two-term determination

Each ordered initial pair (t_0,t_1) admits at most one coherent sequence of length L, and at most one infinite coherent sequence.

Proof. Given t_k and t_{k+1}, the recurrence uniquely fixes t_{k+2} if its normal form exists. Induction fixes every later term. If a required normal form does not exist, no longer coherent extension exists. Two infinite extensions would differ first at some finite index, contradicting the finite result. QED.

This is stronger than saying a particular stored link is fixed: there is no independent freedom to choose later terms once the two starting terms are selected. Existence is not guaranteed by uniqueness.

## Corollary 1a: finite prefix counting

If U has m elements, then |C_L(U)| <= m^2 for every L>=2. If all terms must also remain in U, the same upper bound holds. Without the coherence restriction there are m^L length-L sequences over U. Thus for sequences entirely in U the admissible fraction is at most m^(2-L), for m>=1.

Proof. Mapping a coherent sequence to its first two terms is injective by Theorem 1. There are m^2 such ordered pairs. QED.

The bound counts sequences of a fixed length, not the total number of prefixes of all lengths. It need not be tight: divergence or leaving a finite allowed vocabulary can eliminate initial pairs. It also applies only to fixed finite U, not an unbounded growing repertoire.

## Corollary 1b: no new conditional sequence entropy

For any probability distribution on coherent length-L sequences over a finite U,

    H(t_2,...,t_{L-1} | t_0,t_1) = 0,
    H(t_0,...,t_{L-1}) <= 2 log_2(m).

Consequently H(t_0,...,t_{L-1})/L tends to zero for a family of such distributions as L grows with U fixed.

Proof. The suffix is a deterministic function of the initial pair. The chain rule reduces joint entropy to initial-pair entropy, whose support has size at most m^2. QED.

This is a statement about term-chain uncertainty only. Emitted signals, observations, stochastic activation, and switching among chains can have nonzero entropy. Zero conditional entropy does not imply easy prediction or cheap normalization.

## Theorem 2: meeting chains share their entire future

Let t and u be coherent sequences. If

    (t_i,t_{i+1}) = (u_j,u_{j+1}),

then t_{i+r}=u_{j+r} for every r for which both extensions are defined. In the mathematical partial recurrence, their maximal remaining extensions have the same domain as well.

Proof. The two equal consecutive terms provide identical initial data for the recurrence. Apply Theorem 1 to both suffixes. Whether the next normal form exists is identical for equal applications, so neither maximal suffix can stop earlier than the other. QED.

Sharing ONE term is insufficient: the next application also depends on its preceding term. Equality here is canonical term equality, not similarity of learned embeddings or sampled outputs. A truncated implementation can stop one execution earlier due to budget, without contradicting mathematical coalescence.

## Theorem 3: finite-repertoire trajectories terminate or become periodic

Let Q be a fixed finite set of ordered pair anchors, |Q|=N. Restrict coherent successor traversal to edges whose target is in Q. Every trajectory either stops at an undefined/out-of-repertoire successor or eventually repeats a pair. Once a pair repeats, the remaining pair trajectory is periodic. The transient length mu and cycle length p obey mu+p<=N.

Proof. If N transitions are executed without stopping, N+1 visited anchors contain a repetition. Choose the first repeated anchor. Determinism makes its subsequent successors repeat, by Theorem 2. Before that repetition there are mu+p distinct anchors, no more than N. QED.

The number of length-h pair trajectories in this fixed repertoire is at most N, because each start permits at most one trajectory. The unrestricted count over N anchors would be N^h. This result requires neither normalization of every possible lambda application nor a claim that the infinite lambda universe is ultimately periodic.

## Lambda-specific content versus generic determinism

Two-term determination and coalescence follow from having a well-defined partial function on ordered pairs. They also hold for any deterministic recurrence t_{k+2}=G(t_{k+1},t_k). Finite-state eventual periodicity is even more general. These are real consequences of the coherence condition, but do not distinguish lambda normalization from all arbitrary deterministic rules.

The stronger lambda-specific restriction is not just uniqueness. It is that an allowed triple must satisfy the computational equation

    t_{k+2} = NF(t_{k+1} t_k),

rather than merely being any unique table entry. To claim an advantage over other recurrences, one needs an additional theorem about which triples, junctions or whole graphs this equation can realize. No universality, compression superiority, or impossibility of realizing arbitrary finite functional graphs is established here.

## What this establishes

The coherent sequence class has constrained continuation: two initial terms determine the entire available future; equal pair contexts force identical suffixes; a finite repertoire permits only boundedly many distinct fixed-length trajectories, each ending or entering a cycle. These statements are about the requested sequence class directly and do not assume that a physical environment is already modeled correctly.
