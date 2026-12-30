# Maxwell learning diagnostic

This audit uses the saved two-GPU probe champion at generation 202 and the checkpoint population bred to enter generation 203. All 64 candidates were held constant for repeated evaluations. No cloud resources were accessed, and none of the probe files were changed.

## Frozen scoring and adaptation

The current color trainer explicitly sets evolution_learning to frozen. Every branch scoring these 64 candidates passes learning=False. At the configured interval, only the already selected winner adapts for 16 disjoint training episodes. This cannot select for the ability to benefit from lifetime learning. Expectation emissions still occur and trigger coactivation when the covering is frozen.

## Causal cue intervention

A native CPU diagnostic reproduces the saved champion's training score 0.5894763125, 34/96 hits and 8,203 tested predictions. Frozen held performance reproduces 0.643173984, 94/250 hits. Each of these 250 episodes averaged 82.89 expectations, 127.29 coactivations, and 87.82 motor proposals with 15.65 executed, counting turns. The single-translation rule and early termination discard 82.2% of proposals. This does not establish that executing them all would help.

Using 24 replay seeds, each covering all 768 held tasks, compare correct target views against desired views permuted within heading. Physical target, start, reward, heading and target-view frequencies stay fixed. Replays start with the same seed for each arm. The RNG streams can diverge with actions. The true cue scored 34.84% hits versus 35.35% shuffled. Paired difference was −0.51 percentage points, with approximate 95% t interval [−1.49, +0.47] over replay seeds alone. Mean proximity was 62.02% versus 62.30%. At initial activation the modal pair changed for 56.59% of region and task combinations, and mean total variation was 0.550. The goal input reaches the pair selector, with no detectable net steering benefit under this intervention. These are results for one champion.

## Selection reliability

24 complete batches of 96 training tasks from the generation 203–226 task and policy seed sequence were replayed on the same 64 candidates. Mean Pearson correlation between two score vectors was 0.044. One-batch winners averaged 62.25% proximity on the deciding batch and 56.52% on the other 23, against 56.19% population mean. Correlation rose to 0.352 across three nonoverlapping groups of eight batches, a noisy estimate. Common per-episode random draws across candidates gave mean single-batch correlation 0.055. Matching additional slot-specific draws gave 0.033. There is no compelling evidence for slot matching.

There are 32 species, 21 of them singletons. Each singleton automatically survives and receives no offspring in that generation. Species membership can subsequently change. Within-species selection and independent ranking noise act together. Assigning a fixed quota by species size provides little global pressure to increase the representation of stronger parents.

An optional patch keeps the global top quarter, reserves the remaining survivor places for high-scoring unrepresented species, then distributes the other half of the population as offspring of the top quarter. This changes selection, not agent execution, geometry or scoring. With the original RNG scores and independent re-evaluation from two additional RNG schemes, offspring-weighted parent fitness improved from 56.34 to 56.43% at 96 tasks and from 56.35 to 56.65% at 768 tasks. This pertains only to parent quality on this population. It does not demonstrate improvement in evolved offspring, and 768 tasks increases compute. Do not make this an implicit change to the benchmark.

## Reproduction

Run in the learning-audit sibling directory with the same Python environment, setting OPENBLAS_NUM_THREADS=1. Compile with g++ -march=native -O3 -shared -fPIC -ffp-contract=off audit.cpp -o replay.so. Run test_audit.py, paired.py, exact.py, common.py, inspect_selection.py and compare_selection.py, in order. The diagnostic assumes the fixed paired 12-region 9600-bit geometry and identity covering of this particular frozen checkpoint. The CPU model uses precomputed actual and desired linear logit contributions, which can differ at roundoff level, and advances MT19937 by all unsensed prediction draws. It does not compute exact-bit prediction matches, which have no effect on frozen navigation. It is not a general replacement for the S+ evaluator. The CPU run used six threads, ~0.16s per warm batch of 64 × 96 episodes and 4.4s one-time model reconstruction and activation table preparation in addition to 5.6s to load JSON. This is evaluation-only timing.
