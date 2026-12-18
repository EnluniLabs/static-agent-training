# Can a composed S+ animal recover a skill it never practices under new wiring?

Enluni Labs • Build 001 • 11 December 2026 • Exploratory experiment

**Recommendation. Keep each specialist’s learned associations separate and let the whole animal learn a common sensor mapping.** An S+ bridge already knows how to recruit different computations. A rearranged sensor cable is a single change outside those computations. Giving every component a separate answer to that change creates extra ways for them to disagree.

I tested that distinction using five saved animals. The most informative test involved a bridge evolved with grounded, frozen specialists. After the sensor channels were shuffled, every adaptation goal started to the **left**. The one-slot animal recovered its **right** score from 26.24% to 78.02%, exactly its original right score. It could use the other specialist in the new wiring without practicing right-start tasks there. The same pattern held with the directions reversed and with two bridge slots.

## 1. What S+ already provides

In the manuscript *Structural constraints* (sections 2–5 and 7), an explanation combines a computation with the empirical associations that make it usable. The distinction matters here. S+ activates ordered pairs from a sensory embedding. For an active pair (B,A), reduction yields C = NF(B A) and the next pair (C,B) when available. A canonical result C indexes outputs inside its module. Two occurrences of C can still have different next pairs because the previous B matters. Reusing a computation does not by itself establish that two specialists agree on its interpretation.

The current implementation can reassign 24 sensory and expectation coordinates within two regions while leaving the reduction graph, action head and mode logits fixed. A package can carry separate local mappings for the bridge and its banks. A bridge with expectations has its own empirical output. An activation-only bridge recruits specialists, whose tested expectations produce sensory feedback. The latest code and saved configurations take precedence over early design notes.

The concrete prediction I took from the papers is that a consistent reassignment of the same external coordinates may simultaneously restore several routes. The prototype measures agreement of sensory relationships and motor effects. It does **not** use a structural proof or direct agreement of lambda reductions as its learning signal.

## 2. Why direct fusion lost behavior

The initial union had 56 pairs and 40 result terms. The parents shared eight pair keys and eleven result keys. The merger averaged overlapping logit rows. I reconstructed the exact saved initial union, restored selected parent rows in copies, and replayed every nontrivial start and goal on the native evaluator. Each column uses 820 cases times five common seeds.

| Frozen intervention | Left goals | Right goals |
|---|---:|---:|
| Corresponding intact parent | 83.85% | 77.83% |
| Initial union | 4.24% | 35.44% |
| Restore parent reduction seed alone | 4.24% | 34.49% |
| Restrict initial activation to parent pairs alone | 2.46% | 40.80% |
| Restore parent input rows | 4.10% | 53.22% |
| Restore parent output rows | 37.61% | 33.07% |
| Restore both sets of rows | **81.93%** | **75.56%** |
| Restore both and restrict activation | 83.85% | 77.83% |
| Evolved direct union at generation 620, inherited | 55.95% | 23.49% |
| Same generation, saved adapted state | 88.88% | 22.46% |

**The restoration rows use a separate copy for each parent.** They diagnose interference. No combined animal was given the answer about which parent to use. Preserving both sides of each association recovered most of the deficit with the union still present. Simply changing the reduction seed did little. The direct run was sampled at generation 620, not at its eventual endpoint.

## 3. A shared external mapping

I froze the effective internal mappings of each animal at its saved state. One external permutation acts on the sensory columns of every input row and the corresponding prediction columns of every expectation row. A change always starts from the preserved source. Neither evolution nor local learning runs inside a block. The original expectation and motor logic continues to execute.

The prototype records unpaired sensory summaries from 10,000 original mixed episodes. It then fits a region-preserving permutation from sensor co-occurrences at activation and directed bit changes after a single motor signal between observations. It never receives a correct wire map, paired scenes, direction labels, reward, or a goal-success target. The usual sensor contains goal information. The test harness knows the true permutation only to simulate the environment and audit the result.

**Why motor effects matter.** Reflecting position and goal simultaneously gives an exact coordinate symmetry across all 1,640 starts. Under a uniform start distribution, sensory frequencies alone cannot resolve that reflection. Across four wirings of the two-slot animal, after 5,000 episodes, the sensory-only fit was correct at 754 block ends and reflected at 774. Including motor effects gave 1,528 correct orientations and zero reflections. These are correlated observations within eight phases. The motor wires kept their meanings throughout.

## 4. Matched mixed-direction test

Every saved animal encountered the same 100,000 rewired episodes and then 100,000 original episodes with continued learning and no reset. Wiring seed 20261204. Each cell is a frozen full-grid probe with 8,200 episodes. The existing method enabled learning for every available component. The shared method used the checked whole-reference fit. Both saw calibration episodes, but only the new method retains their summaries. The learning objective, update schedule and stored state also differ.

| Saved candidate | Baseline | Existing on rewired | Shared on rewired | Existing after return | Shared after return |
|---|---:|---:|---:|---:|---:|
| Activation bridge, one slot, g680 | 82.32% | 23.16% | **82.32%** | 69.79% | 82.32% |
| Activation bridge, two slots, g608 | 77.34% | 36.52% | **77.34%** | 77.21% | 77.34% |
| Expectation bridge, one slot, g1599 | 63.98% | 62.68% | 63.98% | 49.57% | 63.98% |
| Expectation bridge, two slots, g2260 | 56.28% | 55.15% | 56.28% | 56.52% | 56.28% |
| Direct fusion, g620 | 55.67% | 49.52% | 55.67% | 55.67% | 55.67% |

The one-slot activation animal averaged 80.16% online during exposure and 80.08% during return. At the instant of the switch back, it scored only **23.24%** on original inputs. The two-slot animal scored **18.60%**. Their original computations remained available, but access depended on finding the old coordinates again. Endpoint recovery and simultaneous competence in both wirings are different measurements.

## 5. A harder test of transfer

Real deployment can change both the wiring and the distribution of tasks. A full mixed reference alone gave only 14.23% and 14.28% mixed rewired success on the left-only and right-only development cases. I therefore added a fallback that also checks reference summaries conditioned on each possible initial sensor bit value. It is free to choose any of these. The displacement sign is particularly informative on this world. This extension was developed on this problem before testing the following three additional recodings.

![Opposite-direction performance by adaptation checkpoint](opposite-direction.png)

| Bridge slots | Starting goal side during adaptation | Frozen test side | New wiring before | New wiring after | Original side baseline |
|---:|---|---|---:|---:|---:|
| 1 | Left | Right | 26.24% | **78.02%** | 78.02% |
| 1 | Right | Left | 10.32% | **86.61%** | 86.61% |
| 2 | Left | Right | 16.15% | **74.00%** | 74.00% |
| 2 | Right | Left | 13.03% | **80.68%** | 80.68% |

The rows average seeds 901–903. All 12 tests recovered all 24 coordinates and the exact opposite-direction score. Their original scores also returned after mixed re-exposure. The median time until the mapping stayed correct through the end was 6,250 episodes on new wiring (4,000–26,500) and 4,250 on return (4,000–5,000). These are retrospective block boundaries. The learner had no oracle telling it when to stop.

The held-out side was excluded from **adaptation starts**. Earlier evolution and original calibration both provided prior experience. Overshooting during an episode can expose a goal on the other side. In a separate two-slot check, 328 start/goal pairs were excluded from both calibration and adaptation. Their endpoint returned to the original 77.62%. Those pairs may have appeared during evolution.

**Who moved the animal?** I traced the opposite-side probes for wiring 901. The one-slot package took at least 93.10% of its left-task actions from the left specialist and 99.28% of its right-task actions from the right specialist. For two slots the fractions were 89.89% and 96.22%. Three actions across the four probes had ambiguous attribution in truncated batches. They count only in denominators. This supports actual reuse of both specialists.

## 6. What to build next

Preserve specialist mappings as separate readouts. Keep a common sensor permutation at the package boundary. The one-slot activation bridge is the strongest saved transfer benchmark in this study. Compare it against the expectation bridge with matched specialists before selecting a production design.

Changes in the task mix can fool the fitter. With unchanged wires, the conditional fitter temporarily reduced mixed success from 77.34% to 57.37% under left-only exposure and 51.27% under right-only exposure. Both recovered by the end. A fresh-block fit comparison left those dips in place. A rule that vetoed changes whenever the incumbent remained plausible recovered the exact opposite-side score in only 2 of 12 trials. The shorter-memory pilot also showed transient dips. A deployment version needs a better way to distinguish changing tasks from changing wiring.

Both packaged animals share the same specialist lineage. The experiment measures re-representation under permutations of familiar sensor channels and stable motor signals. It leaves the incremental contribution of lambda coherence open. A matched Agent J comparison should give both architectures the same external learner, then test whether they differ when an unfamiliar task requires composing familiar transformations. Include independent specialist lineages and a task-distribution-only control.

The prototype executes interactions and fits permutations in native C++. It is opt-in and currently CPU-only. Both calibrated packages replayed 100,000 left-only episodes to the exact saved state. The targeted suite passed 58 tests. See the module README for setup and reproduction.
