# Maxwell S+ GPU optimization and navigation audit

## Findings

On the local RTX 4070 SUPER, the installed trainer completed three consecutive warm generations in 4.62 s, including held-out testing, reproduction and atomic checkpoints. These were generations 217–219 of a local branch with 64 candidates and 768 frozen training episodes per candidate. Lifetime assessment was scheduled every tenth generation. The run below includes that cost.

The faster evaluator makes it practical to select with many more trials. A 10-generation comparison improved raw success in one branch. Evidence that the champion steers using the desired view remains weak. The 16-episode learning assessment is the dominant remaining computational cost.

## Measurement and provenance

The source was the two-GPU probe, separate from the stopped Vast production trajectory. The 202 population checkpoint has SHA-256 e3a9ac7de9efde3bef8546ef0a66260511059ee0aa7fa876a62812ae041d957f. The local exact path continued it through generation 205. Two experiments forked from the same generation-205 population and RNG states. No cloud rental was used. No production checkpoint was overwritten. The camera array's raw payload hash is b24556d2df923a62e7aa44518d550e1c5919354a176e439238ed5448e65bd989.

Both arms used seed 11, 64 candidates, 12 regions with four slots each, 9,600 joint current and goal bits, 15 translations, free turns within 64 rounds, one translation per round, 9×9 world, horizontal same-heading tasks and radius one. Fitness is reciprocal closest distance capped at one. All success percentages below are goal-zone hits. The sensor table, movement, goal criterion, lifetime assignment objective, reduction and pooling rules were unchanged. The random six-action control integrates free turns before each translation. As before it ignores the negligible probability of running out of 64 rounds due solely to turns. The prior recurrence gave turns 50% probability. Two of six uniform actions are turns. Correcting this gives 35.99% on the 250-task monitor set instead of 36.24%, and 35.43% on all 768 held tasks. The trainer checks the task hash, budget and baseline version before using a cached control.

## Time and numerical validation

| Operation | Earlier timing | New timing |
|---|---:|---:|
| Frozen training, 64 × 96, first call | 23.99 s | 5.31 s |
| Frozen training, 64 × 96, warm optimized | — | 0.86 s |
| Two fixed coverings × 250 held episodes, first call | 17.57 s | 1.29 s |
| Full checkpoint write | 9.66 s | 0.50 s |
| 24 weight-mutating children | 1.31 s | 0.28 s |

The first-call timings are single samples. The original draw order and all 13 counters matched on all 64 candidates plus both fixed-cover tests. The fast kernel assigns a warp per region, shares the MT19937 stream by index and checks sampled expectations only until the first mismatch. Every prediction still reserves 9,600 draws. Slow fallback handles excessive draw counts or memory pressure. The dense host path stores float64 tables and validates native Gaussian generation against CPython. See HOST.md and the timing logs. Always transfer checkpoint.zip for fast-host runs. An older gzip seed is not the current population.

The optional revised evaluator uses a different RNG schedule, one indexed SplitMix64 stream per task shared between candidates. It caches the linear current and desired contributions separately in float64. Addition order may differ at roundoff level. This is a new stochastic training condition. The direct and cached kernels matched every per-episode counter in a 64 × 96 replay and in the two-covering regression. It uses one GPU and shared paired wiring. It does not implement an approximate lifetime solver.

| Generations 206–215 | Original selection, optimized runtime | Revised selection |
|---|---:|---:|
| Training episodes per candidate | 96 | 768 |
| Median warm ordinary generation | 3.08 s | 1.35 s |
| Generation 210 including learning | 56.17 s | 89.11 s |
| All ten generations | 88.05 s | 110.45 s |
| Mean including learning | 8.80 s | 11.05 s |
| Mean pairs at generation 215 | 26.16 | 8.78 |

Warm ordinary medians exclude the first generation and generation 210. The revised population became smaller in pair count. These are two observed workloads, not a matched benchmark of the two kernels. The revised run evaluated eight times as many training episodes plus a learning shortlist. It did not win on total time. The remaining bottleneck is the exact one-to-one assignment within 12 regions of 800 channels after feedback-bearing rounds. A shared-memory solver experiment did not reliably speed this up and was not adopted.

## Selection and actual use of the goal

The old selection evaluates frozen candidates. Its champion assessment after 16 learning episodes cannot affect ranking. In 24 rescores of the same 64 candidates, single-batch score vectors correlated 0.044 on average. Batch winners averaged 62.25% proximity on the deciding batch and 56.52% on the other batches, barely above 56.19% population average. Pooling eight batches raised the correlation estimate to 0.352 from only three groups. Of 32 species, 21 consisted of a single candidate protected from both loss and reproduction. See audit/REPORT.md for the original diagnostic.

The experimental arm uses eight batches' worth of tasks per evaluation, per-episode randomness, global top-quarter parent selection and additional species-diverse survivors. Distinct 13-counter outcomes precede duplicates. This is a behavioral proxy, not an identity test. Half of offspring mutation opportunities perturb one random result term's action and mode logits by unit Gaussian noise without perturbing inherited sensory tables. Structural mutations remain available. On generation 210 the eight finalists each learned for one separate episode. Their learned permutations were frozen for rescoring on training tasks. The top four then got three offspring each and the bottom four one each. Other parents received two. No covering updates were inherited. The selected champion independently started from its inherited state for the usual 16-episode learning assessment. Generations without this stage still rank frozen agents. This is not lifetime learning for all candidates in every episode. The changes were tested together, so their individual effects remain unresolved.

## Matched endpoint assessment

We took the generation-215 champions, held them fixed, and scored each on all 768 held-out tasks with 24 paired policy seeds. We grounded both from identity on the same 16 training tasks and replayed the same assessment with their learned permutations frozen. The 16 grounding episodes ran together in 83.39 s on CUDA. For the goal intervention, desired views were permuted within heading, leaving start, physical target, sensor frequencies and score unchanged.

| Uniform random or champion | True target | Shuffled target | True minus shuffled, pp |
|---|---:|---:|---:|
| Uniform six actions | 35.43% | 35.43% | 0 |
| Original frozen | 37.45% | 37.57% | −0.12 ± 0.64 |
| Revised frozen | 38.99% | 38.54% | +0.46 ± 0.82 |
| Original adapted | 37.40% | 38.00% | −0.61 ± 0.72 |
| Revised adapted | 38.23% | 38.87% | −0.64 ± 1.03 |

Revised minus original is +1.55 ± 0.67 pp frozen and +0.83 ± 0.82 pp adapted. Learning changed hit rate by −0.05 ± 0.77 pp in the original and −0.76 ± 0.89 pp in the revised arm. Intervals are paired 95% t half-widths over replay seeds only. This is a single evolutionary lineage with one grounding sequence and two final champions. It does not establish a reliable improvement from lifetime learning, a general advantage for the new selection scheme or successful goal-directed steering.

The original generation-215 champion has three pairs, all reducing to one output term. Swapping desired views changed its initial pair distribution by 0.261 mean total variation, yet the induced distribution over the six actions, expectation mode and failure was identical up to roundoff. Pair selection can still affect subsequent budgets, timing and pooling. In the revised champion nine pairs reach two outputs. The corresponding variation is 0.392 at activation and 0.078 at emission. These are single-activation diagnostics, not whole-trajectory guarantees. The covering changed 99.85% and 99.81% of coordinates respectively. About half of assignments crossed the current/desired boundary. Extensive remapping alone did not yield useful steering. The trainer now logs champion_initial_output_terms, which counts available distinct normal result terms at the initial budget. It does not count realized visits.

## Reproduction

Use the project CUDA Python environment and run from the repository root. The full source population remains locally in runs/maxwell-dual/probe. For a new isolated exact continuation, copy only its checkpoint.json.gz to a new run directory, write 10 to that directory's adapt-every file and use the following with RUN set to the new directory.

```bash
export MAXWELL_FAST_FROZEN=1 MAXWELL_SPLIT_COVER=1 PYTHONHASHSEED=0
python -m static_agent_training.experimental.agent_s_plus_maxwell \
  --directory "$RUN" --axis horizontal --wiring-mode paired \
  --maxwell-views research/maxwell/optimization/maxwell-9600.npy \
  --random-grid --evolve-regions --population 64 --episodes 96 \
  --held-episodes 250 --seed 11 --resume --insertion-probability .20 \
  --fast-host --generations 205
```

For the two arms, copy the generation-205 checkpoint.zip and adapt-every into two separate new directories. Run the same command to generation 215. For the revised arm only, append the flags below. The original 6144-bit Eyes entry point remains separate. The historical logs in audit/candidate.log describe an earlier prototype without replay diversity or offspring weighting. Only baseline.log and revised.log are the final comparison.

```bash
--replay-batches 8 --global-competition --head-mutation .5 --adapt-selection 8
```

The endpoint can be checked with the bundled champions and permutations without the full source population. From research/maxwell/optimization/audit run the following. The CPU audit reproduces the action replay, consuming the prediction draws but skipping exact-bit comparison. That counter has no effect on frozen execution. The learning phase itself is native CUDA. The original audit's test and ranking scripts expect the full generation-202 gzip in seed/ only for population rescoring.

```bash
export PYTHONPATH="$PWD/../../../.." OPENBLAS_NUM_THREADS=1
g++ -march=native -O3 -shared -fPIC -ffp-contract=off audit.cpp -o replay.so
python test_audit.py
python analyze_endpoint.py
python bottleneck.py
python chance.py
```

Run final_assess.py with MAXWELL_SPLIT_COVER=1 only to regenerate the learned permutations. The installed trainer was also resumed from the revised generation-215 state in a separate directory to 219. See installed-check.log. No ongoing training or cloud billing was started by these tests.
