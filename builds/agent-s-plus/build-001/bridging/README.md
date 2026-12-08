# Full Build 01: bridging

## Condition 1 — frozen specialists, learning bridge

Run: `/home/enluni/projects/static-agent-training/runs/splus-full-build-001-frozen-specialist-bridge-20261207-011937`

1000 candidates, 1000 generations, 500 episodes, mixed-direction original number line, seed 11, speciation on, CUDA lifetimes. Both archived final adapted specialists are frozen. Only the bridge input coordinate operator learns from downstream tested expectation feedback; bridge internal output mappings evolve but receive no lifetime updates. Each candidate lifetime starts from its inherited bridge with identity operator and empty evidence. Learned operators are not inherited.

See the run protocol, histories, source snapshot, checkpoints and adapted-champions for provenance. Condition 2 has not been started.

## GPU optimization at generation 13

Resumed from the same generation-13 checkpoint with cached likelihood support and 32-thread cooperative exact assignment. Same-population, same-task 1000 x 500 validation: original evaluator 51.99 s; cooperative evaluator 11.69 s (4.45x faster). All metric counts and learned permutations matched exactly; evidence agreed within 1e-13. All 29 selected tests passed. The pre-optimization checkpoint and both implementation versions are preserved in the run directory.

## Condition 2 — bridge and specialists learn

Condition 1 stopped cleanly at generation 177. New run: `/home/enluni/projects/static-agent-training/runs/splus-full-build-001-all-learning-bridge-20261207-023428`. Same archived specialists, fresh seed-11 bridge population, 1000 candidates x 500 episodes x 1000 generations. All three covering states adapt independently during each training lifetime and reset for each new candidate evaluation; no lifetime state is inherited. The bridge input operator learns from current pre-update specialist prediction logits; bank input and expectation mappings use their respective immutable source logits. All lambda structures and bridge internal output mappings stay fixed within a lifetime. CUDA cooperative/cached path is used.

Condition 3 is recorded in `conditions.json`: bank lifetime learning on, bridge lifetime learning off. It has not been launched.

## Sequential 100-generation pipeline

User capped condition 2 at generation 100 and queued condition 3 for 100 generations. `run_pipeline.py` owns both processes sequentially: condition 2 resumes its existing population; condition 3 starts from fresh seed-11 bridges over the same archived specialists. A failed or manually stopped condition halts the pipeline rather than starting the next run. `pipeline-status.json`, `conditions.json` and `CURRENT_RUN.txt` identify progress.

## Condition 4 — all lifetime learning off

Fresh seed-11 bridge evolution, 1000 candidates, 500 episodes, 1000 generations, mixed direction, speciation on, GPU. Both archived adapted specialists remain fully frozen. Bridge lifetime learning is off; only bridge evolution changes parameters. Run: `/home/enluni/projects/static-agent-training/runs/splus-full-build-001-no-lifetime-bridge-20261207-025851`. Condition 2 was stopped at generation 47; condition 3 remains unstarted and its automatic queue is cancelled.

## All-learning optimization at generation 55

Paused and resumed the same checkpoint with warp-level exact minima, shared sensory activation preserving ordered sums, and reuse of validated evolutionary objects instead of repeated specialist AST reconstruction. Same-population 1000 x 500 test: evaluation 17.34 to 7.07 seconds (2.45x); all scores, update counts and learned permutations matched exactly; evidence tolerance 1e-13. All 31 selected tests passed. Source snapshots, original kernel and pre-optimization checkpoint retained.

Final optimization validation checks all 1000 returned candidate rows explicitly: 17.52 to 7.11 seconds per evaluation (2.47x), all metric counts and operator permutations exact, evidence tolerance 1e-13. The profiling result-packaging bug was fixed before any generation advanced; preliminary validation files are marked superseded. Generation-55 checkpoint and population were preserved. `all-learning-optimization-validation-final.json` is authoritative.

## Condition 3 launched

Specialist lifetime learning on, bridge lifetime learning off. Fresh seed-11 bridge population; 1000 candidates, 500 episodes, 1000 generations, mixed directions, speciation, optimized CUDA. The all-learning condition was stopped and checkpointed at generation 154. The bridge still evolves its structure and mappings; only its lifetime corrections are disabled.

## Expectation-capable bridge variant

Condition 5 adds own expectations alongside internal activations, with no direct physical action. Specialists remain frozen. The bridge fits its own shared input/output covering from its own empirical expectation tests; downstream-only feedback no longer changes the bridge covering. The mode gate and internal head evolve, but remain fixed during lifetimes. New agent/state/checkpoint schemas preserve historical runs. Fresh seed-11 bridge evolution: 1000 candidates, 500 episodes, 1500 generations, mixed tasks, speciation, GPU. [Architecture](../../../../docs/AGENT_S_EXPECTATION_BRIDGE.md). Run: `/home/enluni/projects/static-agent-training/runs/splus-full-build-001-expectation-bridge-20261207-163703`.

## Expectation bridge, everyone learning

Condition 5 stopped at generation 362 with all results preserved. Condition 6 starts fresh with the same archived specialist sources, seed 11, 1000 candidates, 500 episodes and 1500 generations. The bridge learns from its own expectations; each specialist learns from its own expectations. Each has an independent global input/output coordinate covering and feedback-local evidence. Lambda structure, source parameters and mode/target/motor heads remain fixed within a lifetime. No lifetime state is inherited. CUDA execution. Run: `/home/enluni/projects/static-agent-training/runs/splus-full-build-001-expectation-all-learning-20261207-181523`.
