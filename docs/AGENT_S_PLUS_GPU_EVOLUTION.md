# GPU-accelerated S+ evolutionary fitness

This is evolutionary training integration, beyond the frozen evaluator prototype. Use:

```
.venv/bin/python -m static_agent_training.experimental.agent_s_plus_training --backend gpu --learning off --environment original --population 1000 --generations 1000 --episodes 500 --speciation --direction left --workspace-directory runs/<fresh-name>
```

The evolutionary loop now evaluates the inherited population on CUDA, aggregates episode fitness/statistics on GPU, and returns one score row per individual. It then runs the established training-score ranking, structural speciation, survival, structural/parameter mutation, candidate export and checkpoint logic. Reproduction and checkpointing remain on CPU. Held-out champion assessment stays native CPU, inexpensive and independent of selection. Timings for evaluation, reproduction, checkpointing and complete generation are saved separately under `timings/`.

## Supported scope
Current GPU path: S+ original balanced 24-bit number line, lifetime learning OFF. Existing native backend remains default; puzzles/grid/lifetime updates fail explicitly if GPU evolution is requested. Bridge evolution still uses its existing native backend. No live process was hot-patched. Native beta reduction prepares exact budget-sensitive prefixes, and CUDA executes complete frozen lifetimes. It never substitutes learned transitions for coherent reduction.

Populations are evaluated in chunks of 128 agents to limit VRAM. Each chunk keeps model data resident through execution. Episode RNG states and tasks are generated/uploaded once per evaluation protocol key, then tiled on device across agents. Fitness/statistic reduction happens on device, avoiding hundreds of thousands of Python episode dictionaries. The small seed-bank cache and bounded prefix cache reuse immutable data only. Learning modifies no parameters during fitness evaluation; evolution remains the source of new parameters and structures.

## Explicit seeded protocol
GPU checkpoints record `evaluation_protocol="independent-episodes-v1"`. Episode e uses the seed string `<generation replay seed>:episode:<e>`, shared across agents. This yields deterministic fitness, and independent per-episode streams. It differs from the historical native backend's one random stream across all episodes, although task and environment rules are unchanged. Do not silently resume a native historical run as GPU or claim identical historical trajectories. Resume a GPU run normally and its saved backend/protocol are retained. Diagnostic `backend="cpu-batch"` implements the same independent-episode protocol for parity tests; CLI exposes only native/gpu.

## Validation
Two complete generations of CPU-batch/GPU evolution match histories, selected champion, next inherited population, reproduction RNG, species state and checkpoint data (except explicit backend metadata). GPU resume completes another generation. Unsupported learning fails explicitly. Resident evaluator tests validate full traces against native one-episode calls, real-agent budget prefixes and larger per-job statistics.

Full-generation timing and copied-population parity benchmark: `research/re_representation/benchmark_gpu_evolution.py`. Its native historical arm is throughput context because it retains the historical RNG convention; CPU-batch vs GPU is the seed-identical selection/reproduction comparison. No speedup claim should be based only on kernel timing. First-call compilation, resume loading, preparation and saves must be accounted for separately from steady generation timings.
