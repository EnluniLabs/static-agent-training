# Frozen native/GPU batch prototype

Status: correctness-tested experimental prototype, NOT a faster production backend. No live training integration.

Use `FrozenBatch(models, backend="gpu" or "cpu").evaluate(jobs, trace=False)` from `static_agent_training.experimental.agent_s_frozen_gpu`. Each job is `(model_index, (start,goal), explicit_seed)`. Only balanced 24-bit number-line S/S+ models, original wire-sorted batching, frozen learning, and independent per-job random streams are supported. Native C++ owns reduction, sampling, budgets, pooling, environment and feedback. CUDA computes entry softmax; frozen output heads are cached on CPU. Device weights remain resident, but query/probability transfers happen per execution round.

Validation checks exact traces against native one-episode calls. This does not preserve the RNG stream of a historical multi-episode native call and cannot transparently replace it. Full GPU training, puzzles, grid, bridges and lifetime corrections are not implemented here.

Real 4,096-job sample: GPU hybrid ~0.236s vs same batched CPU ~0.230s; existing serial per-model native API ~0.113s with a different RNG protocol. Therefore retain current native execution for production. The experiment report records complete timings, parity and caveats.

Tests: `.venv/bin/python -m unittest tests.test_agent_s_frozen_gpu`.

Artifacts: `/home/enluni/projects/static-agent-training/runs/agent-s-frozen-gpu-prototype-20261205-064825`.
