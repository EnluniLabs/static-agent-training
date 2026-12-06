# GPU bridge evolutionary evaluation

Use `agent_s_bridge_experiment --backend gpu --learning off` for fresh runs. For a stopped existing native run: `.venv/bin/python -m static_agent_training.experimental.agent_s_bridge_experiment --resume <run> --generations <same-target> --migrate-gpu`.

Unlike standalone S+ independent-job GPU evolution, this bridge backend preserves the historical serial RNG stream across episodes (`native-serial-v1`). Every frozen bridge gets one CUDA thread that runs its episodes in native RNG order; bridges run concurrently. Both real trace and complete next-generation checkpoint parity were verified. No silent reseeding is required to migrate. CPU checkpoint backups and explicit migration metadata are written before switching.

Native beta reduction prepares exact budget-sensitive prefixes; GPU performs controller activation/routing, bank traversal, local coactivation, pooling, sampling, action execution and feedback. Frozen banks and structural budgets remain unchanged. GPU storage deduplicates frozen banks. Evolutionary ranking/speciation/mutation and checkpointing remain CPU operations.

Measured 1,000-agent × 500-episode full generation: native ~57.0s, GPU ~11.6s (4.9x), including reproduction and saving. Population fitness ~51.0s -> ~6.1s. One representative generation under shared-machine load, not a general bound.

Scope: balanced 24-bit original number-line bridge, frozen learning, 2–4 banks and at most 8 local regions. No GPU puzzle/grid/lifetime learning. Existing native behavior remains default and historical checkpoints remain readable.

Benchmark and full parity artifacts: `/home/enluni/projects/static-agent-training/runs/agent-s-bridge-gpu-evolution-benchmark-20261205-134006`.
