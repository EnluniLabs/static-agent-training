# Resident CUDA frozen evaluator

Second prototype: actual useful frozen throughput. Native CPU prepares budget-sensitive reduction prefixes and constant output heads; CUDA owns complete frozen lifetimes. See `ResidentFrozen` in `static_agent_training.experimental.agent_s_frozen_resident` and kernel `native/agent_s_frozen_resident.cu`.

One `job` is `(model_index,(start,goal),explicit independent seed)`. It matches the existing native evaluator called on that single task and seed. It does NOT match the historical random stream shared across multiple episodes. No live training/backend changes were made.

Current scope: frozen balanced 24-bit S/S+ number line only, wire-sorted batch actions. Native beta-prefix plans preserve reduction seeds, admissible budgets, node caps, residual capacity and pooling. Region count and repertoire can differ across models. Prefixes and output probabilities are reused only for immutable inputs. No learned successors, lifetime updates, GPU bridge, puzzle or grid support yet.

Correctness: native prefix checks, full trace parity against native one-episode reference, per-job outcome parity at larger scale. GPU transcendental rounding differences are tolerated numerically and checked against seeded traces on fixtures/real models; universal exact-bit parity is not promised. Trace-disabled performance probes include uploads separately from one-time compilation/preparation.

128 agents × 500 frozen episodes: warm rebuild/upload/evaluation ~0.162s, same-seed CPU batch ~1.70s, existing serial native throughput context ~1.65s, cold initial path ~0.75s. This is not a total-generation/training speedup. Explicit versioned RNG/session integration is required before production use.

Detailed results: `/home/enluni/projects/static-agent-training/runs/agent-s-resident-gpu-prototype-20261205-070341/REPORT.md`.
