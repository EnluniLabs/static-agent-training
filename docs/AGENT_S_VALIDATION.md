# Agent S validation

- Full repository discovery:468 tests passed.
- Research discovery:52 tests passed.
- Agent S-specific tests:12, including native CPU/reference parity and workspace lifecycle checks.
- Frontend JavaScript:`node --check static_agent_training/web/workspace.js` passed.
- Native smoke session:`runs/agent-s-native-smoke-20261204-125706` —8 candidates,3 generations,100 episodes each, empirical output correction and speciation enabled.
- Frozen full-grid assessment:1640 nontrivial tasks; input candidate unchanged.

The smoke run is complete. No extended Agent S training campaign has been launched. No existing agent's execution/learning behavior was changed. The second responsibility-based learning approach remains unimplemented.

First-trial limitations: original number-line native adapters only; workspace training uses two regions; seeded normalization is memoized per pair with per-transition budgets; no runtime junction-budget pooling; lifetime input/gate/action updates remain disabled. Empirical-only updates consequently preserve physical trajectories under coupled randomness, while expectation accuracy can change.

## Junction-pair pooling follow-up

Implemented in Python and the complete native CPU evaluator. Pooling keys are canonical ordered pairs, not result terms. Remaining activation budgets are summed at round-boundary convergence, reductions charged once, and residual capacity propagated without per-transition replenishment. Feedback still fills empty regional slots under the documented bounded coactivation scheduler.

Validation: `python -m unittest tests.test_agent_s tests.test_agent_s_experiment tests.test_agent_s_workspace tests.test_agent_z tests.test_agent_z_plus` — 32 tests passed. Includes exact Python/native trace parity, duplicate initial activations, independently arriving chains converging after a transition, budget conservation, a pooled reduction inaccessible to either individual activation, distinct pairs sharing C without pooling, deterministic pre-update gradient aggregation, evolutionary resume and workspace checks. Existing Z/Z+ tests passed. Earlier smoke campaign results predate pooling and are not results for this updated runtime. No new training campaign was started.

## Native-only execution

Removed Agent S's Python reference reduction plan and lifetime evaluator, along with the Python backend selection. Model preparation and complete lifetimes now require NativeS. Python remains for orchestration, serialization, workspace handling, and native bindings. Historical parity checks above describe the implementation before this removal, not an available execution option. Native mathematical fixture tests, deterministic replay, pooling/resource checks, frozen weights, evolution/resume, and workspace coverage remain.

## Empirical input correction follow-up

Actual-activation credit now reaches input embeddings in the native S and S-bridge evaluators. Formula-level fixtures verify negative-log-likelihood input correction, regional features, deduplicated pooled provenance and one shared output correction. Additional native tests cover adapted-state retention/serialization, unchanged inherited candidates and physical/structural parameters, and the original Lights Out 2x2 XOR mapping. Relevant S, bridge, workspace, evolutionary resume and historical Z/Z+ regression tests: 39 passed. Python reference execution was not reintroduced.
