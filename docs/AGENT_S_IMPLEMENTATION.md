# Agent S implementation

Agent S is independent of Z/Z+. It has pair-level input embeddings and canonical result-term output mappings. The result is computed as C=NF(B A); no learned pair-continuation or supplied successor table controls evaluation. See AGENT_S_SPEC.md for first-trial semantics and limits.

## Train and resume

From the repository root:

```sh
./project agent-s --workspace-directory runs/YOUR_AGENT_S_RUN --backend native --population 32 --generations 50 --episodes 500 --learning empirical --speciation
./project agent-s --resume runs/YOUR_AGENT_S_RUN --generations 100
```

The native CPU backend is the default. There is no Python reference evaluator or fallback. `--backend native` is the only accepted backend; Python handles orchestration, serialization, and native bindings.

Learning modes: `empirical` or `off`. Empirical rate defaults to0.05 (`--rate`). The per-activation reduction budget defaults to64 (`--reduction-budget`); runtime node cap defaults to256 (`--max-nodes`). These limits are separate from structural development budgets. Direction can be mixed/left/right with minimum/maximum target distance filters. Baseline structural mutation is default; exploratory preset and structural speciation are available. Empirical lifetime learning updates input embeddings from actual-activation prediction error and shared term expectation decoders. Gates and action heads receive no lifetime updates. There are no task reward gradients or structural loss. Evolution still evaluates cloned lifetimes rather than inheriting their adapted weights.

Each generation evaluates all candidates on common tasks, ranks them by external goal success and assesses the training champion frozen on held-out goals. Selection never uses held-out scores. With speciation, the existing per-species top-half survival/representative classification applies. Without it, a top-quarter parent pool and one elite are used. Seeds and mappings evolve with existing structural/numeric mutation operators. Shared result-term rows inherit by canonical term ID; pair embeddings inherit by ordered pair ID.

A complete population/RNG/speciation checkpoint is saved atomically after each generation's reproduction, so extension agrees with uninterrupted training. Compact top19 candidate exports retain development seeds/budgets. Champion snapshots are saved at generation1, multiples of10 and the target generation; small summaries are saved each generation. Create STOP in the run directory for a generation-boundary stop; an explicit resume removes that marker. An interrupted native call resumes from the last complete checkpoint, not an unsaved partial generation.

## Save, load and assess

```sh
./project agent-s --candidate runs/YOUR_AGENT_S_RUN/result.json.gz --learning off --episodes 2000
./project agent-s --workspace-directory runs/REUSED_AGENT_S --initial-population runs/YOUR_AGENT_S_RUN/best-population.json.gz --population 32 --generations 50 --episodes 500
```

`--candidate` accepts a standalone S model, a final result containing a champion, or a saved S population (first member). Model schema: `crt-agent-s-result-term-v1`; population schema: `crt-agent-s-population-v1`; checkpoint schema: `crt-agent-s-checkpoint-v1`. Historical Z/Z+/W/Q artifacts are not reinterpreted as S.

`AgentS.to_data()` stores pair/term ASTs, pair input weights, term expectation weights, term motor/gate weights and normalization settings. It contains neither a continuation field nor a successor table. Native calls reconstruct canonical reduction results directly from the ASTs, even though derived successor metadata is exposed for speciation and visualization.

Python API:

```python
from static_agent_training.experimental.agent_s import AgentS, evaluate
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
model = AgentS.from_data(read_z_artifact('runs/YOUR_AGENT_S_RUN/result.json.gz')['champion'])
result = evaluate(model, [(0, 5), (0, -5)], seed=7, learning='off', trace=True)
```

Evaluation uses copied output weights; it does not mutate inherited candidates. Request `return_weights=True` and explicitly retain both `result['embedding']` and `result['expectations']` for a continuing adapted lifetime. Traces include source pair, result term, computed next pair, reduction status/cost, mode, sampled signal, observed feedback, mismatch count and physical frame. Reduction failures have no sampled signal. The `emitted` counter counts trace attempts, including failed reductions; failure counters distinguish them. `logical_beta_steps` is a logical charge, not a timing benchmark, because repeated seeded normalizations are memoized.

## Native implementation

`native/evaluate_agent_s.cpp` implements immutable De Bruijn trees, capture-avoiding substitution, seeded stochastic full beta reduction, canonical result matching, regional sensory activation, term-level emission, physical environment batches and deterministic empirical input/output aggregation. Complete lifetimes run in one C++ call, without Python callbacks. `agent_s_kernels.py` supplies validated arrays and seeded MT states and loads a content-hashed compiled library. Native compilation failures raise an error.

The reduction stream reproduces Python's random-redex rejection sampling exactly. Canonical term equality uses the existing AST encoding. The interpreter caps expression size and per-pair contractions; failed transitions never acquire invented successors. At identical ordered pair junctions, active chains pool remaining budgets and execute once. Successors carry residual capacity without refreshing it; feedback activation of empty regions supplies a fresh activation budget. Equal result terms alone never pool. Traces expose before/after capacity and arrival counts; see AGENT_S_SPEC.md.

## Workspace

Agent S is selectable in Setup, session filtering and Playground. Workspace launches use native CPU. Progress monitoring, checkpoint stop/resume/extension, candidate saving/reuse, frozen assessments, empirical input/output live learning and reset, and pair/result-term brain scans are supported. The brain scan shows distinct pair anchors and shared canonical result anchors. Unsupported structural lifetime learning is rejected rather than silently enabled. Passive arbitrary-file stream inspection and additional native environments are not implemented for S. An already-running workspace backend must reload/restart to pick up newly installed model registration.

## Validation

Run:

```sh
.venv/bin/python -m unittest tests.test_agent_s tests.test_agent_s_experiment tests.test_agent_s_workspace
```

Tests cover orientation, immutable canonical term sharing, native reductions and deterministic full lifetimes, source immutability, pre-update empirical gradients and originating-activation credit, absence of action feedback, failed reduction statuses, input and output learning with frozen structural/motor parameters, versioned serialization, evolution parity, deterministic resume, candidate reuse, task validation and end-to-end workspace assessment/playground/brain scans. Full repository regression results and the initial native smoke run are recorded separately after verification. No navigation-performance or coherence-advantage conclusion follows from the smoke run.

## Bridged agents

`AgentSBridge.evaluate` supports explicit empirical adaptation with `learning='empirical'` and `return_weights=True`. It returns controller input embeddings, separately namespaced specialist input embeddings, and specialist expectation decoders. `retain_lifetime(model,result)` constructs a serializable adapted copy and recomputes current bank identities; keep source identities with the experiment record. The inherited bank structures, gate/action heads and evolved bridge target mappings do not change. In ordinary bridge evolution these lifetimes remain frozen (`learning='off'`). A bridge-driven internal activation carries its controller input provenance; it is not falsely treated as a sensory sample from the bank input embedding. Local sensory coactivation creates bank-local provenance. Both original number line and native 2x2 Lights Out are supported for explicit bridge assessment/adaptation.

The native evaluation API also supports `learning='input'` for expectation-error correction of originating input embeddings only. All term expectation decoders remain byte-for-byte unchanged in that mode. The rewired bridge assessment runner accepts `--learning input` (its new default); `--learning empirical` reproduces the previous input-plus-output experiment. Output freezing is asserted before saving the adapted candidate.
