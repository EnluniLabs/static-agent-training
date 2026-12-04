# Coherence controls: direct, fresh-mapping comparisons

This area is independent of the historical agent implementations and training runs. It holds an explicitly specified experiment, common-runtime adapters, validation tests, a resumable runner and report generator. It does not rewire a trained candidate and treat resulting damage as proof of coherence.

Read [PROTOCOL.md](PROTOCOL.md) before interpreting results. The hypothesis is that lambda-derived deterministic substrates help acquiring and combining useful behavior beyond stable labels and ordinary deterministic topology. No finite experiment establishes that no other anchoring scheme works.

## Run

From the repository root in WSL:

```sh
.venv/bin/python -m unittest research.coherence_controls.test_controls -v
.venv/bin/python -m research.coherence_controls.run --output runs/coherence-fresh-mapping-pilot-<timestamp>
```

The pilot uses three independent specialist/bridge substrate ancestries, four arms,32 candidates,40 generations and150 training episodes per stage. Each arm trains left and right specialists from fresh mappings, matches their competence on a separate800-episode calibration set, then trains a fresh bridge. Every final candidate is assessed on2000 fresh tasks plus directional/distance partitions. All lifetime evaluations use full native CPU. The same command resumes matching per-generation model/RNG checkpoints. Source hashes and config must match; it never overwrites historical runs.

The four actual evolutionary arms are lambda, arbitrary deterministic, per-node-degree-matched deterministic, and topology-matched deterministic. Exact consistent relabeling is a sanity check, not a fifth independent statistical arm.

The native D runtime is used as a *common execution engine*: every arm receives fixed one-hot transition buffers, no transition parameters are evolved, and all arms consume the same transition-sampling draw. No stochastic-D training condition is used. Lambda pair expressions remain in provenance metadata only; the runtime sees anonymous indices and their deterministic adjacency. Buffers are asserted unchanged each generation. Core coherent/D agent behavior and serialization are not modified by this area.

Outputs include REPORT.md, config.json, graphs.json, results.json, source hashes, independent-ancestry paired contrasts, optional comparison.png, competence selection records, all training histories and compressed resumable checkpoints. Code: graphs.py (substrates), models.py (common runtime/weights), run.py (training/calibration/evaluation), report.py (report/plot).

This is a validated pilot of fixed-substrate mapping evolution and composition, not the confirmatory study or a full structural-mutation comparison. Raise budgets and independent ancestries deliberately; do not interpret an undertrained or poorly matched result as proof for or against lambda coherence.
