# Architecture-controlled learning comparison — completed native pilot

The independent pilot is complete: `runs/independent-native-architecture-pilot-20261203-163910/REPORT.md`.

Six systems x three fresh ancestry seeds. Each uses population 48, 80 generations and 160 episodes; 11,059,200 training episodes total. All lifetimes run in native CPU kernels. A shared parameter ceiling is enforced, but actual parameter usage differs and is reported. No production agent or ongoing historical run was changed.

## Results

Mean inherited frozen mixed success: MLP 90.0%, GRU 80.65%, Z+both 19.39%, Z+off/empirical 19.49%, anonymous both 19.45%. The pilot does not support a Z+ advantage and does not establish a general neural-versus-coherence theorem. Read the protocol and report for limits.

## Implementation

- `native_nn.cpp`: complete native MLP, Elman and GRU lifetimes and prediction-gradient updates using the exact existing Z+ environment/RNG/action protocol.
- `neural_models.py`: native bindings, serialization and a parity reference; neural models receive no lambda graph or route labels.
- `run_comparison.py`: fresh evolutionary populations, actual Z+ seed operators with a declared pair cap, anonymous graph mutation, matched episode protocol, resumable checkpoints, before/after frozen assessments.
- `neural_graph.py`: the separate fixed-graph oracle control, given Z+'s graph; this is NOT independent neural discovery.
- `reporting/analyze.py`: plots and final statistical report.
- `PROTOCOL.md`: predeclared methods and acknowledged differences.

Reproduce a NEW pilot directory:

    .venv/bin/python -m research.architecture_comparison.run_comparison --output runs/NEW_DIRECTORY
    .venv/bin/python -m research.architecture_comparison.reporting.analyze runs/NEW_DIRECTORY

Resume an interrupted run using the identical command and source version. Training source hashes and configuration changes are checked. The original run's source snapshot is retained in its `source/` directory. Reporting should be run after completion. The run's human-readable report has been extended with interpretation/diagnostics; re-running the basic summary replaces it with its generated core.

Native gradients pass finite-difference tests; Python/native lifetimes and frozen-state checks pass. The combined targeted suite including historical Z+ tests has 57 passing tests. No full-repository suite is claimed.

## Proof status

`research/coherence_proof/ZPLUS_EMPIRICAL_INVARIANCE.md` proves from the actual update dependencies why empirical-only/off have the same physical trajectory when matched. All three pilot ancestries also produced identical inherited champions and physical score curves. Lean verifies the generic erasure invariant, not a full verified compilation of the production program.

The stronger positive learning-efficiency theorem is NOT proved. Existing fixed-graph equivalence, sharing, universality and sigmoid-rate limitations remain as explicitly documented in the proof area. The current evidence cannot honestly be presented as establishing the desired architectural advantage.
