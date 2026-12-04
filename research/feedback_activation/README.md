# Bounded feedback activation (research-only)

This ablation does not modify production Agent Z/Z+, their native kernels, UI defaults or previous checkpoints. It reuses their representation, fixed lambda successor orientation, action mapping and local correction equations.

- `runtime.evaluate(..., variant="original"|"extra_persistent"|"feedback_refresh", learning="off"|"empirical"|"structural"|"both")` executes a complete native CPU lifetime on copied arrays. `backend="python"` selects the independent parity reference. Source candidates are immutable.
- `original`: one active chain per region (two total).
- `extra_persistent`: two chains per region (four total), replenishing only empty slots from feedback.
- `feedback_refresh`: four total; retain primary successor chains, refresh one auxiliary chain per region from each actual returned measurement. This is a bounded replacement role, not unbounded coactivation. It never edits successor links.
- In both four-slot settings, shared parameter gradients use the original region, aggregate deterministically and apply only after all round corrections and activations have been calculated.
- All physical actions remain determined by evolved action/mode heads; lifetime learning only changes empirical expectations and/or embeddings.

The C++ evaluator includes the historical implementation for exact RNG, adapter, probability kernels and aggregation utilities; its separate loop changes slot handling only. All original-symbol entrypoints retain their old implementation. No full-agent Python training path is used by the experiment.

## Reproduce

From the repository root:

```sh
.venv/bin/python -m unittest research.feedback_activation.test_runtime research.feedback_activation.test_run
.venv/bin/python -u -m research.feedback_activation.run --output runs/YOUR_NEW_DIRECTORY
.venv/bin/python -m research.feedback_activation.reporting.analyze runs/YOUR_NEW_DIRECTORY
```

Default matrix: 3 ancestries, 48 candidates, 80 generations, 160 episodes; 18 Z+ cells and six smaller neural cells. `LATEST_RUN.txt` records the completed/current directory. The runner resumes matching population/RNG checkpoints, rejects changed configuration or source hashes and writes incremental results. Historical capacity-source champions are read-only dependencies; the completed run records their counts and common-seed evaluations. The old archive is not overwritten.

Read `PROTOCOL.md` for prespecified choices and limitations. `COMPOSITION_PROTOCOL.md` distinguishes a proposed explanatory-composition test from this executed navigation diagnostic. Prediction accuracy, navigation success and coherence are distinct claims.
