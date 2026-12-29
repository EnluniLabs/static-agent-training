# Autoverse research handoff

## Where work lives

| Location | Role |
| --- | --- |
| GitHub `EnluniLabs/static-agent-training` | Shared source, reproducible scripts, configuration, and compact research reports |
| WSL `~/projects/static-agent-training` | Original workstation checkout and historical run artifacts |
| ROCK `/srv/autoverse/workspace/static-agent-training` | Always-on checkout used by mobile Codex |
| ROCK `/srv/autoverse/checkpoints` | Verified training checkpoints |
| ROCK `/srv/autoverse/dashboard` | Small telemetry and history plus the signed Android download |
| Windows `android-autoverse/` in the Codex workspace | Android and dashboard deployment source, outside this Git repository |

Treat `main` as the shared starting point. Use named research branches for unverified implementation changes. Fetch before a handoff, record the branch and full commit, and use a separate worktree when the recipient's checkout has local changes. Push tracked work and verify the remote ref. A matching `main` says nothing about dirty files, ignored runs, or unpublished branches. Retain historical runs in place and transfer only the artifacts the recipient needs. Keep credentials, virtual environments, APKs, and large checkpoints out of Git.

## Current Maxwell work

[Maxwell provenance branch](https://github.com/EnluniLabs/static-agent-training/tree/research/maxwell-provenance), snapshot `14060d5`.

- Renderer and generator: `research/maxwell/renderer/`. Adjust contrast in `ga_playable.py` before 4-bit quantization. Each pixel is one grayscale level (0–15); `ga_sensor_table.py` packs MSB first logically into little-bit-order storage. Record any new sensor hash.
- Original table: `static_agent_training/experimental/eye_geometry_maxwell/Maxwell-Views.npy`. Array-byte SHA-256: `a9c3410ec20fca981b78286c322c64bf1268de016a78679ed9bea80397a9d125`. Exact match to the ROCK generation-443 checkpoint. The dashboard history extends to 494; it is not a resumable state.
- The branch adds the 6,144-coordinate trainer, evaluator and CUDA snapshot, alongside the renderer and launcher. Cortex/ROCK is for orchestration and artifact access; GPU validation belongs on CUDA. GPU regression and exact renderer rebake parity are still open. Verify candidate-specific wiring, held-out inputs, and checkpoint compatibility before another training run.
- Separate original, contrast-only, and retrained results. Hold geometry, tasks, action limits, seeds and evaluation budget fixed when comparing contrast. Report proximity and goal-hit metrics separately. The staged copy on the ROCK under `/srv/autoverse/workspace/maxwell-provenance` is reference material; use the named Git ref for source work.

## Research entry points

- [Navigation benchmarks and intervention boundary](SPLUS_NAVIGATION_BENCHMARK.md)
- [Specialist composition and assessment protocol](SPLUS_STANDARD_WORKING_PROCEDURE.md)
- [S+ coherent structure and covering](AGENT_S_PLUS_SPEC.md)
- [S+ implementation](AGENT_S_PLUS_IMPLEMENTATION.md)
- [Environments](AGENT_S_PLUS_ENVIRONMENTS.md)
- [Experiment index](IMPORTANT_EXPERIMENTS.md)
- [Archived builds and assessments](../builds/agent-s-plus/build-001/)
- [Re-representation experiments](../research/re_representation/)

Preserve the distinction between structure, covering, lifetime evidence and inherited state. Keep frozen, adapted, retention and return-learning results separate. See the working procedure for matched checkpoints, task seeds and recovery definitions. When a report points to an absent run, record where it was last verified and ask the originating session for that artifact.

## Minimum handoff

1. Record objective, verified result, remaining blocker and next authorized step.
2. Record host, absolute checkout, branch, commit, dirty files and any run or checkpoint identifiers.
3. Include the experiment config or its path: sensor hash, environment, tasks and seeds, movement budget, backend, covering/evidence rules, and whether assessment was frozen.
4. Publish the source and small reports. For bulky artifacts list location, generation and checksum. Verify the recipient can actually read them.
5. Recipient checks the ref and inputs and repeats the concrete next step before acting. Starting paid compute or ending a rental requires explicit user authorization.
