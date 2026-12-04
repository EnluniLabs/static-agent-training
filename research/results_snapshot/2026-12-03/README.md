# Research and training snapshot — December 3, 2026

This publication includes the current agent implementations, workspace integration, native CPU evaluators, mathematical/Lean work, controlled experiments, four-specialist acquisition results and the in-progress four-bank bridge campaign. It does not claim that the experiments establish an advantage from coherence.

`artifacts/` contains compact reports, configurations, histories, assessments and plots from the available local runs. The four-specialist campaign also includes its captured population checkpoints and selected frozen specialists. Its bridge training remained active during publication; these files are a file-by-file snapshot, not the eventual final result. `INDEX.json` lists available runs.

Complete available run artifacts, including large historical population files and per-generation snapshots, are published as split archive assets on the [research snapshot release](https://github.com/EnluniLabs/static-agent-training/releases/tag/research-2026-12-03). Incomplete `.tmp` writes are excluded. Previously deleted local training files are not reconstructed; their deletions reflect the requested storage cleanup. Existing Git history remains unchanged.

Download all `run-artifacts.tar.gz.partNNN` assets and `ARTIFACTS.json` into one directory. Check each part's SHA256 against the manifest, concatenate parts in numerical order, then extract from the repository root:

```sh
cat run-artifacts.tar.gz.part* | tar -xz
```

The archive contains paths beginning with `runs/`. Extract into a separate checkout if you want to preserve newer local training files. All archive files and parts are indexed with SHA256 checksums in `ARTIFACTS.json`.

Validation results are recorded in `VALIDATION.md`. The training pipeline remains fully native CPU, with lifetime learning off and all acquired specialists frozen during bridge evolution.
