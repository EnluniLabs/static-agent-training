#!/usr/bin/env bash
set -euo pipefail

# Run from the extracted checkpoint bundle on a CUDA 13 GPU host.
run=runs/splus-eyes-maxwell-24x16-seed11
python3 -m venv .venv
.venv/bin/python -m pip install 'cupy-cuda13x[ctk]==14.2.0' numpy
.venv/bin/python -c 'import cupy as cp; assert cp.cuda.runtime.getDeviceCount(); print(cp.arange(8).sum().item())'
next=$(.venv/bin/python -c 'import gzip,json,sys; print(len(json.load(gzip.open(sys.argv[1]))["history"])+1)' "$run/checkpoint.json.gz")
exec .venv/bin/python -u -m static_agent_training.experimental.agent_s_plus_eyes_color \
  --directory "$run" --resume --generations "$next" --random-grid --evolve-regions \
  --maxwell-views static_agent_training/experimental/eye_geometry_maxwell/Maxwell-Views.npy
