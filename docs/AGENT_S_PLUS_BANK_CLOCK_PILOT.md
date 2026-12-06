# Native S+ bank-local evidence-clock pilot

Experimental files: `agent_s_plus_bank_bridge.py`, `evaluate_agent_s_plus_bank_bridge.cpp`, and `research/re_representation/splus_bank_clock_test.py`. Historical S/S+ execution is unchanged.

Each frozen specialist owns an immutable source covering, a coordinate permutation, its own positive-support matrix and effective evidence count. Only receiving tested feedback contributes observations to its evidence. Exact existing regional Hungarian fitting is applied after a round; all observations in that round use pre-update heads. Input/output coverings are rematerialized from immutable source columns. No inverse environment map is supplied to learning.

Permanent evidence never decays. Global-clock evidence decays before each episode. Local-clock evidence decays before each tested recipient, including zero-support feedback. Local half-lives are calibrated by frozen-source feedback per episode; realized activity is logged and need not stay matched. Existing rounded effective-count convention is preserved.

Bridge input mappings, bridge output routing, lambda structures, gates and motor heads are fixed in this first substructure-only pilot. Four-arm bridge-input-versus-bank-learning ablation and forced-routing shielding tests remain separate work. This pilot is not a complete execution of IMPORTANT_EXPERIMENTS.md.

Five phases: original, rewired, original, rewired, original; stationary control remains original. Three interaction replay seeds for one evolutionary checkpoint. 10,000 episodes per phase, three evidence clocks; 900,000 total adaptation episodes. Frozen original and rewired evaluations use fixed 2,000-episode task sets. Checkpoints save independent bank covering states and diagnostics, permitting resume. No original checkpoints are modified.

Run: `.venv/bin/python -m research.re_representation.splus_bank_clock_test --source SOURCE --output NEW_RUN`.
