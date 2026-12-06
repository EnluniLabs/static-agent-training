# Retired agents

Active families: Z, Z+, S, S+, J and their retained composition tools. W, Q, D, NEO, Y and the old non-S bridge implementations have been removed. Their source snapshot is preserved in runs/retired-agent-implementations-20261205.tar.gz. Training runs, candidates, checkpoints, papers and research results have not been deleted. Shared legacy numerical, serialization and sensory utilities are retained where still used by Z/S or artifact readers.

Removed files:

- static_agent_training/workspace_agent_bridge.py
- static_agent_training/workspace_agent_d_control.py
- static_agent_training/experimental/agent_q_accelerated.py
- static_agent_training/experimental/agent_neo_experiment.py
- static_agent_training/experimental/agent_w_accelerated.py
- static_agent_training/experimental/wd_structural_shielding.py
- static_agent_training/experimental/agent_q.py
- static_agent_training/experimental/agent_d.py
- static_agent_training/experimental/agent_d_experiment.py
- static_agent_training/experimental/agent_d_control.py
- static_agent_training/experimental/agent_internal_bridge.py
- static_agent_training/experimental/agent_w_environment.py
- static_agent_training/experimental/agent_bridge.py
- static_agent_training/experimental/wd_learning_ablation_report.py
- static_agent_training/experimental/wd_learning_ablation.py
- static_agent_training/experimental/agent_neo.py
- static_agent_training/experimental/agent_bridge_accelerated.py
- static_agent_training/experimental/wd_structural_shielding_report.py
- static_agent_training/experimental/agent_neo_checkpoint.py
- static_agent_training/experimental/agent_y_accelerated.py
- static_agent_training/experimental/wd_puzzle_evolution_transfer.py
- static_agent_training/experimental/agent_bridge_experiment.py
- static_agent_training/experimental/agent_y.py
- static_agent_training/experimental/agent_d_control_accelerated.py
- static_agent_training/experimental/agent_neo_accelerated.py
- static_agent_training/experimental/agent_internal_bridge_accelerated.py
- static_agent_training/experimental/agent_w_experiment.py
- static_agent_training/experimental/agent_w.py
- static_agent_training/experimental/agent_q_experiment.py
- static_agent_training/experimental/agent_d_control_experiment.py
- static_agent_training/native/evaluate_agent_neo.cpp
- static_agent_training/native/evaluate_d_control.cpp
- static_agent_training/native/evaluate_agent_bridge.cpp
- static_agent_training/native/evaluate_agent_w.cpp
- static_agent_training/native/evaluate_agent_q.cpp
- static_agent_training/native/evaluate_internal_bridge.cpp
- static_agent_training/native/evaluate_agent_y.cpp
- tests/test_agent_d.py
- tests/test_agent_neo_spatial.py
- tests/test_agent_d_control.py
- tests/test_agent_internal_bridge_multi.py
- tests/test_agent_d_control_workspace.py
- tests/test_agent_bridge.py
- tests/test_agent_q.py
- tests/test_agent_internal_bridge.py
- tests/test_agent_neo.py
- tests/test_agent_y_native.py
- tests/test_agent_w.py
- tests/test_agent_y.py
- tests/test_agent_bridge_native.py
- tests/test_agent_neo_emission.py
- tests/test_agent_bridge_workspace.py
- docs/AGENT_Q_IMPLEMENTATION.md
- docs/AGENT_NEO_EMISSION.md
- docs/AGENT_NEO_SPATIAL.md
- docs/AGENT_D_CONTROL.md
- docs/AGENT_Q_SPEC.md

## Obsolete session-launch tests

Tests requiring retired baseline/X/Y/comparison session launchers were archived in runs/retired-agent-launch-tests-20261205.tar.gz. Unrelated shared utility, UI-security, artifact, and retained-family tests remain. New retirement assertions verify those launchers are rejected.

- tests/test_agent_x_workspace.py
- tests/test_environments_populations.py:test_ui_command_includes_environment_and_validates_import_compatibility
- tests/test_exploratory_workspace.py
- tests/test_workspace.py:test_launch_track_extend_and_download_baseline_session
- tests/test_workspace.py:test_adopt_external_baseline_and_reject_completed_target
- tests/test_workspace.py:test_stop_preserves_checkpoint_and_session_validation_is_strict
- tests/test_workspace.py:test_failed_session_registration_does_not_leave_untracked_child
- tests/test_workspace.py:test_agent_y_session_resume_and_playback
- tests/test_workspace.py:test_sensory_generation_sessions_checkpoint_resume_and_playback
- tests/test_workspace.py:test_evolutionary_model_comparison_session_uses_generations
- tests/test_retina_workspace.py:test_server_adopts_saved_apparatus_and_rejects_manual_conflicts
- tests/test_starting_population_benchmark.py:test_setup_command_validates_both_sources_before_launch
