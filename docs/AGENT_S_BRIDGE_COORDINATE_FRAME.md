# Bridge covering evidence experiment — reverted

Production behavior is restored: the activation-only bridge receives evidence from the specialists' current, already-remapped predictions. CPU and GPU use the same rule. Specialist-local fitting continues to use its fixed source predictions, as before.

The alternative canonical-prediction bridge rule was tested and rejected at the user's request. Matched 100,000-episode rewired success fell from 36.48% under the prior rule to 4.33% under the alternative. The synthetic coordinate-identification check did not establish that canonical fitting was appropriate for this coupled architecture. The earlier description of the old behavior as a demonstrated implementation error was too strong.

The experimental implementation and its rule-specific tests are archived under `research/re_representation/bridge_coordinate_frame_fix/failed-canonical-experiment/`. Original and experimental run artifacts are untouched. Do not mix evidence learned under the two rules; the experimental assessment is a separate historical result.

Two-region coactivation, junction pooling, native CPU/GPU support, environmental adapters, and the dashboard remain unchanged.
