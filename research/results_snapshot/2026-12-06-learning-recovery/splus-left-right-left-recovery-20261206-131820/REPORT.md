# S+ directional forgetting and recovery — stopped early

Status: user-stopped, 13 of 18 condition/replay cells complete. Partial third-replay data remains in checkpoints. This is not a completed 3-replay comparison.

Baseline frozen left success: 82.00%. 100,000 right-only episodes, then 100,000 left-only return episodes; left-only stationary controls. No rewiring or evolution.

| Condition | Clock | Completed replay seeds | Left after exposure | Left after return |
|---|---|---|---:|---:|
| right_then_left | permanent | 0,1 | 58.66% | 63.27% |
| right_then_left | global | 0,1 | 58.73% | 22.07% |
| right_then_left | local | 0,1 | 58.73% | 37.48% |
| left_then_left | permanent | 0,1 | 22.07% | 22.07% |
| left_then_left | global | 0,1 | 49.15% | 37.59% |
| left_then_left | local | 0,1 | 37.40% | 37.15% |

The table deliberately uses matched completed seeds 0 and 1 for every arm. No arm regained baseline or came within one percentage point at sampled recovery checkpoints in these matched replays. Decay did not solve recovery; deterioration also occurred without decay and during stationary original-direction learning. These results do not establish that decay always harms learning. One evolved specialist, correlated ancestry, interaction replays only.

Local/global half-lives are matched by frozen-source feedback calibration, not guaranteed equal realized feedback volume. Coordinate coverings were initialized from the original candidate, with no preloaded lifetime evidence. Structures and source parameters remain fixed; covering states are independent per condition.
