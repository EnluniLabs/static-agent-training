# Extended all-component lifetime-learning assessment

Generation 316 adapted champion, continued from the saved 10000-episode states to 100000 episodes without reset. No evolution. Original source weights/structures remain unchanged. Main GPU evolution continued separately.

| Episodes | Bridge-only mixed | Everyone learns mixed | Everyone learns left | Everyone learns right |
|---|---:|---:|---:|---:|
| 0 | 45.00% | 45.00% | 13.29% | 76.71% |
| 10000 | 44.21% | 45.00% | 14.56% | 75.44% |
| 20000 | 44.23% | 45.01% | 14.61% | 75.41% |
| 50000 | 44.61% | 44.56% | 12.39% | 76.73% |
| 100000 | 44.33% | 41.07% | 11.12% | 71.02% |

At the final checkpoint, everyone-learning is -3.26 percentage points relative to bridge-only, and -3.93 points relative to its starting baseline. No sustained mixed-score improvement emerged in this single-candidate, single-adaptation-sequence assessment. The late endpoint drop should not be treated as a replicated architectural result.

Each checkpoint uses the same 820 tasks per direction, five fixed replay seeds (8200 frozen episodes total), with both kinds of lifetime updates disabled during evaluation. Full learned states and incremental resumable checkpoints are saved separately for each arm.
