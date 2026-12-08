# Expectation bridge: all-component lifetime-learning assessment

Generation 316 adapted champion. The already learned bridge covering and evidence were preserved. Both arms start from the same state; no evolution. Adaptation uses 10000 matched original-world mixed-direction episodes.

| Episodes | Bridge-only mixed | Everyone-learning mixed | Everyone-learning left | Everyone-learning right |
|---|---:|---:|---:|---:|
| 0 | 45.00% | 45.00% | 13.29% | 76.71% |
| 500 | 44.83% | 41.82% | 12.27% | 71.37% |
| 1000 | 45.10% | 45.51% | 13.78% | 77.24% |
| 5000 | 44.30% | 44.65% | 12.66% | 76.63% |
| 10000 | 44.21% | 45.00% | 14.56% | 75.44% |

Frozen checkpoint evaluations use 4100 episodes per direction (all 820 tasks x five fixed replay seeds). No lifetime learning occurs during these evaluations. Only the representational covering operators change during adaptation; source weights and lambda structures remain unchanged. The main evolutionary run continues with specialists frozen.

At 10000 episodes, all-learning retains the 45.00% mixed baseline, while bridge-only ends at 44.21%. The all-learning arm shifts some performance from right to left; it does not produce a substantial mixed-success gain in this assessment.
