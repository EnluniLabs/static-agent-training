# Rewired adaptation and return: generation 565 expectation bridge

Continued from the prior 100000-episode everyone-learning original-world assessment endpoint. Bridge and both specialists learn throughout adaptation and return. No covering/evidence reset, mutation, selection or source-weight changes. Native CPU execution; main evolutionary run unchanged.

| Phase | Episodes in phase | Original mixed | Rewired mixed |
|---|---:|---:|---:|
| baseline | 0 | 47.04% | 23.65% |
| rewired | 100 | 23.89% | 20.98% |
| rewired | 500 | 26.95% | 21.20% |
| rewired | 1000 | 23.06% | 27.27% |
| rewired | 3000 | 20.17% | 18.41% |
| rewired | 5000 | 24.67% | 39.85% |
| rewired | 10000 | 17.23% | 38.95% |
| rewired | 20000 | 16.48% | 39.96% |
| rewired | 50000 | 18.51% | 48.72% |
| rewired | 100000 | 20.54% | 47.77% |
| return-original | 100 | 11.52% | 18.01% |
| return-original | 500 | 12.70% | 19.66% |
| return-original | 1000 | 18.82% | 25.96% |
| return-original | 3000 | 12.61% | 20.12% |
| return-original | 5000 | 46.05% | 24.49% |
| return-original | 10000 | 47.57% | 24.48% |
| return-original | 20000 | 39.60% | 24.73% |
| return-original | 50000 | 41.96% | 20.91% |
| return-original | 100000 | 46.76% | 24.98% |

Original-world baseline 47.04%; after rewired exposure 20.54%; final original-world success 46.76%. First within one percentage point at 5000 return episodes; first exceeding baseline at 10000. Recovery subsequently regressed and is not monotonic or demonstrated permanently stable.

Rewired mixed success increased from 23.65% to 47.77% during 100000 exposure episodes. Original mixed success fell by 26.50 percentage points (56.34% relative). Final original mixed was 46.76%, 0.28 percentage points below baseline, recovering 98.94% of the measured exposure loss. Final rewired mixed returned to 24.98%; this run does not demonstrate simultaneous retention of both coverings.

Every frozen checkpoint evaluation uses all 820 tasks per direction x five replay seeds, independently in each environment (16400 evaluation episodes per checkpoint). Evaluation never changes learning state. One candidate and one adaptation sequence, with overlapping evaluation/training task domains; no causal coherence or general superiority claim follows. All source structures and parameters were verified unchanged.
