# Matched specialist-plasticity assessment

Generation 565 adapted champion from frozen-specialist bridge evolution. Same starting bridge covering/evidence and specialist mappings in both arms; no reset or evolution.

| Episodes | Bridge-only mixed | Everyone-learning mixed |
|---|---:|---:|
| 0 | 48.195% | 48.195% |
| 500 | 48.732% | 47.890% |
| 1000 | 48.354% | 48.159% |
| 5000 | 48.671% | 48.366% |
| 10000 | 47.695% | 47.476% |
| 20000 | 47.878% | 48.024% |
| 50000 | 48.378% | 47.610% |
| 100000 | 47.378% | 47.195% |

100000 episodes per arm; 8200 frozen evaluation episodes at every checkpoint. Matched task and replay seed sequences; source weights and structures verified unchanged. Full checkpoint states saved. Single candidate and adaptation sequence: the final 0.18 percentage-point difference is descriptive, not evidence of a reliable advantage.
