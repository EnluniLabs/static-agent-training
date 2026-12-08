# Specialist lifetime-learning assessment

Generation 273 bridge champion; bridge learning off, both specialist coverings learning. Native CPU assessment; main GPU evolution unchanged.

| Adaptation episodes | Left frozen test | Right frozen test | Mixed frozen test |
|---|---:|---:|---:|
| 0 | 72.51% | 25.59% | 49.05% |
| 500 | 73.37% | 19.24% | 46.30% |
| 1000 | 73.00% | 19.85% | 46.43% |
| 5000 | 72.56% | 20.02% | 46.29% |
| 10000 | 72.68% | 20.32% | 46.50% |

Each checkpoint uses 4100 episodes per direction (all 820 tasks, five fixed seeds), with evaluation learning disabled. Adaptation uses 10000 mixed-direction episodes drawn from original training goals. Source structure/weights and bridge parameters remain unchanged; only specialist covering operators adapt.

Online adaptation success: 46.58%; matched frozen-control success: 49.66%.
