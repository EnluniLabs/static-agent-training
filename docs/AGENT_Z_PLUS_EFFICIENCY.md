# Z+ move-efficiency fitness

Z+ embedding activation, mode selection, categorical physical actions and
expectations all use seeded random sampling in Python and native CPU.
The historical workspace argmax option belongs to separate sensory-training
families and does not select Z+ embedding activation.

An optional efficiency_bonus in [0,1] controls evolutionary fitness:

episode fitness = success * (1 + bonus * (12 - actions_used) / 12).

A failed episode contributes zero. Successful episodes with fewer physical
actions earn a larger bonus. Physical no-op actions count toward the budget.
Expectation rounds do not count as physical actions. Fitness is summed over
the training episodes for ranking within species. Goal-success percentages
remain reported independently in history and candidate metadata.
Additional history fields record mean_fitness, champion_fitness and
held_out_fitness. Held-out results remain excluded from selection.

The CLI option is --efficiency-bonus, also available in Z+ setup.
The fresh left/right runs use bonus 0.1, allowing at most a 10 percent bonus
relative to one goal success. They retain 1000 agents, 1000 generations,
500 episodes per generation, seed 7, native Batch evaluation, two partitions,
four-neighbor input, evolved gate and action head, speciation enabled,
lifetime learning disabled, and merging disabled.

This intentionally changes evolutionary selection. Lifetime losses and fixed
physical transformations are unchanged. No improvement is asserted in advance.
