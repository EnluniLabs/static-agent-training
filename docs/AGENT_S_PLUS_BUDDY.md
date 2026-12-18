# S+ Buddy on the food grid

The grounded four-region navigator is structurally frozen. Its source matrices and motor weights have no mutation path. The separate goal-setting bank evolves coherent pairs, embeddings, energy expectations, mode weights, and term-indexed goal action weights. Both banks have four regions with four chain slots per region and use the S+ positive-support covering rule. Every lifetime begins with the original grounded navigation covering and a fresh goal covering. Offspring inherit no lifetime updates.

Energy is encoded as a 24-bit scalar proportional to the energy fraction. Each tick it enters ordinary embedding activation in the goal bank. Free slots receive normal reduction budgets independent of the animal's energy. External signals use a common activation path that offers the same raw packet to both banks. When a navigation chain requests a measurement, the native navigation observation and the food observation are each broadcast to both banks in that order. They use ordinary embedding activation and free slots. In the goal bank these arrivals can pool with energy-induced arrivals at the same pair before the next reduction. Physical action emissions do not enter the sensory activation path. Goal-bank expectations are tested against the actual post-action energy signal. They do not request external measurements.

The goal bank runs first each tick, then its action emissions vote over 49 complete destination signals. A unique plurality sets that tick's desired signal, encoded through the existing grid interface. A tie or a lack of proposals leaves no goal that tick. There is no periodic goal sampler or stored goal. The navigator may continue its active chains and uses the goal-free observation when no goal was selected. Only the navigator emits physical actions. The existing rotating physical batch order is preserved.

The food observation reports nutrition at the current cell and four neighbors, walls, and quantized energy. Four food sources default to distinct random cells. Consumed food respawns at a random free cell with new nutrition. Each physical action costs one energy, and a tick without physical actions also costs one. Goal emissions incur no additional physical action charge. Death or the configurable step cap ends the lifetime.

Selection uses mean survival only. The champion is retained and offspring are sampled from the top quarter. The original navigator is not mutated. Each generation uses common training world seeds, with separate held-out seeds. The run saves per-tick goals, position, energy, food and action counts, and periodic frozen navigation retention probes.

Run from the repository root with the native CPU backend.

    .venv/bin/python -m static_agent_training.experimental.agent_s_plus_buddy       --navigator PATH_TO_GROUNDED_CANDIDATE --directory NEW_RUN_DIRECTORY

The new architecture requires a v6 checkpoint for resume. V5 used bank-specific environmental routing. V4 and earlier used an independent goal distribution.
