# Agent S+ Global covering experiment

This opt-in variant uses the existing Agent S+ lambda repertoire, activation rules, action heads, fitness, and local-clock lifetime covering objective. It changes only the allowed covering assignments in the 24-bit light-grid GPU evaluator.

Launch with `--cross-region-cover --freeze-goal-cover --environment light-grid --backend gpu --learning global --evidence-clock local`. The first 12 signal bits encode the current four light sensors. Their assignments may now cross sensory-region boundaries. The final 12 goal bits remain at identity, so lifetime learning cannot rewrite the desired measurement. Region-wise activation still partitions positions of the signal; a remapped current bit may therefore influence a different region's activation and expectation.

The covering is a one-to-one permutation, not a dense linear map. The solver maximizes accumulated expectation-support evidence using the same assignment algorithm as S+. Cross-region support uses a dense 12-by-12 current-signal evidence block. The source lambda structure and inherited parameters remain frozen within a lifetime. Covering changes are not inherited by offspring. Frozen evaluations reuse the learned permutation when assessing an adapted champion.

This is a test of whether the region restriction was blocking useful re-representation. It does not add cross-chain gradient updates or a goal-directed lifetime-learning signal. Historical S+ retains within-region assignments by default. The current implementation is GPU-only for 24-bit light-grid with frozen goal covering.

The light-grid physical alphabet has twelve signals: cardinal displacements of one, three, or five cells. Motor signal labels are deterministically shuffled by the light-grid environment adapter; the agent is not given direction labels. Each action costs one of twelve allowed moves. An action that lands on the goal terminates immediately; a three- or five-cell action may overshoot it. The 7x7 historical grid retains its original neighbor-step alphabet.
