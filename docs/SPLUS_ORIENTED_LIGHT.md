# Agent S+ oriented light-view navigation

This is a separate environment mode, `light-grid-oriented`. It preserves S+ coherent execution, evolution, and covering learning. Earlier light-grid runs remain intact.

## Measurement

The world is a fixed 9×9 grid. Each cell has fixed pseudorandom brightness (20–255), as in the earlier light grid. A physical state is a cell plus one of four orientations. The agent receives neither directly.

Four sensors face forward at angles −60°, −20°, +20°, and +60° relative to heading. Each has a 35° half-field of view. A source outside that cone contributes zero. A source inside contributes according to angular alignment and the existing distance attenuation, 1/(1+2d²). Contributions from all sources are summed. Each sensor is quantized to three bits with scale 24, producing a 12-bit view. All 324 physical states use the same renderer; 189 distinct quantized views occur in this fixed world.

The desired view is another 12-bit measurement. S+ receives the four signed differences, desired minus current, each encoded in six-bit two's complement. This is one 24-bit signal with the existing covering and sensory regions. It includes no coordinate, heading, spatial displacement, or object identity.

## Actions and goal

The 12 actions are two 90° rotations; forward and backward movements of 1, 3, or 5 cells; and lateral left and right movements of 1 or 3 cells. Movement is relative to heading and clips at the boundary. The 12 motor-signal codes are assigned by the same fixed environmental shuffle used for the light grid.

A goal is a desired quantized view sampled from a reachable physical state. Any physical state producing that view satisfies the goal. Training and held-out goal views are disjoint. Candidate goal states are reachable from the start within three actions and at most three Manhattan cells. Tasks with an already matching view are excluded. Each episode permits up to 12 actions.

## Evaluation

The trainer reports frozen held-out success and held-out success after a 500-episode lifetime adaptation of the champion. Held-out evaluation itself has learning off. Evolution selects by external goal success, as before.

The exact random-action control independently chooses uniformly among the same 12 physical actions at each step and stops when it produces the desired view. On the fixed 500 held-out tasks for seed 11, its 12-action success probability is **13.8318%**. This matches world, task set, action alphabet, and action budget. It does not match S+'s expectation/action emission process.

The initial run is `runs/splus-oriented-light-local-views-20261220`: 128 fresh candidates, 500 learning episodes per candidate per generation, 1,000 planned generations, 4 sensory regions × 4 chain slots, speciation, GPU global lifetime covering learning with local evidence decay (half-life 10,000), seed 11. It contains no food or endogenous goal-setting structures.

## Limits

The sensory field is precomputed for this fixed world, so the GPU evaluator uses a table lookup per physical state; this preserves the defined renderer. The 24-bit difference signal contains eight redundant sign-extension bits because each sensor difference lies between −7 and +7. Multiple physical states may share a view by design. The initial world has fixed lights and no obstacles or occlusion.


## Specialist axis runs

The horizontal specialist changes the sampled target's global x position while keeping its y position on the same row. The vertical specialist changes y while keeping x fixed. Target heading is unrestricted in both conditions, as intended: a task may require navigation and reorientation. Success remains view-based, so an alternative physical pose with the same view also counts.

The horizontal run is runs/splus-oriented-light-horizontal-20261220. The vertical run, runs/splus-oriented-light-vertical-20261220, was checkpoint-paused during an attempted simplification and then resumed with the original tasks. The rejected same-heading pilot is preserved separately in runs/splus-oriented-light-horizontal-same-heading-20261220 and was stopped. It is not part of the planned merge.

The two original specialists train sequentially. Their final adapted champions will be directly merged by canonical pair/term union and the merged seed population trained on mixed local views.

A diagnostic of the original horizontal training task pool found 4,389 tasks but only 1,713 distinct four-sensor difference signals; 80.4% of tasks share a difference signal with another task. The same 24-bit width used as raw current-plus-desired views yields 3,670 distinct signals and 29.0% collision by task. This is evidence of information loss in the difference encoding, not proof that it alone causes low performance. The final 50 generations of the horizontal run averaged 24.24% frozen and 23.48% adapted held-out success, versus a 15.59% exact random-action baseline. Its final frozen champion executed about 10.2 actions and emitted about 7.0 expectations per held-out episode; exact full-signal prediction matches were zero in that 500-episode replay.
