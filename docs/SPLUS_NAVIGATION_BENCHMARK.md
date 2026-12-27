# Agent S+ navigation benchmark and light difference experiment

## Historical benchmark: remarkable direct merge

`runs/splus-grid-merged-4r4c-20261215-023426` is the primary **7×7 coordinate-relative direct-union benchmark**. It combined the trained horizontal and vertical specialists into one S+ repertoire and one global covering. Its sensory signal was 24 bits: two relative goal-displacement bytes and a local-neighbor byte. Lifetime learning could change all 24 covering bits **within their four regions**. The run used 128 candidates, 500 learning episodes per candidate, 4 regions × 4 chain slots, local evidence decay with a 10,000 half-life, speciation, seed 11, and the GPU evaluator for 3,000 generations.

At generation 2,922, population training mean was 56.23%, champion training 77.0%, frozen held-out 4.0%, and post-learning held-out 81.6%. Over the final 50 generations, the respective averages were 59.75%, 79.2%, 5.52%, and 77.42%. These are the saved run's scores, not an estimate for the light world. Source: its `report.json` and `history.json`.

## New run: light-sensor difference

`runs/splus-light-difference-mixed-full-cover-20261220` is a **fresh 9×9 mixed-direction light-sensor experiment**. It does not continue the benchmark population. The physical action set has 12 horizontal and vertical movements of sizes 1, 3, and 5. The four oriented light sensors each measure one of eight intensity levels. For each sensor, the environmental adapter computes signed desired intensity minus current intensity and encodes it in six-bit two's complement. The four differences form one 24-bit signal. It supplies neither coordinates nor an explicit direction. The GPU uses the same fixed measurement operation at every location.

The new run restores the benchmark's covering rule: all 24 bits can be remapped during lifetime learning, with permutation restricted to each sensory region. It does not freeze a goal half or allow cross-region swaps. It uses 128 fresh candidates, 500 episodes, 4 regions × 4 chain slots, seed 11, 6,000 total generations after extension, speciation, global lifetime learning, and the GPU evaluator. Its scores must be read from its own `history.json`.

The worlds, action alphabets, populations' starting structures, and sensory meanings differ. Score differences between these runs do not isolate a covering or architectural effect. The earlier same-genotype covering diagnostic is in `runs/splus-learning-architecture-diagnostic-20261220/REPORT.md`.

## In-run covering intervention

The light-difference run was checkpointed after generation 5,514 and resumed at generation 5,515 with cross-region covering enabled. Before that boundary, lifetime covering updates could only match signal bits within the same sensory region. Afterward, the existing GPU solver accumulates evidence and solves a single 24-by-24 assignment over all signal positions. The four activation regions, coherent structures, action alphabet, tasks, and evolutionary settings were not changed. The run records this intervention in runs/splus-light-difference-mixed-full-cover-20261220/INTERVENTIONS.json; do not read the complete 6,000-generation history as one uniform learning condition.
