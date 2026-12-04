# Four independent Z+ specialists, then an evolved four-bank bridge

Purpose: first acquire strong number-line constituent skills, then evolve internal connections that use all four frozen skill repertoires. This campaign is skill acquisition/composition, not a controlled proof of coherence advantage.

Four disjoint training/evaluation domains on the original -20..20 line:

| Domain | Signed goal displacement |
|---|---|
| Left short | -12..-1 |
| Right short | 1..12 |
| Left long | -40..-13 |
| Right long | 13..40 |

The domains cover every nontrivial start/goal pair exactly once. Tasks are sampled uniformly from eligible pairs. Goals with absolute value3,7,12,17 are held out in every domain. Both training and progress evaluation obey the specialist domain. State0 is allowed; trivial start=goal tasks are excluded. No extra reward or hand-coded direction routing.

Specialists start independently from fresh development seeds and weights: seeds7,1007,2007,3007. Z+ balanced-v4, 24-bit position/displacement/local-neighbor signal; two regions; batch execution; 12 physical actions and64 rounds. Baseline structural development and mutation, structural speciation enabled (existing within-species half survival, max64 species), lifetime learning OFF, merging OFF during specialist acquisition. No extra feedback-activation variant. Every lifetime runs fully native CPU.

Default per-stage budget:1000 candidates x1000 generations x500 episodes. Four specialists train concurrently. After all finish, evaluate each final top19 on a separate fixed10000-task training-goal validation set and freeze the best. The held-out goals never select candidates. Record full-grid directional/distance assessments with five common replay seeds.

Then train one bridge over all four frozen repertoires with the same per-stage budget and speciation. Only the bridge receives initial environmental input. It can activate any source-qualified anchor in any specialist, or another bridge anchor; it cannot output physical actions. Each specialist retains its separate embedding, fixed successor links, outputs and local coactivation from its own expectation feedback. No lifetime updates occur anywhere. Bridge seeds, topology and numerical embedding/activation distributions evolve using existing operators. Physical actions still come exclusively from the frozen specialists, through the unchanged batch adapter.

The existing two-parent bridge format remains v4. Three/four-parent bridges use explicit multi-v5 serialization. Native and reference execution support2..4 parents with at most8 inherited regional slots. The workspace loader, frozen assessment/playground and graph renderer recognize the new schema; this research campaign uses a dedicated resumable checkpoint format rather than pretending its checkpoint is a production workspace session.

Storage is bounded: retain one latest atomic population/RNG/speciation checkpoint (every10 generations), overwrite the compact top19 candidate list, save one champion snapshot every10 generations, and keep small per-generation summaries. Frozen parent data is stored once per bridge population checkpoint. Prior runs are not overwritten. Latest checkpoint may replay up to9 generations after abrupt interruption.

Run/resume, from repository root:

```sh
.venv/bin/python -u -m research.four_specialists.campaign --output runs/YOUR_NEW_CAMPAIGN
```

Use identical settings and source for resuming. Source hashes/snapshots and config are retained. To request a cooperative stop, create `STOP` inside the campaign directory; workers save current checkpoints at the next generation boundary. Remove `STOP` before resuming. Snapshot/candidate export schemas remain compatible with the existing assessment tools. The UI's generic training-session resume action does not understand this research checkpoint; use the command above.

Validation includes native/Python2/3/4-parent parity, every specialist/self address, immutable frozen banks, schema roundtrip, source-qualified brain graph identities, task-domain disjointness/coverage, held-goal separation, complete small acquisition→bridge execution and deterministic checkpoint resume. Old binary bridge semantics remain tested.
