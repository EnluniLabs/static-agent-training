# Agent NEO

NEO's interface takes one opaque observation symbol and emits opaque symbols.
The environment decides which emissions have physical effects and supplies
feedback. The agent has no action registry, bit features, receptor addresses,
or environment-specific logic. Every chain slot sees the complete observation.

Each pair has one embedding logit per input symbol and slot, and one
continuation logit per output symbol. Activation samples across pairs.
Continuation samples across the common alphabet. A chain follows its fixed
lambda successor. Feedback can fill vacant slots. When enabled, empirical
learning updates the emitting pair's continuation using the measured symbol.
Structural learning updates the embedding for the sampled expectation toward
the fixed successor when compatibility is below 0.1, as in Z+. Both corrections use the pre-update parameters.

The bundled adapters retain the existing physical transformations and
12-action budget. They rotate action order across emitting slots, independently
of symbol labels. The 512-symbol alphabet covers all 3×3 board states. Its
ordered declaration indexes parameter tables and seeded draws. A consistent
relabeling of alphabet entries and adapter mappings preserves a seeded replay
exactly. Rearranging the table order while preserving its associations
preserves the probability law, but can change the seeded draws.

Opaque symbols provide no built-in similarity between observations. The
native CPU evaluator is the default. Use `--backend python` for the reference evaluator. The workspace supports
training sessions, candidate assessments, Playground and Brain Scan.

    ./project agent-neo --environment lights-out-2x2 --learning off --speciation --workspace-directory runs/neo-2x2
    ./project agent-neo --resume runs/neo-2x2 --generations 10

The trainer writes one atomic `checkpoint.neo` per generation. It contains
lossless float64 weights, the evaluated population and its ranks, and the RNG
state before reproduction. Resume regenerates offspring deterministically.
The workspace reads only the selected candidates when exporting a population.
Older JSON checkpoints remain readable for migration.

Select `--action-policy vote` in the CLI or choose Vote in Workspace Setup.
A unique plurality of physical signal proposals executes once. Ties spend no
actions, and expectations still receive feedback. Batch remains the default.
Saved runs and exported candidate sets retain their action policy.

### Evolutionary merging

Enable with `--merge-rate 0.1 --merge-top-percent 25`, or set the equivalent
Workspace controls. Each offspring slot gets an independent chance to merge
two distinct candidates sampled uniformly from the eligible top fraction
ranked by training success. The pool includes at least two candidates when
available. Direction labels and held-out scores play no role in the draw.
Normal selection determines which parents survive. A merged child uses an
existing offspring slot. Shared ordered pairs average their logits, unique
pairs retain their logits, and successor edges are unioned. The merged graph
is classified by the existing speciation rule. The merge probability defaults
to zero.
