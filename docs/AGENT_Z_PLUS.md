# Agent Z+

Z+ uses Z's byte emissions, fixed lambda successors, environment adapter, and
lifetime updates. When an expectation yields actual sensory feedback, each
region without a surviving chain samples one new anchor using that byte and the
region's pre-update embedding. The new chains first emit in the next round.
Surviving chains keep their fixed successors. No region can hold more than one
chain. Action-only rounds and terminal episodes produce no new activations.

The native evaluator is the default. Use the same number-line action budget and
learning flags as Z. Z+ artifacts and checkpoints have separate schema IDs.

    ./project agent-z-plus --workspace-directory runs/z-plus --speciation --learning off
    ./project agent-z-plus --resume runs/z-plus --generations 10

## Merge candidate sets

    ./project agent-z-plus-merge left.json.gz right.json.gz --output merged.json.gz
    ./project agent-z-plus --candidate merged.json.gz --candidate-index 1 --learning off

Every candidate in the first set is paired with every candidate in the second.
Matching ordered lambda pairs share one anchor. Their embedding and continuation
logit rows are averaged element by element. Unique pairs retain their rows.
This averages parameters before the normal softmax or sigmoid. Fixed successor
edges are unioned, including edges missing from one parent because its graph
ended there. A conflicting target is rejected. Merged candidates carry parent
indices and overlap counts and can be assessed without retraining.

## Action voting

Pass `--action-policy vote` for training or assessment. Each physical action
proposal gets one vote. A unique plurality executes one move, and a tie spends
no action budget. Expectations still request feedback, including on tied rounds.
Batch mode remains the default. Resuming a checkpoint preserves its policy.
Pass the policy explicitly when assessing stand-alone candidate snapshots.
