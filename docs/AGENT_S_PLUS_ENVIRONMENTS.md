# Fixed rewired number-line environment

`rewired-number-line` preserves the original bounded -20..20 number line, nine action signals and meanings, batch ordering, 12-action limit, success condition and four neighboring cells. It changes the balanced 24-bit observation using a fixed bijective permutation of sensor coordinates. Rewiring spans the position, displacement and neighborhood fields while preserving the two sensory regions. This is a genuine change to the observations the agent receives, not a translation of the physical origin.

The fixed definition is `research/re_representation/environments/number-line-rewired-v1.json`, encoding seed 20261204. Every coordinate is moved; individual signals invariant under a permutation can still exist. The validation record reports the actual changed-signal fraction rather than claiming every possible signal must change. No encoding was selected against champion performance.

The new observation is provided directly to the native evaluator. The environment mapping is kept separate from the agent's learned covering; it is not copied into the candidate or used to initialize its covering. Learning is off unless explicitly requested. Original inputs are not restored before the agent receives them. Physical actions do not get recoded.

Verified over all 1,681 physical start/goal states and 14,760 legal single-action transitions. Position, action count, recipients, success and termination agree with the original environment, and feedback is the new encoding of the corresponding original measurement. Bijection preserves all observational distinctions; equal physical transition rules imply matching finite action sequences. Native feedback is separately tested.

## Assess after the current run finishes

```sh
./project agent-s-plus assess --source-run /home/enluni/projects/static-agent-training/runs/agent-s-plus-native-left-baseline-20261204-154244 --output runs/agent-s-plus-left-rewired-assessment --direction left --learning off
```

The command rejects an unfinished training run. It assesses the same final champion frozen on both original and rewired sensors, using matched task grids and replay seeds. It reports held-out goals separately from the complete left-task grid and verifies the source candidate file is unchanged. Five replays are the default. It creates a new directory and does not overwrite training artifacts. No assessment or adaptation was automatically launched when this environment was prepared.

For a separately requested adaptation test, use `--learning global --adaptation-episodes N` (or `local` for the existing local-learning baseline) and a fresh output directory. These explicit adaptation conditions save their state separately and still use frozen evaluations. The input and output covering—not the lambda structure—is learned in global mode.

## API

```python
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine
from static_agent_training.experimental.agent_s_plus import evaluate
world = RewiredNumberLine.create()  # deterministic fixed external encoding
result = evaluate(model, tasks, environment=world, learning='off')
```

An environment definition can be saved/loaded independently of an agent. The named string `environment='rewired-number-line'` uses this same fixed default. Supplying both that definition and a second raw environment mapping is rejected to avoid accidental double encoding. Native execution uses the already supported external observation-recoding path; no Python reference agent was added.
