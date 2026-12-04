# What the evolved internal bridge is doing

Source: final generation 1000 of `ui-20261126-205101-Bridge-input-local-coactivation-256-296db4`.

All assessments use native CPU, learning off, both specialist parameter tables unchanged. Diagnostic sample: every one of 1,640 nontrivial ordered start/goal pairs, replay seeds 81200–81204 (8,200 episodes per condition). This includes training states; it is not a new held-out assessment. Task-side labels are analysis-only, never passed into the bridge. See `analyze.py` and `results.json` for reproduction and raw counts.

## Observations

The bridge's first internal activation goes to the left specialist on 91.8% of left tasks and to the right specialist on 77.8% of right tasks. This is learned input-dependent invocation, not an externally supplied specialist label.

Both specialists are invoked within 83.0% of all episodes (72.0% left, 94.1% right), and emit concurrently in 42.1% of rounds. Both retain meaningful access to physical actions: the left specialist executes 53.0% of all physical actions, the right 47.0%. On left tasks the left specialist executes 67.3% of actions; on right tasks the right specialist executes 62.0%.

Private-copy interventions, with identical task buckets and replay seeds:

| Intervention | Mixed | Left | Right |
|---|---:|---:|---:|
| Intact bridge |34.59%|28.00%|41.17%|
| Remove left internal addresses |23.79%|7.66%|39.93%|
| Remove right internal addresses |20.85%|33.44%|8.27%|
| Zero bridge sensory feature weights, retain biases |20.54%|18.22%|22.85%|
| Reflect only bridge sensory inputs |11.43%|9.61%|13.24%|

Removing access sets all bridge logits targeting that specialist to -1000, retaining other logits. This is effectively zero access at these finite weights, and renormalizes other activation choices; it is not a matched action-budget intervention. The input-off intervention retains state-independent embedding biases, and changes all future bridge sensory activations. Reflection swaps balanced sign channels and reverses neighbor-cell groups only for bridge input. Specialist sensory feedback is unchanged. Conditions share seeds but diverge in RNG consumption as behavior changes.

The intervention results demonstrate that both specialists and the bridge's input-conditioned mapping contribute to this candidate's behavior. They do not establish general architectural superiority or a lambda-specific advantage.

Interference remains. Removing right access improves left success from 28.00% to 33.44%, including long-left from 6.16% to 11.63%. Removing left access improves long-right from 34.09% to 36.35%, although overall right success falls slightly. Thus coexistence and interference occur together.

Trace analysis finds a strong asymmetry in bridge replacement: on left tasks 88.7% of activations targeting the left specialist replace a surviving region-zero chain with a different anchor. On right tasks only 16.8% of activations targeting the right specialist do so. Replacing the same anchor is counted separately. These counts infer survival from the preceding emission's actual fixed successor; they exclude vacant-slot local refills, and are not causal proof that replacement causes failure.

## Interpretation

Separate embeddings avoid direct cross-specialist softmax competition. The evolved bridge uses sensory input to initiate the appropriate specialist more often than the other, while local coactivation and persistent chains allow both to remain active. This explains partial coexistence more concretely than describing it as a random mixture or one dominant repertoire.

There is no exclusive handoff: activating one specialist does not turn off the other. They can act concurrently on one world and share 12 moves. The bridge also repeatedly redirects region zero, disproportionately disrupting continuing left-specialist sequences. These observed execution patterns and specialist-access interventions explain why partial retention can coexist with substantial loss, particularly long-left.

The bridge's environmental input contains explicit goal displacement inherited from the number-line interface. Input sensitivity and side-appropriate invocation establish use of that supplied information; they do not prove an abstract concept of goals or an explanatory model. No lifetime learning occurs. This candidate evolved input-to-internal-activation coordination; whether coherent lambda relations provide a benefit requires an appropriate structural control.

## Limits

One final champion, one evolutionary seed, five stochastic replays of a complete finite task grid. Parent removal, input changes and RNG divergence alter trajectories and available alternatives. No isolated intervention on interruptions has been performed, and the long-right improvement is not specifically attributed to cooperation. Raw scores from this five-seed control evaluation differ slightly from the earlier twenty-seed assessment. Original candidates and training files were not modified.
