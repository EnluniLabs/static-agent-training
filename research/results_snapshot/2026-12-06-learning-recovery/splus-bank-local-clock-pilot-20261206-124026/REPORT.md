# Native S+ bank-clock pilot

One fixed seed-11 coherent bridge; 3 interaction replays, not independent evolutionary seeds. 10,000 episodes per phase, five phases; structures, bridge mappings and routing fixed. Only separate specialist global coverings adapt.

Baseline original success: 80.45%

| Condition | Clock | Final original success: mean ± replay SD |
|---|---|---:|
| switching | permanent | 58.42% ± 12.85% |
| switching | global | 40.07% ± 4.56% |
| switching | local | 42.70% ± 0.00% |
| stationary | permanent | 57.38% ± 15.18% |
| stationary | global | 56.03% ± 16.07% |
| stationary | local | 58.22% ± 15.40% |

Local decay ticks on tested feedback recipients, including zero-support events; inactive banks do not decay. Global decay ticks at every episode. Local half-lives use frozen-policy calibration; actual feedback volume can differ after adaptation. Every arm uses identical tasks and chunk seeds, but closed-loop RNG consumption may diverge.

Frozen 2,000-episode evaluation sets are identical at every checkpoint. Evaluation changes no state. Evidence is not reset at environment switches.

Reported score advantage over identity is a diagnostic contrast, not the minimum margin over all alternate coverings. This pilot does not include forced routing, incompatible environments, or bridge-input-correction arms. It cannot establish a causal coherence advantage. Full histories and adapted states are saved.
