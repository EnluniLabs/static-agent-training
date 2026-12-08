# Native S+ bank-clock pilot

One fixed seed-11 coherent bridge; 1 interaction replays, not independent evolutionary seeds. 100 episodes per phase, phases; structures, bridge mappings and routing fixed. Only separate specialist global coverings adapt.

Baseline original success: 60.90%

| Condition | Clock | Final original success: mean ± replay SD |
|---|---|---:|
| switching | permanent | 55.35% ± 0.00% |
| switching | global | 55.40% ± 0.00% |
| switching | local | 54.35% ± 0.00% |
| stationary | permanent | 59.30% ± 0.00% |
| stationary | global | 54.90% ± 0.00% |
| stationary | local | 54.90% ± 0.00% |

Local decay ticks on tested feedback recipients, including zero-support events; inactive banks do not decay. Global decay ticks at every episode. Local half-lives use frozen-policy calibration; actual feedback volume can differ after adaptation. Every arm uses identical tasks and chunk seeds, but closed-loop RNG consumption may diverge.

Frozen 2,000-episode evaluation sets are identical at every checkpoint. Evaluation changes no state. Evidence is not reset at environment switches.

Reported score advantage over identity is a diagnostic contrast, not the minimum margin over all alternate coverings. This pilot does not include forced routing, incompatible environments, or bridge-input-correction arms. It cannot establish a causal coherence advantage. Full histories and adapted states are saved.
