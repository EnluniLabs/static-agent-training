# Canonical frame for activation-only bridge covering evidence

The bridge input covering maps its fixed original sensory coordinates into the current environment's coordinates. Its source embedding is fixed. When specialist covers are adaptive, their runtime expectation rows are already column-permuted. Treating those runtime rows as canonical evidence fits a residual transform while materializing it as an absolute transform.

The activation-only package now uses the emitting specialist's immutable source expectation logits for bridge covering evidence. Bank-local covering evidence already used these canonical rows. The actual measured observation remains the target. Decay, positive-support scoring, regional Hungarian matching, reduction, actions, and routing heads are unchanged. Native C++, optimized CUDA, and reference CUDA use canonical rows/support constants. The separate bridge that emits its own expectations is unchanged.

Fresh package states identify `bridge_evidence_frame: canonical-v1`. Old positive-evidence bridge states are not silently mixed with the new objective: enabling bridge learning from such a state raises an explicit error. Frozen replay and specialist-only learning remain available. Previous artifacts are preserved; the matched new assessment starts from the original gen-608 champion and fresh evidence.

Regression tests reconstruct bridge evidence from actual native trace observations and canonical source rows under nonidentity bank covers, reject old-frame evidence, and verify CPU/GPU parity including independently disabled learning. A synthetic native-fitter sanity check distinguishes residual identity alignment from full canonical recoding.

## Experimental result

The correction is mathematically consistent about coordinate frames, but does not solve empirical identification. Matched 100,000-episode rewired learning from the original gen-608 champion yields 4.33% frozen mixed success (left 2.88%, right 5.78%), versus 36.48% under the old mixed-frame path. Initial rewired success was 19.59%. Original-world immediate frozen retention after exposure is 17.57%. No return-learning phase was requested or performed.

This is a negative experimental result, not successful repair of adaptation. Correct-frame evidence from imperfect downstream predictions is still insufficient here and can drive the shared bridge covering into a poor assignment. No task labels, directional priorities, rewards, or correct environmental mappings were supplied to learning. Further changes to the learning objective require a separate design decision.
