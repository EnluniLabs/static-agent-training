# Protocol: coherence beyond anchoring and deterministic traversal

Recorded2026-12-02. Primary claim: sampled lambda-derived deterministic substrates improve acquisition and composition relative to specified deterministic alternatives, under matched mapping parameterization and execution. The unique-necessity claim (“no other anchors work”) is outside the testable claim.

## Arms

1. Lambda: independently develop four closed lambda seed pairs per ancestry/role using budget64, max256nodes and32transitions per development group. Fix the resulting graph for this phase. Each ancestry independently generates left, right and bridge substrates.
2. Arbitrary fixed: same node count and per-source presence/absence of an outgoing edge. Each nonterminal source gets a uniformly sampled target. No mathematical successor constraint.
3. Degree matched: permute the lambda graph's nonterminal target multiset over its existing sources. This preserves each source's outgoing status and each node's indegree exactly. Cycles/funnels can differ.
4. Topology matched: conjugate adjacency by a randomly chosen node permutation. The unlabeled graph is exactly isomorphic, including cycle lengths and connected components. Fresh numerical mappings are assigned to the common state indices independently of adjacency. Because mappings are exchangeable, this arm has the same distribution as lambda conditional on topology; systematic differences would require careful audit, not attribution to invisible term semantics.

A separate pure relabeling maps graph labels, parameters and internal addresses consistently and must preserve aggregate native results exactly. It is not a distinct architecture or independent replication. Degenerate graphs may coincide with one or more controls; changed-edge counts, topology and informative-substrate coverage must be reported.

## Constant execution

All arms use the same native specialist and bridge evaluators, balanced24-bit number-line interface, fixed physical action alphabet, learned/evolved embedding and emission heads, separate specialist embeddings, bridge-only initial input, own-expectation local coactivation, bridge region-zero activation including occupied slots,12-action/64-round budgets and no lifetime updates. Bridge continuations address internal states only. There are no extra trained action-policy/transition parameters in controls. Fixed adjacency is represented by nontrained one-hot transition buffers in every arm so runtime and RNG-draw conventions match.

No lambda syntax enters sensory input, output, fitness or runtime transitions. All models use identical anonymous row identities and exactly matching numerical-array dimensions across arms. Initial Gaussian arrays are paired by ancestry, role and candidate index. Deterministic adjacency differs by arm. Common random numbers pair task/evaluation/mutation streams as far as possible; trajectories and selections can diverge.

## Fresh evolution and competence matching

Pilot: ancestries11,29,47;32candidates ×40generations ×150episodes for each of two specialists and the bridge in every arm. Half survive by training fitness, Gaussian mutations with std0.1 refill the population, no crossover. Substrates are fixed and there is effectively one structural species per arm. Structural mutation is deliberately excluded in this phase because an arbitrary substitute for lambda seed mutation would change the search space. This phase estimates mapping-learning/selection on graph ensembles, not full structural evolutionary accessibility.

Task goals are split symmetrically by absolute coordinate: ±3,±7,±12,±17 are assessment/calibration goals; all others including0 are training goals. Initial positions remain unrestricted except start≠goal. Left/right task generators are exact reflections when passed the same task seed. Both architectures receive the same tasks and budgets. Specialist selection uses goal success plus0.1 success-conditioned physical-move efficiency; bridge selection uses goal success alone.

After specialist evolution, score the complete final population on800 calibration episodes per direction. For each direction and ancestry, choose the common target as the lowest arm-specific best calibration success. Within each arm choose the candidate closest to that target (tie: training rank). Matching tolerance is5percentage points. Do not discard a failed match or silently retrain until it passes: flag it and limit interpretation. Keep unmatched strongest specialists and their calibration scores in checkpoints/selection records. Freeze selected specialists before training fresh bridges.

## Outcomes

Final2000-task held-out draw is independent of calibration draws, shared across arms within ancestry, and never used for selection. All constituent and combined candidates are evaluated on that same task set and replay seed. Primary metric: combined success minus the stronger constituent's mixed-task success. Secondary: absolute combined success, left/right and short1–12/long13–40 breakdowns, action usage, per-side retention, task-side oracle-reference fraction, trainable parameter counts and graph characteristics. Oracle reference uses observed side proportions and specialist-side scores, not an absolute ceiling.

The ancestry is the statistical unit. Report all three, means and exploratory percentile paired bootstrap intervals over ancestry differences. Episodes and related candidates are not evolutionary replications. No confirmatory significance claim from three seeds or uncorrected multiple control comparisons. Calibration can fail to match final test competence; retain final constituent scores and qualify accordingly.

## Validation and reproducibility

Test graph counts, exact degree constraints, topology invariance, identical numerical initialization, exact trainable counts, unchanged transition buffers, relabeling invariance, specialist immutability, disjoint goal sets, task reflection, checkpoint signature rejection, resumed-state equality and native execution. Record source hashes in addition to git revision because source can be uncommitted. Write per-generation RNG/model checkpoints and bounded scalar histories. Existing artifacts are read only for code reuse; no pretrained weights are initialized from prior campaigns.

## Confirmatory follow-up and falsification

If pilots justify more compute, preregister independent ancestry counts and budgets before evaluating final test results. Test whole structural evolution separately with transparent operator/budget differences. Add at least one environment with different transformation relationships and a remapped sensory representation. Require observed structural engagement and performance beyond cheap direction-only loops; task success alone does not establish explanation quality. A reproducible advantage over deterministic arbitrary controls supports a generator/topology/search bias, not proof of unique mathematical necessity. Equivalence to topology controls is expected when lambda terms supply no additional runtime information. Negative or inconclusive results remain valid outcomes.
