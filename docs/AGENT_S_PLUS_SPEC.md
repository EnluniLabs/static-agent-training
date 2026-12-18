# Agent S+: global re-representation pilot

Status: experimental native CPU implementation. Agent S, its local lifetime-learning rule, its historical artifacts, and the existing activation scheduler are unchanged. This version wraps one standalone Agent S specialist; it does not yet wrap a composed S bridge.

## What the existing covering contains

Agent S stores input-softmax weights Theta[q,0..d] on canonical ordered pairs and expectation Bernoulli logits Z[C,0..d-1] on canonical result terms. These are real-valued parameter tables, not an embedding of lambda ASTs into a geometrically justified Euclidean space. Mode/gate and motor categorical rows are additional evolved parameters. They remain fixed here. Normalization computes C=NF(B A) and the successor (C,B) from actual ASTs; those mathematical relationships are never optimized.

An arbitrary matrix applied to pair probabilities or lambda IDs would have no established meaning. Agent S+ instead starts with an exact restricted linear family: a global permutation of the coordinates of the input and expectation-output embedding tables. This is a transformation of those two learned mappings only.

## Shared transformation and exactness

Let p[j] designate the old coordinate corresponding to new coordinate j, and let P[j,i]=1 if i=p[j]. P is a permutation matrix with one 1 in each row and column. Require p[j] mod r = j mod r, where r is the existing number of sensory regions. This preserves the information available to every region. A cross-region remapping is outside this first family's exactness guarantee.

The same P acts on every pair and every result term:

    Theta_T[q,0] = Theta_1[q,0]
    Theta_T[q,j+1] = Theta_1[q,p[j]+1]
    Z_T[C,j] = Z_1[C,p[j]].

Thus inputs are effectively interpreted using P-transformed columns, and expectations are emitted in the same new coordinate system. No individual Theta or Z row is fitted under global learning. The original tables are immutable, retained in the candidate. Gates, motor rows, reduction seeds, lambda terms and successor relationships are unchanged.

If the environment really supplies y_j=x_p[j], the correctly transformed input scores and emitted Bernoulli probabilities agree with the original covering under relabeling. Independent Bernoulli distributions remain independent Bernoullis under a permutation. This exactness would not hold automatically for an arbitrary dense matrix mixing binary coordinates. General dense linear maps, complements, nonlinear transforms, changes of sensory dimension and action-alphabet relabelings are not implemented.

## Repaired evidence-gated fitting objective

The default global fitter accumulates positive empirical support, not raw contradiction costs. For the actual reduced result term C and new feedback y, calculate

    loss(i,j) = softplus(z_Ci) - y_j z_Ci
    support(i,j) = max(0, log(2) - loss(i,j))
    U_ij <- U_ij + support(i,j).

Only region-compatible correspondences are considered. Fit one shared bijection by maximizing sum_j U_(p[j],j). The native Hungarian solver performs that maximum-support assignment; it retains the current mapping on numerical ties. A feedback event with no positive support does not modify the matrix or evidence count and does not trigger a fit. Uniform predictions and predictions contradicted on every permitted coordinate cannot force a new covering. Every observed result C comes from actual lambda reduction, and feedback is actual environmental feedback. No goal score, distance, action reward or correct encoding map enters the fit.

The same bijection still reinterprets both input and output mappings globally; it does not turn S+ into local row learning. Original source Theta/Z remain immutable. A global transform changes materialized interpretations, including the output interpretation, as required by this architecture. It is distinct from the input-only local correction.

`local` now uses the repaired S input-only evidence rule: actual originating input activations receive bounded support max(0, log(2)-mean_NLL), with probabilities recomputed from the round's current embedding parameters. Output embeddings are frozen. No alternative anchor's output is graded.

The prior algorithms remain explicit baselines: `local-legacy` is the old input/output penalty correction; `global-legacy` is raw-NLL minimum-cost assignment. Schema `crt-agent-s-plus-global-cover-v2` records `cover_objective` as positive-support or nll. Old v1 artifacts load with nll semantics; their local adaptation is labeled local-legacy. Existing nonempty NLL evidence cannot be passed to the new global fitter. Explicitly reset the covering to start a fresh positive-support lifetime, or choose global-legacy to reproduce/continue the old rule. No evidence matrix is silently reinterpreted.

Global and local learning remain experimental. Positive support removes the demonstrated negative-only penalty mechanism; it does not establish calibration, correct explanations, goal-directed adaptation, or retention guarantees. Different reliable correspondences may remain unidentifiable, and a predictable observation can still be unhelpful for the task.

## Numerical and collapse properties

Support uses stable softplus and is bounded above by log(2) per permitted correspondence; the bijection constraint prevents T from collapsing multiple coordinates together. Costs and permutations are validated. This does not guarantee that the original covering discriminates all states or that empirical data identify the correct T. Equal predictive coordinate signatures cause ambiguity. Uncalibrated original predictions can favor an incorrect covering, and minimizing predictive contradiction can favor predictable behavior. The experiment must report these failures rather than treating a lower objective as a correct explanation.

Incremental storage is O(d^2); each informative tested prediction adds O(d^2/r) evidence, and each round solves assignments in O(d^3/r^2). Runtime also materializes the changed covering over all pair/term rows. Lambda evaluation, signal sampling, empirical feedback, global fitting and execution remain entirely native CPU. Python provides orchestration and native bindings; no Python reference evaluator is provided.

## Execution and baselines

The original S activation/pooling rules are preserved at the user's explicit direction to ignore the proposed additional self/occupied-chain restrictions. A result can emit an expectation or a physical action using the original gate. Only tested expectations provide fitting evidence. Gate/motor parameters receive no global update. Modes are off, corrected local, corrected global, and explicit local-legacy/global-legacy baselines. Local and global conditions require independent copies; the API rejects silently mixing their fitted states.

Each candidate retains its original source plus T, evidence, and materialized tables. Frozen evaluation changes neither. Resetting the covering explicitly restores the source exactly. This is recoverable context-specific knowledge storage, not evidence of automatic context recognition or structural shielding.

## Paper motivation and limits

The attached alphaXiv saved page contains the paper's abstract and opening pages. Platonic Reasoning uses a frozen source encoder and a target JEPA trained on unpaired text; pairs are still used for view selection/calibration and for a linear map. It does not supply this interaction-based learning rule or show that arbitrary pretrained representations are exactly linearly alignable. Source: Randall Balestriero and Yann LeCun, Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data, arXiv:2611.41696, https://www.alphaxiv.org/abs/2611.41696 .

The present hypothesis is different: one original covering plus fixed lambda-derived structure constrains a new covering. A successful limited permutation test would establish an instance of global re-representation, not universality, improved learning complexity, or a causal advantage from lambda coherence.

### Experimental specialist activation capacity

The native CPU specialist assessment accepts `chains_per_region` in
`static_agent_training.experimental.agent_s_plus.evaluate`. The default is one.
The total capacity across regions is at most sixteen live chains. For a two-region
specialist, `chains_per_region=2` permits four live chains.

Each region samples one activation at episode start. A subsequent measurement
can launch one new chain per region with a free slot, even if an older chain
from that region is still running. Full regions keep their active chains.
New chains enter on the next tick. Before each tick's reductions, chains at
the same ordered pair pool their remaining reduction budget and input learning
credit. Arrivals on different ticks do not wait for one another. Every live
chain advances by one pair transition per tick, and environmental interpretation
still operates on the round's batch. No extra measurements are introduced.

Capacity is an evaluation option. GPU evolution, bridge execution, and existing
candidate serialization keep their current behavior.

Use `sensory_regions=4, chains_per_region=4` for a four-region assessment
with up to 16 simultaneous chains. Changing from two to four regions changes
which sensor columns each activation uses. The evaluator repartitions an
unadapted source in memory and leaves the saved candidate untouched.
