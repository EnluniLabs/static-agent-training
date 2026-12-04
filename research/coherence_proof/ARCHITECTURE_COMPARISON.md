# Establishing an advantage over conventional learning architectures

Status: comparison target and an exact fixed-graph equivalence argument. No superiority over MLPs, GRUs, transformers or graph networks has been proved or experimentally established by this document. No training campaign or production change is introduced.

## 1. The existing theorem is not a neural-network separation

Z+'s shared expectation bit is an ordinary Bernoulli logit with update

    z <- z + eta*(y-sigmoid(z)).

A neural predictor with one shared sigmoid head and the same routed feedback uses exactly this update. Its parameter sequence is identical to Z+'s at the shared head. SharedLearning.lean already quantifies over arbitrary parameter types and update maps, so the pooling identities apply equally to that neural implementation.

The m-fold comparison in ZPLUS_SHARING_THEOREM.md is against m INDEPENDENT heads. It is valid for that baseline but cannot be advertised as a result against feature-learning neural networks generally. Parameter sharing is already a conventional architectural tool.

## 2. Proposition: a fixed developed Z+ graph has a neural-controller realization

Fix a particular developed Q,S and configuration. Enumerate Q by indices 0,...,N-1 and represent an active pair q in each region by a one-hot vector h_q. The all-zero vector represents an empty slot. Construct a fixed sparse recurrent matrix T with

    T[i,j]=1 if S(q_j)=q_i, otherwise 0.

Then T*h_q is h_S(q), or zero for a missing successor. This matrix has at most one nonzero per source column. It receives no learned transition weights in this control.

The remaining computations are:

- region-masked affine sensory features followed by softmax and categorical sampling;
- linear row selection from h_q for expectation, action and gate logits;
- sigmoid/Bernoulli and softmax/categorical emissions;
- the identical environmental protocol;
- the identical local numerical updates and vacancy reactivation.

These operations define a neural controller with a fixed sparse recurrent substrate, ordinary learned affine/softmax/sigmoid heads, and discrete sampled activation. This is an EXACT control for the developed model, not a claim that an off-the-shelf GRU with arbitrary parameters is identical to Z+.

**Proposition.** If this controller receives the SAME graph, initial numeric arrays, event ordering and random-number stream as Z+, all within-lifetime observations, actions and numeric updates are identical under a corresponding indexed implementation.

**Proof by round induction.** At reset, both compute the same embedding scores and sample the same indexed anchors from the same random draws. Assuming matching world state, active indices, parameters and RNG state before a round, they select identical head rows and sample identical modes/signals. Sparse recurrence and successor lookup yield the same next indices. Identical wire ordering gives identical physical actions and feedback. Both calculate identical pre-update gradients indexed by the same source/successor and aggregate the same contributions. They refill the same vacant slots with the same draws and obtain identical updated parameters/RNG state. Induction completes the argument. QED.

This argument is written for the matched indexed implementation; it has not been separately encoded as a complete Z+/neural refinement theorem in Lean. Dense multiplication with a different floating-point operation order must not be silently substituted for exact sparse row/column selection. It is an equality argument, not a timing benchmark.

## 3. Why this does not make lambda structure irrelevant

The neural control is GIVEN the developed graph and its correct parameter-sharing identities. Lambda development is a mechanism for CONSTRUCTING that prior and recognizing shared pairs; the control does not derive it independently. Giving the result of development to the controller removes the very discovery problem on which an advantage could depend.

The efficiency question is therefore whether coherent development plus Z+'s mapping/evolution rules finds useful graphs and their physical interpretations more efficiently than specified alternative learners. Once the same structure and rules are supplied, a within-lifetime advantage cannot be attributed merely to using lambda names instead of indices.

## 4. Required comparison hierarchy

A. Fixed-graph neural control: same developed graph, heads and local updates. Expected to tie exactly in observations/behavior under the coupling above. Validates that a claimed advantage does not arise from different execution/feedback or hidden information. It is an oracle control for the structural-discovery stage, not the principal competitor.

B. Anonymous deterministic graph control: same observation/action interface, active-slot rules, total numerical parameter budget, loss/update semantics and evaluation episodes; substitute a clearly specified non-lambda graph generator/mutation mechanism. Count its graph-description/search budget. This isolates the proposed coherent structural prior. Randomized graphs must be fresh or trained comparably, rather than damage an already trained graph and call the performance loss a coherence effect.

C. Learned conventional controller: a precisely specified MLP for a Markov-observed task, and a recurrent controller such as a GRU when memory is needed. Permit normal parameter sharing and representation learning. Specify the information available at each action, optimization/evolution algorithm, initialization and capacity. One or two selected models do not stand for all neural architectures. No pre-supplied route equivalence is given unless it is also supplied to Z+.

Keep two objectives distinct: (i) same explanatory/predictive learning problem to isolate inductive bias; (ii) best task-performance comparison under declared data/compute budgets. A goal-reward-trained recurrent policy and Z+'s reward-free lifetime correction solve different optimization problems; the difference must be acknowledged, not hidden in an architecture comparison.

## 5. Fair resources and outcomes

Match or report:

- observations and physical interventions, including the same 24-bit sensory features;
- relevant memory/active-state capacity and numerical parameter count;
- graph/program/seed description budget in addition to learned weights;
- all development, mutation/optimization and assessment compute;
- exploration opportunities, action limits, selection signals and frozen tests;
- discovery from fresh starts and transfer to genuinely new contexts/representations.

The number line explicitly supplies displacement in its observation. It is not a strong general benchmark for inferring hidden transformation laws alone; useful task success may be achievable directly from that feature. Do not infer explanatory universality or a broad neural separation from number-line scores.

Use independent training ancestries as the unit of uncertainty. The same strong frozen specialists or shared graph may be used for a CONDITIONAL composition comparison, but then cannot answer the original discovery question. Count structural reductions as computational work; do not charge only the final graph lookup.

## 6. A genuinely comparative theorem target

Choose an independently specified family F_k of environments with structural complexity parameter k. Let A_Z and A_B be the COMPLETE specified training algorithms, including representation learning and exploration. Define, for each environment f and test risk:

    S_A(f,epsilon,delta) = a declared sufficient observation/intervention budget
                           guaranteeing test error <=epsilon with probability >=1-delta,

and a separate computation bound C_A. If the algorithm never reaches the error target, the budget is infinite. Do not define risk as successor compatibility alone.

Seek an upper bound for A_Z and a lower bound for the named baseline algorithm/class on the SAME family/distribution, or an explicitly average-case comparison. A smaller loose upper bound alone is not a separation: the baseline's actual requirement may be much smaller than its bound. A worst-case separation does not mean every individual environment favors Z+.

Crucially, include the cost of FINDING the sharing structure and input mapping. The currently proved pooling result begins after those are available and cannot discharge that part. The fixed-graph equality proposition shows why the structural-discovery term is essential.

## 7. What remains unproved

No family has yet been shown to be efficiently learned by the complete current Z+ evolutionary/lifetime algorithm while requiring asymptotically more experience for a specified feature-learning MLP/GRU baseline. Establishing such a result requires new architecture-specific analysis, not relabeling the independent-head comparison.

A positive result could be that lambda-derived relations constrain WHICH contexts share predictions correctly before the baseline discovers that relation, with a quantified discovery advantage. That is a hypothesis to establish under explicit physical/environmental conditions, not an assumption that ordinary neural architectures cannot learn explanations.

## Primary sources

Conventional parameter sharing: Goodfellow, Bengio and Courville, Deep Learning, Chapter 9, https://www.deeplearningbook.org/contents/convnets.html . Neural feature sharing and learning dynamics need architecture-specific treatment; see Jacot, Gabriel and Hongler (2018), https://proceedings.neurips.cc/paper_files/paper/2018/hash/5a4be1fa34e62bb8a6ec6b91d2462f5a-Abstract.html . The fixed-graph construction above is derived here from the source-grounded Z+ model, not claimed to be a result of those references.
