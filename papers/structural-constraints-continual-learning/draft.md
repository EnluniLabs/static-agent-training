# Agent S+ Structural Constraint and Recovery Through Global Re-representation

Ryan MacDonald · Enluni Labs

Working technical manuscript · December 6, 2026 · Version 0.2

**Abstract.** Agent S+ separates a computational structure from the mappings connecting it to observations and physical actions. Ordered lambda pairs reduce to canonical result terms and determine coherent successors. Evolution develops the repertoire and its initial mappings; lifetime learning fits one shared, region-preserving coordinate permutation across the input and expectation-output tables while keeping the source structure and parameters immutable. We specify this architecture, its empirical support objective, and feedback-local evidence decay. In a case study, a left-specialized agent evolved with lifetime learning was grounded for 10,000 original-world episodes, then exposed to right-only tasks or a rewired sensory representation of left-only tasks. Original left-task success declined from 81.17% to 70.29% under right-only exposure and to 32.07% under rewiring. The first sampled return checkpoints within one percentage point of baseline were 500 and 5,000 episodes, respectively. Both conditions matched baseline at the end of recovery. Rewired success rose from 43.73% to 80.78%, demonstrating useful re-representation in this instance. These results establish adaptation, condition-dependent interference, and recovery under a constrained learner. Conditional sharing theorems connect this architecture to context-sensitive reuse, and completed historical seed/control studies provide a broader empirical comparison.

## 1. Introduction

Cumulative knowledge acquisition requires more than improving a policy on one task. A useful learner must preserve what it has discovered, recognize where that knowledge applies, and connect independently acquired capabilities without rebuilding every component. If computational relationships and their empirical interpretation are represented as one freely changing parameter field, adapting the interpretation can also disturb the relationships that made earlier behavior possible. The question is whether those roles can be separated explicitly.

Agent S+ investigates that separation. Its computational knowledge is organized as executable lambda structures with fixed relationships between neighboring terms. Its representational covering determines how sensory observations activate those structures and how their results are interpreted. The same structure can consequently be proposed for more than one empirical domain. Learning a new interpretation need not require constructing the computational organization again.

The motivating framework defines an explanation as coherent computational structure together with an empirical theory connecting it to physical processes [1, 2]. A structure supplies relationships that a covering must jointly interpret, rather than a set of independent labels that can be reassigned without consequence. The term knowledge here denotes reusable computational relationships and learned interpretations; empirical success is required to establish whether a candidate explanation is useful or correct in a given domain.

This distinction suggests a route to cumulative systems. Independently evolved specialists could retain their internal computations while a bridge learns when and how to recruit them. A specialist could acquire a new sensory interpretation without replacing its original source representation. A higher-level package could then use several such components as an animal uses previously acquired capabilities. The central ambition is reusable explanatory organization: new learning should extend access to existing computational resources and establish relationships between them, rather than merely accumulate isolated task policies.

S+ makes a tractable first restriction. Lifetime learning fits one shared, region-preserving coordinate permutation across its sensory input and expectation-output tables. This finite covering family permits a precise implementation and clear tests: which behavior survives an interpretation change, how effectively a new interpretation works, and how much interaction is needed to recover the old behavior? Evolution acts on a slower timescale, selecting structures and source mappings that can use the lifetime learner.

The mathematical results explain why structural organization can matter beyond immutability. Coherent execution retains context in consecutive term pairs while sharing an interpretation across equal result terms. We characterize when that sharing is exact, quantify its estimation benefit and its cost when interpretations conflict, and exhibit periodic streams requiring fewer distinct interpreted terms under coherent continuation than under specified first-order laws. These results connect representation reuse to context rather than assuming that more sharing is always better.

The empirical study then examines a grounded S+ specialist under directional exposure and sensory recoding, together with historical multi-seed acquisition and matched bridge-substrate studies. Parameter preservation, behavioral retention, and recovery are measured separately. The resulting research program asks how executable structure, empirical coverings, and compositional access can jointly support persistent and cumulative knowledge.

## 2. Mathematical foundations

### 2.1 Coherence and lambda execution

Let $\Lambda$ denote untyped lambda terms modulo alpha-equivalence. For an ordered pair $q=(B,A)$, execution attempts

$$
C=\operatorname{NF}(BA),\qquad F(q)=(C,B).
$$

The application is $B$ applied to $A$. A successful successor is fixed mathematically, not selected by a learned transition distribution. If the finite repertoire omits $(C,B)$, the chain terminates after its valid emission of $C$.

Interleave explanatory states and transformations as $t_0,t_1,\ldots$. The recurrence

$$
t_{k+1}=\operatorname{NF}(t_k t_{k-1})
$$

requires each interaction to constrain the next transformation as well as the next state. This is the recursive role exchange of the framework papers. It differs from giving arbitrary nodes independently chosen successor links. Ordinary beta-reduction is confluent: any normal form reached is unique up to alpha-equivalence. Confluence does not imply termination, finite-budget success, or a useful physical interpretation.

The implementation distinguishes successful normalization, budget exhaustion, expression-size exhaustion, and a result absent from the output registry. Resource exhaustion is not a proof that a normal form does not exist.

### 2.2 Structural identity and empirical coverings

Canonical ordered pairs index input mappings. Canonical result terms index output interpretations. Two pairs reducing to the same $C$ share its output mapping, even if their other components and subsequent transitions differ. Pair equality additionally permits junction pooling.

A structure $S$ comprises its repertoire, reduction and sharing relationships, and execution restrictions. A covering $R$ connects those computations to sensory and physical interpretations. Structural identity does not establish a term's physical meaning.

In a deterministic idealization, preservation of an internal transformation $f$ under physical action $u$ and encoding $E$ requires $E(u(x))=f(E(x))$ on the relevant domain. Finite observational agreement is weaker than a global isomorphism: sensors may alias states and the repertoire may not distinguish every transformation. S+ uses empirical evidence rather than assuming this relation holds universally.

### 2.3 Global coordinate transformations

Partition $d$ binary sensory coordinates into $r$ interleaved regions. The experiments use $d=24$ and $r=2$. Define

$$
G=\{p\in\operatorname{Sym}(d):p(j)\equiv j\pmod r\}.
$$

Here $p(j)$ identifies the source coordinate assigned to external coordinate $j$. One permutation acts across every input row $\Theta_q$ and expectation-output row $Z_C$:

$$
\Theta^p_{q,0}=\Theta^0_{q,0},\qquad
\Theta^p_{q,j+1}=\Theta^0_{q,p(j)+1},\qquad
Z^p_{C,j}=Z^0_{C,p(j)}.
$$

The source tables remain immutable. This is a restricted linear operator represented by a permutation matrix, not an arbitrary dense transformation of binary signals or probabilities. Region preservation maintains which coordinates each region can inspect.

**Proposition 1: coordinate equivalence.** If an external recoding supplies $y_j=x_{p(j)}$ with $p\in G$, transforming both tables as above preserves regional input scores and consistently relabels output Bernoulli probabilities.

**Argument.** Reindexing the regional input sum by the bijection leaves it unchanged, including its bias. Output probability at coordinate $j$ becomes the source probability at $p(j)$. Coordinate permutation preserves the independent Bernoulli family. This establishes representational equivalence when the correct transformation is given, not that feedback identifies it or learning discovers it.

The structural foliation conjecture motivates reuse under different empirical coverings. Its experimental scope here is the finite family $G$ over one existing repertoire. We do not assume every environment admits a covering over one fixed finite structure.

### 2.4 Context, shared results, and synchronization

The following results concern successful natural continuation with a fixed result readout. External reactivation, internal routing overrides, and finite-budget failure are held apart from that mathematical trajectory. Their proofs are developed in the repository's structural-sharing notes [10, 11].

**Proposition 2: two-result synchronization.** If two chains emit the same consecutive results $c,e$, then after those two reductions they occupy the same pair $(e,c)$. Their subsequent natural result sequences agree wherever normal forms exist. A single shared result does not force synchronization.

**Proof.** Starting from $(B,A)$, the first result $c$ leaves $(c,B)$, and the second result $e$ leaves $(e,c)$. The initial $B$ has disappeared from the pair. Repeating the deterministic normal-form recurrence proves future agreement. After only one result the pairs may instead be $(c,B)$ and $(c,B')$, preserving distinct contexts.

Thus interpretation can be shared without immediately erasing continuation context. Let $Q$ be $N$ successful pair contexts, $C:Q\to V$ their result map, and $P_q$ a desired distribution over $M$ fixed targets.

**Proposition 3: exact sharing criterion.** A result-indexed readout $P_q=\rho_{C(q)}$ exists if and only if $C(q)=C(q')$ implies $P_q=P_{q'}$.

**Proof.** Necessity follows by substituting the common result identity. For sufficiency, define $\rho_c=P_q$ for any context yielding $c$; the condition makes that definition independent of the chosen context.

If $k=|C(Q)|$, compatible sharing uses $k(M-1)$ readout degrees of freedom rather than $N(M-1)$ independently parameterized context rows. The actual dense implementation may allocate additional unused term rows and input mappings; this count concerns the used readout factorization.

### 2.5 Generalization benefit and the price of incorrect sharing

Assume a known result map and $b$ independent categorical target observations per context, independent across contexts, with compatible target law $p_c$ for every context sharing result $c$. These are informative target labels in a statistical model, not the agent's own sampled routing choices. Let $r_c=|C^{-1}(c)|$ and $V_c=1-\|p_c\|_2^2$. The empirical-frequency estimators satisfy

$$
R_{\mathrm{ind}}=\frac{1}{Nb}\sum_c r_c V_c,\qquad
R_{\mathrm{shared}}=\frac{1}{Nb}\sum_c V_c.
$$

Here risk is expected squared Euclidean error averaged uniformly across contexts. The empirical mean of $h$ categorical draws has risk $(1-\|p\|_2^2)/h$. A shared result row pools $br_c$ draws, and multiplying by its context weight $r_c/N$ gives the second formula. For equal class size $N/k$ and nonzero variance, the error ratio is exactly $N/k$ [12]. A new context can inherit a calibrated result interpretation if its result identity and activation are already known.

When the desired laws differ within a result class, let $\bar p_c$ be their context-weighted mixture and $W_c$ its weight. The best tied row has an exact excess-log-loss decomposition:

$$
\sum_q w_q\operatorname{KL}(P_q\|\rho_{C(q)})=
\sum_q w_q\operatorname{KL}(P_q\|\bar p_{C(q)})+
\sum_c W_c\operatorname{KL}(\bar p_c\|\rho_c).
$$

Expanding the logarithm through $\bar p_c$ proves the identity. Its minimum is the first term, equivalently $I(A;Q\mid C)$ for a target $A$ drawn conditionally from $P_Q$. Thus exact sharing is cost-free precisely when the target is conditionally independent of context given result. Two equally weighted contexts requiring opposite deterministic targets incur at least $\log 2$ nats under one shared row [10].

This identifies both a generalization mechanism and an interference mechanism: correct structural grouping pools evidence, while incompatible shared semantics create irreducible error. The statistical theorem assumes informative observations and known grouping; native bridge evolution must discover useful grouping and receives task-level feedback instead of these oracle labels.

### 2.6 A sharp comparison of continuation laws

Consider uninterrupted normal-form trajectories with a fixed result readout under three laws:

$$
\text{coherent: }t_{i+1}=\operatorname{NF}(t_i t_{i-1}),\quad
\text{fixed anchor: }t_{i+1}=\operatorname{NF}(t_i A),\quad
\text{self application: }t_{i+1}=\operatorname{NF}(t_i t_i).
$$

The anchor $A$ is immutable throughout a trajectory. No external state, time-dependent readout, reactivation, or routing override supplies additional context. The comparison counts distinct interpreted term identities, not AST nodes or beta-contraction cost [13].

**Theorem 4: periodic context separation.** A purely periodic readout stream of least period $P$ requires at least $P$ distinct emitted terms under either first-order law above. A coherent realization with $K$ distinct emitted terms satisfies $P\le K^2$. For every $k\ge2$, there is a stream with $k$ readout values and least period $k^2$ realizable by exactly $k$ coherent emitted terms, while either first-order law requires exactly $k^2$.

**Proof sketch.** A repeated first-order term determines an identical future. Repetition at a distance below $P$ would contradict least period, so all $P$ positions require distinct terms. Coherence determines the future from an ordered pair, giving at most $K^2$ pair contexts. For the sharp construction, take an order-two de Bruijn cycle on $k$ symbols: every adjacent ordered pair occurs exactly once, so its next-symbol rule is a well-defined finite binary operation. There are distinct closed normal-form packets $U(v)$ implementing that operation through $\operatorname{NF}(U(w)U(v))=U(f(w,v))$, yielding the coherent cycle with $k$ interpreted terms. The packet construction follows lambda representability and normal-form quotation [11].

The four-phase stream $L,L,R,R,\ldots$ illustrates the distinction. Two coherent result meanings can preserve four pair contexts. A first-order realization with fixed readout needs four distinct phase terms because the same current meaning sometimes repeats and sometimes switches. An alternative architecture supplied additional state or explicit readout tying can reproduce the same sharing; the theorem compares the stated continuation laws.

Under the informative-label model of Section 2.5, with $b$ samples per phase and a separately fitted row per emitted term, the construction gives

$$
R_{\mathrm{coherent}}=\frac{1}{k^2b}\sum_{j=1}^{k}V_j,\qquad
R_{\mathrm{first\ order}}=\frac{1}{kb}\sum_{j=1}^{k}V_j.
$$

It yields a $k$-fold estimation-risk separation for nonzero variance. The guarantee concerns result-identity-mediated sharing under known phase alignment. It is a concrete conditional generalization result, not a bound on arbitrary first-order learners or native evolutionary generations.

### 2.7 Accounting for structural discovery

If a fixed finite family $\mathcal H$ of candidate result maps is searched and each map has at most $k$ result classes and $M$ deterministic target choices, there are at most $|\mathcal H|M^k$ composite predictors. For independent identically distributed labeled contexts and a realizable target, a union bound gives

$$
T\ge\frac{\log|\mathcal H|+k\log M+\log(1/\delta)}{\varepsilon}
$$

as a sufficient sample count to exclude every consistent predictor with true error exceeding $\varepsilon$, with confidence $1-\delta$. Each such bad predictor survives $T$ samples with probability at most $e^{-\varepsilon T}$; multiplying by the class count proves the bound [12]. This explicitly charges for choosing a structural map rather than treating useful sharing as free. Search computation and the informativeness of actual interaction remain separate quantities.

## 3. Agent architecture

### 3.1 Sensory activation

For observation $s\in\{0,1\}^d$ and sensory region $a$, activation samples a pair from

$$
h_a(q,s)=\Theta^p_{q,0}+\sum_{j\equiv a\ (\mathrm{mod}\ r)}\Theta^p_{q,j+1}s_j,
\qquad E(q\mid s,a)=\frac{\exp h_a(q,s)}{\sum_v\exp h_a(v,s)}.
$$

Activation is sampled rather than chosen by argmax. Regions share the repertoire but inspect their respective sensory coordinates. Each new activation supplies a contraction budget; subsequent structural transitions carry remaining capacity rather than replenishing it.

### 3.2 Expectations and actions

After successful reduction to registered term $C$, its evolved mode gate chooses action or expectation. An expectation samples independent bits:

$$
P(e\mid C,p)=\prod_j\sigma(Z^p_{C,j})^{e_j}[1-\sigma(Z^p_{C,j})]^{1-e_j}.
$$

In action mode an evolved categorical head attached to $C$ samples a motor signal. Global lifetime learning updates neither gate nor motor head. There is no learned continuation distribution selecting the structural successor. An expectation remains an expectation even if its bytes coincide with an action code.

The environment defines motor meanings. The number-line adapter maps nine signals to displacements $-5,-3,-2,-1,0,1,2,3,5$. Zero displacement is an existing motor transformation, not an added prediction action. Lambda reduction contains no handcrafted movement direction or goal semantics.

### 3.3 Simultaneous chains and execution restrictions

The standalone implementation permits at most one active chain per region. At a round boundary, chains reaching an identical canonical ordered pair pool their remaining budgets and execute that pair once. Sharing only $C$ does not establish a junction. The storing slot is bookkeeping rather than a learned priority.

Actions within a round execute in fixed wire order, including duplicate proposals, until termination. When expectations are emitted, their feedback is a shared post-batch measurement. It is not an individually isolated consequence of one chain's action. Action emissions receive no immediate empirical correction. Empty regional slots may reactivate from feedback using pre-update mappings; surviving chains retain their computed continuation. Covering updates occur after the round's tested observations have accumulated.

Each episode permits 12 physical actions and 64 rounds. A new activation supplies 64 beta contractions; expression size is limited to 256 nodes. Pair-local seeded redex choices are memoized by available budget, but revisits pay their logical reduction cost. Resource limits remain effective when chains pool or loop. This is a bounded scheduler, not unrestricted asynchronous activation.

<!-- architecture-diagram -->

### 3.4 Architectural classification

S+ combines explicit symbolic computation with probabilistic representational mappings. It is not a Joint Embedding Predictive Architecture (JEPA). It does not train context and target encoders to predict latent embeddings or backpropagate through lambda chains. Softmax activation and Bernoulli heads do not erase the distinction between the fixed computational recurrence and its learned environmental interpretation.


## 4. Evolution and lifetime learning

### 4.1 Evolution under the learning rule

Evolution mutates development seeds and representational, mode, and motor parameters. Developed successors retain their mathematical orientation. Selection uses goal success during 500-episode candidate lifetimes with covering learning enabled. Each directional run contains 1,000 candidates, uses seed 11 and the baseline mutation preset, and enables structural speciation. Within a nonempty species the best half survive, rounded to retain at least one, and supply mutated replacements. The species cap is 64 at this population size.

A candidate evaluation starts from its inherited source covering with an identity coordinate transformation and no carried lifetime evidence. Lifetime adaptation does not overwrite those inherited tables. Fitted permutations are not inherited by offspring in these runs; adapted champions are saved separately. Evolution can therefore select systems that benefit from their own updates without directly inheriting a fitted permutation. This is adaptation-aware selection, not reward-gradient training of the lifetime fitter.

Reports distinguish online training success, frozen held-out success before adaptation, and frozen held-out success after the training lifetime. Held-out scores do not enter selection. Declining inherited performance can coexist with improving adapted performance: an evolved agent may become dependent on lifetime adaptation.

### 4.2 Empirical support and global assignment

For the actual tested result $C$ and actual feedback bit $o_j$, source logit $z^0_{C,i}$ supplies

$$
\ell_{ij}(C,o)=\operatorname{softplus}(z^0_{C,i})-o_jz^0_{C,i},
\qquad \rho_{ij}(C,o)=\max\{0,\log 2-\ell_{ij}(C,o)\}.
$$

Only region-compatible correspondences contribute. The evidence matrix $U$ accumulates these bounded positive-support values. At the round boundary, the learner fits

$$
p^*\in\underset{p\in G}{\operatorname{argmax}}\ \sum_j U_{p(j),j}.
$$

An exact regional Hungarian assignment implements this objective, with a small incumbent-preserving numerical tie penalty. A zero-support event does not add evidence or itself trigger a fit. The objective compares an actually executed result with feedback. It does not grade unexecuted actions using counterfactual outcomes, and it uses neither goal success nor distance as a lifetime target.

Positive support does not guarantee explanatory correctness. Predictable marginals, uncalibrated source outputs, or changed on-policy visitation can favor a permutation that improves this objective while disrupting navigation. Global fitting is distinct from S's local input-row correction; it jointly reinterprets all input and expectation-output rows without independently fitting them.

### 4.3 Evidence decay and local clocks

With half-life $H=10,000$ locally tested expectation recipients and $\alpha=2^{-1/H}$, the idealized update is

$$
U_{n+1}=\alpha U_n+\rho_n.
$$

The clock ticks on tested feedback, including zero-support events, rather than on every action or episode. In a composed agent each specialist can maintain separate evidence and its own clock. Inactivity then leaves that bank's evidence unchanged if no other update mechanism acts on it. Permanent evidence and global episode-clock decay are separate experimental conditions.

The implementation also discounts and rounds an integer effective count used for objective normalization and the tie penalty. This count is neither cumulative feedback volume nor an exact continuous effective sample size. Actual feedback totals and raw evidence mass must be distinguished from it. For example, a saturated effective count does not mean observations have stopped arriving.

### 4.4 Native and GPU execution

Complete lifetimes run in native CPU or CUDA implementations. CUDA retains each candidate's permutation and evidence across sequential episodes. A cooperative warp parallelizes independent evidence entries and assignment-cost calculations while preserving random-draw order, ascending minimum scans, tie decisions, and round-end updates. Immutable support values are precomputed instead of repeatedly evaluated.

Recorded optimization checks compared 256 candidate lifetimes of 500 episodes and found exact equality of event counts, evidence matrices, and permutations between serial and cooperative GPU paths. Native CPU comparisons used tight double-precision evidence tolerances. These are checks on tested lifetimes, not a formal floating-point equivalence theorem over all inputs. No reduced precision, skipped feedback, or reduced episode budget is part of the optimization.

## 5. Structural constraint

### 5.1 Behavioral possibilities under a fixed repertoire

For source covering $R_0$ and admissible transformations $\mathcal{T}$, define

$$
\mathcal{B}(S,R_0)=\{\operatorname{Law}(\operatorname{Trace}(S,T(R_0))):T\in\mathcal{T}\}.
$$

This behavioral law includes activation, emission, environmental interaction, and resource bounds. The current implementation uses $\mathcal{T}=G$. Evolution can change $S$ and $R_0$, but the lifetime assessments cannot. Observations constrain a shared interpretation instead of adding arbitrary new rows or computational transitions.

**Proposition 5: restricted degrees of freedom.** For fixed source tables, the number of materialized input/output table pairs reachable by coordinate re-representation is at most $|G|$. For equal region sizes,

$$
|G|=((d/r)!)^r.
$$

At 24 coordinates and two regions this is $(12!)^2$, approximately $2.29\times10^{17}$. Different permutations can produce identical tables or equivalent behavior, so this is an upper bound rather than a count of distinguishable explanations.

**Argument.** Each reachable table pair is the deterministic image of one permitted permutation applied to the source. No independent row degree of freedom exists. Permutation preserves each row's multiset of entries and each result's factorized expectation entropy, although it can change term activation and execution frequencies.

This does not prove that behavior outside a learned task is impossible. With finite logits a softmax motor head generally gives positive probability to every available action. Fixed heads constrain probabilities without necessarily restricting action support. A finite family also need not be easy to identify: it can be large, observationally ambiguous, or poorly constrained by the evidence objective.

### 5.2 Preservation of parameters and preservation of access

Source parameters are preserved by construction. Active input interpretation, access to useful circuits, and original-task success are not guaranteed to remain intact. A bijection prevents many-to-one coordinate collapse, but an inappropriate permutation can still make an informative observation activate the wrong pair. A coherent computation can receive an empirically incorrect interpretation.

Fitting the covering costs $O(d^3/r^2)$ for equal region sizes, with $O(d^2/r)$ correspondence contributions per tested result and $O(d^2)$ evidence storage. These bounds concern this finite assignment algorithm. They do not establish polynomial-time explanatory discovery in general or an advantage over all statistical learning methods.

### 5.3 Shielding as a comparative hypothesis

Structural constraint denotes the explicit restriction on permissible changes. Structural shielding denotes the hypothesis that such a restriction selectively limits destructive interference while allowing useful adaptation. Retention, new-condition performance, and recovery latency measure different parts of that hypothesis. Its empirical signature must include both retained function and meaningful adaptation.

Bank-local clocks have a limited invariance: adding episodes with no tested feedback to a bank leaves its evidence unchanged, absent other updates. This follows directly from the clock definition. It does not prove that irrelevant tasks leave banks inactive or that forced routing is harmless. The standalone specialist in the primary experiments has one active covering learner and does not test inactive-bank protection.


## 6. Experimental results

### 6.1 Environment and assessment protocol

The number line contains integer positions from -20 to 20. Sensors encode balanced position, goal displacement, and four neighboring cells at offsets -2, -1, 1, and 2 in the established 24-bit interface. Actions clamp at boundaries. Episodes terminate on reaching the goal or exhausting the action/round allowance. This is an engineered sensor interface, not a demonstrated representation-independent universal interface.

The primary candidate is the generation-831 training champion from the fresh left-only S+ run evolved with global covering learning and local feedback decay. Selection used training score, not held-out score. No evolution, structural mutation, reward gradient, or motor-head adaptation occurs during the assessments.

Frozen assessment uses all 820 nontrivial start/goal pairs in a direction with five fixed replay seeds, totaling 4,100 episodes per direction. Testing changes no candidate state and does not consume the adaptation random stream. Adaptation samples from that same task domain: this measures retention and recovery, not generalization to unseen start/goal pairs. Separate evolutionary held-out evaluations use the existing training/assessment goal partition.

First, 10,000 original-world left-only episodes establish a grounded reference. Grounding here is ordinary S+ lifetime learning, not a separate decoder-calibration procedure. The exact grounded permutation and accumulated evidence are copied into each condition. We then perform 100,000 original-sensor right-only exposure episodes or 100,000 rewired-sensor left-only episodes. Each is followed by 100,000 original-sensor left-only return episodes. A stationary control receives original left-only tasks throughout both phases.

Rewiring is a fixed region-preserving permutation of external sensor coordinates. The agent encounters the changed observations directly. Physical movement, boundaries, goals, and motors remain unchanged. Learning receives no inverse map, environment identifier, or paired original/rewired observations. Right-only exposure changes goal distribution, not physical transformation relationships. The two conditions therefore are not a demonstrated contrast between incompatible and compatible physical laws.

Checkpoints occur at 0, 100, 500, 1,000, 3,000, 5,000, 10,000, 20,000, 30,000, 50,000, 75,000, and 100,000 episodes per phase. Candidate covering and evidence persist at switches. Episode boundaries reset chains and budgets, not the learned covering. Interaction is chunked with deterministic recorded seeds. Original checkpoints are preserved separately from adapted candidates.

### 6.2 Retention and recovery metrics

Let $s_0$ be grounded original-task success, $s_B$ its success after exposure, and $s_t$ its success after $t$ return episodes. Absolute degradation is $D=s_0-s_B$; relative degradation is $D/s_0$; retention is $s_B/s_0$. Recovery of lost performance is $(s_t-s_B)/(s_0-s_B)$ when its denominator is positive. Recovery is not capped: exceeding baseline can exceed 100% on the latter metric.

For tolerance $\epsilon$, sampled recovery latency is the first tested return checkpoint satisfying $s_t\ge s_0-\epsilon$. We report $\epsilon=0.01$ and the first observed baseline match separately. These are not exact first-passage times, statistical equivalence tests, or guarantees of sustained recovery.

### 6.3 Evolution with lifetime learning

A fixed descriptive snapshot captures the left run at generation 860 and the right run at generation 944. They each use 1,000 candidates and 500 lifetime-learning episodes per generation. These are intermediate checkpoints, not independently replicated final outcomes.

| Metric | Left, generation 860 | Right, generation 944 |
|---|---:|---:|
| Population training success | 78.42% | 64.70% |
| Champion online training success | 85.00% | 76.60% |
| Frozen held-out before learning | 40.20% | 36.60% |
| Frozen held-out after learning | 78.60% | 80.40% |

The separation between inherited and adapted performance is consistent with selection for agents that use their lifetime learner. It does not establish improved adaptation to new domains. Weak inherited performance also shows dependence on adaptation rather than preservation of a strong immediate policy.

### 6.4 Grounded directional exposure

Before grounding, the selected candidate scores 38.10% left and 0.71% right on the exhaustive assessment. After 10,000 left-only episodes it scores 81.17% left and 6.17% right.

After 100,000 right-only episodes, left success is 70.29%: a 10.88-point absolute decline and 13.40% relative degradation. Right success is 4.59%, so this exposure does not demonstrate acquisition of a useful right-navigation skill. On return, left success reaches 80.27% at 500 episodes and 81.17% at 10,000. At the final return checkpoint it again equals 81.17%.

The stationary left-only control scores 81.17% after the first 100,000 episodes and 80.76% after the second. This is more stable than the earlier navigation-only evolved agents that could be damaged by learning in their original world. That historical comparison changes several factors together, especially evolution under the lifetime rule, and does not isolate a causal contribution from coherence.

### 6.5 Rewired-left adaptation and return

The exact same grounded state initially scores 43.73% on rewired left tasks. After 100,000 rewired-left episodes it scores 80.78% there, while original-left success falls to 32.07%. The learner therefore acquires a useful covering of the recoded observations while substantially losing original-context access.

On return to original sensors, left success reaches 68.10% after 1,000 episodes, 79.83% after 3,000, 80.73% after 5,000, and 81.17% after 20,000. It finishes at 81.17%. Rewired success returns to 43.73%. It switches useful interpretations rather than simultaneously maintaining both adapted performances.

| Original-left metric | Right-only exposure | Rewired-left exposure |
|---|---:|---:|
| Grounded baseline | 81.17% | 81.17% |
| After 100,000 exposure episodes | 70.29% | 32.07% |
| Absolute degradation | 10.88 points | 49.10 points |
| Relative degradation | 13.40% | 60.49% |
| Baseline performance retained | 86.60% | 39.51% |
| Final return success | 81.17% | 81.17% |
| Lost performance recovered at final checkpoint | 100.00% | 100.00% |
| First checkpoint within one percentage point | 500 episodes | 5,000 episodes |
| First checkpoint matching baseline | 10,000 episodes | 20,000 episodes |

![Original-left success through exposure and return. Both conditions start from the same grounded state; the dashed boundary marks return to original left tasks.](figures/exposure-and-return.png)

![Recovery after return. The horizontal baseline and one-percentage-point tolerance are shown; sampled crossings do not establish sustained recovery.](figures/recovery-latency.png)

Saved-state audits confirm that the exposure endpoint equals the return-phase initial state exactly. No evidence or covering was reset, and source parameters remained unchanged. In the directional test, the first baseline-matching covering differs from the grounded permutation in two coordinates: identical measured behavior need not imply an identical internal map.

### 6.6 Failures and evidential scope

Earlier pilots showed that original-world covering fitting could damage agents evolved without the current lifetime learner. In one audited bridge case, grounding reduced success from 80.45% to 50.35%. Restoring original input mappings alone restored 80.45%; restoring expectation outputs alone did not. Fixed-record prediction fit could improve while task success declined. These diagnostics motivate evolution under the actual update rule without identifying the structural property responsible for the later candidate's stability.

The primary observations show condition-dependent interference, successful sensory re-representation, and autonomous behavioral recovery with fixed source parameters. The stationary control separates return learning from ordinary continued practice; the broader seed and control evidence below addresses acquisition and composition under different protocols.


### 6.7 Independent specialist ancestries and bridge variability

A completed acquisition campaign evolved three independently seeded pairs of S+ left/right specialists, with seeds 11, 23, and 37. Each specialist run used 1,000 candidates, 1,000 generations, and 500 episodes; lifetime learning was off. Their frozen specialists seeded separate mixed-task bridges with the same population and episode count. For a common comparison we extract generation 383, the latest checkpoint available for every bridge. This common checkpoint was chosen retrospectively rather than prescribed as the original endpoint.

| Seed | Left specialist, left | Right specialist, right | Bridge mixed | Bridge left | Bridge right |
|---|---:|---:|---:|---:|---:|
| 11 | 80.8% | 86.0% | 75.2% | 71.8% | 76.2% |
| 23 | 87.4% | 85.4% | 47.6% | 28.0% | 84.4% |
| 37 | 88.6% | 62.2% | 51.4% | 47.6% | 50.4% |

The component columns are directional held-out scores from the final specialist generation; bridge columns are its own frozen assessments at generation 383. They are descriptive measurements, not a matched composition-gain calculation on one identical evaluation set. They show why independent ancestry matters: strong directional specialists can still yield very different balance and combined competence. These runs replicate acquisition and composition attempts, not the lifetime recovery protocol of Sections 6.4 and 6.5.

### 6.8 Completed matched bridge-substrate controls

A historical fixed-substrate composition study holds the same competent complementary specialist pair constant across four bridge substrates. Its five paired bridge ancestry seeds are 101, 211, 307, 401, and 503, with 256 candidates, 500 generations, and 500 episodes per arm. Mappings start fresh with identical numerical parameter counts. Only bridge numerical parameters evolve; lifetime learning, structural mutation, crossover, and speciation are off.

The arms are a lambda-derived graph, an arbitrary deterministic graph with matched node and terminal masks, a target-shuffled degree-matched graph, and an isomorphic topology control with rearranged initial mapping assignments. Final mixed evaluation uses 1,640 start/goal pairs and ten replays. A separate 4,000-episode assessment excludes the four goals withheld from bridge training. The full-grid metric includes training-domain states and is not labeled wholly held out.

| Bridge ancestry | Lambda graph | Arbitrary fixed | Degree matched | Isomorphic topology |
|---|---:|---:|---:|---:|
| 101 | 30.70% | 29.48% | 27.84% | 37.60% |
| 211 | 32.27% | 58.76% | 29.12% | 51.87% |
| 307 | 28.87% | 28.36% | 34.11% | 32.71% |
| 401 | 28.49% | 29.34% | 28.40% | 27.13% |
| 503 | 36.10% | 44.03% | 32.24% | 34.20% |
| Mean | 31.28% | 37.99% | 30.34% | 36.70% |
| Between-seed SD | 3.09 points | 13.30 points | 2.71 points | 9.28 points |
| Withheld-goal mean | 30.03% | 37.33% | 30.24% | 36.58% |

All 20 planned cells completed. Every lambda-graph arm remained below the stronger standalone specialist's 41.23% mixed reference. The largest arbitrary-graph result exceeded that reference, while performance varied substantially across seeds. The stored paired bootstrap interval for lambda minus arbitrary on the prespecified normalized additional-gain metric is [-0.529, 0.016], with a mean of -0.206. This exploratory five-seed interval is conditional on one shared specialist ancestry.

This comparison uses a historical graph-runtime bridge, not the current S+ covering learner or online AST-normalization engine. It tests graph substrate and mapping search under the declared budget. Its outcome gives no consistent lambda advantage and shows that graph identity alone did not secure reliable composition. The isomorphic controls also reinforce the need to distinguish topology from the names of terms.

### 6.9 Historical conventional-controller baseline

A separate complete-system pilot trained Z+, anonymous-node, MLP, and GRU controllers from fresh genotypes across three evolutionary seeds, 101, 211, and 307. Each cell used 48 candidates, 80 generations, and 160 episodes, with a common parameter ceiling of 1,888 and no speciation. Native forward execution and the configured lifetime updates were used throughout. The main frozen mixed-domain results were:

| Historical system | Mean success | Between-seed SD | Mean used parameters |
|---|---:|---:|---:|
| Z+ learning off | 19.49% | 0.55 points | 747 |
| Z+ both local updates | 19.39% | 0.70 points | 649 |
| Anonymous nodes, both updates | 19.45% | 1.62 points | 1,888 |
| MLP empirical updates | 90.00% | 4.94 points | 1,863 |
| GRU empirical updates | 80.65% | 4.13 points | 1,774 |

The conventional controllers outperformed those historical Z+ variants in this acquisition pilot. Parameter ceilings were matched, but used capacity, initialization, structural mutation, and information-use dynamics differed. It is not an S+ versus neural recovery comparison: the architectures, training budgets, and lifetime mechanisms differ from the main case study. Including it prevents navigation success or modular computation alone from being mistaken for evidence of explanatory superiority.

Across these studies, independent evolutionary acquisition and matched graph controls already exist, while independent replication of the new grounded S+ recovery result remains a separate requirement. The frozen data snapshot preserves the individual seed results and distinguishes each experiment's unit of replication.

## 7. Compositional architecture

### 7.1 Specialists and internal bridges

A bridge is a computational controller whose reduced result terms select internal activation targets in specialist repertoires or in the bridge itself. It cannot emit physical motor signals directly. Only the bridge receives the initial sensory observation; specialists retain separate input spaces and local feedback coactivation. Parameter namespaces keep identical term identifiers from automatically fusing their mappings across banks.

A bridge can activate any available target pair in a bank rather than only a designated entry pair. The specialist then executes its own reductions, mode decisions, expectations, and motor heads. During bridge evolution the inherited banks remain frozen. This permits reuse without directly averaging the specialists' weights.

The bridge's lambda transitions obey the coherent recurrence. Its learned target mapping is a representational connection, not an additional beta-derived successor edge. The composite system is therefore not asserted to form one uninterrupted coherent chain. A bridge can be interpreted as a candidate explanation about using other explanations, but routing competence alone does not establish that stronger interpretation.

### 7.2 Coverings and interference within packages

An experimental native extension maintains independent S+ coordinate coverings and support matrices for specialist banks. Only feedback tested by a bank contributes to its evidence. Local clocks preserve inactive-bank evidence; bridge input correction is a separate mechanism from bank covering adaptation. The main case study in Section 6 tests a standalone specialist, not inactive-bank protection in this extension.

Frozen source parameters and separate banks are generic protection mechanisms. They can support packaging without a special contribution from coherence. Conversely, fixed banks may still suffer interference when a bridge repeatedly sends inappropriate inputs or when result interpretations are reused in conflicting contexts. Selective activation, shared-output interference, and evidence margins must be measured.

Agent J is a candidate control: it retains ordinary lambda reduction but allows independently evolved successor links instead of mandatory coherent successors. Its directly generated pair repertoire and independently evolved specialists differ from S+ in capacity and history, so current J/S+ comparisons do not isolate coherence. A stronger control should match competence and budgets while changing the relevant recurrence and preserving other learning mechanisms.

### 7.3 Recursive packaging

Packaging an already bridged agent requires retaining internal namespaces, subpackages, resource budgets, and local covering states. A higher-level bridge should access defined targets without silently flattening all parameter tables. Reliable repeated composition with preserved performance remains future work. It is not established by a standalone specialist recovering after sensor recoding.

## 8. Related work

The Platonic Representation Hypothesis proposes convergence among representations learned by different models and modalities [3]. S+ shares the interest in reusable representational relationships, but starts from an explicit computational substrate rather than identifying shared structure only through neural alignment.

Platonic Reasoning uses a frozen source encoder as an anchor, trains a target Platonic JEPA on unpaired text with selected views, and fits a map from a small paired set [4]. Its recipes use rotations, regularized linear maps, or anchored alignment. S+ borrows the strategy of adapting a shared transformation around a fixed learned system, but obtains its empirical constraints through existing computation and interaction. It does not train a second target encoder or receive paired old/new observations. Coordinate permutation is our restricted implementation, not that paper's alignment algorithm.

JEPA means joint embedding predictive architecture. I-JEPA learns by predicting target-region embeddings from context [5]. S+ is not a JEPA: its recurrence is explicit, its expectations concern sensory bits, and its global learner solves a discrete correspondence assignment instead of training context and target encoders.

Continual-learning methods already protect parameters in several ways. Elastic weight consolidation penalizes changes to parameters important for previous tasks [6]. Progressive networks retain prior columns while adding capacity and connections [7]. PathNet evolves reusable pathways and can freeze learned pathways between tasks [8]. Immutable components, modular reuse, and evolutionary routing are therefore not sufficient novelty claims by themselves.

Gradient Episodic Memory constrains updates using memories of previous tasks [9]. S+ does not replay stored old episodes in these lifetime assessments, but it retains immutable source tables and an evidence matrix. That remains persistent memory. Comparisons should account for stored parameters, evidence, interaction budgets, and specialist acquisition costs rather than equating no episodic replay with no retained prior information.

The proposed combination consists of beta-derived recurrence, canonical result-term sharing, global empirical covering search, and compositional bridges. It motivates controls that separate computational organization from generic parameter protection and mapping constraints.

## 9. Limitations and future work

The central empirical boundary is attribution. The grounded recovery study uses one S+ candidate from one evolutionary lineage and one interaction seed. Its fixed-source covering constraint preserves parameters by design, while decay and familiar feedback can support recovery without a unique contribution from coherence. Right-only exposure changes goal distribution rather than physical laws, and the rewiring remains inside the permitted permutation family. The result is useful adaptation and recovery under constraint, not a causal demonstration that lambda coherence shields knowledge.

The expanded evidence contains three independently evolved specialist ancestries, five paired bridge ancestries in the qualified substrate study, and three complete-system comparison seeds. These are distinct replication units under different protocols. They must not be pooled as independent replications of the S+ lifetime test. Shared specialists limit the qualified study's inference to bridge variation; its five-seed bootstrap interval is exploratory. The conventional-controller pilot concerns older Z+ systems with unequal used capacity, and the S+ bridge snapshot uses a retrospectively chosen common checkpoint. Independent current-S+ recovery seeds and matched current-S+ controls remain necessary.

The mathematical results are written proofs with explicit observation and continuation models, not machine verification of the whole production runtime. The sharp periodic separation counts interpreted identities rather than AST size, contraction cost, or total input-table storage. Its first-order comparators exclude additional context and readout tying. The statistical bounds assume known compatible result classes and informative labels or a finite prespecified hypothesis family; task-driven evolution and on-policy sensory feedback do not automatically satisfy those premises. The theorems identify conditions for useful sharing, not universal superiority over other learning architectures.

A confirmatory recovery study should repeat complete specialist acquisition across independent evolutionary seeds, ground each candidate using the same prespecified budget, and pair every source with the same exposure and return sequences. It should compare coherent recurrence, an arbitrary-link control with matched sensory/motor interfaces and representational budgets, and a conventional frozen-module learner with the identical covering and decay restrictions. Initial competence should be matched on a separate calibration set, with the selection rule fixed before final recovery assessment. Untied-readout and isomorphic-graph controls would separate correct sharing from topology or arbitrary identifier effects. No such new campaign is represented as completed here.

The covering family is narrow. Coordinate permutations cannot introduce missing sensory dimensions, arbitrary nonlinear interpretations, new computational states, or new motor-head distributions. A fixed-repertoire conjecture must specify a task family admitting adequate coverings; it cannot be assumed for arbitrary worlds. Recovery should also be compared against acquisition and relearning from reset mappings, accounting for interaction cost, computation, retained source parameters, and package-acquisition cost.

Further measurements should include local feedback volume, margins against actual alternative assignments, pair/result utilization, and predictive support versus goal success. Predictable marginals can dominate the evidence objective, so fixed-history and shuffled-feedback controls remain important. A separate composed-agent study should test genuinely inactive banks, forced irrelevant routing, and later reactivation. Retaining multiple context-specific coverings and selecting among them is different from replacing one active permutation.

Together, the mathematical and empirical evidence motivate a specific cumulative-learning program: discover structures whose sharing relationships remain useful under new interpretations, preserve the underlying resources, and learn compositional access to them. Whether this yields faster acquisition, reliable recursive packaging, or coherence-specific shielding is the next experimental question.


## References

[1] Ryan MacDonald. *The Universal Explainer: Toward a Formal Theory of Explanation*. Enluni Labs preprint, July, 2026. [Repository preprint](../../docs/references/MacDonald_The_Universal_Explainer.pdf)

[2] Ryan MacDonald. *The Coherence Engine: Exploring the Space of Coherent Structures*. Enluni Labs preprint, July, 2026. [Repository preprint](../../docs/references/MacDonald_The_Coherence_Engine.pdf)

[3] Minyoung Huh, Brian Cheung, Tongzhou Wang, and Phillip Isola. *The Platonic Representation Hypothesis*. ICML position paper; arXiv:2405.07987, 2024. [Source](https://arxiv.org/abs/2405.07987)

[4] Randall Balestriero and Yann LeCun. *Platonic Reasoning: Open-World Multimodal Reasoning Without Training on Paired Data*. arXiv:2611.41696v1, 2026. [Source](https://arxiv.org/abs/2611.41696)

[5] Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, and Nicolas Ballas. *Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*. CVPR; arXiv:2301.08243, 2023. [Source](https://arxiv.org/abs/2301.08243)

[6] James Kirkpatrick et al.. *Overcoming catastrophic forgetting in neural networks*. PNAS; arXiv:1612.00796, 2017. [Source](https://arxiv.org/abs/1612.00796)

[7] Andrei A. Rusu et al.. *Progressive Neural Networks*. arXiv:1606.04671, 2016. [Source](https://arxiv.org/abs/1606.04671)

[8] Chrisantha Fernando et al.. *PathNet: Evolution Channels Gradient Descent in Super Neural Networks*. arXiv:1701.08734, 2017. [Source](https://arxiv.org/abs/1701.08734)

[9] David Lopez-Paz and Marc'Aurelio Ranzato. *Gradient Episodic Memory for Continual Learning*. NeurIPS; arXiv:1706.08840, 2017. [Source](https://arxiv.org/abs/1706.08840)

[10] Enluni Labs. *Coherent bridge context, exact sharing and its limits*. Repository mathematical research note, December 6, 2026. [Source](https://github.com/EnluniLabs/static-agent-training/blob/b3e79d6/proofs/BRIDGE_CONTEXT_AND_SHARING.md)

[11] Enluni Labs. *Coherent bridges: compression of applicability mappings*. Repository mathematical research note, December 6, 2026. [Source](https://github.com/EnluniLabs/static-agent-training/blob/b3e79d6/proofs/BRIDGE_APPLICABILITY.md)

[12] Enluni Labs. *Empirical efficiency of coherent bridge sharing*. Repository mathematical research note, December 6, 2026. [Source](https://github.com/EnluniLabs/static-agent-training/blob/b3e79d6/proofs/BRIDGE_SAMPLE_COMPLEXITY.md)

[13] Enluni Labs. *Comparative continuation laws: structural context and generalization*. Repository mathematical research note, December 6, 2026. [Source](https://github.com/EnluniLabs/static-agent-training/blob/b3e79d6/proofs/COHERENCE_COMPARATIVE_GENERALIZATION.md)
