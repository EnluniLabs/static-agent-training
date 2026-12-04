# Agent Z+ as the concrete explanatory-learning model

Status: source-grounded mathematical specification, 2026-12-03. No agent behavior, training settings or historical files are changed. This document supplies the operational premises for a learning-efficiency theorem; it does not assume the theorem's conclusion or claim the model is already formalized in Lean.

## 1. Fix the version rather than mix historical variants

Primary model: current `AgentZPlus`, balanced 24-bit neighbor input, evolved emission gate, categorical physical-action head, batch environmental action execution. Default R=2 sensory regions. Source schema: `crt-agent-z-plus-balanced-v4`. Historical byte-only, categorical-without-gate, voting and puzzle variants are distinct parameterized cases, not silently combined.

Lifelong learning mode is an explicit parameter: off, empirical, structural or both. Speciation and merging are also explicit options. Describing their rules here does not turn them on in a run.

## 2. Environment and initial information

For the number line, physical state includes position p, goal g and remaining action budget. Starts/goals lie in [-20,20]. Available moves are -5,-3,-2,-1,0,1,2,3,5. The adapter supplies a fixed seeded permutation of these movements to nine byte signals. The action alphabet is fixed and available for sampling; the agent has no separately learned movement simulator.

The observation is one 24-bit signal containing position, relative displacement and four neighboring cells at offsets -2,-1,+1,+2. The balanced signed encoding has separate positive/negative channels and magnitude channels; cells identify goal/ordinary/out-of-range locations. This is the actual engineered observation interface and therefore part of the prior information; the proof must not call it an arbitrary raw-photon interface or assume it supplies less information than it does.

Physical actions count against a 12-action budget, including the zero displacement action. The usual round limit is 64. Bounds are evaluation-protocol parameters. The environment terminates on an exact goal hit or exhaustion of physical actions, and evaluation also stops at the round limit or when no chains remain.

The individual initially inherits a developed structure and numerical arrays. Task success is used by evolution. No distance-reduction, correctness-of-direction or external goal reward gradient is supplied to lifetime corrections.

## 3. Candidate explanation and parameter budget

Write an inherited individual as

    Gamma=(seedPairs,developmentBudgets,Q,S,theta,phi,u,g,config).

Q is the developed set of ordered lambda pairs; S is its stored partial successor graph. For q=(B,A), developed successors have S(q)=(NF(B A),B). Normalization/resource exhaustion creates missing edges; it does not license an arbitrary replacement successor.

A candidate loaded from serialization is checked by Structure for closed terms, correct pair IDs and overlap/orientation. That constructor does NOT independently recompute every normalization equation. A proof needs a development-soundness invariant or certified loaded graph, not an assumption that the lightweight loader already proves full lambda coherence.

For N=|Q|, sensory width w and A=9 physical symbols:

- theta: N x (w+1) sensory embedding parameters;
- phi: N x w Bernoulli expectation logits;
- u: N x 9 categorical physical-action logits;
- g: N x 1 act/expect gate logits.

Total numeric parameter count is N(2w+11), hence 59N for w=24. The R regional activations use shared arrays, not separate independent parameter copies. Structure seed descriptions and budgets are ADDITIONAL description/search costs. N is the number of developed PAIRS; the development `max_nodes` option bounds individual term size, not simply N.

## 4. Region-wise sensory representation

For region r in {0,...,R-1}, let f_r(s) consist of bias 1 and the set input bits j for which j mod R=r. In ideal real-valued notation,

    h_theta(q,s,r)=theta[q,0]+sum_j theta[q,j+1]*s_j*[j mod R=r],
    E_theta(q|s,r)=softmax_q h_theta(q,s,r).

Each region samples an initial pair from this distribution at episode reset. No argmax activation is substituted. Different regions can activate the same pair. Their numerical parameters are then shared by pair identity.

The exact machine implementation uses floating-point exp/sigmoid and seeded pseudorandom sampling. A real-probability proof must state its idealization and supply a later numerical refinement theorem. Alternatively include the full RNG state and floating-point arrays in the exact deterministic execution state. Seeded pseudorandom draws are not automatically independent physical samples.

## 5. Emission model and lifetime state

For each active pair q:

    P(action|q)=sigmoid(g_q),
    P(a|action,q)=softmax(u_q)_a,
    P(s|expectation,q)=product_j Bernoulli(sigmoid(phi[q,j]))(s_j).

Draw the mode first. In action mode draw one of the nine fixed signals. In expectation mode sample all w sensory bits. An explicit mode mask means prediction bytes coinciding with an action code remain predictions.

The full round state is

    Z=(worldState,active[0..R-1],theta_live,phi_live,u,g,Q,S,RNGstate).

There is at most one active pair per region. The coherent successor is followed regardless of which emission was sampled; learned weights do not rewrite S. The action and gate rows are evolution-only, remaining fixed within a lifetime. A terminal anchor can emit once in its current round and then leaves its slot empty if no successor exists.

## 6. Environmental ordering, feedback and coactivation

Sample emissions in ascending region order. For batch mode, collect action-mode signals, sort by wire pattern, retain duplicate proposals, execute in that order and stop at environmental termination. This ordering is part of the concrete model, not an abstract invariant under arbitrary action renaming.

After the action batch, all expectation-producing chains receive ONE shared measurement o of that final world state. Action-only rounds return no learning measurement. A move does not automatically re-embed the new observation. Feedback exists because some chain requested an expectation comparison.

Advance each existing chain to its fixed successor. When feedback exists and the episode has not ended, refill only vacant region slots by sampling their E_theta(.|o,r). Existing occupied slots are not replaced. Reactivation uses the pre-update embedding. Thus coactivation is bounded by R and does not create unrestricted simultaneous chains. If no feedback exists, empty regions are not refilled by this mechanism.

## 7. Exact lifetime corrections, before applying any update

For an expectation emission at originating q, sampled expectation s, observed o, and successor q'=S(q), let p_j=sigmoid(phi[q,j]) and c=E_theta(q'|s,r).

Empirical contribution, when enabled:

    Delta phi[q,j] = eta_emp * (o_j-p_j).

This is the local Bernoulli negative-log-likelihood correction to the ACTUAL observation. The sampled s is recorded for mismatch diagnostics but is not the empirical gradient target.

Structural contribution exists only when q' exists and c < tau (current tau=0.1), and structural learning is enabled:

    Delta theta[v,j] = eta_struct * ([v=q']-E_theta(v|s,r)) * f_r(s)_j.

The input is the SAME sampled expectation s, including when it is empirically wrong. It is not replaced by o. Bias and active regional input features receive contributions for ALL embedding rows v.

Both contributions are computed from the same round-wide pre-update arrays. Contributions to shared rows/columns are deterministically aggregated before application. Action/gate rows receive no such contributions. Compatibility c is an internal score, not a goal reward or proof of physical truth.

Typical nonzero rates in the runner are 0.05. Off sets both rates to zero; empirical and structural enable only their respective rates. All of these are parameters of the modeled algorithm.

## 8. Two levels of adaptation: lifetime and evolution

A lifetime is evaluated on a CLONE of the inherited individual. theta_live and phi_live persist across that lifetime's episode list. The original inherited rows are not overwritten by this evaluation. Returning learned weights for diagnostics does not by itself make them heritable. Selection uses the lifetime's performance but reproduces the inherited genome.

The evolutionary individual also contains closed seed pairs and development budgets. Mutation may change subtrees, replace terms, insert/delete seeds, modify development budgets, and perturb the numerical arrays according to configured probabilities. Unchanged seed/budget structures can reuse the parent's developed graph. Surviving pair IDs inherit their associated rows; new pairs receive initialized rows.

Without speciation, the code selects the top quarter as parent pool, preserves the top candidate and fills remaining slots with offspring. With speciation, rank WITHIN each species, retain its top half (at least one) and refill from those survivors. Representatives/cached structural fingerprints use pair/edge overlap. Current cap is min(64,max(1,population//2)); threshold 0.5. These choices constrain the actual search process and cannot be replaced by uniform random enumeration in the theorem.

Optional merging is a separate configured evolutionary operator and should be disabled for the first isolated theorem unless explicitly part of its statement. The bridge architecture is not Agent Z+ and is not assumed here.

Training fitness is goal-success count, optionally augmented by a success-conditioned move-efficiency bonus. Held-out results do not rank parents. With lifetime learning off, progress is evolutionary only; a theorem about lifetime gradient updates would not explain the gains in such a run.

## 9. Relation to The Universal Explainer

Correspondences:

- coherent structure: the developed term-pair graph and shared junction identities;
- representational theory, operational approximation: shared theta plus expectation/action/gate rows and the fixed environment adapter;
- empirical tests: expectation-triggered sensory feedback;
- theory revision: local shared-parameter corrections and/or evolutionary changes.

The paper's theory-level condition requires mutually compatible interpretations of multiple routes reaching a common explanatory state. Z+ DOES share parameters at common pairs and apply local corrections, but it DOES NOT explicitly construct a theory union, test every route-composition equality, or run a complete constraint-propagation solver. Shared parameters can couple hypotheses; the proof must establish which constraints those local dynamics actually enforce. It must not import a global solver or assume it has already eliminated inconsistent theories.

E_theta is a stochastic regional embedding, not automatically a faithful deterministic physical encoding. Phi is a sensory expectation model, not an explicit action-conditioned physical simulator. The mapping from the paper's exact hypothesis tuples to these parameterized distributions is itself a statement to specify, not an identity to assume.

## 10. Learning objective and efficiency statement

Define a target environment family, training-task distribution, assessment protocol, representation/resource budget and success criterion BEFORE proving a rate. Keep distinct:

1. goal success and move efficiency;
2. predictive accuracy of expectation emissions;
3. compatibility of shared routes with observations;
4. internal successor embedding compatibility.

Prediction accuracy conditional on expectation emissions must report coverage: an individual that emits no expectations has not demonstrated perfect prediction. Finite action/round budgets also limit what environmental distinctions can be tested. A true explanation may not be identifiable under the agent's visited observations/actions.

The agent-specific theorem we want has the form:

    P[Risk_E(Gamma_returned_after_budget_b) <= epsilon] >= 1-delta,

with a bound on b in training episodes, physical interventions, rounds, structure-development work and numerical search operations. Probability must name the sources of randomness and task sampling. The returned frozen candidate and the risk on new task draws must be specified; a selected training champion is not guaranteed to have discovered a correct explanation.

For comparison, replace only the structural-generation/successor premise with a specified matched control and retain interface, parameter budget, lifetime rules, mutation effort and evaluation budgets. A bias in target environments, a structural search-space prior or a hypothesis-class restriction must be explicitly quantified. There is no current proof that the specified Z+ update/selection process obtains a smaller learning bound than that control.

## 11. Budget bookkeeping is not a learning-rate theorem

For population M, G executed generations, E episodes per candidate and maximum H rounds, the TRAINING budget is MGE episodes and at most MGEHR sampled emissions. Each episode executes at most the physical action limit. Champion assessments add extra episodes (one per generation when learning is off; separate learned/frozen assessments when on). Development and reproduction incur additional charged work.

These are bounds on a chosen run, not a bound on G REQUIRED to learn an environment. That required-G or required-experience bound is the desired result. The eight-beta-overhead theorem concerns the mathematical program-packet construction, not how many experiences Z+ needs to discover one.

## 12. Lean boundary and next proof obligations

The current Lean project verifies lambda-chain facts and a mathematical simulator, not Agent Z+'s floating-point stochastic learner. Before proving an agent-specific rate it needs:

- a formal inherited/lifetime/population state matching the fields above;
- a round transition matching emission, environmental ordering, feedback and updates;
- development soundness and an exact or approximation-aware kernel model;
- a precise environment family and observable risk;
- a theorem deriving information sharing/learning progress from THESE local operations, rather than assuming consistency or global constraint solving.

No additional prior asserting efficient discoverability has been inserted. The implementation has now fixed the operational premises; remaining learning claims are explicitly open.
