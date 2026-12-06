# Empirically grounded reference covering

## The issue
Fixed lambda coherence restricts computation, not the empirical meaning of its output rows. A navigation-only evolved S agent can reach goals with inaccurate expectation decoders. S+ then uses those inaccurate decoders as coordinate references. This diagnostic tests one specific missing empirical constraint, without changing reduction, action/mode parameters, or input embeddings.

## Grounding from prior experience
Collect original-environment feedback ONLY from actual expectation emissions after successful budget-admissible reductions. For actual result term C and original sensory coordinate j, count N_C observations and n_Cj ones. Estimate p_Cj=(n_Cj+1/2)/(N_C+1) and z_Cj=log(p_Cj/(1-p_Cj)). Unobserved terms retain their previous logits and are explicitly not calibrated. This is a separate experimental copy, not a modification of the original trained candidate or baseline learner.

This estimates observation frequencies conditional on an executed term under the original policy. It is not a proof that term C has the correct explanatory interpretation, an action-conditioned world model, or a sequence model. On-policy occupancy shifts can change these conditional distributions. No matching original/new observation pairs, target coordinates, inverse, or environmental mapping are supplied to the learner. Grounding uses old-world experience; adaptation uses only new-world feedback. The known rewiring is used for evaluation diagnostics only.

## Nontrivial fixed-history guarantee
For unsmoothed empirical probabilities p_Cj, evaluate the ordinary Bernoulli log loss of a permutation pi on the SAME original empirical record. It equals sum_C N_C sum_j H(p_Cj,p_C,pi(j)). Since pi permutes j, subtracting identity loss gives

L(pi)-L(I) = sum_C N_C sum_j KL(Bern(p_Cj) || Bern(p_C,pi(j))) >= 0.

Thus identity is a global optimum for the original record. A nonidentity permutation ties only when it permutes coordinates with identical conditional profiles across all observed terms. This is a real constraint learned from experience; it is absent for arbitrary original decoder logits. The theorem concerns a fixed record, exact empirical probabilities and NLL. Smoothing, held-out histories, policy changes and the positive-support objective are outside this guarantee and must be tested. It does not imply fast convergence or recovery after mixing environmental histories.

Under a true coordinate permutation and unchanged physical execution, corresponding new-world conditional profiles are permuted in the same way, so the true permutation is likewise an optimum for matched histories. A separating set of coordinate profiles is needed for uniqueness.

## Native behavior preservation
S chooses mode/actions independently of expectation logits when learning is off. Bernoulli expectation draws consume the same random draws; their correctness affects only diagnostic statistics. Therefore replacing only expectation logits should preserve physical trajectories in frozen execution. This is verified by exact comparison of native pairs, result terms, successors, modes, action signals, budgets, pooling, positions, and action counts on 2,000 independent validation episodes. The check is empirical for this candidate; future runtime changes must preserve or retest the property.

## Experiment
Use a fresh copy of the original S+ left-trained champion, 10,000 calibration episodes and 2,000 held-out calibration-validation episodes. Two adaptation/replay seeds; positive-support and ordinary NLL matching tested separately. Each runs 100,000 rewired-left episodes then 100,000 original-left return episodes, retaining evidence at the switch. Both remain the existing native S+ kernels. Frozen checkpoints use the same 820-task left grid and five seeds (4,100 episodes). No bridge, evolution, goal-directed gradient, input calibration or action mutation. The source checkpoint is preserved. This is a diagnostic of prior reference grounding, not an established architectural fix.

Reproduce: PYTHONPATH=. .venv/bin/python research/re_representation/grounded_cover_diagnostic.py <fresh output directory>.
