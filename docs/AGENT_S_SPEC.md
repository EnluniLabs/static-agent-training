# Agent S — initial learning trial

Status: implemented as a separate experimental agent, with native CPU execution only. See AGENT_S_IMPLEMENTATION.md for usage and validation.

## Structural execution

A learned sensory embedding selects an ordered pair q=(B,A). Compute C=NF(B A), then advance to (C,B). The first term applies to the second. Structural successors are computed mathematical relationships, never selected by a learned continuation distribution. Failed normalization or resource exhaustion must be reported explicitly, not replaced by an arbitrary successor or invented output.

Canonical result terms identify output anchors. Identical C terms share one output mapping across every incoming pair, chain and partner. Pair identities continue to identify input-embedding rows. Alpha-equivalent terms must use the existing canonical representation. Sharing only C differs intentionally from sharing the entire successor pair (C,B).

## Empirical lifetime correction of actual activations

Input embeddings and canonical term expectation decoders are lifetime-adjustable. Gates and categorical physical action heads remain evolved and receive no immediate action feedback. Lambda reductions and successor relationships remain fixed. The previously implemented output-only restriction was a defect and has been removed.

An input activation samples q0 from p_k=E_theta(k|x,r), where x is its actual sensory input and r its region. Store the sampled q0, the regional input features (including bias), and the probabilities at the time of sampling. Track this originating activation through the chain. Do not attribute an expectation to a successor's unsampled input embedding.

For the actual observed feedback o and the emitting result term C, define mean empirical negative log likelihood

    ell = (1/d) sum_j [softplus(z_Cj) - o_j z_Cj].

The selected sampled-activation input correction is

    delta theta_kj = -eta * ell * (1[k=q0] - p_k) * feature_rj(x).

This is an empirical-loss score-function/eligibility correction. Greater prediction loss suppresses the originating selection more strongly. Competition through the softmax changes other rows; their unexecuted outputs are never evaluated or graded. No goal success, distance, task reward, or structural target enters the correction. There is no learned baseline or added reward. One isolated input choice with fixed conditional losses admits this as a stochastic estimator of the expected-loss gradient. Reusing the recorded eligibility after online updates is an explicitly local online approximation, not an exact gradient of the whole interactive lifetime.

The existing direct output correction remains

    delta z_Cj = eta * (o_j - sigmoid(z_Cj)).

Input credit uses mean per-bit loss to control scale; output corrections use the per-bit Bernoulli gradient. The same configured learning rate applies to both. Both use values captured before the relevant update. All round contributions aggregate deterministically before applying either table's updates. Embedding activations introduced by feedback use pre-update input weights.

Only actual originating activations are corrected. No posterior responsibilities over alternative pair hypotheses are computed. The user selected actual-activation correction rather than the deferred posterior approach.

At junction pooling, retain the distinct originating activations as a deduplicated provenance set. A downstream expectation corrects each contributing origin once and its shared output term once. Pooled capacity is not counted as multiple identical output errors. New external feedback activations receive independent provenance. Action emissions alone cause no immediate update. Old provenance is discarded when a chain is replaced or ends; it does not cross episode boundaries.

This update can change future activation and physical behavior. It does not guarantee useful explanations, prevent collapse, or remove incentives toward predictable observations. Frozen evaluation clones both learned parameter tables and changes neither inherited table.

## Concrete first-trial execution

- Standard training uses the existing24-bit balanced position/displacement/four-neighbor observation, two interleaved sensory regions, original -20..20 number line,12-action limit and64-round limit. The core evaluator also supports8-bit and unbalanced24-bit observations; the workspace training interface currently fixes two regions.
- Input activation samples a pair from its regional embedding. Before any output is emitted, normalize that pair's application B A. Only a successful mapped normal form C can emit.
- Each candidate has an explicit reduction seed. Each ordered pair receives its own seeded stochastic redex-choice stream, keyed by that seed and pair ID. Each external activation supplies a beta-contraction budget (default64), carried as remaining capacity along the chain and expression-size limit (default256 nodes). The native evaluator computes the plan from the actual ASTs, not a supplied successor table. It memoizes seeded result/status/cost by pair and available budget for the lifetime; repeated visits have the same logical reduction charge. Budget is not replenished on a successor transition. Random redex choices are not redrawn on every visit. This is an explicit first-trial reduction-policy choice.
- The output registry contains canonical full terms encountered as pair components during development. NORMAL results not present in that registry are UNMAPPED. Budget exhaustion, size exhaustion or unmapped results terminate that chain without inventing an output. Budget exhaustion is not proof of divergence.
- A successfully computed C emits before advancement. The next pair is (C,B) if that pair exists in the developed input repertoire; otherwise the chain ends after its valid result emission. Pair-level structural context is retained: equal C terms do not imply equal next pairs when their preceding B differs.
- Sample the term's evolved mode first. In action mode sample its categorical motor head; in expectation mode sample its term-level Bernoulli sensory decoder. An expectation whose bytes match an action code remains an expectation.
- Batch actions execute through the existing external adapter in wire-code order, including duplicates, until termination. If any chain expects feedback, measure once after the batch and share that observation among expectation emitters. Action emissions receive no immediate correction or automatic measurement.
- Feedback fills empty regional slots using pre-update input embeddings. Surviving chains keep their calculated successors. At most one active chain per region. Distinct pairs using the same C independently sample the shared output mapping; their empirical gradients aggregate deterministically before updates. Equal ordered pairs pool as described below.
- Lifetime learning supports off or empirical-only. Empirical corrections update input embeddings and term expectation decoders. Gates and action heads remain unchanged during a lifetime. Changed input activation can change physical trajectories; output-only trajectory invariance is no longer claimed.

## Junction-pair pooling

At each round boundary, active chains at the identical canonical ordered pair q=(B,A) form one junction. Sum their remaining budgets and execute that pair once. Sharing C alone does not establish a junction. The lowest occupied regional index stores the pooled chain solely as deterministic bookkeeping; it does not select the output mapping or alter mathematical reduction. Other arriving slots become empty. Arrivals at different rounds only pool if an earlier chain is still at that exact pair; past visits do not leave a budget bank.

For arriving budgets b_1,...,b_n, B=sum_i b_i. Normalize B A using the seeded pair-local redex stream with at most B contractions. On success with cost c, the successor (C,B) carries B-c. The reduction is charged once and C emits once, not once per arrival. A zero remainder can still traverse a zero-cost transition; it cannot contract another beta redex. Failure discards the failed chain's capacity. Unmapped/terminal results do not create new anchors. Expression-size limits remain independent of budget pooling.

Initial sensory activations and subsequent feedback activations each inject the configured budget. Feedback fills empty regions with the pre-update embedding, including slots vacated by pooling. Successor motion itself injects nothing. There is no episode-to-episode budget carryover. The inherited Z+ round limit and environmental termination still apply, bounding zero-cost loops. These scheduling choices implement simultaneous pair-junction pooling, not unrestricted asynchronous coactivation or the entire paper's network construction.

Trace fields budget_before, beta_steps, budget_after, pooled_chains expose resource accounting. pooled_arrivals counts additional chains absorbed, not unique junctions. Derived model.plan/structure remain fixed-budget inspection metadata; runtime reductions use the actually available pooled/residual budget and can succeed where that metadata reports budget exhaustion.

## Deferred alternative: posterior responsibility learning

Do not enable this in the first version. The deferred proposal updates input and output embeddings together through empirical latent-hypothesis responsibilities:

w_q = P(q | input, actual interaction history, expectation mode)
r_q = w_q O(o | C_q) / sum_p w_p O(o | C_p), where C_q=NF(B_q A_q).

The input-softmax direction is r_q-w_q. Output corrections are responsibility weighted and shared across identical result terms. Compute both from pre-update parameters. Hypotheses must be consistent with actual action/history; feedback from an executed action cannot grade an unexecuted alternative action. This is an experimental likelihood objective, not a theorem required by coherence. History conditioning, normalization failures, computational cost and collapse require explicit treatment before implementation.

The user explicitly requested trying the first approach first and remembering this second approach. Subsequent corrections take precedence over this working interpretation.

## Input-only expectation-error correction

A separate `learning='input'` mode applies the same actual-origin input-embedding correction but freezes every expectation-output row. It updates neither gates/motor heads nor lambda structure. The older `empirical` mode remains available as an input-plus-output baseline, and `off` updates neither. Both standalone S and bridged S provide native execution for this mode. In the requested rewired mixed bridge rerun, input-only is used explicitly from the untouched pre-adaptation candidate.

## Repaired input-evidence default

See AGENT_S_EVIDENCE_FIX.md for the current default. It uses bounded above-uninformative empirical support and current input distributions, freezes output embeddings, and preserves the old penalty rules under explicit legacy mode names.
