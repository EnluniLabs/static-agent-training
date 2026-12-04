# Coherence proof development

Read [PROOF.md](PROOF.md) for the complete statements, assumptions, proofs and counterexamples.

No historical agent is modified. General arguments are mathematical proofs written for review, not formally verified Lean/Coq theorems. Finite Python checks exercise witnesses only.

Current conclusion: coherent successors constrain internal chains; physically correct composition additionally requires a faithful transition-preserving representational relation. This relation is not implied by the present local learning losses. Structural incompatibility can exclude a faithful encoding without guaranteeing protection of learned weights.

See [SEQUENCE_CLASS.md](SEQUENCE_CLASS.md) for the direct sequence-class target: two-term determination, prefix counting, coalescence and finite-repertoire periodicity.

[Lambda-specific constraints](LAMBDA_CONSTRAINTS.md): application-respecting junctions and two-step synchronization of beta-equivalent seeds.

[Uniform coherent-chain universality](UNIVERSALITY_CONJECTURE.md) formalizes the stronger open existence claim, a non-simulating structural readout, exact/macro-step variants and constructive proof obligations.

[Physical-task refinement](PHYSICAL_TASK_FORMULATION.md) distinguishes constructor tasks, quantum operational behavior and the still-open coherent realization problem.

[Lean formalization contract](LEAN_CONTRACT.md) fixes syntax, relational coherence, environmental evaluation, the structural readout and the quantified open target; it is specification pseudocode, not compiled Lean.

**Construction update:** [EXACT_CONSTRUCTION.md](EXACT_CONSTRUCTION.md) gives the SK-coded packet construction. Lean verifies the execution kernel conditional on correct program code; the general compiler and top-level universality assembly remain to formalize.

[Search complexity](SEARCH_COMPLEXITY.md) distinguishes structural pruning from an actual improvement in finding useful explanations, with explicit success-density conditions.

**Primary learning question:** [LEARNING_EFFICIENCY.md](LEARNING_EFFICIENCY.md) states the observation bound, a universal-learning obstruction and the remaining agent-specific assumptions.

**Verified learning limit:** [LEARNING_COUNTEREXAMPLE.md](LEARNING_COUNTEREXAMPLE.md), with Lean source `lean/Coherence/LearningLimit.lean`, shows that a fixed three-anchor coherent graph can support all finite Boolean input lookup mappings; unseen labels cannot be inferred from coherence alone.

**Concrete learning model:** [AGENT_Z_PLUS_MODEL.md](AGENT_Z_PLUS_MODEL.md) records the current Z+ interface, stochastic execution, local learning and evolutionary search, with source hashes in agent-z-plus-model-sources.json.

**Positive local result:** [ZPLUS_SHARING_THEOREM.md](ZPLUS_SHARING_THEOREM.md) proves a stable-bit empirical learning bound and pooling advantage under explicit conditions; Lean checks the sharing identities, not the real-analysis rate or the full agent learning theorem.

**Architecture comparison:** [ARCHITECTURE_COMPARISON.md](ARCHITECTURE_COMPARISON.md) shows why the current pooling theorem also holds for a tied neural head, gives a fixed-graph neural realization, and specifies the still-open structural-discovery comparison.
