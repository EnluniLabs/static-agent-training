# Verification report — current research snapshot

`lake build`: PASS on Lean4 v4.19.0; 84 theorem declarations. No new custom axioms or proof placeholders.

The project now includes EmpiricalErasure.lean: a factorized core/predictor model retains the same physical core under empirical-only updates. Correspondence to the production runtime is a source-level argument with native parity tests, not a machine-verified refinement of the complete Python/C++ implementation.

NeuralControl.lean proves fixed successor-to-one-hot matrix equivalence. Full round equivalence remains an explicit premise of its generic run theorem. The construction/complexity results retain their documented premises and compiler obligations. No generic efficient-learning bound or superiority over neural architectures is proved.

The repository publication's full Python verification is recorded in research/results_snapshot/2026-12-03/VALIDATION.md. Historical test counts in older reports refer to those reports' original validation scope.
