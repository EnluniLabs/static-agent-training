# Coherent-chain formalization in Lean 4

Verified with Lean 4.19.0. This project uses Lean/Std only; no Mathlib download is needed.

## Build

Install Lean/Elan using https://lean-lang.org/install/manual/ and run, from this directory:

    lake build

The pinned `lean-toolchain` selects Lean 4.19.0. `Coherence.lean` imports the complete project. See `BUILD_REPORT.md` and `build.log` for the local check.

## What is verified

- Explicit De Bruijn syntax, binder-aware substitution, full contextual beta reduction, finite reduction sequences, normal forms and the exact function-first coherent-step predicate.
- Under an explicit `Confluent` hypothesis: uniqueness of normal forms and coherent successors; identical initial pairs have identical chains; chains meeting at a pair share their future; a repeated anchor forces a repeated suffix.
- Under the same hypothesis: beta-equivalent starting terms produce the same second successor when both steps exist (`equivalent_seeds_synchronize`).
- Injectivity of the bit-list encoding and uniqueness of the fixed-field readout.
- A closed identity anchor with an actual beta-reduction witness is a coherent self-loop; a constant readout cannot represent both values of a toggle.

## What is NOT proved

The general Church-Rosser/confluence theorem is NOT proved or imported here. It is an explicit theorem parameter, not a project axiom. Do not describe the conditional theorems as independently establishing confluence. Closedness preservation of arbitrary beta steps, full quotation adequacy and construction of the universal compiler remain to be proved. No Lean theorem currently asserts universality.

`UniformExactRealization` is a **definition of a proposition**, not an axiom or a proved theorem. It quantifies a common fixed syntax path and an effectively representable compiler. `CompilerComputable` has a concrete ordinary-lambda normalization witness over quoted program inputs and pair outputs. The environmental program class is total functions represented by the independently defined ordinary beta-evaluation relation on encoded words. Extending that class to an external machine model requires an explicit adequacy theorem.

The decoder is a fixed AST-field readout, not the learned embedding in the training agents. This is a deliberate proposed interpretation contract, not a claim about deployed agents. Quantum and constructor-theory variants are discussion documents only, not formalized Lean statements here.

## Trust and reproducibility

There are no project `axiom`, `sorry` or `admit` declarations. Lean reports `propext` for some proved statements because their tactics use propositional extensionality, a standard Lean foundational axiom. The identity example and toggle counterexample require no axioms. Explicit hypotheses such as `Confluent` do not appear in `#print axioms`; inspect the theorem types as well. No custom physics or universality assumptions are hidden in the audit.

The archive includes source, pinned toolchain, Lake manifest, mathematical notes and local build logs. It excludes installed toolchains, generated build caches and training artifacts. Historical agents and running experiments are unchanged.

## Exact-step construction update

See `notes/EXACT_CONSTRUCTION.md` in the archive, or `../EXACT_CONSTRUCTION.md` in the repository. `Coherence/Construction.lean` proves closed-packet reductions and full-normal-form preservation. `Coherence/Simulator.lean` supplies a SINGLE explicit closed normal handler, a fixed syntactic state readout, and proofs of `compiled_transition`, `coded_trajectory_chain`, `coded_trajectory_reads` and `coded_trajectory_closed`.

`uniform_exact_of_code_compiler` reduces the top-level realization statement to two explicit premises: a general SK code compiler is correct, and its finite syntax transformation is effectively represented. Those premises are NOT axioms, and are not yet discharged in Lean. The mathematical construction and standard bracket-abstraction proof are given in the notes; Python implements the compiler and finite checks. No unconditional Lean universality theorem is claimed.

The new exact-simulation lemmas do not assume confluence: they exhibit finite reductions to actual full normal forms. Uniqueness of normal forms is separately conditional on confluence. The top-level conditional assembly uses Lean's standard `Classical.choice` to select successors from the totality premise; audits also show standard `propext`. No `sorry` or custom axioms are used.

## Learning-efficiency limit

`Coherence/LearningLimit.lean` proves the actual three-anchor lambda graph is coherent, arbitrary finite Boolean labelings can be represented by changing its input mapping, and no transcript learner can guarantee exact predictions at an unseen input for every such environment. See notes/LEARNING_COUNTEREXAMPLE.md. This is a limit on coherence-only guarantees, not a theorem that coherence never helps.

## Local positive learning theorem

`Coherence/SharedLearning.lean` verifies route-independent pooling of a fixed update and route-specific update counts in an untied baseline. `notes/ZPLUS_SHARING_THEOREM.md` proves the real-valued stable-bit rate and observation-saving argument in writing. The sigmoid rate is not yet Lean-verified, and neither these identities nor the finite tests establish an end-to-end Z+ environment-learning advantage. See the explicit conditions and limitations.

## Architecture-control verification

`Coherence/NeuralControl.lean` verifies the one-hot recurrent matrix implementation of a fixed successor map, empty-slot behavior, and a general conditional multiround simulation lemma. Actual indexed/native oracle tests reproduce Z+ traces and learning. This is a structural oracle control, not an independently trained GRU or proof of superior discovery.
