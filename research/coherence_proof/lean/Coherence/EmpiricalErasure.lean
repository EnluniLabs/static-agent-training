import Coherence.NeuralControl

namespace Coherence
namespace EmpiricalErasure

/-- An operational factorization: the physical core carries world, chain slots,
fixed parameters and RNG; empirical-only updates alter a separate predictor.
Connecting this factorization to the production source remains a refinement obligation. -/
def round {C P : Type} (core : C → C) (update : C → P → P) (state : C × P) : C × P :=
  (core state.1, update state.1 state.2)

theorem erase_one_round {C P : Type} (core : C → C) (update : C → P → P) (s : C × P) :
    (round core update s).1 = core s.1 := rfl

theorem erase_run {C P : Type} (core : C → C) (update : C → P → P) (n : Nat) (s : C × P) :
    (NeuralControl.runSteps (round core update) n s).1 = NeuralControl.runSteps core n s.1 := by
  exact NeuralControl.matched_rounds_match_runs (round core update) core Prod.fst
    (fun _ => rfl) n s

/-- With the same core state and random stream, off and empirical-only update
functions have the same physical projection for every finite horizon. -/
theorem empirical_and_off_same_core {C P : Type} (core : C → C)
    (update : C → P → P) (n : Nat) (s : C × P) :
    (NeuralControl.runSteps (round core update) n s).1 =
      (NeuralControl.runSteps (round core (fun _ p => p)) n s).1 := by
  rw [erase_run, erase_run]

#print axioms empirical_and_off_same_core

end EmpiricalErasure
end Coherence
