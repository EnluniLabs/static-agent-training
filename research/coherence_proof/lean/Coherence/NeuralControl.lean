import Std

namespace Coherence
namespace NeuralControl

/-- Explicit finite sum: no imported matrix or quantum assumptions. -/
def sumFin : {n : Nat} → (Fin n → Nat) → Nat
  | 0, _ => 0
  | _+1, f => f 0 + sumFin (fun i => f i.succ)

@[simp] theorem sumFin_zero (n : Nat) : sumFin (n := n) (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simpa [sumFin] using ih

/-- A sum over a one-hot coordinate selects that coordinate. -/
theorem sumFin_select {n : Nat} (f : Fin n → Nat) (k : Fin n) :
    sumFin (fun j => if j = k then f j else 0) = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    refine Fin.cases ?_ (fun k => ?_) k
    · simp [sumFin, Fin.succ_ne_zero]
    · simp only [sumFin]
      have first : (if (0 : Fin (n+1)) = k.succ then f 0 else 0) = 0 := by
        simp [(Fin.succ_ne_zero k).symm]
      rw [first, Nat.zero_add]
      simpa using ih (fun j => f j.succ) k

def oneHot {n : Nat} (k : Fin n) : Fin n → Nat := fun j => if j = k then 1 else 0

def matrixApply {n : Nat} (M : Fin n → Fin n → Nat) (h : Fin n → Nat) : Fin n → Nat :=
  fun i => sumFin (fun j => M i j * h j)

theorem matrixApply_oneHot {n : Nat} (M : Fin n → Fin n → Nat) (k i : Fin n) :
    matrixApply M (oneHot k) i = M i k := by
  unfold matrixApply
  have eq : (fun j => M i j * oneHot k j) = (fun j => if j = k then M i j else 0) := by
    funext j
    by_cases h : j = k <;> simp [oneHot, h]
  rw [eq]
  exact sumFin_select (fun j => M i j) k

/-- Compile a partial coherent or anonymous successor table to a fixed 0/1 matrix. -/
def transitionMatrix {n : Nat} (next : Fin n → Option (Fin n)) : Fin n → Fin n → Nat :=
  fun i j => if next j = some i then 1 else 0

def encodeActive {n : Nat} : Option (Fin n) → Fin n → Nat
  | none => fun _ => 0
  | some k => oneHot k

/-- Exact sparse recurrent realization of one structural successor. -/
theorem successor_matrix_equivalence {n : Nat} (next : Fin n → Option (Fin n)) (k : Fin n) :
    matrixApply (transitionMatrix next) (oneHot k) = encodeActive (next k) := by
  funext i
  rw [matrixApply_oneHot]
  cases h : next k with
  | none => simp [transitionMatrix, h, encodeActive]
  | some j => simp [transitionMatrix, h, encodeActive, oneHot, eq_comm]

/-- A missing chain remains empty under the same fixed recurrent matrix. -/
theorem empty_stays_empty {n : Nat} (next : Fin n → Option (Fin n)) :
    matrixApply (transitionMatrix next) (encodeActive none) = encodeActive none := by
  funext i
  simp [matrixApply, encodeActive]

/-- Ordinary round-by-round simulation lemma. A concrete controller proof must
supply the one-round compatibility equation; it is NOT an assumed superiority claim. -/
def runSteps {State : Type} (step : State → State) : Nat → State → State
  | 0, s => s
  | n+1, s => runSteps step n (step s)

theorem matched_rounds_match_runs {A B : Type} (stepA : A → A) (stepB : B → B)
    (encode : A → B) (round_eq : ∀ s, encode (stepA s) = stepB (encode s))
    (n : Nat) (s : A) : encode (runSteps stepA n s) = runSteps stepB n (encode s) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    simp only [runSteps]
    rw [ih, round_eq]

#print axioms successor_matrix_equivalence
#print axioms matched_rounds_match_runs

end NeuralControl
end Coherence
