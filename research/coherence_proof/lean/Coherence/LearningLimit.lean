import Coherence.Examples

namespace Coherence
namespace LearningLimit

/-- Three anchors: an identity loop and a two-cycle, all actually lambda-coherent. -/
inductive Node where
  | zero | oneA | oneB
  deriving DecidableEq, Repr

def falseTerm : Term := .lam (.lam (.var 0))

def next : Node → Node
  | .zero => .zero
  | .oneA => .oneB
  | .oneB => .oneA

def anchor : Node → Anchor
  | .zero => identityAnchor
  | .oneA => ⟨identity, falseTerm⟩
  | .oneB => ⟨falseTerm, identity⟩

def output : Node → Bool
  | .zero => false
  | .oneA | .oneB => true

theorem false_closed : Closed falseTerm := by
  simp [Closed, Scoped, falseTerm]

theorem false_normal : Normal falseTerm := by
  intro u h
  cases h with
  | lam h => cases h with
    | lam h => cases h

theorem graph_coherent (q : Node) : CoherentStep (anchor q) (anchor (next q)) := by
  cases q with
  | zero => exact identity_coherent
  | oneA =>
    constructor
    · rfl
    · have b : Beta (.app identity falseTerm) falseTerm := by
        simpa [identity, subst, lift, falseTerm] using Beta.root (.var 0) falseTerm
      exact ⟨Steps.cons b (Steps.refl _), false_normal⟩
  | oneB =>
    constructor
    · rfl
    · have b : Beta (.app falseTerm identity) identity := by
        simpa [falseTerm, identity, subst] using Beta.root (.lam (.var 0)) identity
      exact ⟨Steps.cons b (Steps.refl _), identity_normal⟩

theorem output_preserved (q : Node) : output (next q) = output q := by
  cases q <;> rfl

def orbit : Nat → Node → Node
  | 0, q => q
  | n+1, q => next (orbit n q)

theorem orbit_output (n : Nat) (q : Node) : output (orbit n q) = output q := by
  induction n with
  | zero => rfl
  | succ n ih => exact (output_preserved (orbit n q)).trans ih

def embed {N : Nat} (labels : Fin N → Bool) (x : Fin N) : Node :=
  if labels x then .oneA else .zero

/-- Changing only the input mapping on this ONE coherent graph represents any finite lookup environment. -/
theorem arbitrary_lookup_represented {N : Nat} (labels : Fin N → Bool) (x : Fin N) (n : Nat) :
    output (orbit n (embed labels x)) = labels x := by
  rw [orbit_output]
  cases h : labels x <;> simp [embed, h, output]

abbrev Transcript (N : Nat) := List (Fin N × Bool)

def samples {N : Nat} (labels : Fin N → Bool) (inputs : List (Fin N)) : Transcript N :=
  inputs.map (fun x => (x, labels x))

def allFalse {N : Nat} : Fin N → Bool := fun _ => false

def singleTrue {N : Nat} (j : Fin N) : Fin N → Bool := fun x => decide (x = j)

theorem indistinguishable_samples {N : Nat} (inputs : List (Fin N)) (j : Fin N)
    (unseen : j ∉ inputs) : samples allFalse inputs = samples (singleTrue j) inputs := by
  induction inputs with
  | nil => rfl
  | cons a rest ih =>
    have ne : a ≠ j := by
      intro eq
      apply unseen
      simp [eq]
    have tail : j ∉ rest := by
      intro h
      exact unseen (List.mem_cons_of_mem a h)
    change (a, allFalse a) :: samples allFalse rest =
      (a, singleTrue j a) :: samples (singleTrue j) rest
    rw [ih tail]
    simp [allFalse, singleTrue, ne]

/-- No learner can promise exact learning of all these coherent lookup environments
from observations that omit a possible input. The same fixed graph represents BOTH witnesses. -/
theorem no_uniform_exact_learning_from_missing_input {N : Nat}
    (learner : Transcript N → Fin N → Bool) (inputs : List (Fin N)) (j : Fin N)
    (unseen : j ∉ inputs) :
    ¬ (∀ labels : Fin N → Bool, ∀ x,
      learner (samples labels inputs) x = labels x) := by
  intro guarantee
  have h0 := guarantee allFalse j
  have h1 := guarantee (singleTrue j) j
  rw [← indistinguishable_samples inputs j unseen] at h1
  have bad : false = true := by
    simpa [allFalse, singleTrue] using h0.symm.trans h1
  cases bad

#print axioms graph_coherent
#print axioms arbitrary_lookup_represented
#print axioms no_uniform_exact_learning_from_missing_input

end LearningLimit
end Coherence
