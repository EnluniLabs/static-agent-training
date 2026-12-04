import Coherence.Realization

namespace Coherence

def identity : Term := .lam (.var 0)
def identityAnchor : Anchor := ⟨identity, identity⟩

theorem identity_closed : Closed identity := by
  change 0 < 1
  decide

theorem identity_normal : Normal identity := by
  intro u h
  cases h with
  | lam h => cases h

theorem identity_beta : Beta (.app identity identity) identity := by
  exact Beta.root (.var 0) identity

theorem identity_coherent : CoherentStep identityAnchor identityAnchor := by
  constructor
  · rfl
  · exact ⟨Steps.cons identity_beta (Steps.refl identity), identity_normal⟩

theorem identity_chain : Chain (fun _ => identityAnchor) := fun _ => identity_coherent

theorem identity_chain_closed : ∀ n : Nat, ClosedAnchor ((fun _ => identityAnchor) n) := by
  intro _
  exact ⟨identity_closed, identity_closed⟩

/-- Concrete no-go witness: a constant chain/readout cannot model two distinct values. -/
theorem constant_readout_cannot_toggle {R : Anchor → Bool}
    (h0 : R identityAnchor = false) (h1 : R identityAnchor = true) : False := by
  have : false = true := h0.symm.trans h1
  cases this

#print axioms identity_coherent
#print axioms successor_unique
#print axioms chain_unique
#print axioms chain_meeting
#print axioms repeat_is_periodic
#print axioms constant_readout_cannot_toggle

end Coherence
