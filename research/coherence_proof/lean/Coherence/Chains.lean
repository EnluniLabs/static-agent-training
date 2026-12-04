import Coherence.Syntax

namespace Coherence

structure Anchor where
  fn : Term
  arg : Term
  deriving DecidableEq, Repr

def ClosedAnchor (q : Anchor) : Prop := Closed q.fn ∧ Closed q.arg

def CoherentStep (q r : Anchor) : Prop :=
  r.arg = q.fn ∧ NormalizesTo (.app q.fn q.arg) r.fn

def Chain (q : Nat → Anchor) : Prop := ∀ n, CoherentStep (q n) (q (n+1))

theorem step_overlap {q r : Anchor} (h : CoherentStep q r) : r.arg = q.fn := h.1

theorem successor_unique (hc : Confluent) {q r s : Anchor}
    (hr : CoherentStep q r) (hs : CoherentStep q s) : r = s := by
  have hf : r.fn = s.fn := normal_form_unique hc hr.2 hs.2
  have ha : r.arg = s.arg := hr.1.trans hs.1.symm
  cases r
  cases s
  simp_all

/-- A common successor requires the same function term at both sources. -/
theorem junction_same_function {q r target : Anchor}
    (hq : CoherentStep q target) (hr : CoherentStep r target) : q.fn = r.fn :=
  hq.1.symm.trans hr.1

/-- With the same source function, equal normal-form results give the same successor. -/
theorem junction_iff {q r target : Anchor} (hqr : q.fn = r.fn)
    (hq : CoherentStep q target) : CoherentStep r target ↔
    NormalizesTo (.app r.fn r.arg) target.fn := by
  constructor
  · exact fun h => h.2
  · intro h
    exact ⟨hq.1.trans hqr, h⟩

theorem chain_unique (hc : Confluent) {q r : Nat → Anchor}
    (hq : Chain q) (hr : Chain r) (h0 : q 0 = r 0) : ∀ n, q n = r n := by
  intro n
  induction n with
  | zero => exact h0
  | succ n ih =>
    have a := hq n
    have b := hr n
    rw [← ih] at b
    exact successor_unique hc a b

theorem chain_meeting (hc : Confluent) {q r : Nat → Anchor}
    (hq : Chain q) (hr : Chain r) (i j : Nat) (hij : q i = r j) :
    ∀ k, q (i+k) = r (j+k) := by
  intro k
  induction k with
  | zero => simpa using hij
  | succ k ih =>
    have a := hq (i+k)
    have b := hr (j+k)
    rw [← ih] at b
    simpa [Nat.add_assoc] using successor_unique hc a b

theorem repeat_is_periodic (hc : Confluent) {q : Nat → Anchor}
    (hq : Chain q) (i period : Nat) (h : q i = q (i+period)) :
    ∀ k, q (i+k) = q (i+period+k) :=
  chain_meeting hc hq hq i (i+period) h

end Coherence
