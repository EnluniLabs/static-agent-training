import Coherence.Simulator

namespace Coherence

/-- Exact-length full contextual beta reduction, with no unit-time machine claim. -/
inductive CountSteps : Nat → Term → Term → Prop where
  | refl (t : Term) : CountSteps 0 t t
  | cons {n : Nat} {a b c : Term} : Beta a b → CountSteps n b c → CountSteps (n+1) a c

theorem count_trans {n m : Nat} {a b c : Term}
    (ab : CountSteps n a b) (bc : CountSteps m b c) : CountSteps (n+m) a c := by
  induction ab with
  | refl => simpa using bc
  | cons step _ ih => simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using (CountSteps.cons step (ih bc))

theorem count_app_left {n : Nat} {a b : Term} (h : CountSteps n a b) (x : Term) :
    CountSteps n (.app a x) (.app b x) := by
  induction h with
  | refl => exact .refl _
  | cons step _ ih => exact .cons (.appLeft x step) ih

theorem count_app_right (x : Term) {n : Nat} {a b : Term} (h : CountSteps n a b) :
    CountSteps n (.app x a) (.app x b) := by
  induction h with
  | refl => exact .refl _
  | cons step _ ih => exact .cons (.appRight x step) ih

theorem count_lam {n : Nat} {a b : Term} (h : CountSteps n a b) :
    CountSteps n (.lam a) (.lam b) := by
  induction h with
  | refl => exact .refl _
  | cons step _ ih => exact .cons (.lam step) ih

theorem count_packet {n : Nat} {a b : Term} (h : CountSteps n a b) (handler : Term) :
    CountSteps n (pairTerm handler a) (pairTerm handler b) :=
  count_lam (count_app_right (.app (.var 0) handler) h)

theorem count_packet_apply {handler data other : Term}
    (hh : Closed handler) (hd : Closed data) (ho : Closed other) :
    CountSteps 1 (.app (pairTerm handler data) other) (.app (.app other handler) data) := by
  apply CountSteps.cons _ (CountSteps.refl _)
  have step := Beta.root (.app (.app (.var 0) handler) data) other
  simpa [pairTerm, subst, lift, hh, hd, ho] using step

theorem count_handler_outer {previous data : Term} (hd : Closed data) :
    CountSteps 3 (.app (.app (.app codedHandler codedHandler) previous) data)
      (pairTerm codedHandler (.app data codeUpdate)) := by
  refine CountSteps.cons (Beta.appLeft _ (Beta.appLeft _ (Beta.root _ _))) ?_
  simp only [subst]
  refine CountSteps.cons (Beta.appLeft _ (Beta.root _ _)) ?_
  simp only [subst]
  refine CountSteps.cons (Beta.root _ _) ?_
  simpa [subst, lift, codedHandler, codeUpdate, pairTerm, hd]
    using CountSteps.refl (pairTerm codedHandler (.app data codeUpdate))

theorem count_update {pc x : Term} (hp : Closed pc) (hx : Closed x) :
    CountSteps 2 (.app (.app codeUpdate pc) x)
      (pairTerm pc (.app (.app (.app pc sBasis) kBasis) x)) := by
  refine CountSteps.cons (Beta.appLeft _ (Beta.root _ _)) ?_
  simp only [subst]
  refine CountSteps.cons (Beta.root _ _) ?_
  simpa [subst, lift, codeUpdate, sBasis, kBasis, pairTerm, hp, hx]
    using CountSteps.refl (pairTerm pc (.app (.app (.app pc sBasis) kBasis) x))

/-- The coherent wrapper adds eight beta contractions to ANY supplied encoded-program derivation.
This is an existence claim for the explicit schedule, not a bound on every strategy. -/
theorem coherent_overhead_eight {n : Nat} {pc previous current next : Term}
    (hp : Closed pc) (hprev : Closed previous) (hc : Closed current)
    (run : CountSteps n (.app (.app (.app pc sBasis) kBasis) current) next) :
    CountSteps (8+n) (.app (compiledState pc current) (compiledState pc previous))
      (compiledState pc next) := by
  have pprev := pairTerm_closed hp hprev
  have pcur := pairTerm_closed hp hc
  have outerPrevious := pairTerm_closed codedHandler_closed pprev
  have first := count_packet_apply codedHandler_closed pcur outerPrevious
  have second := count_app_left (count_packet_apply codedHandler_closed pprev codedHandler_closed) (pairTerm pc current)
  have third := count_handler_outer (previous := pairTerm pc previous) pcur
  have unpack := count_packet_apply hp hc codeUpdate_closed
  have update := count_update hp hc
  have execute := count_packet run pc
  have inner := count_trans unpack (count_trans update execute)
  have handler := count_trans third (count_packet inner codedHandler)
  have all := count_trans first (count_trans second handler)
  simpa [compiledState, ← Nat.add_assoc] using all

def nodeCount : Term → Nat
  | .var _ => 1
  | .lam b => 1 + nodeCount b
  | .app f a => 1 + nodeCount f + nodeCount a

theorem pairTerm_size (a b : Term) :
    nodeCount (pairTerm a b) = 4 + nodeCount a + nodeCount b := by
  simp [pairTerm, nodeCount]
  omega

theorem bitTerm_size (b : Bool) : nodeCount (bitTerm b) = 3 := by
  cases b <;> rfl

theorem encodeWord_size (xs : Word) : nodeCount (encodeWord xs) = 3 + 8 * xs.length := by
  induction xs with
  | nil => rfl
  | cons b bs ih =>
    simp only [encodeWord, consTerm, nodeCount, bitTerm_size, List.length_cons]
    omega

theorem compiledState_size (pc : Term) (xs : Word) :
    nodeCount (compiledState pc (encodeWord xs)) =
      nodeCount pc + nodeCount codedHandler + 11 + 8 * xs.length := by
  simp only [compiledState, pairTerm_size, encodeWord_size]
  omega

#print axioms coherent_overhead_eight
#print axioms compiledState_size

end Coherence
