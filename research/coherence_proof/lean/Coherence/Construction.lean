import Coherence.Realization
import Coherence.Equivalence

namespace Coherence

 theorem scoped_mono {t : Term} {d e : Nat} (h : Scoped d t) (de : d ≤ e) : Scoped e t := by
  induction t generalizing d e with
  | var i => exact Nat.lt_of_lt_of_le h de
  | lam b ih => exact ih h (Nat.add_le_add_right de 1)
  | app f a ihf iha => exact ⟨ihf h.1 de, iha h.2 de⟩

theorem lift_scoped {t : Term} (amount cutoff : Nat) (h : Scoped cutoff t) :
    lift amount cutoff t = t := by
  induction t generalizing cutoff with
  | var i =>
    change i < cutoff at h
    simp [lift, h]
  | lam b ih => simp only [lift]; exact congrArg Term.lam (ih _ h)
  | app f a ihf iha => simp only [lift]; rw [ihf _ h.1, iha _ h.2]

@[simp] theorem lift_closed (amount cutoff : Nat) {t : Term} (h : Closed t) :
    lift amount cutoff t = t := lift_scoped amount cutoff (scoped_mono h (Nat.zero_le _))

theorem subst_scoped {t : Term} (argument : Term) (depth : Nat) (h : Scoped depth t) :
    subst argument depth t = t := by
  induction t generalizing depth with
  | var i =>
    change i < depth at h
    simp [subst, h]
  | lam b ih => simp only [subst]; exact congrArg Term.lam (ih _ h)
  | app f a ihf iha => simp only [subst]; rw [ihf _ h.1, iha _ h.2]

@[simp] theorem subst_closed (argument : Term) (depth : Nat) {t : Term} (h : Closed t) :
    subst argument depth t = t := subst_scoped argument depth (scoped_mono h (Nat.zero_le _))

theorem packet_apply {handler data other : Term}
    (hh : Closed handler) (hd : Closed data) (ho : Closed other) :
    Steps (.app (pairTerm handler data) other) (.app (.app other handler) data) := by
  apply Steps.cons _ (Steps.refl _)
  have step := Beta.root (.app (.app (.var 0) handler) data) other
  simpa [pairTerm, subst, lift, hh, hd, ho] using step

 theorem packet_normal {handler data : Term} (hh : Normal handler) (hd : Normal data) :
    Normal (pairTerm handler data) := by
  intro u h
  cases h with
  | lam h =>
    cases h with
    | appLeft _ h =>
      cases h with
      | appLeft _ h => cases h
      | appRight _ h => exact hh _ h
    | appRight _ h => exact hd _ h

/-- Closed-normal packets turn the second-order recurrence into a reusable handler call. -/
theorem packet_transition {handler previous current next : Term}
    (hh : Closed handler) (hp : Closed previous) (hc : Closed current)
    (hn : Normal handler) (hnext : Normal next)
    (run : Steps (.app (.app (.app handler handler) previous) current)
       (pairTerm handler next)) :
    NormalizesTo (.app (pairTerm handler current) (pairTerm handler previous))
      (pairTerm handler next) := by
  have hpkt : Closed (pairTerm handler previous) := by
    unfold Closed pairTerm
    exact ⟨⟨by change 0 < 1; decide, scoped_mono hh (by decide)⟩, scoped_mono hp (by decide)⟩
  have first := packet_apply hh hc hpkt
  have second := steps_app_left (packet_apply hh hp hh) current
  exact ⟨steps_trans first (steps_trans second run), packet_normal hn hnext⟩

def isLam : Term → Bool
  | .lam _ => true
  | _ => false

def checkNF : Term → Bool
  | .var _ => true
  | .lam b => checkNF b
  | .app f a => (checkNF f && checkNF a) && !isLam f

theorem checkNF_sound {t : Term} (h : checkNF t = true) : Normal t := by
  induction t with
  | var i => intro u step; cases step
  | lam b ih =>
    intro u step
    cases step with
    | lam step => exact ih h _ step
  | app f a ihf iha =>
    intro u step
    cases step with
    | root body arg => simp [checkNF, isLam] at h
    | appLeft x step =>
      have h' := Bool.and_eq_true_iff.mp h
      exact ihf (Bool.and_eq_true_iff.mp h'.1).1 _ step
    | appRight x step =>
      have h' := Bool.and_eq_true_iff.mp h
      exact iha (Bool.and_eq_true_iff.mp h'.1).2 _ step

@[simp] theorem bitTerm_closed (b : Bool) : Closed (bitTerm b) := by
  cases b <;> simp [Closed, Scoped, bitTerm]

theorem consTerm_closed {a b : Term} (ha : Closed a) (hb : Closed b) :
    Closed (consTerm a b) := by
  unfold Closed consTerm
  exact ⟨⟨by change 0 < 2; decide, scoped_mono ha (by decide)⟩,
    scoped_mono hb (by decide)⟩

@[simp] theorem encodeWord_closed (xs : Word) : Closed (encodeWord xs) := by
  induction xs with
  | nil => simp [Closed, Scoped, encodeWord, nilTerm]
  | cons b bs ih => exact consTerm_closed (bitTerm_closed b) ih

theorem encodeWord_checkNF (xs : Word) : checkNF (encodeWord xs) = true := by
  induction xs with
  | nil => rfl
  | cons b bs ih => cases b <;> simp [encodeWord, consTerm, checkNF, bitTerm, isLam, ih]

theorem encodeWord_normal (xs : Word) : Normal (encodeWord xs) :=
  checkNF_sound (encodeWord_checkNF xs)

/-- H = lambda self previous current k. k self (cons false current). -/
def pushHandler : Term :=
  .lam (.lam (.lam (.lam
    (.app (.app (.var 0) (.var 3))
      (.lam (.lam (.app (.app (.var 0) (bitTerm false)) (.var 3))))))))

@[simp] theorem pushHandler_closed : Closed pushHandler := by
  simp [pushHandler, Closed, Scoped, bitTerm]

theorem pushHandler_normal : Normal pushHandler := checkNF_sound (by rfl)

theorem pushHandler_runs (previous current : Word) :
    Steps (.app (.app (.app pushHandler pushHandler) (encodeWord previous))
      (encodeWord current)) (pairTerm pushHandler (encodeWord (false :: current))) := by
  refine Steps.cons (Beta.appLeft _ (Beta.appLeft _ (Beta.root _ _))) ?_
  simp only [subst]
  refine Steps.cons (Beta.appLeft _ (Beta.root _ _)) ?_
  simp only [subst]
  refine Steps.cons (Beta.root _ _) ?_
  simpa [subst, lift, pairTerm, encodeWord, consTerm, bitTerm, pushHandler]
    using Steps.refl (pairTerm pushHandler (encodeWord (false :: current)))

end Coherence
