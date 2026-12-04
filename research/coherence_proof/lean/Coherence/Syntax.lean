import Std

namespace Coherence

inductive Term where
  | var : Nat → Term
  | lam : Term → Term
  | app : Term → Term → Term
  deriving DecidableEq, Repr

open Term

def Scoped : Nat → Term → Prop
  | d, .var i => i < d
  | d, .lam b => Scoped (d + 1) b
  | d, .app f a => Scoped d f ∧ Scoped d a

def Closed (t : Term) : Prop := Scoped 0 t

/-- Raise free indices by `amount`, starting at `cutoff`. -/
def lift (amount cutoff : Nat) : Term → Term
  | .var i => .var (if i < cutoff then i else i + amount)
  | .lam b => .lam (lift amount (cutoff + 1) b)
  | .app f a => .app (lift amount cutoff f) (lift amount cutoff a)

/-- Remove one binder and substitute its argument; indices above it decrease. -/
def subst (argument : Term) (depth : Nat) : Term → Term
  | .var i => if i < depth then .var i
      else if i = depth then lift depth 0 argument else .var (i - 1)
  | .lam b => .lam (subst argument (depth + 1) b)
  | .app f a => .app (subst argument depth f) (subst argument depth a)

inductive Beta : Term → Term → Prop where
  | root (body argument : Term) :
      Beta (.app (.lam body) argument) (subst argument 0 body)
  | lam {a b : Term} : Beta a b → Beta (.lam a) (.lam b)
  | appLeft {a b : Term} (x : Term) : Beta a b → Beta (.app a x) (.app b x)
  | appRight (x : Term) {a b : Term} : Beta a b → Beta (.app x a) (.app x b)

inductive Steps : Term → Term → Prop where
  | refl (t : Term) : Steps t t
  | cons {a b c : Term} : Beta a b → Steps b c → Steps a c

def Normal (t : Term) : Prop := ∀ u, ¬ Beta t u

def NormalizesTo (t u : Term) : Prop := Steps t u ∧ Normal u

def Confluent : Prop := ∀ t u v, Steps t u → Steps t v →
    ∃ w, Steps u w ∧ Steps v w

theorem steps_trans {a b c : Term} (ab : Steps a b) (bc : Steps b c) : Steps a c := by
  induction ab with
  | refl => exact bc
  | cons step _ ih => exact .cons step (ih bc)

theorem normal_steps_eq {t u : Term} (h : Normal t) (r : Steps t u) : t = u := by
  cases r with
  | refl => rfl
  | cons step _ => exact False.elim (h _ step)

/-- Conditional on confluence. This project does not assume or claim a proof of Church-Rosser. -/
theorem normal_form_unique (hc : Confluent) {t u v : Term}
    (hu : NormalizesTo t u) (hv : NormalizesTo t v) : u = v := by
  obtain ⟨w, uw, vw⟩ := hc t u v hu.1 hv.1
  exact (normal_steps_eq hu.2 uw).trans (normal_steps_eq hv.2 vw).symm

end Coherence
