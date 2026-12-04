import Coherence.Chains

namespace Coherence

abbrev Word := List Bool

/-- Closed normal-form bit values. -/
def bitTerm (b : Bool) : Term :=
  if b then .lam (.lam (.var 0)) else .lam (.lam (.var 1))

def nilTerm : Term := .lam (.lam (.var 1))
def consTerm (head tail : Term) : Term :=
  .lam (.lam (.app (.app (.var 0) head) tail))

def encodeWord : Word → Term
  | [] => nilTerm
  | b :: bs => consTerm (bitTerm b) (encodeWord bs)

theorem bitTerm_injective : ∀ {a b : Bool}, bitTerm a = bitTerm b → a = b := by
  intro a b h
  cases a <;> cases b <;> simp_all [bitTerm]

theorem encodeWord_injective : ∀ {xs ys : Word}, encodeWord xs = encodeWord ys → xs = ys := by
  intro xs
  induction xs with
  | nil =>
    intro ys h
    cases ys with
    | nil => rfl
    | cons b bs => simp [encodeWord, nilTerm, consTerm] at h
  | cons a xs ih =>
    intro ys h
    cases ys with
    | nil => simp [encodeWord, nilTerm, consTerm] at h
    | cons b bs =>
      have hh : bitTerm a = bitTerm b ∧ encodeWord xs = encodeWord bs := by
        simpa [encodeWord, consTerm] using h
      rw [bitTerm_injective hh.1, ih hh.2]

/-- A separate normal-form quotation of natural indices in a term AST. -/
def quoteNat : Nat → Term
  | 0 => nilTerm
  | n+1 => consTerm (bitTerm false) (quoteNat n)

def quoteTerm : Term → Term
  | .var n => consTerm (bitTerm false) (quoteNat n)
  | .lam b => consTerm (bitTerm true) (consTerm (bitTerm false) (quoteTerm b))
  | .app f a => consTerm (bitTerm true)
      (consTerm (bitTerm true) (consTerm (quoteTerm f) (quoteTerm a)))

def pairTerm (a b : Term) : Term := .lam (.app (.app (.var 0) a) b)
def quoteAnchor (q : Anchor) : Term := pairTerm (quoteTerm q.fn) (quoteTerm q.arg)

inductive Edge where
  | body | left | right
  deriving DecidableEq, Repr

abbrev Path := List Edge

def subterm : Term → Path → Option Term
  | t, [] => some t
  | .lam b, .body :: rest => subterm b rest
  | .app f _, .left :: rest => subterm f rest
  | .app _ a, .right :: rest => subterm a rest
  | _, _ => none

/-- Relational readout: extract a fixed syntax field; never execute the environment. -/
def Reads (path : Path) (q : Anchor) (x : Word) : Prop :=
  subterm q.fn path = some (encodeWord x)

abbrev Program := {t : Term // Closed t}

def Eval (p : Program) (x y : Word) : Prop :=
  NormalizesTo (.app p.val (encodeWord x)) (encodeWord y)

def TotalProgram (p : Program) : Prop := ∀ x, ∃ y, Eval p x y

def Trajectory (p : Program) (x0 : Word) (x : Nat → Word) : Prop :=
  x 0 = x0 ∧ ∀ n, Eval p (x n) (x (n+1))

abbrev Compiler := Program → Word → Anchor

/-- Effective compiler witnessed by ordinary lambda evaluation on quoted finite input.
Not a coherent-chain universality assumption. Encoding/quotation adequacy proofs remain open. -/
def CompilerComputable (compile : Compiler) : Prop :=
  ∃ code : Program, ∀ p x,
    NormalizesTo
      (.app code.val (pairTerm (quoteTerm p.val) (encodeWord x)))
      (quoteAnchor (compile p x))

/-- The central research target, a proposition ONLY: no proof is asserted. -/
def UniformExactRealization : Prop :=
  ∃ path : Path, ∃ compile : Compiler,
    CompilerComputable compile ∧
    ∀ p : Program, TotalProgram p → ∀ x0 : Word,
      ∃ q : Nat → Anchor, ∃ x : Nat → Word,
        q 0 = compile p x0 ∧
        (∀ n, ClosedAnchor (q n)) ∧
        Chain q ∧ Trajectory p x0 x ∧
        (∀ n, Reads path (q n) (x n))

theorem readout_unique {path : Path} {q : Anchor} {x y : Word}
    (hx : Reads path q x) (hy : Reads path q y) : x = y := by
  apply encodeWord_injective
  exact Option.some.inj (hx.symm.trans hy)

/-- This implication merely exposes the semantic guarantee if a realization is supplied. -/
theorem realization_has_trajectory
    {path : Path} {compile : Compiler} {p : Program} {x0 : Word}
    (h : ∃ q : Nat → Anchor, ∃ x : Nat → Word,
      q 0 = compile p x0 ∧ (∀ n, ClosedAnchor (q n)) ∧
      Chain q ∧ Trajectory p x0 x ∧ (∀ n, Reads path (q n) (x n))) :
    ∃ x : Nat → Word, Trajectory p x0 x := by
  obtain ⟨_, x, _, _, _, ht, _⟩ := h
  exact ⟨x, ht⟩

end Coherence
