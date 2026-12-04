import Coherence.Construction

namespace Coherence

def sBasis : Term :=
  (.lam (.lam (.lam (.app (.app (.var 2) (.var 0)) (.app (.var 1) (.var 0))))))

def kBasis : Term :=
  (.lam (.lam (.var 1)))

def codeUpdate : Term :=
  (.lam (.lam (.lam (.app (.app (.var 0) (.var 2)) (.app (.app (.app (.var 2) (.lam (.lam (.lam (.app (.app (.var 2) (.var 0)) (.app (.var 1) (.var 0))))))) (.lam (.lam (.var 1)))) (.var 1))))))

def codedHandler : Term :=
  (.lam (.lam (.lam (.lam (.app (.app (.var 0) (.var 3)) (.app (.var 1) (.lam (.lam (.lam (.app (.app (.var 0) (.var 2)) (.app (.app (.app (.var 2) (.lam (.lam (.lam (.app (.app (.var 2) (.var 0)) (.app (.var 1) (.var 0))))))) (.lam (.lam (.var 1)))) (.var 1))))))))))))

@[simp] theorem codedHandler_closed : Closed codedHandler := by
  simp [codedHandler, Closed, Scoped]

theorem codedHandler_normal : Normal codedHandler := checkNF_sound (by rfl)

@[simp] theorem codeUpdate_closed : Closed codeUpdate := by
  simp [codeUpdate, Closed, Scoped]

theorem pairTerm_closed {a b : Term} (ha : Closed a) (hb : Closed b) : Closed (pairTerm a b) := by
  unfold Closed pairTerm
  exact ⟨⟨by change 0 < 1; decide, scoped_mono ha (by decide)⟩,
    scoped_mono hb (by decide)⟩

theorem packet_steps {a b : Term} (h : Steps a b) (handler : Term) :
    Steps (pairTerm handler a) (pairTerm handler b) :=
  steps_lam (steps_app_right (.app (.var 0) handler) h)

/-- Three outer contractions expose the stored state to a closed normal-form updater. -/
theorem codedHandler_outer {previous data : Term} (_hp : Closed previous) (hd : Closed data) :
    Steps (.app (.app (.app codedHandler codedHandler) previous) data)
      (pairTerm codedHandler (.app data codeUpdate)) := by
  refine Steps.cons (Beta.appLeft _ (Beta.appLeft _ (Beta.root _ _))) ?_
  simp only [subst]
  refine Steps.cons (Beta.appLeft _ (Beta.root _ _)) ?_
  simp only [subst]
  refine Steps.cons (Beta.root _ _) ?_
  simpa [subst, lift, codedHandler, codeUpdate, pairTerm, hd]
    using Steps.refl (pairTerm codedHandler (.app data codeUpdate))

theorem codeUpdate_runs {pc x : Term} (hp : Closed pc) (hx : Closed x) :
    Steps (.app (.app codeUpdate pc) x)
      (pairTerm pc (.app (.app (.app pc sBasis) kBasis) x)) := by
  refine Steps.cons (Beta.appLeft _ (Beta.root _ _)) ?_
  simp only [subst]
  refine Steps.cons (Beta.root _ _) ?_
  simpa [subst, lift, codeUpdate, sBasis, kBasis, pairTerm, hp, hx]
    using Steps.refl (pairTerm pc (.app (.app (.app pc sBasis) kBasis) x))

def compiledState (pc x : Term) : Term := pairTerm codedHandler (pairTerm pc x)

/-- The program executes INSIDE the one coherent application, not in the readout. -/
theorem codedHandler_runs {previous pc x y : Term}
    (hp : Closed previous) (hc : Closed pc) (hx : Closed x)
    (run : Steps (.app (.app (.app pc sBasis) kBasis) x) y) :
    Steps (.app (.app (.app codedHandler codedHandler) previous) (pairTerm pc x))
      (compiledState pc y) := by
  have first := codedHandler_outer hp (pairTerm_closed hc hx)
  have unpack := packet_apply hc hx codeUpdate_closed
  have execute := codeUpdate_runs hc hx
  have inner := steps_trans unpack (steps_trans execute (packet_steps run pc))
  exact steps_trans first (packet_steps inner codedHandler)

theorem compiled_transition {pc previous current next : Term}
    (hp : Closed pc) (hpn : Normal pc)
    (hprev : Closed previous) (hc : Closed current) (hn : Normal next)
    (run : Steps (.app (.app (.app pc sBasis) kBasis) current) next) :
    NormalizesTo (.app (compiledState pc current) (compiledState pc previous))
      (compiledState pc next) := by
  exact packet_transition codedHandler_closed (pairTerm_closed hp hprev)
    (pairTerm_closed hp hc) codedHandler_normal (packet_normal hpn hn)
    (codedHandler_runs (pairTerm_closed hp hprev) hp hc run)

/-- Separate, explicit SK compiler-correctness obligation. -/
def CorrectCode (program : Program) (pc : Term) : Prop :=
  Closed pc ∧ Normal pc ∧ ∀ x y, Eval program x y →
    Steps (.app (.app (.app pc sBasis) kBasis) (encodeWord x)) (encodeWord y)

def trajectoryAnchor (pc : Term) (x : Nat → Word) (n : Nat) : Anchor :=
  ⟨compiledState pc (encodeWord (x n)), compiledState pc (encodeWord (x (n-1)))⟩

theorem coded_trajectory_chain {program : Program} {pc : Term} {x : Nat → Word}
    (hc : CorrectCode program pc) (hx : ∀ n, Eval program (x n) (x (n+1))) :
    Chain (trajectoryAnchor pc x) := by
  intro n
  constructor
  · simp [trajectoryAnchor]
  · exact compiled_transition hc.1 hc.2.1 (encodeWord_closed _) (encodeWord_closed _)
      (encodeWord_normal _) (hc.2.2 _ _ (hx n))

def statePath : Path := [.body, .right, .body, .right]

theorem coded_trajectory_reads (pc : Term) (x : Nat → Word) (n : Nat) :
    Reads statePath (trajectoryAnchor pc x n) (x n) := by
  simp [Reads, statePath, trajectoryAnchor, compiledState, pairTerm, subterm]

theorem coded_trajectory_closed {pc : Term} (hp : Closed pc) (x : Nat → Word) (n : Nat) :
    ClosedAnchor (trajectoryAnchor pc x n) := by
  constructor <;> exact pairTerm_closed codedHandler_closed (pairTerm_closed hp (encodeWord_closed _))

def compiledInitial (pc : Term) (x : Word) : Anchor :=
  ⟨compiledState pc (encodeWord x), compiledState pc (encodeWord x)⟩

noncomputable def environmentNext (p : Program) (total : TotalProgram p) (x : Word) : Word :=
  Classical.choose (total x)

noncomputable def environmentStates (p : Program) (total : TotalProgram p) (x0 : Word) : Nat → Word
  | 0 => x0
  | n+1 => environmentNext p total (environmentStates p total x0 n)

theorem environmentStates_step (p : Program) (total : TotalProgram p) (x0 : Word) (n : Nat) :
    Eval p (environmentStates p total x0 n) (environmentStates p total x0 (n+1)) :=
  Classical.choose_spec (total _)

/-- All coherent-simulation machinery is discharged. The two premises below
are the still-open general compiler correctness and effectiveness obligations. -/
theorem uniform_exact_of_code_compiler (code : Program → Term)
    (correct : ∀ p, CorrectCode p (code p))
    (effective : CompilerComputable (fun p x => compiledInitial (code p) x)) :
    UniformExactRealization := by
  refine ⟨statePath, (fun p x => compiledInitial (code p) x), effective, ?_⟩
  intro p total x0
  let x := environmentStates p total x0
  refine ⟨trajectoryAnchor (code p) x, x, ?_, ?_, ?_, ?_, ?_⟩
  · rfl
  · exact coded_trajectory_closed (correct p).1 x
  · exact coded_trajectory_chain (correct p) (environmentStates_step p total x0)
  · exact ⟨rfl, environmentStates_step p total x0⟩
  · exact coded_trajectory_reads (code p) x

#print axioms uniform_exact_of_code_compiler
#print axioms compiled_transition
#print axioms coded_trajectory_chain
#print axioms coded_trajectory_reads

end Coherence
