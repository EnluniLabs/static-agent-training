import Coherence.Chains

namespace Coherence

/-- Beta convertibility, with equivalence and application congruence explicit. -/
inductive Convertible : Term → Term → Prop where
  | refl (a : Term) : Convertible a a
  | beta {a b : Term} : Beta a b → Convertible a b
  | symm {a b : Term} : Convertible a b → Convertible b a
  | trans {a b c : Term} : Convertible a b → Convertible b c → Convertible a c
  | app {a b c d : Term} : Convertible a b → Convertible c d →
      Convertible (.app a c) (.app b d)
  | lam {a b : Term} : Convertible a b → Convertible (.lam a) (.lam b)

theorem steps_app_left {a b : Term} (h : Steps a b) (x : Term) :
    Steps (.app a x) (.app b x) := by
  induction h with
  | refl => exact .refl _
  | cons step _ ih => exact .cons (.appLeft x step) ih

theorem steps_app_right (x : Term) {a b : Term} (h : Steps a b) :
    Steps (.app x a) (.app x b) := by
  induction h with
  | refl => exact .refl _
  | cons step _ ih => exact .cons (.appRight x step) ih

theorem steps_lam {a b : Term} (h : Steps a b) : Steps (.lam a) (.lam b) := by
  induction h with
  | refl => exact .refl _
  | cons step _ ih => exact .cons (.lam step) ih

theorem convertible_common_reduct (hc : Confluent) {a b : Term}
    (h : Convertible a b) : ∃ w, Steps a w ∧ Steps b w := by
  induction h with
  | refl a => exact ⟨a, .refl _, .refl _⟩
  | beta h => exact ⟨_, .cons h (.refl _), .refl _⟩
  | symm _ ih => obtain ⟨w, a, b⟩ := ih; exact ⟨w, b, a⟩
  | trans _ _ ih₁ ih₂ =>
    obtain ⟨u, au, bu⟩ := ih₁
    obtain ⟨v, bv, cv⟩ := ih₂
    obtain ⟨w, uw, vw⟩ := hc _ _ _ bu bv
    exact ⟨w, steps_trans au uw, steps_trans cv vw⟩
  | app _ _ ih₁ ih₂ =>
    obtain ⟨u, au, bu⟩ := ih₁
    obtain ⟨v, cv, dv⟩ := ih₂
    exact ⟨.app u v,
      steps_trans (steps_app_left au _) (steps_app_right _ cv),
      steps_trans (steps_app_left bu _) (steps_app_right _ dv)⟩
  | lam _ ih =>
    obtain ⟨u, au, bu⟩ := ih
    exact ⟨.lam u, steps_lam au, steps_lam bu⟩

theorem normalizes_forward (hc : Confluent) {a b u : Term}
    (h : NormalizesTo a u) (ab : Steps a b) : NormalizesTo b u := by
  obtain ⟨w, uw, bw⟩ := hc _ _ _ h.1 ab
  have eq : u = w := normal_steps_eq h.2 uw
  exact ⟨eq.symm ▸ bw, h.2⟩

theorem convertible_normal_forms (hc : Confluent) {a b u v : Term}
    (hab : Convertible a b) (ha : NormalizesTo a u) (hb : NormalizesTo b v) : u = v := by
  obtain ⟨w, aw, bw⟩ := convertible_common_reduct hc hab
  exact normal_form_unique hc (normalizes_forward hc ha aw) (normalizes_forward hc hb bw)

/-- The lambda-specific two-step synchronization theorem, conditional on confluence. -/
theorem equivalent_seeds_synchronize (hc : Confluent)
    {q q' r r' s s' : Anchor}
    (hf : Convertible q.fn q'.fn) (ha : Convertible q.arg q'.arg)
    (qr : CoherentStep q r) (qr' : CoherentStep q' r')
    (rs : CoherentStep r s) (rs' : CoherentStep r' s') : s = s' := by
  have c : r.fn = r'.fn := convertible_normal_forms hc (.app hf ha) qr.2 qr'.2
  have args : Convertible r.arg r'.arg := by
    rw [qr.1, qr'.1]
    exact hf
  have funcs : Convertible r.fn r'.fn := c ▸ Convertible.refl r.fn
  have d : s.fn = s'.fn := convertible_normal_forms hc (.app funcs args) rs.2 rs'.2
  have overlap : s.arg = s'.arg := rs.1.trans (c.trans rs'.1.symm)
  cases s
  cases s'
  simp_all

#print axioms equivalent_seeds_synchronize

end Coherence
