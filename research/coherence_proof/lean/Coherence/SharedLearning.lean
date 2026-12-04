import Std

namespace Coherence
namespace SharedLearning

/-- Repeated application of a fixed local update, e.g. one stable-target empirical bit correction. -/
def updates {P : Type} (U : P → P) : Nat → P → P
  | 0, p => p
  | n+1, p => updates U n (U p)

def shared {P X : Type} (U : P → P) (p : P) : List X → P
  | [] => p
  | _ :: rest => shared U (U p) rest

theorem shared_pools_every_visit {P X : Type} (U : P → P) (p : P) (routes : List X) :
    shared U p routes = updates U routes.length p := by
  induction routes generalizing p with
  | nil => rfl
  | cons x rest ih => exact ih (U p)

/-- Untied baseline: a route's observation updates only its own parameter row. -/
def untied {P X : Type} [DecidableEq X] (U : P → P) (state : X → P) : List X → X → P
  | [], x => state x
  | e :: rest, x => untied U (fun y => if y = e then U (state y) else state y) rest x

theorem untied_uses_only_local_visits {P X : Type} [DecidableEq X]
    (U : P → P) (state : X → P) (routes : List X) (x : X) :
    untied U state routes x = updates U (routes.count x) (state x) := by
  induction routes generalizing state with
  | nil => rfl
  | cons e rest ih =>
    rw [untied, ih]
    by_cases h : x = e
    · subst e
      simp [updates]
    · have he : e ≠ x := Ne.symm h
      simp [h, he]

theorem shared_route_irrelevance {P X : Type} (U : P → P) (p : P)
    (a b : List X) (same : a.length = b.length) : shared U p a = shared U p b := by
  rw [shared_pools_every_visit, shared_pools_every_visit, same]

#print axioms shared_pools_every_visit
#print axioms untied_uses_only_local_visits

end SharedLearning
end Coherence
