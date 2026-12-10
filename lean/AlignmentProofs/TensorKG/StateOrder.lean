import AlignmentProofs.TensorKG.State

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

/-!
# Reasoning State Ordering

Reasoning states are ordered by their established
membership information.

The represented individuals and graph relationships
remain fixed during materialization.
-/

-- State t extends state s when both describe the
-- same underlying graph and every established
-- membership in s is also established in t.
def StateLE (s t : State) : Prop :=
  s.individuals = t.individuals ∧
  s.rel = t.rel ∧
  (∀ a c, s.score a c = true →
    t.score a c = true)


-- A state transformation is inflationary when
-- it never removes established information.
def StateInflationary (f : State → State) : Prop :=
  ∀ s, StateLE s (f s)


-- A state transformation is monotone when
-- it preserves the state ordering.
def StateMonotone (f : State → State) : Prop :=
  ∀ s t, StateLE s t →
    StateLE (f s) (f t)

end AlignmentProofs.TensorKG
