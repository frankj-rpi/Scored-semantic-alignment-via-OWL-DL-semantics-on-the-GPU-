import AlignmentProofs.TensorKG.State

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

-- Set a particular class membership to true,
-- preserving all other state information.
def addMembership
    (s : State)
    (a : IndividualId)
    (c : ClassId) : State :=
  { s with
    cls := fun b d =>
      if b = a ∧ d = c then true
      else s.cls b d
  }

end AlignmentProofs.TensorKG
