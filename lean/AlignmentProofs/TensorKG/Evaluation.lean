import AlignmentProofs.OWL.Syntax
import AlignmentProofs.TensorKG.State

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

-- Conservative evaluation of class membership.
def eval (s : State) :
    ClassExpr → IndividualId → Bool
  | .named c, a => s.cls a c
  | .top, _ => true
  | .bottom, _ => false
  | .inter c d, a =>
      eval s c a && eval s d a
  | .union c d, a =>
      eval s c a || eval s d a
  | .some r c, a =>
      s.individuals.any
        (fun b => s.rel r a b && eval s c b)

  -- Unsupported evaluation cases.
  -- False means "not established", not logical falsity.
  | .compl _, _ => false
  | .all _ _, _ => false

end AlignmentProofs.TensorKG
