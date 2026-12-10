import AlignmentProofs.TensorKG.State
import AlignmentProofs.TensorKG.Expr

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

-- Evaluate a computational expression against
-- the current reasoning state.
def eval (s : State) :
    ComputeExpr → IndividualId → Bool
  | .atomic c, a =>
      s.score a c

  | .inter p q, a =>
      eval s p a && eval s q a

  | .union p q, a =>
      eval s p a || eval s q a

  | .existsRestriction r p, a =>
      s.individuals.any
        (fun b => s.rel r a b && eval s p b)

end AlignmentProofs.TensorKG
