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

  -- At a, an inverse-role witness b must have the ORIGINAL edge r(b,a).
  -- Only the lookup direction changes; no reverse edge is materialized.
  | .existsInverseRestriction r p, a =>
      s.individuals.any
        (fun b => s.rel r b a && eval s p b)
  -- Reversing an edge on the diagonal leaves its endpoints unchanged.
  -- This models the edge-based HAS_SELF_RESTRICTION branch, without the
  -- separate reflexive-property metadata shortcut in the Python evaluator.
  | .selfRestriction r, a => s.rel r a a
  | .selfInverseRestriction r, a => s.rel r a a

end AlignmentProofs.TensorKG
