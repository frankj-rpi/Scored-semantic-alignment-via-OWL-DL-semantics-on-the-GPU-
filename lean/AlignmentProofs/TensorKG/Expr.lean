import AlignmentProofs.OWL.Syntax

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

-- Computational expressions used by TensorKG.
--
-- These represent the recursive unfolding of
-- computational DAG nodes, not OWL syntax itself.
inductive ComputeExpr where
  -- Read an established score from the matrix.
  -- The referenced expression may be anonymous.
  | atomic : ClassExpr → ComputeExpr

  -- Boolean reductions.
  | inter : ComputeExpr → ComputeExpr → ComputeExpr
  | union : ComputeExpr → ComputeExpr → ComputeExpr

  -- Existential reduction over graph relationships.
  | existsRestriction :
      PropertyId → ComputeExpr → ComputeExpr

  deriving Repr, DecidableEq

-- Translate a computational expression into the
-- OWL expression whose membership it establishes.
def ComputeExpr.toOWL : ComputeExpr → ClassExpr
  | .atomic c => c
  | .inter p q => .inter p.toOWL q.toOWL
  | .union p q => .union p.toOWL q.toOWL
  | .existsRestriction r p => .some r p.toOWL

end AlignmentProofs.TensorKG
