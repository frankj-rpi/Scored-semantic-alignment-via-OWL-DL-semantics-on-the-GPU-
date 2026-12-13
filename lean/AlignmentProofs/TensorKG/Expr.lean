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

  -- Backward traversal of the same stored named-role edges. This separate
  -- constructor preserves the existing forward evaluator and its callers.
  | existsInverseRestriction :
      PropertyId → ComputeExpr → ComputeExpr

  -- Self restrictions test a diagonal entry of the stored relation.
  -- Keep both directions explicit in the translation to OWL syntax.
  | selfRestriction : PropertyId → ComputeExpr
  | selfInverseRestriction : PropertyId → ComputeExpr

  deriving Repr, DecidableEq

-- Translate a computational expression into the
-- OWL expression whose membership it establishes.
def ComputeExpr.toOWL : ComputeExpr → ClassExpr
  | .atomic c => c
  | .inter p q => .inter p.toOWL q.toOWL
  | .union p q => .union p.toOWL q.toOWL
  | .existsRestriction r p => .some r p.toOWL
  | .existsInverseRestriction r p => .some (.inverse r) p.toOWL
  | .selfRestriction r => .hasSelf (.named r)
  | .selfInverseRestriction r => .hasSelf (.inverse r)

end AlignmentProofs.TensorKG
