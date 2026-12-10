
import AlignmentProofs.OWL.Syntax

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

structure State where
  -- Individuals represented in the graph.
  individuals : List IndividualId

  -- Established membership in OWL class expressions.
  --
  -- A complement expression is an independent index.
  -- False means unestablished, not logically false.
  score : IndividualId → ClassExpr → Bool

  -- Established object property relationships.
  rel : PropertyId → IndividualId → IndividualId → Bool

-- Convenience accessor for named classes.
def State.cls
    (s : State)
    (a : IndividualId)
    (c : ClassId) : Bool :=
  s.score a (.named c)

end AlignmentProofs.TensorKG
