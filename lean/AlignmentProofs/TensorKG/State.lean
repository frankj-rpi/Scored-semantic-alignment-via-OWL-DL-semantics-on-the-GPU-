import AlignmentProofs.OWL.Syntax

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

-- Abstract representation of TensorKG's Boolean state.
structure State where
  -- Individuals represented in the graph.
  individuals : List IndividualId

  -- Known class memberships.
  cls : IndividualId → ClassId → Bool

  -- Known object property relationships.
  rel : PropertyId → IndividualId → IndividualId → Bool

end AlignmentProofs.TensorKG
