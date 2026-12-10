import AlignmentProofs.TensorKG.State

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

/-!
# TensorKG Initialization

Construct the initial reasoning state from the
explicit assertions of an OWL knowledge base.

An established score represents an asserted
membership in an arbitrary OWL class expression.

An unestablished score represents unknown information,
not logical nonmembership.
-/

/-! ## 1. Individual collection -/

-- Collect the individuals explicitly mentioned
-- in an axiom.
def axiomIndividuals : Axiom → List IndividualId
  | .subClassOf _ _ => []
  | .classAssertion a _ => [a]
  | .propertyAssertion _ a b => [a, b]


-- Collect all individuals mentioned in the KB.
--
-- Duplicate identifiers are removed.
def collectIndividuals
    (K : KnowledgeBase) : List IndividualId :=
  (K.flatMap axiomIndividuals).eraseDups


/-! ## 2. Initial reasoning state -/

-- Initialize the score matrix and relationship
-- structure using explicit ABox assertions.
--
-- TBox axioms are handled by the compiler.
def initializeState (K : KnowledgeBase) : State where

  individuals := collectIndividuals K

  score := fun a c =>
    decide (Axiom.classAssertion a c ∈ K)

  rel := fun r a b =>
    decide (Axiom.propertyAssertion r a b ∈ K)

end AlignmentProofs.TensorKG
