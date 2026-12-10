namespace AlignmentProofs.OWL

-- Identifiers for entities in the knowledge base.
abbrev ClassId := Nat
abbrev PropertyId := Nat
abbrev IndividualId := Nat

-- Abstract syntax of selected OWL class expressions.
inductive ClassExpr where
  | named  : ClassId → ClassExpr
  | top    : ClassExpr
  | bottom : ClassExpr
  | inter  : ClassExpr → ClassExpr → ClassExpr
  | union  : ClassExpr → ClassExpr → ClassExpr
  | compl  : ClassExpr → ClassExpr
  | some   : PropertyId → ClassExpr → ClassExpr
  | all    : PropertyId → ClassExpr → ClassExpr
  deriving Repr, DecidableEq

-- Selected OWL axiom types.
inductive Axiom where
  | subClassOf : ClassExpr → ClassExpr → Axiom
  | classAssertion : IndividualId → ClassExpr → Axiom
  | propertyAssertion :
      PropertyId → IndividualId → IndividualId → Axiom
  deriving Repr, DecidableEq

-- A knowledge base is a collection of axioms.
abbrev KnowledgeBase := List Axiom

end AlignmentProofs.OWL
