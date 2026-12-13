namespace AlignmentProofs.OWL

-- Identifiers for entities in the knowledge base.
abbrev ClassId := Nat
abbrev PropertyId := Nat
abbrev IndividualId := Nat

-- SROIQ object roles. Inverses of inverses normalize to named roles.
inductive RoleExpr where
  | named : PropertyId → RoleExpr
  | inverse : PropertyId → RoleExpr
  | top : RoleExpr
  | bottom : RoleExpr
  deriving Repr, DecidableEq

instance : Coe PropertyId RoleExpr := ⟨RoleExpr.named⟩

-- Full SROIQ object-class grammar (datatype restrictions are separate).
-- Role simplicity and regularity are ontology well-formedness conditions;
-- the soundness proofs below do not require those restrictions.
inductive ClassExpr where
  | named  : ClassId → ClassExpr
  | top    : ClassExpr
  | bottom : ClassExpr
  | inter  : ClassExpr → ClassExpr → ClassExpr
  | union  : ClassExpr → ClassExpr → ClassExpr
  | compl  : ClassExpr → ClassExpr
  | some   : RoleExpr → ClassExpr → ClassExpr
  | all    : RoleExpr → ClassExpr → ClassExpr
  | oneOf : List IndividualId → ClassExpr
  | hasSelf : RoleExpr → ClassExpr
  | minCard : Nat → RoleExpr → ClassExpr → ClassExpr
  | maxCard : Nat → RoleExpr → ClassExpr → ClassExpr
  | exactCard : Nat → RoleExpr → ClassExpr → ClassExpr
  deriving Repr, DecidableEq

-- Has-value is existential membership in a singleton nominal.
-- Unqualified cardinalities use top; finite Boolean operations nest binary
-- constructors, with top/bottom for empty intersection/union.
def ClassExpr.hasValue (r : RoleExpr) (a : IndividualId) : ClassExpr :=
  .some r (.oneOf [a])

-- Selected OWL axiom types; the full RBox is outside this model.
inductive Axiom where
  | subClassOf : ClassExpr → ClassExpr → Axiom
  | classAssertion : IndividualId → ClassExpr → Axiom
  | propertyAssertion :
      PropertyId → IndividualId → IndividualId → Axiom
  deriving Repr, DecidableEq

-- A knowledge base is a collection of axioms.
abbrev KnowledgeBase := List Axiom

end AlignmentProofs.OWL
