
import AlignmentProofs.OWL.Syntax

namespace AlignmentProofs.OWL

-- An OWL interpretation with a nonempty domain.
structure Interpretation where
  Domain : Type
  nonempty : Nonempty Domain
  cls : ClassId → Domain → Prop
  rel : PropertyId → Domain → Domain → Prop
  ind : IndividualId → Domain

-- Denotational semantics of class expressions.
def denotes (I : Interpretation) :
    ClassExpr → I.Domain → Prop
  | .named c, x => I.cls c x
  | .top, _ => True
  | .bottom, _ => False
  | .inter c d, x =>
      denotes I c x ∧ denotes I d x
  | .union c d, x =>
      denotes I c x ∨ denotes I d x
  | .compl c, x =>
      ¬ denotes I c x
  | .some r c, x =>
      ∃ y, I.rel r x y ∧ denotes I c y
  | .all r c, x =>
      ∀ y, I.rel r x y → denotes I c y

-- Satisfaction of an individual axiom.
def satisfies (I : Interpretation) : Axiom → Prop
  | .subClassOf c d =>
      ∀ x, denotes I c x → denotes I d x
  | .classAssertion a c =>
      denotes I c (I.ind a)
  | .propertyAssertion r a b =>
      I.rel r (I.ind a) (I.ind b)

-- Satisfaction of an entire knowledge base.
def Models (I : Interpretation) (K : KnowledgeBase) : Prop :=
  ∀ ax, ax ∈ K → satisfies I ax

-- Semantic entailment.
def Entails (K : KnowledgeBase) (ax : Axiom) : Prop :=
  ∀ I : Interpretation, Models I K → satisfies I ax

-- Consistency: existence of a model.
def Consistent (K : KnowledgeBase) : Prop :=
  ∃ I : Interpretation, Models I K

end AlignmentProofs.OWL
