
import AlignmentProofs.OWL.Syntax

namespace AlignmentProofs.OWL

-- An OWL interpretation with a nonempty domain.
structure Interpretation where
  Domain : Type
  nonempty : Nonempty Domain
  cls : ClassId → Domain → Prop
  rel : PropertyId → Domain → Domain → Prop
  ind : IndividualId → Domain

-- Inverse roles reverse the interpreted relation, not the stored graph.
def RoleExpr.denotes (I : Interpretation) :
    RoleExpr → I.Domain → I.Domain → Prop
  | .named r, x, y => I.rel r x y
  | .inverse r, x, y => I.rel r y x
  | .top, _, _ => True
  | .bottom, _, _ => False

-- Count DISTINCT domain elements, not identifiers or graph edges. This
-- works for infinite domains and does not assume that names are distinct.
def AtLeast {α : Type} (n : Nat) (P : α → Prop) : Prop :=
  ∃ witnesses : Fin n → α,
    (∀ i j, witnesses i = witnesses j → i = j) ∧
    ∀ i, P (witnesses i)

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
      ∃ y, r.denotes I x y ∧ denotes I c y
  | .all r c, x =>
      ∀ y, r.denotes I x y → denotes I c y
  | .oneOf individuals, x =>
      ∃ a, a ∈ individuals ∧ x = I.ind a
  | .hasSelf r, x => r.denotes I x x
  | .minCard n r c, x =>
      AtLeast n (fun y => r.denotes I x y ∧ denotes I c y)
  | .maxCard n r c, x =>
      ¬ AtLeast (n + 1) (fun y => r.denotes I x y ∧ denotes I c y)
  | .exactCard n r c, x =>
      AtLeast n (fun y => r.denotes I x y ∧ denotes I c y) ∧
      ¬ AtLeast (n + 1) (fun y => r.denotes I x y ∧ denotes I c y)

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
