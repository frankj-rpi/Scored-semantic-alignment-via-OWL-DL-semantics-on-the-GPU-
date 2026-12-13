import AlignmentProofs

set_option autoImplicit false

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG
open AlignmentProofs.Proofs

/-!
Regression tests for the enlarged object-class grammar. These distinguish
semantic expressiveness from the deliberately unchanged evaluator fragment.
-/

-- Exercise every new constructor under the old structural operations.
def richFiller : ClassExpr :=
  .inter (.oneOf [0, 1])
    (.union (.hasSelf (.inverse 0))
      (.inter (.minCard 2 (.named 0) (.all (.inverse 1) .top))
        (.inter (.maxCard 3 .top (.compl (.named 0)))
          (.exactCard 1 (.inverse 0) (.some .bottom .top)))))

def richKB : KnowledgeBase :=
  [ .classAssertion 1 richFiller
  , .propertyAssertion 0 0 1
  , .subClassOf (.some (.named 0) richFiller) (.named 9)
  ]

#guard (materialize richKB 2).score 0 (.named 9)

example : Entails richKB (.classAssertion 0 (.named 9)) := by
  apply materialized_membership_entailed richKB 2 0 (.named 9)
  decide

-- Any expression can be propagated symbolically, including a new restriction
-- in an intersection on the RHS and in a downstream premise.
example (c : ClassExpr) :
    Entails [.classAssertion 0 (.named 0),
      .subClassOf (.named 0) (.inter c .top),
      .subClassOf c (.named 1)] (.classAssertion 0 (.named 1)) := by
  intro I hI
  have hseed := hI (.classAssertion 0 (.named 0)) (by simp)
  have hsplit := hI (.subClassOf (.named 0) (.inter c .top)) (by simp)
  have huse := hI (.subClassOf c (.named 1)) (by simp)
  exact huse (I.ind 0) (hsplit (I.ind 0) hseed).1

def symbolicKB : KnowledgeBase :=
  [ .classAssertion 0 (.named 0)
  , .subClassOf (.named 0) (.inter richFiller (.some (.inverse 0) .top))
  , .subClassOf richFiller (.named 1)
  , .subClassOf (.some (.inverse 0) .top) (.named 2)
  , .classAssertion 1 (.compl (.named 2))
  ]

#guard (materialize symbolicKB 3).score 0 (.named 1)
#guard (materialize symbolicKB 3).score 0 (.named 2)
#guard (materialize symbolicKB 3).score 1 (.compl (.some (.inverse 0) .top))

example : Entails symbolicKB (.classAssertion 0 (.named 2)) := by
  apply materialized_membership_entailed symbolicKB 3 0 (.named 2)
  decide

-- No new evaluation rules: even semantically true restrictions need evidence
-- in a score column. Absence of edges is not a maximum-cardinality proof.
def noEvidenceKB : KnowledgeBase :=
  [ .classAssertion 0 .top
  , .subClassOf (.maxCard 0 (.named 0) .top) (.named 1)
  , .subClassOf (.minCard 0 (.named 0) .top) (.named 2)
  , .subClassOf (.oneOf [0]) (.named 3)
  ]

#guard !(materialize noEvidenceKB 3).score 0 (.named 1)
#guard !(materialize noEvidenceKB 3).score 0 (.named 2)
#guard !(materialize noEvidenceKB 3).score 0 (.named 3)

-- Semantic checks are independent of the evaluator and of finite graphs.
example (I : Interpretation) (r : PropertyId) (x y : I.Domain) :
    RoleExpr.denotes I (.inverse r) x y ↔ I.rel r y x := Iff.rfl

example (I : Interpretation) (r : RoleExpr) (a : IndividualId) (x : I.Domain) :
    denotes I (ClassExpr.hasValue r a) x ↔ r.denotes I x (I.ind a) := by
  simp [ClassExpr.hasValue, denotes]

example (I : Interpretation) (r : RoleExpr) (c : ClassExpr) (x : I.Domain) :
    denotes I (.minCard 0 r c) x := by
  exact ⟨Fin.elim0, (by intro i; exact Fin.elim0 i),
    (by intro i; exact Fin.elim0 i)⟩

-- Nominals use semantic equality; identifiers are not assumed distinct.
example (I : Interpretation) (a b : IndividualId) (h : I.ind a = I.ind b) :
    denotes I (.oneOf [b]) (I.ind a) := by
  exact ⟨b, by simp, h⟩

example (I : Interpretation) (r : RoleExpr) (c : ClassExpr) (x : I.Domain) :
    denotes I (.exactCard 2 r c) x ↔
      denotes I (.inter (.minCard 2 r c) (.maxCard 2 r c)) x := Iff.rfl

-- Arbitrarily many names may alias one object. They cannot provide two
-- distinct witnesses, even when every possible edge is present.
def aliasModel : Interpretation where
  Domain := Unit
  nonempty := inferInstance
  cls := fun _ _ => True
  rel := fun _ _ _ => True
  ind := fun _ => ()

example : denotes aliasModel (.maxCard 1 (.named 0) .top) () := by
  intro ⟨witnesses, distinct, _⟩
  have impossible : (0 : Fin 2) = 1 :=
    distinct 0 1 (@Subsingleton.elim Unit inferInstance (witnesses 0) (witnesses 1))
  exact (by decide : (0 : Fin 2) ≠ 1) impossible

-- Cardinalities do not require a finite interpretation or named witnesses.
def infiniteModel : Interpretation where
  Domain := Nat
  nonempty := inferInstance
  cls := fun _ _ => True
  rel := fun _ _ _ => True
  ind := fun _ => 0

example (n : Nat) :
    denotes infiniteModel (.minCard n (.named 0) .top) (0 : Nat) := by
  refine ⟨Fin.val, ?_, ?_⟩
  · intro i j hij
    exact Fin.ext hij
  · intro i
    exact ⟨True.intro, True.intro⟩

#print axioms materialization_sound
#print axioms fixpoint_correct
