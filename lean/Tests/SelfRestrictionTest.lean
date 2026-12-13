import AlignmentProofs

set_option autoImplicit false

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG
open AlignmentProofs.Proofs

/-! Self evaluation requires a diagonal edge, not merely a cycle or a neighbor.
The tests also preserve the distinction between symbolic facts and graph edges.
-/
namespace SelfRestrictionTest

def selfKB : KnowledgeBase :=
  [ .propertyAssertion 0 0 0
  , .propertyAssertion 0 1 2
  , .propertyAssertion 0 2 1
  , .subClassOf (.hasSelf (.named 0)) (.named 0)
  , .subClassOf (.hasSelf (.inverse 0)) (.named 1)
  , .subClassOf (.hasSelf (.named 1)) (.named 2)
  ]

#guard (materialize selfKB 2).score 0 (.named 0)
#guard (materialize selfKB 2).score 0 (.named 1)
-- A different property, or a two-edge cycle, cannot supply the diagonal.
#guard !(materialize selfKB 2).score 0 (.named 2)
#guard !(materialize selfKB 2).score 1 (.named 0)
#guard !(materialize selfKB 2).score 2 (.named 1)

example : Entails selfKB (.classAssertion 0 (.named 0)) := by
  apply materialized_membership_entailed selfKB 2 0 (.named 0)
  decide

example : Entails selfKB (.classAssertion 0 (.named 1)) := by
  apply fixpoint_membership_entailed selfKB 0 (.named 1)
  decide

-- Both computational orientations and semantic orientations coincide on
-- the diagonal for every state/interpretation, not just these example KBs.
example (s : State) (r : PropertyId) (a : IndividualId) :
    eval s (.selfRestriction r) a = eval s (.selfInverseRestriction r) a := rfl

example (I : Interpretation) (r : PropertyId) (x : I.Domain) :
    denotes I (.hasSelf (.named r)) x ↔
      denotes I (.hasSelf (.inverse r)) x := Iff.rfl

-- Self tests compose with both directions of existential evaluation.
def nestedKB : KnowledgeBase :=
  [ .propertyAssertion 0 1 1
  , .propertyAssertion 1 0 1
  , .propertyAssertion 2 1 2
  , .subClassOf (.some (.named 1) (.hasSelf (.inverse 0))) (.named 3)
  , .subClassOf (.some (.inverse 2) (.hasSelf (.named 0))) (.named 4)
  ]

#guard (materialize nestedKB 2).score 0 (.named 3)
#guard (materialize nestedKB 2).score 2 (.named 4)

example : Entails nestedKB (.classAssertion 2 (.named 4)) := by
  apply materialized_membership_entailed nestedKB 2 2 (.named 4)
  decide

-- Established self facts need not have materialized edges. Test the seed
-- branches for each orientation independently, including RHS normalization.
def symbolicKB : KnowledgeBase :=
  [ .classAssertion 0 (.named 0)
  , .subClassOf (.named 0)
      (.inter (.hasSelf (.named 0)) (.hasSelf (.inverse 1)))
  , .subClassOf (.hasSelf (.named 0)) (.named 1)
  , .subClassOf (.hasSelf (.inverse 1)) (.named 2)
  ]

#guard (materialize symbolicKB 3).score 0 (.named 1)
#guard (materialize symbolicKB 3).score 0 (.named 2)
#guard !(materialize symbolicKB 3).rel 0 0 0
#guard !(materialize symbolicKB 3).rel 1 0 0

example : Entails symbolicKB (.classAssertion 0 (.named 2)) := by
  apply materialized_membership_entailed symbolicKB 3 0 (.named 2)
  decide

-- Missing edges supply neither positive self evidence nor negative evidence.
def missingKB : KnowledgeBase :=
  [ .classAssertion 0 .top
  , .subClassOf (.hasSelf (.named 0)) (.named 0)
  , .subClassOf (.hasSelf (.inverse 0)) (.named 1)
  , .subClassOf (.compl (.hasSelf (.named 0))) (.named 2)
  ]

#guard !(materialize missingKB 2).score 0 (.named 0)
#guard !(materialize missingKB 2).score 0 (.named 1)
#guard !(materialize missingKB 2).score 0 (.named 2)

example : (materialize selfKB 5).score 0 (.named 1) = true := by
  apply materialized_membership_persists selfKB 2 5 (by decide) 0 (.named 1)
  decide

#print axioms eval_sound
#print axioms eval_monotone
#print axioms compilePremise_correct
#print axioms materialization_sound
#print axioms fixpoint_correct

end SelfRestrictionTest
