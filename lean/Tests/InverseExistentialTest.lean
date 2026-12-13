import AlignmentProofs

set_option autoImplicit false

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG
open AlignmentProofs.Proofs

/-!
Inverse existential regression tests. Asymmetric edges distinguish incoming
from outgoing traversal; the filler belongs to the witness, not the target.
-/
namespace InverseExistentialTest

def A : ClassExpr := .named 0
def B : ClassExpr := .named 1
def C : ClassExpr := .named 2

def incomingKB : KnowledgeBase :=
  [ .classAssertion 0 A
  , .propertyAssertion 0 0 1
  , .subClassOf (.some (.inverse 0) A) B
  ]

#guard (materialize incomingKB 2).score 1 B
#guard !(materialize incomingKB 2).score 0 B
#guard !(materialize incomingKB 2).rel 0 1 0

example : Entails incomingKB (.classAssertion 1 B) := by
  apply materialized_membership_entailed incomingKB 2 1 B
  decide

example : Entails incomingKB (.classAssertion 1 B) := by
  apply fixpoint_membership_entailed incomingKB 1 B
  decide

-- An outgoing edge and a filler at the destination do not justify an
-- incoming existential. Nor does a filler at the target replace the witness.
def wrongDirectionKB : KnowledgeBase :=
  [ .classAssertion 1 A
  , .propertyAssertion 0 0 1
  , .subClassOf (.some (.inverse 0) A) B
  ]

#guard !(materialize wrongDirectionKB 2).score 0 B
#guard !(materialize wrongDirectionKB 2).score 1 B

-- Arbitrary SROIQ fillers remain valid inputs, including those established
-- only symbolically. Here inverse traversal is nested inside forward traversal.
def filler : ClassExpr := .minCard 2 (.inverse 1) (.oneOf [0, 1])
def nestedKB : KnowledgeBase :=
  [ .classAssertion 0 filler
  , .propertyAssertion 0 0 1
  , .propertyAssertion 1 2 1
  , .subClassOf (.some (.named 1) (.some (.inverse 0) filler)) C
  ]

#guard (materialize nestedKB 2).score 2 C
example : Entails nestedKB (.classAssertion 2 C) := by
  apply materialized_membership_entailed nestedKB 2 2 C
  decide

-- The seed branch remains necessary: an existential may be entailed without
-- any represented witness or stored edge. Evaluation must not invent either.
def symbolicKB : KnowledgeBase :=
  [ .classAssertion 0 A
  , .subClassOf A (.some (.inverse 0) B)
  , .subClassOf (.some (.inverse 0) B) C
  ]

#guard (materialize symbolicKB 3).score 0 C
#guard !(materialize symbolicKB 3).rel 0 0 0
#guard (materialize symbolicKB 3).individuals.length == 1

example : Entails symbolicKB (.classAssertion 0 C) := by
  apply materialized_membership_entailed symbolicKB 3 0 C
  decide

-- A later pass can consume newly established filler membership. This also
-- exercises persistence and convergence with the new computational constructor.
def delayedKB : KnowledgeBase :=
  [ .classAssertion 0 A
  , .propertyAssertion 0 0 1
  , .subClassOf (.some (.inverse 0) B) C
  , .subClassOf A B
  ]

#guard !(materialize delayedKB 1).score 1 C
#guard (materialize delayedKB 2).score 1 C
example : (materialize delayedKB 5).score 1 C = true := by
  apply materialized_membership_persists delayedKB 2 5 (by decide) 1 C
  decide

example : reasoningPass delayedKB (materializeToFixpoint delayedKB) =
    materializeToFixpoint delayedKB := fixpoint_is_fixed delayedKB

#print axioms eval_sound
#print axioms eval_monotone
#print axioms compilePremise_correct
#print axioms materialization_sound
#print axioms fixpoint_correct

end InverseExistentialTest
