
import AlignmentProofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG
open AlignmentProofs.Proofs

/-!
# AlignmentProofs Smoke Tests

Tests for the abstract TensorKG materialization model
and its associated soundness proofs.
-/

/-! ## 1. Example reasoning state -/

-- Individuals: 0, 1, 2
-- Classes: A = 0, B = 1
-- Properties: r = 0
--
-- Established assertions:
--   A(1)
--   B(1)
--   B(2)
--   r(0, 1)

def exampleState : State where
  individuals := [0, 1, 2]
  cls := fun a c =>
    (a == 1 && c == 0) ||
    (a == 1 && c == 1) ||
    (a == 2 && c == 1)
  rel := fun r a b =>
    r == 0 && a == 0 && b == 1

def A : ClassExpr := .named 0
def B : ClassExpr := .named 1


/-! ## 2. Named class evaluation -/

#guard eval exampleState A 1 == true
#guard eval exampleState A 2 == false
#guard eval exampleState B 2 == true


/-! ## 3. Top and bottom -/

#guard eval exampleState .top 0 == true
#guard eval exampleState .bottom 0 == false


/-! ## 4. Intersection -/

-- Individual 1 belongs to both A and B.
#guard eval exampleState (.inter A B) 1 == true

-- Individual 2 only has established membership in B.
#guard eval exampleState (.inter A B) 2 == false


/-! ## 5. Union -/

#guard eval exampleState (.union A B) 1 == true
#guard eval exampleState (.union A B) 2 == true
#guard eval exampleState (.union A B) 0 == false


/-! ## 6. Existential restrictions -/

-- Individual 0 has an r-successor belonging to A.
#guard eval exampleState (.some 0 A) 0 == true

-- Individual 2 has no established r-successor.
#guard eval exampleState (.some 0 A) 2 == false

-- Nested class expression.
#guard eval exampleState
  (.some 0 (.inter A B)) 0 == true

-- Nested existential without an established witness.
#guard eval exampleState
  (.some 0 (.some 0 A)) 0 == false


/-! ## 7. Conservative handling of unsupported expressions -/

-- These expressions currently return false because
-- positive membership has not been established.
--
-- This does NOT establish logical nonmembership.

#guard eval exampleState (.compl A) 0 == false
#guard eval exampleState (.all 0 A) 0 == false


/-! ## 8. State updates -/

def updatedState : State :=
  addMembership exampleState 0 0

-- The new membership has been established.
#guard eval updatedState A 0 == true

-- The original state remains unchanged.
#guard eval exampleState A 0 == false

-- Existing memberships are preserved.
#guard eval updatedState A 1 == true
#guard eval updatedState B 2 == true

-- Unrelated memberships remain unchanged.
#guard eval updatedState A 2 == false

-- Existing relationships are preserved.
#guard updatedState.rel 0 0 1 == true

-- The represented individuals remain unchanged.
#guard updatedState.individuals == [0, 1, 2]


/-! ## 9. Theorem availability -/

-- Interpretation-relative soundness.
#check StateSound
#check eval_sound
#check addMembership_sound
#check subclass_inference_sound

-- Generic iteration.
#check run_preserves

-- Knowledge-base-relative soundness.
#check SoundFor
#check membership_entailed
#check relationship_entailed
#check evaluation_entailed
#check step_preserves_soundness
#check iteration_sound


/-! ## 10. Proof dependency inspection -/

#print axioms eval_sound
#print axioms addMembership_sound
#print axioms subclass_inference_sound
#print axioms run_preserves
#print axioms membership_entailed
#print axioms relationship_entailed
#print axioms evaluation_entailed
#print axioms step_preserves_soundness
#print axioms iteration_sound
