import AlignmentProofs

set_option autoImplicit false

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG
open AlignmentProofs.Proofs

/-!
# TensorKG End-to-End Smoke Tests
-/

def A : ClassExpr := .named 0
def B : ClassExpr := .named 1
def C : ClassExpr := .named 2
def D : ClassExpr := .named 3

def r : PropertyId := 0

def alice : IndividualId := 0
def bob : IndividualId := 1


/-! ## 1. Initialization -/

def initializationKB : KnowledgeBase :=
  [ .classAssertion alice A
  , .classAssertion bob (.compl B)
  , .propertyAssertion r alice bob
  ]

def initialState := initializeState initializationKB

#guard initialState.score alice A == true
#guard initialState.score alice B == false

#guard initialState.score bob (.compl B) == true
#guard initialState.score bob B == false

#guard initialState.rel r alice bob == true
#guard initialState.rel r bob alice == false

#guard initialState.individuals.contains alice
#guard initialState.individuals.contains bob
#guard initialState.individuals.length == 2


/-! ## 2. Subclass chains -/

def chainKB : KnowledgeBase :=
  [ .classAssertion alice A
  , .subClassOf A B
  , .subClassOf B C
  , .subClassOf C D
  ]

#guard (materialize chainKB 0).score alice A
#guard !(materialize chainKB 0).score alice D

#guard (materialize chainKB 4).score alice B
#guard (materialize chainKB 4).score alice C
#guard (materialize chainKB 4).score alice D


/-! ## 3. LHS intersections -/

def lhsIntersectionKB : KnowledgeBase :=
  [ .classAssertion alice A
  , .classAssertion alice B
  , .classAssertion bob A
  , .subClassOf (.inter A B) C
  ]

#guard (materialize lhsIntersectionKB 4).score alice C
#guard !(materialize lhsIntersectionKB 4).score bob C


/-! ## 4. RHS intersections -/

def rhsIntersectionKB : KnowledgeBase :=
  [ .classAssertion alice A
  , .subClassOf A (.inter B C)
  ]

#guard (materialize rhsIntersectionKB 4).score alice B
#guard (materialize rhsIntersectionKB 4).score alice C


/-! ## 5. Contraposition -/

def negativeKB : KnowledgeBase :=
  [ .classAssertion alice (.compl C)
  , .subClassOf A B
  , .subClassOf B C
  ]

#guard (materialize negativeKB 4).score alice (.compl B)
#guard (materialize negativeKB 4).score alice (.compl A)

-- Negative information must not establish
-- the corresponding positive membership.
#guard !(materialize negativeKB 4).score alice A


/-! ## 6. Negative intersections -/

def negativeIntersectionKB : KnowledgeBase :=
  [ .classAssertion alice (.compl C)
  , .subClassOf (.inter A B) C
  ]

def negativeIntersectionState :=
  materialize negativeIntersectionKB 4

-- The conjunction is established to be false.
#guard negativeIntersectionState.score
  alice (.compl (.inter A B))

-- Neither individual conjunct can be selected
-- as false without further evidence.
#guard !negativeIntersectionState.score alice (.compl A)
#guard !negativeIntersectionState.score alice (.compl B)


/-! ## 7. Existential reasoning with graph witnesses -/

def witnessKB : KnowledgeBase :=
  [ .classAssertion bob B
  , .propertyAssertion r alice bob
  , .subClassOf (.some r B) C
  ]

#guard (materialize witnessKB 4).score alice C
#guard !(materialize witnessKB 4).score bob C


/-! ## 8. Witness-free existential reasoning -/

def symbolicExistentialKB : KnowledgeBase :=
  [ .classAssertion alice A
  , .subClassOf A (.some r B)
  , .subClassOf (.some r B) C
  ]

def symbolicExistentialState :=
  materialize symbolicExistentialKB 4

-- The existential fact is established symbolically.
#guard symbolicExistentialState.score alice (.some r B)

-- Downstream reasoning consumes that symbolic fact.
#guard symbolicExistentialState.score alice C

-- No explicit relationship is invented.
#guard !symbolicExistentialState.rel r alice alice
#guard !symbolicExistentialState.rel r alice bob

-- No new represented individual is introduced.
#guard symbolicExistentialState.individuals.length == 1

example :
    Entails symbolicExistentialKB
      (.classAssertion alice C) := by

  apply materialized_membership_entailed
    symbolicExistentialKB 4 alice C

  decide



/-! ## 9. Contradiction detection -/

def inconsistentKB : KnowledgeBase :=
  [ .classAssertion alice A
  , .classAssertion alice (.compl B)
  , .subClassOf A B
  ]

def inconsistentState :=
  materialize inconsistentKB 4

#guard inconsistentState.score alice B
#guard inconsistentState.score alice (.compl B)

-- Prove that the detected contradiction establishes
-- inconsistency of the original knowledge base.
example : ¬ Consistent inconsistentKB := by

  apply materialized_contradiction_implies_inconsistent
    inconsistentKB 4 alice B

  · decide
  · decide



/-! ## 10. End-to-end theorem availability -/

#check initialize_sound
#check compile_sound
#check executePass_sound
#check reasoningPass_sound
#check materialization_sound

#check materialized_membership_entailed
#check materialized_relationship_entailed
#check materialized_evaluation_entailed

#check materialized_contradiction_implies_inconsistent


/-! ## 11. End-to-end proof dependency inspection -/

#print axioms initialize_sound
#print axioms compile_sound
#print axioms reasoningPass_sound
#print axioms materialization_sound

#print axioms materialized_membership_entailed
#print axioms materialized_relationship_entailed
#print axioms materialized_evaluation_entailed

#print axioms materialized_contradiction_implies_inconsistent


/-! ## 12. Monotonicity and inflationarity -/

#check StateLE
#check StateInflationary
#check StateMonotone

#check stateLE_refl
#check stateLE_trans
#check stateLE_antisymm

#check eval_monotone

#check execute_inflationary
#check execute_monotone

#check executePass_inflationary
#check executePass_monotone

#check reasoningPass_inflationary
#check reasoningPass_monotone

#check materialization_inflationary
#check materialization_increasing
#check materialized_membership_persists


/-! ## 13. Concrete persistence proofs -/

-- An established positive membership persists
-- through subsequent reasoning passes.
example :
    (materialize chainKB 10).score alice D = true := by

  apply materialized_membership_persists
    chainKB 4 10 (by decide) alice D

  decide


-- Established negative information also persists.
example :
    (materialize negativeKB 10).score
      alice (.compl A) = true := by

  apply materialized_membership_persists
    negativeKB 4 10 (by decide) alice (.compl A)

  decide


/-! ## 14. Proof dependency inspection -/

#print axioms stateLE_antisymm
#print axioms eval_monotone

#print axioms execute_inflationary
#print axioms execute_monotone

#print axioms reasoningPass_inflationary
#print axioms reasoningPass_monotone

#print axioms materialization_increasing
#print axioms materialized_membership_persists


/-! ## 15. Finite materialization bounds -/

-- The mutable region contains every compiled
-- target expression paired with every
-- represented individual.
#eval targetExpressions chainKB
#eval mutableEntries chainKB
#eval materializationBound chainKB

#eval establishedCount chainKB
  (initializeState chainKB)

#eval establishedCount chainKB
  (materializeToFixpoint chainKB)


/-! ## 16. Converged materialization -/

-- Positive subclass reasoning.
#guard (materializeToFixpoint chainKB).score alice D

-- Negative reasoning.
#guard (materializeToFixpoint negativeKB).score
  alice (.compl A)

-- LHS intersections.
#guard (materializeToFixpoint lhsIntersectionKB).score
  alice C

#guard !(materializeToFixpoint lhsIntersectionKB).score
  bob C

-- Existential reasoning with represented witnesses.
#guard (materializeToFixpoint witnessKB).score alice C

-- Symbolic existential reasoning.
#guard (materializeToFixpoint symbolicExistentialKB).score
  alice (.some r B)

#guard (materializeToFixpoint symbolicExistentialKB).score
  alice C

-- Contradiction detection.
#guard (materializeToFixpoint inconsistentKB).score
  alice B

#guard (materializeToFixpoint inconsistentKB).score
  alice (.compl B)


/-! ## 17. Edge cases -/

-- An empty KB has no mutable entries.
#guard materializationBound [] == 0

#guard (materializeToFixpoint []).individuals.isEmpty

-- A KB without subclass axioms requires no
-- reasoning passes.
#guard materializationBound initializationKB == 0

#guard (materializeToFixpoint initializationKB).score
  alice A

-- Cyclic subclass dependencies still terminate.
def cyclicKB : KnowledgeBase :=
  [ .classAssertion alice A
  , .subClassOf A B
  , .subClassOf B C
  , .subClassOf C A
  ]

#guard (materializeToFixpoint cyclicKB).score alice A
#guard (materializeToFixpoint cyclicKB).score alice B
#guard (materializeToFixpoint cyclicKB).score alice C


/-! ## 18. Concrete formal guarantees -/

-- The cyclic ontology reaches a fixpoint.
example :
    reasoningPass cyclicKB
      (materializeToFixpoint cyclicKB) =
    materializeToFixpoint cyclicKB := by

  exact fixpoint_is_fixed cyclicKB


-- The converged result entails the expected
-- subclass consequence.
example :
    Entails chainKB (.classAssertion alice D) := by

  apply fixpoint_membership_entailed
    chainKB alice D

  decide


-- Symbolic existential reasoning remains sound
-- at convergence.
example :
    Entails symbolicExistentialKB
      (.classAssertion alice C) := by

  apply fixpoint_membership_entailed
    symbolicExistentialKB alice C

  decide


-- Contradiction detection at convergence
-- establishes inconsistency.
example : ¬ Consistent inconsistentKB := by

  apply fixpoint_contradiction_implies_inconsistent
    inconsistentKB alice B

  · decide
  · decide


/-! ## 19. Final theorem inspection -/

#check reasoningPass_preserves_outside_mutable
#check establishedCount_bounded
#check establishedCount_monotone
#check reasoningPass_strict_progress

#check materialization_terminates
#check materialization_terminates_tight
#check materialization_least_fixpoint

#check fixpoint_sound
#check fixpoint_is_fixed
#check fixpoint_is_least
#check fixpoint_correct

#check early_termination_correct


/-! ## 20. Final proof dependency inspection -/

#print axioms reasoningPass_strict_progress

#print axioms materialization_terminates
#print axioms materialization_terminates_tight
#print axioms materialization_least_fixpoint

#print axioms fixpoint_sound
#print axioms fixpoint_membership_entailed
#print axioms fixpoint_contradiction_implies_inconsistent
#print axioms fixpoint_correct

#print axioms early_termination_correct
