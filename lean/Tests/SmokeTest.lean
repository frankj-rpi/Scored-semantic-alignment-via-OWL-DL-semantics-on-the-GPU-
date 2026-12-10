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
