
import AlignmentProofs.TensorKG.Inference

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

/-!
# TensorKG Compilation

Compilation proceeds in three stages:

1. Normalize OWL subclass axioms into implications.
2. Generate additional implications by contraposition.
3. Compile implications into computational target DAGs.
-/

/-! ## 1. Intermediate representation -/

-- A logical implication between OWL class expressions.
structure Implication where
  premise : ClassExpr
  conclusion : ClassExpr
  deriving Repr, DecidableEq

-- Interpret an implication as an OWL subclass axiom.
def Implication.toAxiom (i : Implication) : Axiom :=
  .subClassOf i.premise i.conclusion


/-! ## 2. Structural normalization -/

-- Recursively decompose intersections on the RHS.
--
-- A ⊑ B ⊓ C becomes:
--   A ⊑ B
--   A ⊑ C
--
-- Other conclusions remain intact, including
-- existential restrictions and complements.
def normalizeRHS
    (premise : ClassExpr) :
    ClassExpr → List Implication
  | .inter c d =>
      normalizeRHS premise c ++
      normalizeRHS premise d
  | conclusion =>
      [{ premise := premise
         conclusion := conclusion }]


-- Extract normalized implications from an OWL axiom.
--
-- ABox assertions are handled during initialization,
-- rather than compilation of target DAGs.
def normalizeAxiom : Axiom → List Implication
  | .subClassOf c d => normalizeRHS c d
  | .classAssertion _ _ => []
  | .propertyAssertion _ _ _ => []


/-! ## 3. Signed dependencies -/

-- Construct the contrapositive of an implication.
--
-- C ⊑ D becomes ¬D ⊑ ¬C.
--
-- Complement expressions are symbolic score columns,
-- not computational Boolean negations.
def Implication.contrapositive
    (i : Implication) : Implication :=
  { premise := .compl i.conclusion
    conclusion := .compl i.premise }


-- Retain the original implication and its
-- contrapositive.
def signedImplications
    (i : Implication) : List Implication :=
  [i, i.contrapositive]


/-! ## 4. Computational expression construction -/

-- Compile an OWL expression into sufficient
-- computational conditions for its membership.
--
-- For structurally evaluable expressions, combine
-- explicitly established membership with membership
-- established by evaluating their structure.
--
-- Other expressions are read directly from their
-- corresponding score columns. Top/bottom-role existentials,
-- nominals, top/bottom-role self and cardinality restrictions remain symbolic reads.
-- No counting, equality reasoning, or closed-world negation is added.
def compilePremise : ClassExpr → ComputeExpr
  | .inter c d =>
      .union
        (.atomic (.inter c d))
        (.inter
          (compilePremise c)
          (compilePremise d))

  | .union c d =>
      .union
        (.atomic (.union c d))
        (.union
          (compilePremise c)
          (compilePremise d))

  | .some (.named r) c =>
      .union
        (.atomic (.some r c))
        (.existsRestriction r (compilePremise c))

  -- Preserve symbolic membership as well as evidence from incoming edges.
  | .some (.inverse r) c =>
      .union
        (.atomic (.some (.inverse r) c))
        (.existsInverseRestriction r (compilePremise c))

  -- A self fact can be established symbolically even when no diagonal
  -- edge is stored. Retain that seed alongside the structural edge test.
  | .hasSelf (.named r) =>
      .union (.atomic (.hasSelf (.named r))) (.selfRestriction r)
  | .hasSelf (.inverse r) =>
      .union (.atomic (.hasSelf (.inverse r))) (.selfInverseRestriction r)

  | c =>
      .atomic c


-- Compile an implication into a target DAG.
--
-- The target's existing score is retained as
-- a seed branch of the root union.
def compileImplication
    (i : Implication) : TargetDAG :=
  { target := i.conclusion
    body := .union
      (.atomic i.conclusion)
      (compilePremise i.premise) }


/-! ## 5. Complete compilation pipeline -/

-- Compile a single OWL axiom.
def compileAxiom (ax : Axiom) : List TargetDAG :=
  ((normalizeAxiom ax).flatMap signedImplications).map
    compileImplication


-- Compile all supported implications in a KB.
def compile (K : KnowledgeBase) : List TargetDAG :=
  K.flatMap compileAxiom

-- Combine the bodies of two target DAGs.
-- Soundness requires that their targets agree.
def mergeDAGs (p q : TargetDAG) : TargetDAG :=
  { target := p.target
    body := .union p.body q.body }

end AlignmentProofs.TensorKG
