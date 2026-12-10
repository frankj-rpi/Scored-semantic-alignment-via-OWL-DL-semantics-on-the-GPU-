import AlignmentProofs.TensorKG.Materialization

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

/-!
# Finite Materialization Domain

Although the abstract score function has an
infinite domain, only finitely many of its
entries can change during materialization.
-/

-- All expressions targeted by the compiled DAGs.
def targetExpressions
    (K : KnowledgeBase) : List ClassExpr :=
  ((compile K).map
    (fun dag => dag.target)).eraseDups


-- Every score entry that may be modified during
-- materialization.
def mutableEntries
    (K : KnowledgeBase) :
    List (IndividualId × ClassExpr) :=
  (collectIndividuals K).flatMap
    (fun a =>
      (targetExpressions K).map
        (fun c => (a, c)))


-- Count established scores in the finite
-- mutable region.
def establishedCount
    (K : KnowledgeBase)
    (s : State) : Nat :=
  ((mutableEntries K).filter
    (fun entry =>
      s.score entry.1 entry.2)).length


-- Upper bound on the number of mutable entries.
def materializationBound
    (K : KnowledgeBase) : Nat :=
  (mutableEntries K).length

-- Materialize using the proven finite iteration
-- bound, accounting for initially established
-- mutable entries.
--
-- This is a reference definition of converged
-- materialization, not an efficient scheduling
-- strategy.
def materializeToFixpoint
    (K : KnowledgeBase) : State :=

  materialize K
    (materializationBound K -
      establishedCount K (initializeState K))


end AlignmentProofs.TensorKG
