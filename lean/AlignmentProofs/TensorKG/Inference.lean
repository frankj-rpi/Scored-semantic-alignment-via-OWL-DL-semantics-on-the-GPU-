
import AlignmentProofs.TensorKG.Evaluation

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

/-!
# TensorKG Inference

A target DAG computes additional established membership
information for a particular OWL class expression.

All score updates are inflationary: established
memberships are never removed.
-/

-- A computational expression associated with the
-- score column that it is responsible for updating.
structure TargetDAG where
  target : ClassExpr
  body : ComputeExpr
  deriving Repr, DecidableEq


-- Establish membership in an arbitrary OWL expression.
-- All unrelated scores and relationships are preserved.
def addMembership
    (s : State)
    (a : IndividualId)
    (c : ClassExpr) : State :=
  { s with
    score := fun b d =>
      if b = a ∧ d = c then true
      else s.score b d
  }


-- Execute a target DAG for a single individual.
def executeAt
    (s : State)
    (dag : TargetDAG)
    (a : IndividualId) : State :=
  if eval s dag.body a then
    addMembership s a dag.target
  else
    s


-- Execute a target DAG for every represented individual.
--
-- All evaluations read from the original state s.
-- The resulting target column is updated by Boolean OR.
def execute
    (s : State)
    (dag : TargetDAG) : State :=
  { s with
    score := fun a c =>
      if c = dag.target ∧ a ∈ s.individuals then
        s.score a c || eval s dag.body a
      else
        s.score a c
  }


-- Execute a sequence of target DAGs.
--
-- Each DAG reads the state produced by its predecessors.
def executePass
    (s : State)
    (dags : List TargetDAG) : State :=
  dags.foldl execute s

end AlignmentProofs.TensorKG
