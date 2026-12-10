import AlignmentProofs.TensorKG.Compilation
import AlignmentProofs.TensorKG.Initialization
import AlignmentProofs.TensorKG.Iteration

namespace AlignmentProofs.TensorKG

open AlignmentProofs.OWL

/-!
# TensorKG Materialization

Initialize a reasoning state, compile the ontology
into target DAGs, and execute repeated reasoning
passes.

This defines bounded materialization independently
of the proofs establishing its correctness.
-/

-- One complete reasoning pass for a knowledge base.
def reasoningPass
    (K : KnowledgeBase)
    (s : State) : State :=
  executePass s (compile K)


-- Execute n reasoning passes starting from the
-- initialized state.
def materialize
    (K : KnowledgeBase)
    (n : Nat) : State :=
  run (reasoningPass K) n (initializeState K)

end AlignmentProofs.TensorKG
