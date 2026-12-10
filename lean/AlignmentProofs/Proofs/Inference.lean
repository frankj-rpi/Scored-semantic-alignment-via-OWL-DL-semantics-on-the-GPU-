
import AlignmentProofs.Proofs.Evaluation
import AlignmentProofs.TensorKG.Inference

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

/-!
# TensorKG Inference Soundness

A target DAG is semantically valid when membership
in its translated computational expression implies
membership in its target OWL expression.
-/

-- Validity relative to a single interpretation.
def DAGValid
    (dag : TargetDAG)
    (I : Interpretation) : Prop :=
  satisfies I
    (.subClassOf dag.body.toOWL dag.target)


-- Validity relative to a knowledge base.
def DAGValidFor
    (dag : TargetDAG)
    (K : KnowledgeBase) : Prop :=
  Entails K
    (.subClassOf dag.body.toOWL dag.target)


-- Establishing a semantically valid membership
-- preserves state soundness.
theorem addMembership_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (a : IndividualId)
    (c : ClassExpr)
    (hc : denotes I c (I.ind a)) :
    StateSound (addMembership s a c) I := by
  constructor
  · intro b d h
    change
      (if b = a ∧ d = c then true
       else s.score b d) = true at h
    by_cases heq : b = a ∧ d = c
    · obtain ⟨rfl, rfl⟩ := heq
      exact hc
    · exact hs.1 b d (by simpa [heq] using h)
  · exact hs.2


-- Positive evaluation of a valid target DAG
-- establishes membership in its target.
theorem target_eval_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (dag : TargetDAG)
    (hd : DAGValid dag I)
    (a : IndividualId)
    (heval : eval s dag.body a = true) :
    denotes I dag.target (I.ind a) := by
  exact hd (I.ind a)
    (eval_sound s I hs dag.body a heval)


-- Executing a valid target DAG for one individual
-- preserves state soundness.
theorem executeAt_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (dag : TargetDAG)
    (hd : DAGValid dag I)
    (a : IndividualId) :
    StateSound (executeAt s dag a) I := by
  unfold executeAt
  split
  · rename_i heval
    apply addMembership_sound s I hs
    exact target_eval_sound s I hs dag hd a heval
  · exact hs


-- Executing a valid target DAG for all represented
-- individuals preserves state soundness.
theorem execute_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (dag : TargetDAG)
    (hd : DAGValid dag I) :
    StateSound (execute s dag) I := by
  constructor
  · intro a c h
    change
      (if c = dag.target ∧ a ∈ s.individuals then
        s.score a c || eval s dag.body a
       else
        s.score a c) = true at h

    by_cases heq : c = dag.target ∧ a ∈ s.individuals
    · have hor :
          s.score a c = true ∨
          eval s dag.body a = true := by
        simpa [heq] using h

      cases hor with
      | inl hold =>
          exact hs.1 a c hold
      | inr hnew =>
          rw [heq.1]
          exact target_eval_sound s I hs dag hd a hnew

    · exact hs.1 a c (by simpa [heq] using h)

  · exact hs.2


-- Executing any sequence of valid target DAGs
-- preserves state soundness.
theorem executePass_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (dags : List TargetDAG)
    (hd : ∀ dag ∈ dags, DAGValid dag I) :
    StateSound (executePass s dags) I := by
  induction dags generalizing s with
  | nil =>
      exact hs

  | cons dag rest ih =>
      have hdag : DAGValid dag I :=
        hd dag (by simp)

      have hrest : ∀ d ∈ rest, DAGValid d I := by
        intro d hm
        exact hd d (by simp [hm])

      have hs' :=
        execute_sound s I hs dag hdag

      change StateSound
        (executePass (execute s dag) rest) I

      exact ih (execute s dag) hs' hrest
      
end AlignmentProofs.Proofs