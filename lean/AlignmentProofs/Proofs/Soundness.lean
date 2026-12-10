import AlignmentProofs.Proofs.Compilation
import AlignmentProofs.Proofs.Initialization
import AlignmentProofs.Proofs.Iteration
import AlignmentProofs.TensorKG.Materialization

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

/-!
# TensorKG Materialization Soundness

The materialization algorithm produces only
semantically entailed memberships and relationships.

Soundness is established relative to every model
of the original knowledge base.
-/

/-! ## 1. Knowledge-base-relative soundness -/

-- A state is sound for a KB if every established
-- fact is satisfied by every model of that KB.
def SoundFor
    (s : State)
    (K : KnowledgeBase) : Prop :=
  ∀ I : Interpretation, Models I K → StateSound s I


/-! ## 2. Entailment of established information -/

-- Every established expression membership
-- is entailed by the original KB.
theorem membership_entailed
    (K : KnowledgeBase)
    (s : State)
    (hs : SoundFor s K)
    (a : IndividualId)
    (c : ClassExpr)
    (hc : s.score a c = true) :
    Entails K (.classAssertion a c) := by
  intro I hI
  exact (hs I hI).1 a c hc


-- Every established relationship is entailed
-- by the original KB.
theorem relationship_entailed
    (K : KnowledgeBase)
    (s : State)
    (hs : SoundFor s K)
    (r : PropertyId)
    (a b : IndividualId)
    (hr : s.rel r a b = true) :
    Entails K (.propertyAssertion r a b) := by
  intro I hI
  exact (hs I hI).2 r a b hr


-- Positive evaluation of a computational expression
-- establishes membership in its OWL translation.
theorem evaluation_entailed
    (K : KnowledgeBase)
    (s : State)
    (hs : SoundFor s K)
    (p : ComputeExpr)
    (a : IndividualId)
    (heval : eval s p a = true) :
    Entails K (.classAssertion a p.toOWL) := by
  intro I hI
  exact eval_sound s I (hs I hI) p a heval


/-! ## 3. Initialization -/

-- Initialization produces a state that is sound
-- relative to the original knowledge base.
theorem initialize_soundFor
    (K : KnowledgeBase) :
    SoundFor (initializeState K) K := by
  intro I hI
  exact initialize_sound K I hI


/-! ## 4. Reasoning pass soundness -/

-- Every target DAG generated from the KB is valid
-- in every model of that KB.
theorem compiledDAGs_valid
    (K : KnowledgeBase)
    (I : Interpretation)
    (hI : Models I K) :
    ∀ dag ∈ compile K, DAGValid dag I := by
  intro dag hd
  exact compile_sound K dag hd I hI


-- A complete reasoning pass preserves soundness
-- relative to any model of the original KB.
theorem reasoningPass_sound
    (K : KnowledgeBase)
    (s : State)
    (I : Interpretation)
    (hI : Models I K)
    (hs : StateSound s I) :
    StateSound (reasoningPass K s) I := by

  unfold reasoningPass

  exact executePass_sound
    s I hs (compile K)
    (compiledDAGs_valid K I hI)


-- A complete reasoning pass preserves soundness
-- relative to the original KB.
theorem reasoningPass_soundFor
    (K : KnowledgeBase)
    (s : State)
    (hs : SoundFor s K) :
    SoundFor (reasoningPass K s) K := by
  intro I hI
  exact reasoningPass_sound K s I hI (hs I hI)


/-! ## 5. Generic soundness preservation -/

-- Any transformation that preserves soundness
-- relative to individual models also preserves
-- soundness relative to the knowledge base.
theorem step_preserves_soundness
    (K : KnowledgeBase)
    (step : State → State)
    (hstep : ∀ (I : Interpretation) (s : State),
      Models I K →
      StateSound s I →
      StateSound (step s) I)
    (s : State)
    (hs : SoundFor s K) :
    SoundFor (step s) K := by
  intro I hI
  exact hstep I s hI (hs I hI)


-- Repeated application of a sound transformation
-- preserves soundness.
theorem iteration_sound
    (K : KnowledgeBase)
    (step : State → State)
    (hstep : ∀ (I : Interpretation) (s : State),
      Models I K →
      StateSound s I →
      StateSound (step s) I)
    (s : State)
    (hs : SoundFor s K)
    (n : Nat) :
    SoundFor (run step n s) K := by

  apply run_preserves
    (fun t => SoundFor t K) step

  · intro t ht
    exact step_preserves_soundness
      K step hstep t ht

  · exact hs


/-! ## 6. End-to-end materialization soundness -/

-- MAIN THEOREM:
--
-- For any knowledge base and any finite number
-- of reasoning passes, the resulting reasoning
-- state is sound relative to the original KB.
--
-- No assumptions about initialization or compiler
-- validity are required: both have been proven.
theorem materialization_sound
    (K : KnowledgeBase)
    (n : Nat) :
    SoundFor (materialize K n) K := by

  unfold materialize

  exact run_preserves
    (fun s => SoundFor s K)
    (reasoningPass K)
    (reasoningPass_soundFor K)
    (initializeState K)
    (initialize_soundFor K)
    n


/-! ## 7. Observable materialization guarantees -/

-- Every expression membership established by
-- materialization is entailed by the original KB.
theorem materialized_membership_entailed
    (K : KnowledgeBase)
    (n : Nat)
    (a : IndividualId)
    (c : ClassExpr)
    (h : (materialize K n).score a c = true) :
    Entails K (.classAssertion a c) := by

  exact membership_entailed
    K
    (materialize K n)
    (materialization_sound K n)
    a c h


-- Every relationship established in the
-- materialized state is entailed by the original KB.
theorem materialized_relationship_entailed
    (K : KnowledgeBase)
    (n : Nat)
    (r : PropertyId)
    (a b : IndividualId)
    (h : (materialize K n).rel r a b = true) :
    Entails K (.propertyAssertion r a b) := by

  exact relationship_entailed
    K
    (materialize K n)
    (materialization_sound K n)
    r a b h


-- Every positively evaluated computational
-- expression after materialization is entailed.
theorem materialized_evaluation_entailed
    (K : KnowledgeBase)
    (n : Nat)
    (p : ComputeExpr)
    (a : IndividualId)
    (h : eval (materialize K n) p a = true) :
    Entails K (.classAssertion a p.toOWL) := by

  exact evaluation_entailed
    K
    (materialize K n)
    (materialization_sound K n)
    p a h


/-! ## 8. Soundness of contradiction detection -/

-- A sound state containing established membership
-- in both an expression and its complement
-- demonstrates inconsistency of the original KB.
theorem contradiction_implies_inconsistent
    (K : KnowledgeBase)
    (s : State)
    (hs : SoundFor s K)
    (a : IndividualId)
    (c : ClassExpr)
    (hp : s.score a c = true)
    (hn : s.score a (.compl c) = true) :
    ¬ Consistent K := by

  intro hc

  obtain ⟨I, hI⟩ := hc

  have hsI := hs I hI

  exact (hsI.1 a (.compl c) hn)
    (hsI.1 a c hp)


-- A contradiction detected after any number
-- of reasoning passes establishes inconsistency
-- of the original knowledge base.
theorem materialized_contradiction_implies_inconsistent
    (K : KnowledgeBase)
    (n : Nat)
    (a : IndividualId)
    (c : ClassExpr)
    (hp : (materialize K n).score a c = true)
    (hn : (materialize K n).score a (.compl c) = true) :
    ¬ Consistent K := by

  exact contradiction_implies_inconsistent
    K
    (materialize K n)
    (materialization_sound K n)
    a c hp hn

end AlignmentProofs.Proofs
