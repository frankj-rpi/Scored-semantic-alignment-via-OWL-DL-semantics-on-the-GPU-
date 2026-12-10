import AlignmentProofs.Proofs.Inference
import AlignmentProofs.Proofs.Iteration

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

/-!
# Materialization Soundness

This module connects interpretation-relative soundness
of TensorKG states and inference operations to semantic
entailment with respect to an OWL knowledge base.

Admissibility and consistency-preserving non-deductive
inference are currently outside the scope of this module.
-/

-- A state is sound with respect to a knowledge base
-- if it is sound in every model of that knowledge base.
def SoundFor (s : State) (K : KnowledgeBase) : Prop :=
  ∀ I : Interpretation, Models I K → StateSound s I


-- Every established named-class membership in a
-- sound state is entailed by the knowledge base.
theorem membership_entailed
    (K : KnowledgeBase)
    (s : State)
    (hs : SoundFor s K)
    (a : IndividualId)
    (c : ClassId)
    (hc : s.cls a c = true) :
    Entails K (.classAssertion a (.named c)) := by
  intro I hI
  exact (hs I hI).1 a c hc


-- Every established object property assertion in a
-- sound state is entailed by the knowledge base.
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


-- Positive evaluation of an arbitrary class expression
-- in a sound state establishes semantic entailment.
theorem evaluation_entailed
    (K : KnowledgeBase)
    (s : State)
    (hs : SoundFor s K)
    (c : ClassExpr)
    (a : IndividualId)
    (heval : eval s c a = true) :
    Entails K (.classAssertion a c) := by
  intro I hI
  exact eval_sound s I (hs I hI) c a heval


-- An inference operation that preserves state soundness
-- in every model of K also preserves SoundFor.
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


-- Any finite number of sound inference steps preserves
-- soundness with respect to the original knowledge base.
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
  apply run_preserves (fun t => SoundFor t K) step
  · intro t ht
    exact step_preserves_soundness K step hstep t ht
  · exact hs

end AlignmentProofs.Proofs
