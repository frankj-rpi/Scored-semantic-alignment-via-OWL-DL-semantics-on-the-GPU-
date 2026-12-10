import AlignmentProofs.Proofs.Evaluation
import AlignmentProofs.TensorKG.Inference

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

-- Adding a semantically justified membership
-- preserves the soundness invariant.
theorem addMembership_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (a : IndividualId)
    (c : ClassId)
    (hc : I.cls c (I.ind a)) :
    StateSound (addMembership s a c) I := by
  constructor
  · intro b d h
    change
      (if b = a ∧ d = c then true
       else s.cls b d) = true at h
    by_cases heq : b = a ∧ d = c
    · obtain ⟨rfl, rfl⟩ := heq
      exact hc
    · exact hs.1 b d (by simpa [heq] using h)
  · exact hs.2

-- Inference using a subclass axiom C ⊑ A,
-- where A is a named class.
theorem subclass_inference_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (a : IndividualId)
    (c : ClassExpr)
    (d : ClassId)
    (hax : satisfies I (.subClassOf c (.named d)))
    (heval : eval s c a = true) :
    StateSound (addMembership s a d) I := by
  apply addMembership_sound s I hs a d
  exact hax (I.ind a) (eval_sound s I hs c a heval)

end AlignmentProofs.Proofs
