import AlignmentProofs.TensorKG.Initialization
import AlignmentProofs.Proofs.Evaluation

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

/-!
# Initialization Soundness

Every established membership and relationship in
the initial state is justified by an explicit
assertion in the original knowledge base.
-/

-- Every model of the original knowledge base
-- satisfies all established facts in the
-- initialized reasoning state.
theorem initialize_sound
    (K : KnowledgeBase)
    (I : Interpretation)
    (hI : Models I K) :
    StateSound (initializeState K) I := by

  constructor

  -- Established class memberships.
  · intro a c h

    change
      decide (Axiom.classAssertion a c ∈ K) = true
      at h

    have hm : Axiom.classAssertion a c ∈ K :=
      of_decide_eq_true h

    exact hI (.classAssertion a c) hm

  -- Established object property relationships.
  · intro r a b h

    change
      decide (Axiom.propertyAssertion r a b ∈ K) = true
      at h

    have hm : Axiom.propertyAssertion r a b ∈ K :=
      of_decide_eq_true h

    exact hI (.propertyAssertion r a b) hm

end AlignmentProofs.Proofs
