
import AlignmentProofs.OWL.Semantics
import AlignmentProofs.TensorKG.Evaluation

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

-- All positive information in the state is valid
-- in the given interpretation.
def StateSound (s : State) (I : Interpretation) : Prop :=
  (∀ a c, s.cls a c = true →
    I.cls c (I.ind a)) ∧
  (∀ r a b, s.rel r a b = true →
    I.rel r (I.ind a) (I.ind b))

-- Expression evaluation is a sound under-approximation
-- of the model-theoretic interpretation.
theorem eval_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (c : ClassExpr)
    (a : IndividualId) :
    eval s c a = true →
    denotes I c (I.ind a) := by
  induction c generalizing a with
  | named c =>
      exact hs.1 a c

  | top =>
      intro _
      trivial

  | bottom =>
      simp [eval]

  | inter c d ihc ihd =>
      intro h
      have h' :
          eval s c a = true ∧
          eval s d a = true := by
        simpa [eval] using h
      exact ⟨ihc a h'.1, ihd a h'.2⟩

  | union c d ihc ihd =>
      intro h
      have h' :
          eval s c a = true ∨
          eval s d a = true := by
        simpa [eval] using h
      cases h' with
      | inl hc => exact Or.inl (ihc a hc)
      | inr hd => exact Or.inr (ihd a hd)

  | some r c ih =>
      intro h
      change s.individuals.any
        (fun b => s.rel r a b && eval s c b) = true at h
      obtain ⟨b, _, hb⟩ := List.any_eq_true.mp h
      have hb' :
          s.rel r a b = true ∧
          eval s c b = true := by
        simpa using hb
      exact ⟨I.ind b, hs.2 r a b hb'.1, ih b hb'.2⟩

  | compl c ih =>
      simp [eval]

  | all r c ih =>
      simp [eval]

end AlignmentProofs.Proofs
