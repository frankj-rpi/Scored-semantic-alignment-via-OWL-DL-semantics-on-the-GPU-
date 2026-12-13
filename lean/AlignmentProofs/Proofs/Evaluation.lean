import AlignmentProofs.OWL.Semantics
import AlignmentProofs.TensorKG.Evaluation
import AlignmentProofs.TensorKG.State
import AlignmentProofs.TensorKG.Expr

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

-- Every established score and relationship is
-- semantically valid in the given interpretation.
def StateSound (s : State) (I : Interpretation) : Prop :=
  (∀ a c, s.score a c = true →
    denotes I c (I.ind a)) ∧
  (∀ r a b, s.rel r a b = true →
    I.rel r (I.ind a) (I.ind b))

-- Computational expression evaluation establishes
-- membership in the corresponding OWL expression.
theorem eval_sound
    (s : State)
    (I : Interpretation)
    (hs : StateSound s I)
    (p : ComputeExpr)
    (a : IndividualId) :
    eval s p a = true →
    denotes I p.toOWL (I.ind a) := by
  induction p generalizing a with

  | atomic c =>
      exact hs.1 a c

  | inter p q ihp ihq =>
      intro h
      have h' :
          eval s p a = true ∧
          eval s q a = true := by
        simpa [eval] using h
      exact ⟨ihp a h'.1, ihq a h'.2⟩

  | union p q ihp ihq =>
      intro h
      have h' :
          eval s p a = true ∨
          eval s q a = true := by
        simpa [eval] using h
      cases h' with
      | inl hp => exact Or.inl (ihp a hp)
      | inr hq => exact Or.inr (ihq a hq)

  | existsRestriction r p ih =>
      intro h
      change s.individuals.any
        (fun b => s.rel r a b && eval s p b) = true at h
      obtain ⟨b, _, hb⟩ := List.any_eq_true.mp h
      have hb' :
          s.rel r a b = true ∧
          eval s p b = true := by
        simpa using hb
      exact ⟨I.ind b, hs.2 r a b hb'.1, ih b hb'.2⟩

  -- The witness denotes b, but the relation proof is oriented from b to a.
  -- This is exactly the denotation of the inverse role; the filler induction
  -- hypothesis is unchanged and permits arbitrary nested expressions.
  | existsInverseRestriction r p ih =>
      intro h
      change s.individuals.any
        (fun b => s.rel r b a && eval s p b) = true at h
      obtain ⟨b, _, hb⟩ := List.any_eq_true.mp h
      have hb' :
          s.rel r b a = true ∧
          eval s p b = true := by
        simpa using hb
      exact ⟨I.ind b, hs.2 r b a hb'.1, ih b hb'.2⟩
  -- Relationship soundness directly justifies a diagonal lookup. For the
  -- inverse role the semantic endpoints swap, but both are still I.ind a.
  | selfRestriction r =>
      exact hs.2 r a a
  | selfInverseRestriction r =>
      exact hs.2 r a a

end AlignmentProofs.Proofs