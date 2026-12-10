import AlignmentProofs.TensorKG.Iteration

namespace AlignmentProofs.Proofs

open AlignmentProofs.TensorKG

/-!
# Iteration Soundness

An invariant preserved by a single transformation
is preserved by any finite number of applications
of that transformation.
-/

theorem run_preserves
    {S : Type}
    (P : S → Prop)
    (step : S → S)
    (hstep : ∀ s, P s → P (step s))
    (s : S)
    (hs : P s)
    (n : Nat) :
    P (run step n s) := by
  induction n with
  | zero =>
      exact hs
  | succ n ih =>
      exact hstep _ ih

end AlignmentProofs.Proofs
