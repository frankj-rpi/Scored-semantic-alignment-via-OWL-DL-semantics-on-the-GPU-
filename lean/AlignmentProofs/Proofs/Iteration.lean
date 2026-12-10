namespace AlignmentProofs.Proofs

-- Apply a state transformation n times.
def run {S : Type} (step : S → S) :
    Nat → S → S
  | 0, s => s
  | n + 1, s => step (run step n s)

-- Any invariant preserved by one step is
-- preserved by an arbitrary finite number of steps.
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
