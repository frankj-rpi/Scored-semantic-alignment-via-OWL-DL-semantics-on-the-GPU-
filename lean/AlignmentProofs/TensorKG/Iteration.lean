namespace AlignmentProofs.TensorKG

/-!
# Iteration

Generic repeated application of a state
transformation.
-/

-- Apply a transformation n times.
def run {S : Type} (step : S → S) : Nat → S → S
  | 0, s => s
  | n + 1, s => step (run step n s)

end AlignmentProofs.TensorKG
