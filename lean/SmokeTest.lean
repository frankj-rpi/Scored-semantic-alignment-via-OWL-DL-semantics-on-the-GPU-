import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

theorem test_algebra (x y : ℝ) :
    (x + y)^2 = x^2 + 2*x*y + y^2 := by
  ring

#print axioms test_algebra
