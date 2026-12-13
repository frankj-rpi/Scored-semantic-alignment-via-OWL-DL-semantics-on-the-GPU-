import AlignmentProofs.TensorKG.StateOrder
import AlignmentProofs.TensorKG.Materialization

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

/-!
# Monotonicity and Inflationarity

The Boolean materialization algorithm preserves
established information and respects the ordering
of reasoning states.
-/

/-! ## 1. State ordering properties -/

-- Every state extends itself.
theorem stateLE_refl (s : State) :
    StateLE s s := by
  exact ⟨rfl, rfl, fun _ _ h => h⟩


-- State extension is transitive.
theorem stateLE_trans
    (s t u : State)
    (hst : StateLE s t)
    (htu : StateLE t u) :
    StateLE s u := by

  refine ⟨hst.1.trans htu.1,
          hst.2.1.trans htu.2.1, ?_⟩

  intro a c h

  exact htu.2.2 a c (hst.2.2 a c h)


-- Mutual extension implies equality.
theorem stateLE_antisymm
    (s t : State)
    (hst : StateLE s t)
    (hts : StateLE t s) :
    s = t := by

  have hi := hst.1
  have hr := hst.2.1

  have hscore : s.score = t.score := by
    funext a c

    cases hs : s.score a c with
    | false =>
        cases ht : t.score a c with
        | false =>
            rfl
        | true =>
            have h := hts.2.2 a c ht
            rw [hs] at h
            contradiction

    | true =>
        exact (hst.2.2 a c hs).symm

  cases s
  cases t
  simp_all


/-! ## 2. Computational evaluation monotonicity -/

-- Positive evaluation is preserved when additional
-- membership information becomes established.
theorem eval_monotone
    (s t : State)
    (hst : StateLE s t)
    (p : ComputeExpr)
    (a : IndividualId) :
    eval s p a = true →
    eval t p a = true := by

  induction p generalizing a with

  | atomic c =>
      exact hst.2.2 a c

  | inter p q ihp ihq =>
      intro h

      have h' :
          eval s p a = true ∧
          eval s q a = true := by
        simpa [eval] using h

      have hp := ihp a h'.1
      have hq := ihq a h'.2

      simp [eval, hp, hq]

  | union p q ihp ihq =>
      intro h

      have h' :
          eval s p a = true ∨
          eval s q a = true := by
        simpa [eval] using h

      cases h' with
      | inl hp =>
          have hp' := ihp a hp
          simp [eval, hp']

      | inr hq =>
          have hq' := ihq a hq
          simp [eval, hq']

  | existsRestriction r p ih =>
      intro h

      change s.individuals.any
        (fun b => s.rel r a b &&
          eval s p b) = true at h

      obtain ⟨b, hb, hw⟩ :=
        List.any_eq_true.mp h

      have hw' :
          s.rel r a b = true ∧
          eval s p b = true := by
        simpa using hw

      have hb' : b ∈ t.individuals := by
        rw [← hst.1]
        exact hb

      have hr : t.rel r a b = true := by
        rw [← hst.2.1]
        exact hw'.1

      have hp := ih b hw'.2

      change t.individuals.any
        (fun b => t.rel r a b &&
          eval t p b) = true

      apply List.any_eq_true.mpr

      exact ⟨b, hb', by simp [hr, hp]⟩


-- Backward traversal uses the same fixed relationship table and represented
-- individuals. Growing score information therefore preserves its witnesses.
  | existsInverseRestriction r p ih =>
      intro h

      change s.individuals.any
        (fun b => s.rel r b a &&
          eval s p b) = true at h

      obtain ⟨b, hb, hw⟩ :=
        List.any_eq_true.mp h

      have hw' :
          s.rel r b a = true ∧
          eval s p b = true := by
        simpa using hw

      have hb' : b ∈ t.individuals := by
        rw [← hst.1]
        exact hb

      have hr : t.rel r b a = true := by
        rw [← hst.2.1]
        exact hw'.1

      have hp := ih b hw'.2

      change t.individuals.any
        (fun b => t.rel r b a &&
          eval t p b) = true

      apply List.any_eq_true.mpr

      exact ⟨b, hb', by simp [hr, hp]⟩


  -- StateLE fixes the relation table. Both diagonal tests therefore remain
  -- true as score information grows; no witness search is needed here.
  | selfRestriction r =>
      intro h
      change t.rel r a a = true
      rw [← hst.2.1]
      exact h
  | selfInverseRestriction r =>
      intro h
      change t.rel r a a = true
      rw [← hst.2.1]
      exact h

/-! ## 3. Inflationary updates -/

-- Establishing a membership never removes any
-- previously established information.
theorem addMembership_inflationary
    (s : State)
    (a : IndividualId)
    (c : ClassExpr) :
    StateLE s (addMembership s a c) := by

  refine ⟨rfl, rfl, ?_⟩

  intro b d h

  change
    (if b = a ∧ d = c then true
     else s.score b d) = true

  by_cases heq : b = a ∧ d = c
  · simp [heq]
  · simp [heq, h]


-- Executing a target DAG for one individual
-- never removes established information.
theorem executeAt_inflationary
    (s : State)
    (dag : TargetDAG)
    (a : IndividualId) :
    StateLE s (executeAt s dag a) := by

  unfold executeAt

  split
  · exact addMembership_inflationary
      s a dag.target
  · exact stateLE_refl s


-- Executing a target DAG never removes
-- established information.
theorem execute_inflationary
    (s : State)
    (dag : TargetDAG) :
    StateLE s (execute s dag) := by

  refine ⟨rfl, rfl, ?_⟩

  intro a c h

  change
    (if c = dag.target ∧ a ∈ s.individuals then
      s.score a c || eval s dag.body a
     else
      s.score a c) = true

  by_cases heq :
      c = dag.target ∧ a ∈ s.individuals

  · simp only [ite_eq_left heq]
    simp [h]
  · simp only [ite_eq_right heq]
    exact h


-- A sequence of inflationary DAG executions
-- is itself inflationary.
theorem executePass_inflationary
    (s : State)
    (dags : List TargetDAG) :
    StateLE s (executePass s dags) := by

  induction dags generalizing s with

  | nil =>
      exact stateLE_refl s

  | cons dag rest ih =>
      change StateLE s
        (executePass (execute s dag) rest)

      exact stateLE_trans
        s
        (execute s dag)
        (executePass (execute s dag) rest)
        (execute_inflationary s dag)
        (ih (execute s dag))


-- Every complete reasoning pass is inflationary.
theorem reasoningPass_inflationary
    (K : KnowledgeBase) :
    StateInflationary (reasoningPass K) := by

  intro s

  exact executePass_inflationary
    s (compile K)


/-! ## 4. Execution monotonicity -/

-- Executing the same target DAG on two ordered
-- states preserves their ordering.
theorem execute_monotone
    (s t : State)
    (dag : TargetDAG)
    (hst : StateLE s t) :
    StateLE (execute s dag) (execute t dag) := by

  refine ⟨hst.1, hst.2.1, ?_⟩

  intro a c h

  change
    (if c = dag.target ∧ a ∈ s.individuals then
      s.score a c || eval s dag.body a
     else
      s.score a c) = true at h

  change
    (if c = dag.target ∧ a ∈ t.individuals then
      t.score a c || eval t dag.body a
     else
      t.score a c) = true

  -- Both states contain the same individuals.
  rw [← hst.1]

  by_cases heq :
      c = dag.target ∧ a ∈ s.individuals

  · simp only [ite_eq_left heq] at h ⊢

    have hor :
        s.score a c = true ∨
        eval s dag.body a = true := by
      simpa using h

    cases hor with

    | inl hold =>
        have hold' := hst.2.2 a c hold
        simp [hold']

    | inr hnew =>
        have hnew' :=
          eval_monotone s t hst dag.body a hnew

        simp [hnew']

  · simp only [ite_eq_right heq] at h ⊢
    exact hst.2.2 a c h


-- Executing the same sequence of DAGs on ordered
-- states preserves their ordering.
theorem executePass_monotone
    (s t : State)
    (dags : List TargetDAG)
    (hst : StateLE s t) :
    StateLE
      (executePass s dags)
      (executePass t dags) := by

  induction dags generalizing s t with

  | nil =>
      exact hst

  | cons dag rest ih =>
      change StateLE
        (executePass (execute s dag) rest)
        (executePass (execute t dag) rest)

      exact ih
        (execute s dag)
        (execute t dag)
        (execute_monotone s t dag hst)


-- Every complete reasoning pass is monotone.
theorem reasoningPass_monotone
    (K : KnowledgeBase) :
    StateMonotone (reasoningPass K) := by

  intro s t hst

  exact executePass_monotone
    s t (compile K) hst


/-! ## 5. Iteration properties -/

-- Every successive iteration extends the
-- preceding state.
theorem run_step_inflationary
    (step : State → State)
    (hstep : StateInflationary step)
    (s : State)
    (n : Nat) :
    StateLE
      (run step n s)
      (run step (n + 1) s) := by

  change StateLE
    (run step n s)
    (step (run step n s))

  exact hstep (run step n s)


-- Repeated application of a monotone
-- transformation preserves state ordering.
theorem run_monotone
    (step : State → State)
    (hstep : StateMonotone step)
    (s t : State)
    (hst : StateLE s t)
    (n : Nat) :
    StateLE
      (run step n s)
      (run step n t) := by

  induction n with

  | zero =>
      exact hst

  | succ n ih =>
      exact hstep _ _ ih


-- Any later iteration extends any earlier
-- iteration.
theorem run_increasing
    (step : State → State)
    (hstep : StateInflationary step)
    (s : State)
    (m n : Nat)
    (hmn : m ≤ n) :
    StateLE
      (run step m s)
      (run step n s) := by

  induction hmn with

  | refl =>
      exact stateLE_refl _

  | step hle ih =>
      exact stateLE_trans
        _ _ _ ih
        (run_step_inflationary step hstep s _)


/-! ## 6. Materialization properties -/

-- Each reasoning pass extends the previous
-- materialized state.
theorem materialization_inflationary
    (K : KnowledgeBase)
    (n : Nat) :
    StateLE
      (materialize K n)
      (materialize K (n + 1)) := by

  exact run_step_inflationary
    (reasoningPass K)
    (reasoningPass_inflationary K)
    (initializeState K)
    n


-- Any later materialized state extends any
-- earlier materialized state.
theorem materialization_increasing
    (K : KnowledgeBase)
    (m n : Nat)
    (hmn : m ≤ n) :
    StateLE
      (materialize K m)
      (materialize K n) := by

  exact run_increasing
    (reasoningPass K)
    (reasoningPass_inflationary K)
    (initializeState K)
    m n hmn


-- Once a membership has been established,
-- it remains established in all later iterations.
theorem materialized_membership_persists
    (K : KnowledgeBase)
    (m n : Nat)
    (hmn : m ≤ n)
    (a : IndividualId)
    (c : ClassExpr)
    (h : (materialize K m).score a c = true) :
    (materialize K n).score a c = true := by

  exact
    (materialization_increasing K m n hmn).2.2
      a c h

end AlignmentProofs.Proofs
