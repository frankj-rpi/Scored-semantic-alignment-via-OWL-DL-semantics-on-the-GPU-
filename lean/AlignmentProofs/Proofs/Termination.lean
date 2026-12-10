import Lean.Elab.Tactic
import Lean.Elab.Tactic.Omega
import Init.Data.List.Lemmas

import AlignmentProofs.TensorKG.Termination
import AlignmentProofs.Proofs.Monotonicity
import AlignmentProofs.Proofs.Soundness

namespace AlignmentProofs.Proofs

open AlignmentProofs.OWL
open AlignmentProofs.TensorKG

/-!
# Finite Termination

The materialization algorithm reaches a fixpoint
after finitely many reasoning passes.

Although the abstract score function has an
infinite domain, compilation determines a finite
region containing every mutable score entry.
-/

/-! ## 1. Membership in the finite mutable region -/

-- Every compiled DAG targets an expression in
-- the finite target vocabulary.
theorem target_mem_targetExpressions
    (K : KnowledgeBase)
    (dag : TargetDAG)
    (hd : dag ∈ compile K) :
    dag.target ∈ targetExpressions K := by

  unfold targetExpressions

  apply List.mem_eraseDups.mpr

  exact List.mem_map.mpr ⟨dag, hd, rfl⟩


-- Every represented individual paired with a
-- target expression belongs to the mutable region.
theorem entry_mem_mutableEntries
    (K : KnowledgeBase)
    (a : IndividualId)
    (c : ClassExpr)
    (ha : a ∈ collectIndividuals K)
    (hc : c ∈ targetExpressions K) :
    (a, c) ∈ mutableEntries K := by

  unfold mutableEntries

  apply List.mem_flatMap.mpr

  refine ⟨a, ha, ?_⟩

  exact List.mem_map.mpr ⟨c, hc, rfl⟩


-- Every entry that a compiled DAG may modify
-- belongs to the finite mutable region.
theorem compiled_target_entry_mem
    (K : KnowledgeBase)
    (dag : TargetDAG)
    (hd : dag ∈ compile K)
    (a : IndividualId)
    (ha : a ∈ collectIndividuals K) :
    (a, dag.target) ∈ mutableEntries K := by

  exact entry_mem_mutableEntries
    K a dag.target ha
    (target_mem_targetExpressions K dag hd)


/-! ## 2. Preservation outside the mutable region -/

-- Executing a DAG preserves every score that
-- does not satisfy its update condition.
theorem execute_preserves_outside_target
    (s : State)
    (dag : TargetDAG)
    (a : IndividualId)
    (c : ClassExpr)
    (hout :
      ¬ (c = dag.target ∧ a ∈ s.individuals)) :
    (execute s dag).score a c = s.score a c := by

  change
    (if c = dag.target ∧ a ∈ s.individuals then
      s.score a c || eval s dag.body a
     else
      s.score a c) = s.score a c

  exact ite_eq_right hout


-- If no DAG in a pass can modify an entry,
-- the entire pass preserves that entry.
theorem executePass_preserves_entry
    (s : State)
    (dags : List TargetDAG)
    (a : IndividualId)
    (c : ClassExpr)
    (hout : ∀ dag ∈ dags,
      ¬ (c = dag.target ∧ a ∈ s.individuals)) :
    (executePass s dags).score a c =
      s.score a c := by

  induction dags generalizing s with

  | nil =>
      rfl

  | cons dag rest ih =>

      have hdag :
          ¬ (c = dag.target ∧ a ∈ s.individuals) :=
        hout dag (by simp)

      have hrest :
          ∀ d ∈ rest,
            ¬ (c = d.target ∧
              a ∈ (execute s dag).individuals) := by

        intro d hd

        change
          ¬ (c = d.target ∧ a ∈ s.individuals)

        exact hout d (by simp [hd])

      change
        (executePass (execute s dag) rest).score a c =
          s.score a c

      calc
        (executePass (execute s dag) rest).score a c
            = (execute s dag).score a c :=
                ih (execute s dag) hrest

        _ = s.score a c :=
              execute_preserves_outside_target
                s dag a c hdag


-- A reasoning pass preserves every score
-- outside the finite mutable region.
theorem reasoningPass_preserves_outside_mutable
    (K : KnowledgeBase)
    (s : State)
    (hi : s.individuals = collectIndividuals K)
    (a : IndividualId)
    (c : ClassExpr)
    (hout : (a, c) ∉ mutableEntries K) :
    (reasoningPass K s).score a c =
      s.score a c := by

  unfold reasoningPass

  apply executePass_preserves_entry

  intro dag hd hupdate

  apply hout

  have ha : a ∈ collectIndividuals K := by
    rw [← hi]
    exact hupdate.2

  rw [hupdate.1]

  exact compiled_target_entry_mem K dag hd a ha


/-! ## 3. Generic finite counting lemmas -/

-- Filtering a list cannot increase its length.
theorem count_filter_bounded
    {α : Type}
    (xs : List α)
    (p : α → Bool) :
    (xs.filter p).length ≤ xs.length := by

  induction xs with

  | nil =>
      simp

  | cons x rest ih =>
      cases hp : p x <;>
        simp [List.filter, hp] <;>
        omega


-- Pointwise growth of a Boolean predicate cannot
-- decrease the number of accepted list elements.
theorem count_filter_monotone
    {α : Type}
    (xs : List α)
    (p q : α → Bool)
    (hle : ∀ x, p x = true → q x = true) :
    (xs.filter p).length ≤
      (xs.filter q).length := by

  induction xs with

  | nil =>
      simp

  | cons x rest ih =>

      cases hp : p x with

      | false =>
          cases hq : q x <;>
            simp [List.filter, hp, hq] <;>
            omega

      | true =>
          have hq : q x = true :=
            hle x hp

          simp [List.filter, hp, hq]

          omega


-- If a predicate grows pointwise and accepts
-- at least one additional list element, its
-- filtered list is strictly longer.
theorem count_filter_strict
    {α : Type}
    (xs : List α)
    (p q : α → Bool)
    (hle : ∀ x, p x = true → q x = true)
    (w : α)
    (hw : w ∈ xs)
    (hpw : p w = false)
    (hqw : q w = true) :
    (xs.filter p).length <
      (xs.filter q).length := by

  induction xs with

  | nil =>
      simp at hw

  | cons x rest ih =>

      have hmem : w = x ∨ w ∈ rest := by
        simpa using hw

      cases hmem with

      | inl heq =>

          subst w

          have htail :=
            count_filter_monotone rest p q hle

          simp [List.filter, hpw, hqw]

          omega

      | inr hrest =>

          have htail := ih hrest

          cases hp : p x with

          | false =>
              cases hq : q x <;>
                simp [List.filter, hp, hq] <;>
                omega

          | true =>
              have hq : q x = true :=
                hle x hp

              simp [List.filter, hp, hq]

              omega


/-! ## 4. Properties of the progress measure -/

-- The number of established mutable entries
-- cannot exceed the number of mutable entries.
theorem establishedCount_bounded
    (K : KnowledgeBase)
    (s : State) :
    establishedCount K s ≤
      materializationBound K := by

  unfold establishedCount materializationBound

  exact count_filter_bounded
    (mutableEntries K)
    (fun entry => s.score entry.1 entry.2)


-- Extending a reasoning state cannot decrease
-- the number of established mutable entries.
theorem establishedCount_monotone
    (K : KnowledgeBase)
    (s t : State)
    (hst : StateLE s t) :
    establishedCount K s ≤
      establishedCount K t := by

  unfold establishedCount

  apply count_filter_monotone

  intro entry h

  exact hst.2.2 entry.1 entry.2 h


-- Establishing a previously unknown mutable
-- entry strictly increases the progress measure.
theorem establishedCount_strict
    (K : KnowledgeBase)
    (s t : State)
    (hst : StateLE s t)
    (a : IndividualId)
    (c : ClassExpr)
    (hm : (a, c) ∈ mutableEntries K)
    (hs : s.score a c = false)
    (ht : t.score a c = true) :
    establishedCount K s <
      establishedCount K t := by

  unfold establishedCount

  exact count_filter_strict
    (mutableEntries K)
    (fun entry => s.score entry.1 entry.2)
    (fun entry => t.score entry.1 entry.2)
    (fun entry h =>
      hst.2.2 entry.1 entry.2 h)
    (a, c)
    hm hs ht


/-! ## 5. Strict progress of reasoning passes -/

-- If an extended state differs from the original
-- state, some previously unknown membership
-- must have become established.
theorem stateLE_ne_has_new_score
    (s t : State)
    (hst : StateLE s t)
    (hne : s ≠ t) :
    ∃ a c,
      s.score a c = false ∧
      t.score a c = true := by

  classical

  apply Classical.byContradiction
  intro hnone

  apply hne

  apply stateLE_antisymm s t hst

  refine ⟨hst.1.symm, hst.2.1.symm, ?_⟩

  intro a c ht

  cases hs : s.score a c with

  | false =>
      exact False.elim
        (hnone ⟨a, c, hs, ht⟩)

  | true =>
      rfl


-- Every nonstationary reasoning pass strictly
-- increases the finite progress measure.
theorem reasoningPass_strict_progress
    (K : KnowledgeBase)
    (s : State)
    (hi : s.individuals = collectIndividuals K)
    (hchange : reasoningPass K s ≠ s) :
    establishedCount K s <
      establishedCount K (reasoningPass K s) := by

  have hle :
      StateLE s (reasoningPass K s) :=
    reasoningPass_inflationary K s

  have hne : s ≠ reasoningPass K s :=
    Ne.symm hchange

  obtain ⟨a, c, hs, ht⟩ :=
    stateLE_ne_has_new_score
      s (reasoningPass K s) hle hne

  -- The changed entry must lie within the
  -- finite mutable region.
  have hm : (a, c) ∈ mutableEntries K := by

    apply Classical.byContradiction
    intro hout

    have heq :=
      reasoningPass_preserves_outside_mutable
        K s hi a c hout

    rw [ht, hs] at heq

    contradiction

  -- Therefore the progress measure strictly
  -- increases.
  exact establishedCount_strict
    K s (reasoningPass K s)
    hle a c hm hs ht


/-! ## 6. Materialization invariants -/

-- Materialization never changes the represented
-- individual vocabulary.
theorem materialization_individuals
    (K : KnowledgeBase)
    (n : Nat) :
    (materialize K n).individuals =
      collectIndividuals K := by

  have hle :=
    materialization_increasing
      K 0 n (Nat.zero_le n)

  have heq := hle.1

  change
    collectIndividuals K =
      (materialize K n).individuals at heq

  exact heq.symm


-- The next materialized state is obtained by
-- executing one more reasoning pass.
theorem materialization_succ
    (K : KnowledgeBase)
    (n : Nat) :
    materialize K (n + 1) =
      reasoningPass K (materialize K n) := by

  rfl



-- A stationary iteration implies that the
-- following iteration is stationary as well.
theorem materialization_fixed_succ
    (K : KnowledgeBase)
    (n : Nat)
    (hfix :
      reasoningPass K (materialize K n) =
        materialize K n) :
    reasoningPass K (materialize K (n + 1)) =
      materialize K (n + 1) := by

  rw [materialization_succ K n, hfix]

  exact hfix



-- Every nonstationary materialization iteration
-- strictly increases the progress measure.
theorem materialization_strict_progress
    (K : KnowledgeBase)
    (n : Nat)
    (hchange :
      reasoningPass K (materialize K n) ≠
        materialize K n) :
    establishedCount K (materialize K n) <
      establishedCount K (materialize K (n + 1)) := by

  rw [materialization_succ K n]

  exact reasoningPass_strict_progress
    K
    (materialize K n)
    (materialization_individuals K n)
    hchange


/-! ## 7. Finite termination -/

-- If iteration n is not stationary, then all
-- preceding iterations must have made progress.
--
-- Consequently, at least n additional scores
-- have been established since initialization.
theorem materialization_count_lower_bound
    (K : KnowledgeBase)
    (n : Nat)
    (hchange :
      reasoningPass K (materialize K n) ≠
        materialize K n) :
    establishedCount K (initializeState K) + n ≤
      establishedCount K (materialize K n) := by

  induction n with

  | zero =>

      change
        establishedCount K (initializeState K) + 0 ≤
          establishedCount K (initializeState K)

      omega

  | succ n ih =>

      -- If the previous state were stationary,
      -- the current state would also be stationary.
      have hprev :
          reasoningPass K (materialize K n) ≠
            materialize K n := by

        intro hfix

        exact hchange
          (materialization_fixed_succ K n hfix)

      have hlower := ih hprev

      have hprogress :=
        materialization_strict_progress K n hprev

      omega


-- MAIN TERMINATION THEOREM:
--
-- Materialization reaches a fixpoint after
-- at most as many passes as there are mutable
-- score entries.
theorem materialization_terminates
    (K : KnowledgeBase) :
    reasoningPass K
      (materialize K (materializationBound K)) =
    materialize K (materializationBound K) := by

  classical

  apply Classical.byContradiction
  intro hchange

  have hlower :=
    materialization_count_lower_bound
      K (materializationBound K) hchange

  have hprogress :=
    materialization_strict_progress
      K (materializationBound K) hchange

  have hbounded :=
    establishedCount_bounded
      K
      (materialize K (materializationBound K + 1))

  omega


-- A tighter bound subtracts the number of
-- mutable entries already established during
-- initialization.
theorem materialization_terminates_tight
    (K : KnowledgeBase) :
    let n :=
      materializationBound K -
        establishedCount K (initializeState K)
    reasoningPass K (materialize K n) =
      materialize K n := by

  dsimp only

  classical

  apply Classical.byContradiction
  intro hchange

  have hinitial :=
    establishedCount_bounded K (initializeState K)

  have hlower :=
    materialization_count_lower_bound
      K
      (materializationBound K -
        establishedCount K (initializeState K))
      hchange

  have hprogress :=
    materialization_strict_progress
      K
      (materializationBound K -
        establishedCount K (initializeState K))
      hchange

  have hbounded :=
    establishedCount_bounded
      K
      (materialize K
        (materializationBound K -
          establishedCount K (initializeState K) + 1))

  omega


/-! ## 8. Least-fixpoint characterization -/

-- Every iteration is bounded above by any
-- fixpoint that extends the initialized state.
theorem materialization_le_fixedPoint
    (K : KnowledgeBase)
    (f : State)
    (hinitial : StateLE (initializeState K) f)
    (hfix : reasoningPass K f = f)
    (n : Nat) :
    StateLE (materialize K n) f := by

  induction n with

  | zero =>
      exact hinitial

  | succ n ih =>

      have hmono :=
        reasoningPass_monotone K
          (materialize K n) f ih

      rw [hfix] at hmono

      rw [materialization_succ K n]

      exact hmono


-- The state obtained at the termination bound
-- is the least fixpoint extending initialization.
--
-- The three conjuncts establish:
--
-- 1. It extends the initialized state.
-- 2. It is a fixpoint.
-- 3. It is below every other fixpoint extending
--    the initialized state.
theorem materialization_least_fixpoint
    (K : KnowledgeBase) :
    let result :=
      materialize K (materializationBound K)

    StateLE (initializeState K) result ∧

    reasoningPass K result = result ∧

    (∀ f : State,
      StateLE (initializeState K) f →
      reasoningPass K f = f →
      StateLE result f) := by

  dsimp only

  constructor

  -- The result extends initialization.
  · exact materialization_increasing
      K 0 (materializationBound K)
      (Nat.zero_le _)

  constructor

  -- The result is a fixpoint.
  · exact materialization_terminates K

  -- The result is below every other fixpoint
  -- extending initialization.
  · intro f hinitial hfix

    exact materialization_le_fixedPoint
      K f hinitial hfix
      (materializationBound K)


/-! ## 9. Converged materialization -/

-- The converged materialization result extends
-- the initialized state.
theorem fixpoint_extends_initial
    (K : KnowledgeBase) :
    StateLE
      (initializeState K)
      (materializeToFixpoint K) := by

  unfold materializeToFixpoint

  exact materialization_increasing
    K 0
    (materializationBound K -
      establishedCount K (initializeState K))
    (Nat.zero_le _)


-- The converged materialization result is
-- a fixpoint of the reasoning transformation.
theorem fixpoint_is_fixed
    (K : KnowledgeBase) :
    reasoningPass K (materializeToFixpoint K) =
      materializeToFixpoint K := by

  unfold materializeToFixpoint

  exact materialization_terminates_tight K


-- The converged result is the least fixpoint
-- extending initialization.
theorem fixpoint_is_least
    (K : KnowledgeBase)
    (f : State)
    (hinitial : StateLE (initializeState K) f)
    (hfix : reasoningPass K f = f) :
    StateLE (materializeToFixpoint K) f := by

  unfold materializeToFixpoint

  exact materialization_le_fixedPoint
    K f hinitial hfix
    (materializationBound K -
      establishedCount K (initializeState K))


-- The converged result remains sound relative
-- to the original knowledge base.
theorem fixpoint_sound
    (K : KnowledgeBase) :
    SoundFor (materializeToFixpoint K) K := by

  unfold materializeToFixpoint

  exact materialization_sound K _


-- Every membership in the converged result
-- is logically entailed by the original KB.
theorem fixpoint_membership_entailed
    (K : KnowledgeBase)
    (a : IndividualId)
    (c : ClassExpr)
    (h : (materializeToFixpoint K).score a c = true) :
    Entails K (.classAssertion a c) := by

  exact membership_entailed
    K
    (materializeToFixpoint K)
    (fixpoint_sound K)
    a c h


-- A contradiction in the converged result
-- demonstrates inconsistency of the original KB.
theorem fixpoint_contradiction_implies_inconsistent
    (K : KnowledgeBase)
    (a : IndividualId)
    (c : ClassExpr)
    (hp :
      (materializeToFixpoint K).score a c = true)
    (hn :
      (materializeToFixpoint K).score a (.compl c) = true) :
    ¬ Consistent K := by

  exact contradiction_implies_inconsistent
    K
    (materializeToFixpoint K)
    (fixpoint_sound K)
    a c hp hn


/-! ## 10. Combined correctness theorem -/

-- The fully materialized state is a sound
-- least fixpoint extending initialization.
theorem fixpoint_correct
    (K : KnowledgeBase) :

    SoundFor (materializeToFixpoint K) K ∧

    StateLE
      (initializeState K)
      (materializeToFixpoint K) ∧

    reasoningPass K (materializeToFixpoint K) =
      materializeToFixpoint K ∧

    (∀ f : State,
      StateLE (initializeState K) f →
      reasoningPass K f = f →
      StateLE (materializeToFixpoint K) f) := by

  exact
    ⟨fixpoint_sound K,
     fixpoint_extends_initial K,
     fixpoint_is_fixed K,
     fixpoint_is_least K⟩


-- Every stationary materialization iteration
-- equals the least fixpoint.
--
-- Thus early termination upon detecting no
-- change produces exactly the same result as
-- materialization using the theoretical bound.
theorem early_termination_correct
    (K : KnowledgeBase)
    (n : Nat)
    (hfix :
      reasoningPass K (materialize K n) =
        materialize K n) :
    materialize K n =
      materializeToFixpoint K := by

  apply stateLE_antisymm

  -- Every materialization iteration is below
  -- the converged fixpoint.
  · exact materialization_le_fixedPoint
      K
      (materializeToFixpoint K)
      (fixpoint_extends_initial K)
      (fixpoint_is_fixed K)
      n

  -- Since iteration n is itself a fixpoint
  -- extending initialization, the least fixpoint
  -- must be below it.
  · exact fixpoint_is_least
      K
      (materialize K n)
      (materialization_increasing
        K 0 n (Nat.zero_le n))
      hfix


end AlignmentProofs.Proofs
