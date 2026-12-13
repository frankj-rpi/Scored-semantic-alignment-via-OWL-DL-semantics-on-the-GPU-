The development proves soundness of an abstract Boolean materializer over
the SROIQ **object-class expression grammar**. It does not yet verify the
Python/GPU implementation or all OWL 2 DL inference operations.

The grammar includes Boolean expressions, existential/universal restrictions,
nominals (`oneOf`), self restrictions, and qualified minimum, maximum and exact
cardinalities. Roles may be named, inverse, universal or empty. `hasValue` is
defined using an existential and a singleton nominal; unqualified cardinalities
use `top`. Finite intersections and unions use nested binary constructors.
These denotations follow the object-class clauses of the
[OWL 2 Direct Semantics](https://www.w3.org/TR/owl2-direct-semantics/#Class_Expressions).
Cardinalities count distinct **domain elements**, including unnamed ones,
without assuming finite domains or distinct denotations for different names.

The computational fragment remains score reads, intersection, union, and
existential evaluation over stored named-role edges in **both directions**,
and self-restriction evaluation for named and inverse roles.
Other restrictions are
symbolic score columns: assertions and subclass implications can establish
them, and later computations can consume them. For example, an existential
can use an established cardinality restriction as its filler. This does not
add an evaluator that computes cardinality from a graph or infers negation
from missing edges.

Inverse existentials use `existsInverseRestriction`: at individual `a`, a
represented witness `b` requires the stored edge `r(b,a)` and filler membership
at `b`. This models the backward orientation used by `oriented_edges` in
`src/dag_eval.py` for Boolean existential evidence. It does not add reverse
edges or implement inverse-property axiom closure. The compiler retains both
symbolic membership and structural evaluation branches, so an established
existential can still be consumed without a represented witness.

The inverse case of `eval_sound` applies relationship soundness to `r(b,a)`
and filler soundness to `b`. The corresponding `eval_monotone` case reuses the
same witness: the state order fixes relationships and represented individuals
while allowing membership scores to grow. `compilePremise_correct` mirrors
the forward existential case with the relation endpoints exchanged. Downstream
materialization and termination proofs need no new hypotheses. This remains
an abstract Boolean proof, not a verification of weighted GPU reductions or
all branches of the Python evaluator.

Self restrictions use `selfRestriction` and `selfInverseRestriction`. Both
read `s.rel r a a`: reversing a diagonal edge does not change its endpoints.
The compiler retains a symbolic seed for each orientation. Relationship
soundness justifies both evaluation cases directly, and monotonicity follows
because the state order fixes the relation table. Compiler correctness reduces
the seed/structural disjunction to the same semantic self fact. The regression
suite covers diagonals, wrong properties, cycles without diagonals, nesting
inside existentials, symbolic facts without stored edges, and missing evidence.
This models the stored-edge branch of TensorKG's `HAS_SELF_RESTRICTION`.
The Python shortcut for declared reflexive properties remains outside this
model: it requires role-axiom metadata and a proof that this metadata is sound.
Universal/empty-role self restrictions remain symbolic.

For reviewers, the key boundary is `StateSound`: every established column must
denote true membership in each model. The atomic case of `eval_sound` uses
this invariant for any class expression. `compilePremise_correct` checks the
Boolean, existential and self structural cases and retains other expressions verbatim;
`normalizeRHS_sound` only splits intersections. Consequently the existing
initialization, materialization, entailment, contradiction, monotonicity and
fixpoint theorems apply to the extended grammar without additional assumptions.
This is a soundness result, not a completeness result for SROIQ.

The axiom grammar still contains only subclass, class assertion and named
property assertion axioms. Role inclusion chains, transitivity and other RBox
axioms, equality/difference assertions, OWL datatype/data-property restrictions,
and OWL 2 global well-formedness checks (including simple-role restrictions)
are not modeled. Class denotations are defined even for expressions excluded
by those global checks; proving soundness on this larger syntax also covers
the well-formed subset. Full OWL 2 DL ontology coverage remains future work.

From this directory, run:

```text
lake build
lake env lean Tests/SmokeTest.lean
lake env lean Tests/SROIQTest.lean
lake env lean Tests/InverseExistentialTest.lean
lake env lean Tests/SelfRestrictionTest.lean
```

The second suite covers nested new constructors, symbolic propagation and
contraposition, open-world boundaries, and semantic checks. The inverse-existential suite adds asymmetric-edge, nested-filler, symbolic
seed, and delayed-propagation regressions. All suites inspect
proof dependencies; no `sorry` or custom semantic axioms are introduced.

| File | Responsibility |
| ----- | ----- |
| `OWL/Syntax.lean` | OWL expression and axiom datatypes |
| `OWL/Semantics.lean` | Interpretations, satisfaction, entailment, consistency |
| `TensorKG/State.lean` | Abstract tensor and graph representation |
| `TensorKG/Evaluation.lean` | Computational evaluation of expressions |
| `TensorKG/Inference.lean` | State transformations and inference rules |
| `Proofs/Evaluation.lean` | Structural induction over expressions |
| `Proofs/Inference.lean` | Soundness of individual inference operations |
| `Proofs/Iteration.lean` | Invariant preservation under repeated operations |
| `Proofs/Soundness.lean` | Final knowledge-base-level theorems |
