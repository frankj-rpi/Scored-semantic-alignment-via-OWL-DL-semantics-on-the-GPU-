# Toy ontology fixtures

These are backend-neutral semantic fixtures.  The shared
`src/test_gpu_dl_toys.py` cases use the same schema/data files for the RDFLib
reference/oracle route and for its optional fastkg preprocessing-parity
checks.  Native graph-free smoke checks use those same files as well.  A
fixture name must describe the ontology feature it exercises, never the
implementation used to load it.

The shared suite includes equality (`toy_sameas_nominal`, `toy_haskey`, and
`toy_singleton_nominal`), RDFS domain/range, subclass saturation, and
property-chain/inverse-role closure, numeric datatype facets, and
`toy_symbolic_existential`, which checks witness-free propagation through an
intermediate anonymous existential class expression.  The
native-runtime smoke test may use
these same files for graph-free boundary checks, but that is not a separate
fixture family.

`toy_signed_contrapositive` and `toy_signed_union_resolution` exercise the
GPU-DL signed fragment: respectively, propagation of an established negative
fact through a subclass contrapositive, and deterministic elimination of a
union branch after every alternative has been ruled out.  Neither fixture
creates hypothetical individuals or explores possible-world branches.
`toy_signed_anonymous_complement` covers the same signed routing through an
anonymous `complementOf` expression, without requiring a named `NotX` class.
The signed suite also includes positive/negative intersection propagation,
n-ary deterministic union elimination, a compound nested-complement case,
and `toy_signed_exists_duality`, which propagates a known `not exists`
restriction to a represented successor. The companion
`toy_signed_forall_counterexample_chain` exercises the converse useful path:
a concrete `r` successor known to be `not C` establishes `not forall r.C`,
which then propagates through signed contraposition to a positive named type.
`toy_signed_double_complement` verifies signed-NNF cancellation before
materialization. `toy_signed_demorgan_union` verifies that `not (A or B)`
materializes both established negative memberships through named complement
classes. `toy_signed_complement_intersection_guard` is the companion
soundness guard: `not (A and B)` alone must not manufacture either `not A` or
`not B`; TensorKG does not branch over those alternatives.
`toy_disjunction_branching` uses a named complement assertion (`NotLeft ≡
not Left`) rather than a nonstandard negative assertion over `rdf:type`, so
both TensorKG and external OWL DL oracles evaluate the same union-elimination
semantics.

`toy_cardinality_sameas_boundary` is also the shared certified-cardinality
regression: Bob has two `Pet` successors explicitly certified distinct and
therefore satisfies the qualified lower bound; Alice's two names are joined by
`sameAs` and must not.  It covers both the ordinary DAG evaluator and the
fastkg signed lower-bound materializer; neither is permitted to infer
distinctness from different RDF names alone.

`toy_mixed_native_target_dispatch` is the one documented fastkg-specific
coverage regression.  Its selected targets include an unrelated unsupported
upper bound and a functional qualified-exact-cardinality target.  The native
compiler safely lowers the latter's existential lower-bound consequence,
whereas the legacy RDFLib sufficient-rule compiler intentionally remains
incomplete for that shape.  The harness therefore requires the asserted
native result only for `--data-loader fastkg`; both loaders still share the
same ontology and external-oracle comparison.

`toy_functional_object_equality` verifies native equality saturation from a
functional object property: two fillers of one subject are merged, so a type
assertion on either filler propagates to the other.

Standalone examples and native-runtime-smoke inputs also live here, so all
small hand-built RDF fixtures have one discoverable home. New semantic
regressions must be registered in `src/test_gpu_dl_toys.py` so both parser
routes and the external oracle exercise the same ontology.

`toy_inverse_functional_object_equality` is the dual regression: two subjects
with a common filler of an `owl:InverseFunctionalProperty` are merged, so a
type assertion on either subject propagates to the other.

`toy_irreflexive_distinctness` verifies that an asserted irreflexive-role
edge certifies its endpoints as distinct.  The certificate is then consumed
by a separate qualified minimum-cardinality restriction.

`toy_konclude_min_cardinality_alldifferent.owl` is a self-contained external-
oracle regression probe.  It entails `AtLeastThreeC(a)` solely from three
`r.C` successors certified distinct by `owl:AllDifferent`; it is kept in
RDF/XML for fastkg.
`toy_konclude_min_cardinality_alldifferent.owl.xml` is its equivalent OWL 2
XML serialization for Konclude's non-experimental parser.
The accompanying `*_getinstances_request.xml` asks Konclude's OWLlink API for
the entailed instances, while `*_negated.owl.xml` converts that expected
entailment into a consistency check. The `*_no_distinct_negated.owl.xml`
control stays consistent, documenting why the cardinality kernel must not
assume unique names.

Two fixtures are intentionally harness-only:

- `toy_schema_individual_closure_*` puts asserted individuals in the schema
  input and connects them from the data input.  It checks the provenance-split
  import contract and stable cross-file identity; it is not an ordinary
  reasoner query ontology.
- `toy_disjoint_blocker_*` deliberately contains an inconsistent direct
  disjointness assertion.  It isolates filtered-admissibility blocker removal,
  for which an OWL reasoner would reject the ontology rather than provide a
  useful normal query oracle.

Both harness-only fixtures are still loader-neutral: their checks compare the
native path with the RDFLib reference path where applicable.
