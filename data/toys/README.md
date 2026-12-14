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
n-ary deterministic union elimination, a compound nested-complement boundary,
and a `not exists`/`forall not` boundary.  The last two are intentional
expected-incompleteness fixtures until the virtual signed-expression and
restricted universal-duality stages are implemented.

`toy_cardinality_sameas_boundary` is also the shared certified-cardinality
regression: Bob has two `Pet` successors explicitly certified distinct and
therefore satisfies the qualified lower bound; Alice's two names are joined by
`sameAs` and must not.  It covers both the ordinary DAG evaluator and the
fastkg signed lower-bound materializer; neither is permitted to infer
distinctness from different RDF names alone.

`toy_functional_object_equality` verifies native equality saturation from a
functional object property: two fillers of one subject are merged, so a type
assertion on either filler propagates to the other.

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
