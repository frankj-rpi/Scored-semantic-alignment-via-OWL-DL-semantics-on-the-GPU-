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
