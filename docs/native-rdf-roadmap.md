# Native RDF Migration Roadmap

## Purpose

This document tracks the staged removal of RDFLib from TensorKG's operational
RDF path.  The immediate objective is native ABox graph lowering with
behavioral parity.  The eventual objective is that RDFLib is optional for the
entire project: parsing, TBox/RBox analysis, preprocessing, and graph
lowering all have native implementations.

RDFLib remains a useful reference implementation and test oracle during the
migration.  Removing it from production execution does not mean removing it
from validation.

## Design decisions

1. **RDF 1.1 literal identity is canonical.** Plain strings and explicit
   `xsd:string` use the same internal representation.  Language-tagged values
   use `rdf:langString` plus the normalized language tag.
2. **ABox/TBox is an assertion role, not a file role.** Any input file may
   contain schema and individual facts.  TBox/RBox syntax and declarations do
   not enter the computational ABox merely because they appeared in a data
   file.  Punning remains valid: `Football rdf:type Football` is an ABox fact,
   while `Football rdf:type owl:Class` is a declaration.
3. **RDFLib remains the schema reference during the current phase.** Native
   preprocessing consumes schema maps compiled from the RDFLib TBox, while
   fastkg owns ABox parsing and lowering.
4. **Parity is semantic, not index-layout based.** Compare RDF assertions,
   literal metadata, and relevant derived facts; never require parser-local
   blank-node labels or tensor indices to match.
5. **The desired steady state is one global native store.** File provenance is
   retained for diagnostics and logical views, not used to construct and merge
   independent native ABoxes.

## Target architecture

```text
All RDF input files
        |
        v
fastkg NativeRDFStore (one global term-ID space; provenance per assertion)
        |
        +-- SchemaView: TBox/RBox facts and compiled schema maps
        |
        +-- MutableABoxView: logical individual assertions and assertion overlay
                                      |
                                      v
                         native preprocessing passes
                                      |
                                      v
                                   KGraph
```

`SchemaView` and `MutableABoxView` are views over shared IDs.  They must not
decode/reintern RDF terms or compact/merge separate payloads during normal
execution.  RDF terms are exposed only at API, diagnostics, and parity-test
boundaries.

## Current status

### Completed or substantially complete

- `fastkg.load_files()` parses multiple files with stable combined provenance.
- Native payloads preserve RDF term identity, canonical literals, and file IDs.
- Initial ABox extraction, schema-individual import, explicit sameAs component
  detection, hierarchy, atomic/Horn domain-range, reflexivity, target-role
  closure, and KGraph lowering have parity coverage.
- RDFLib lowering now uses the same ABox-role filtering contract, eliminating
  declaration/TBox pollution from the computational graph.
- Schema-individual import handles sameAs alias expansion consistently.
- Native hierarchy, domain/range, and reflexive passes are available in the
  guarded fastkg production path.  Native target-role saturation has an
  OWL2Bench semantic parity checkpoint.
- `NativeRDFStore` now exposes global-ID schema and mutable ABox overlays;
  combined fastkg loading attaches this canonical store.  Normal
  schema-individual import now selects the data-file ABox mask and adds the
  role-filtered imported assertions directly to that overlay, without merging
  compacted native ABoxes.
- `SchemaView` now performs named-individual discovery, schema-local `sameAs`
  alias rewriting, and recursive individual closure entirely in the global ID
  space.  A focused toy fixture verifies this native closure against the
  RDFLib reference and final KGraph lowering.
- Native hierarchy, domain/range, reflexive, and sameAs lowering now use
  numeric assertion arrays after a one-time schema-term-to-ID compilation.
- Fastkg-backed GPU-DL stratified execution now makes native sameAs/HasKey
  saturation the default both during initial lowering and when a subsequent
  inferred type activates an identity axiom.  The loop ensures the internal
  `owl:sameAs` property ID exists without constructing a compatibility graph,
  runs the union-find/array kernel, preserves the parser-global schema store
  on the replacement dataset, and records the per-iteration native equality
  time.  Compatibility refresh remains only for inputs without a native ABox
  and schema store.  Focused singleton-nominal and HasKey fastkg-vs-RDFLib
  status/edge parity plus native graph-free smoke pass; timing records show
  equality-bearing dataset builds are all-native and never exceed one refresh.
  A bounded GPU-DL OWL2Bench side-by-side check on OWL2EL-1 (six named
  targets) matches final members, inferred assertions, `owl:sameAs` closure,
  and blocker/conflict status. Its raw full-edge comparison differs only
  because the legacy RDFLib path expands schema `owl:AllDifferent` into 4,850
  `owl:differentFrom` structural edges while the native logical ABox correctly
  excludes that TBox content; the equality-edge comparison itself is exact.
  The fastkg run has one all-native initial dataset build and no fallback
  reason. On this workstation the RDFLib comparator for OWL2EL-2 exceeded the
  bounded validation window even for a three-target slice, while fastkg
  completed its corresponding run all-native; repeat that comparison in the
  scheduled, higher-budget benchmark job rather than treating it as a parity
  failure.
- Fastkg-backed GPU-DL positive stratified preprocessing no longer creates a
  mutable RDFLib `current_data_graph` working copy before its first dataset
  build. Native type updates and equality-triggered swaps stay in
  `NativeABox`/`KGraph`; the compatibility graph is allocated lazily only if a
  run actually enters a legacy update branch. The focused fastkg GPU-DL timing
  now reports `initial_data_copy_ms = 0.0`, while the RDFLib reference still
  reports its expected copy and fallback classification.
- Supported fastkg GPU-DL initial dataset construction now reuses the
  already-parsed global `NativeRDFStore`, rather than calling
  `build_reasoning_dataset_from_graphs()`. It applies the native positive
  kernels and native target-role closure, then seeds the stratified loop with
  a `ReasoningDataset` whose schema/data/ontology compatibility graphs are
  all `None`. Eager HasKey components now use an ID-native canonicalization
  mode: union-find finds the component, then type and edge rows are remapped
  to its stable RDF-term-order representative without publishing derived
  `sameAs` edges. This exactly matches the established GPU-DL HasKey fixture,
  including propagation of the representative's object-property facts, while
  keeping the fastkg result graph-free. Normalized sufficient-rule synthetic
  anonymous helper IDs (`urn:dag:anon-class:<sha1>`) are now appended to the
  native class vocabulary before initial KGraph construction, without
  reindexing or remapping any parser-global assertion arrays. This clears the
  direct GPU-DL initial path for the supported anonymous-union helper cases;
  the negative-contrapositive fixture now has an all-native first iteration
  and a final dataset with no compatibility graphs. The current source of
  those deterministic helper IDs is the transitional Python schema compiler,
  so native C++ TBox expression compilation remains the later Phase C/D
  cleanup—not an already-completed fastkg export feature. The singleton and
  HasKey fixtures exercise the native branch with one all-native iteration,
  while the native graph-free smoke and focused GPU-DL parity checks remain
  green.
- Native target-role closure now compiles the supported RBox rules to property
  IDs and uses semi-naive per-property CSR adjacency joins for subproperties,
  inverses, chains, and transitivity.  Its focused production fixture has
  RDFLib KGraph parity.

### Important limitations

- Transitional compacted schema/data sidecars are still retained for fallback
  eligibility and older parity helpers.  The production global-store branch
  still performs a final schema-vocabulary alignment before KGraph creation;
  eliminating that alignment requires the native schema vocabulary view.
- `NativeABoxAdapter` is a correctness adapter: it still converts terms and
  uses Python sets.  Its algorithms are not the final high-performance native
  implementation.
- RDFLib still parses and compiles the TBox/RBox and remains required for some
  iterative materialization/fallback paths.  Native lowering preserves OWL EL
  negative object/data property assertions as DAG helper edges.
- Runner diagnostics can report a fallback dataset after an iterative RDF
  assertion update even when the initial native build was used.

### Native-lowering fallback matrix

Every dataset build records `native_abox_fallback_reasons`; oracle output
prints those reasons when native lowering is unavailable.  The current
intentional fallback cases are:

- no fastkg native ABox payload is attached (for example `data_loader=rdflib`);
- a requested preprocessing operation still requires RDFLib graph mutation;
- schema-individual import has no native file-provenance store;
- `include_type_edges=True`;

Negative object/data property assertions are not a fallback case: native
lowering translates their structural OWL records into the same dedicated DAG
helper edges as the RDFLib path.

These are capability boundaries, not silent semantic fallbacks.  New native
paths must either remove the applicable reason or add a specific replacement
reason and parity test.

## Roadmap

### Phase A — Finish native ABox lowering architecture

**Goal:** remove RDFLib from ABox parsing, mutation, and KGraph lowering in
the normal supported gpu-el paths.

1. **Complete for schema import:** use `NativeRDFStore` assertion masks and a
   mutable global-ID overlay for combined-file data plus schema-individual
   imports.  Keep legacy sidecars only for guarded fallbacks while this is
   rolled out.
2. **Complete:** schema-individual selection and alias expansion use
   `SchemaView` ID masks; all imported assertions stay in the global overlay.
3. **Complete for supported positive passes:** preprocessing operates on
   integer IDs for hierarchy, domain/range, sameAs, reflexive, and target-role
   closure.  Target-role chain joins now use compact CSR adjacency storage;
   add reverse-CSR indexing if inverse-heavy benchmarks justify it.
4. **Complete:** preserve a precise fallback matrix for unsupported features
   (notably negative-property helpers) and make diagnostics identify the exact
   reason.
5. **Complete:** benchmark, oracle, and API entrypoints use the shared loader.
   Iterative timing records expose whether every dataset-build refresh stayed
   native and report any per-iteration fallback reason.

**Acceptance gate:** on representative toys and OWL2Bench, fastkg and RDFLib
produce identical normalized ABox/KGraph semantics for every supported
preprocessing plan; no native-path execution decodes/reinterns terms during
normal lowering.

### Phase B — Native preprocessing performance implementation

**Goal:** turn the parity-correct Python adapter algorithms into efficient
integer-native operations.

1. **Substantially complete:** `NativeAssertionOverlay` stores mutable
   type/edge deltas as typed integer arrays, and target-role saturation uses
   per-property array batches plus CSR joins.  SameAs already operates over
   node IDs and array outputs.  Its expansion now skips singleton components,
   avoiding tens of thousands of temporary batches; on OWL2EL-1 this reduced
   sameAs lowering from about 1.18 s to 184 ms while retaining parity.
2. **Substantially complete:** target-role saturation is semi-naive: every
   round joins a changed property against full property indexes, and reuses a
   property's CSR index until that property receives new assertions.  SameAs
   uses direct union-find component closure rather than iterative saturation;
   future work here is only warranted if profiling finds large non-singleton
   components to be a bottleneck.
3. **Substantially complete:** domain/range lowering builds one property-major
   index and takes slices for each relevant predicate, rather than rescanning
   all edges per predicate.  Target-role chain joins already use forward CSR.
   The inverse rule is a direct delta-column swap, so a reverse CSR would add
   memory and construction cost without avoiding a join; retain it as a
   benchmark-triggered option for a future inverse-heavy operation.
4. **Complete for the Phase B acceptance gate:**
   `python -m src.native_preprocessing_benchmark` runs
   isolated profiles and records wall time, per-pass timers, native fallback
   rate, and optional Python-traced peak allocation.  Its initial OWL2EL-1
   single-run baseline (without allocation tracing) measured native hierarchy
   at 110 ms versus RDFLib's 1.81 s, and native atomic domain/range at 114 ms
   versus RDFLib's 370 ms; native Horn domain/range, sameAs, reflexive, and
   target-role passes measured 89, 135, 77, and 265 ms respectively, all with
   a 0% fallback rate.  The harness now also captures Windows working-set
   high-water marks.  Fresh-process fastkg base runs measured OWL2EL-1/-2/-5
   at 4.09/8.24/31.21 s with 488/592/1,186 MiB peak RSS, respectively, and
   all had 0% fallback.  Matched pass timings were 110 ms versus 1.81 s
   (hierarchy) and 114 ms versus 370 ms (atomic domain/range) on OWL2EL-1;
   174 ms versus 2.59 s and 125 ms versus 711 ms on OWL2EL-2.  Three OWL2EL-1
   native runs produced median hierarchy/domain-range kernels of 72.9/81.0 ms
   (end-to-end wall-time standard deviations 93/301 ms).  Three matching
   RDFLib runs gave medians of 1.36 s/366 ms (standard deviations 514/240 ms).
   On OWL2EL-5, fastkg base/hierarchy/atomic end-to-end times were
   31.2/31.3/32.4 s versus RDFLib's 59.3/87.4/77.0 s; the corresponding
   hierarchy and atomic kernels were 526 ms versus 7.70 s and 432 ms versus
   2.42 s.  Fresh-process base peak RSS was 1,186 MiB with fastkg versus
   1,435 MiB with RDFLib at that scale.  Parity coverage remains part of the
   Phase A smoke/CI matrix.

**Acceptance gate:** demonstrate end-to-end speed and memory improvement over
the RDFLib lowering baseline on multiple OWL2Bench scales, with parity tests
still enabled in CI/smoke mode.

### Phase C — Native TBox/RBox representation

**Goal:** RDFLib is no longer required to compile the supported schema
fragment.

**Measurement-driven design constraints:** Phase B shows that the native
materialization kernels are no longer the limiting cost; boundary work is.
Phase C must therefore use one combined fastkg parse and one stable global ID
space for both `SchemaView` and `MutableABox`.  In particular, it must not
parse the data once for the compatibility graph and again to attach the
combined native store.  It should keep numeric payload arrays zero-copy through
native schema compilation and lowering, decode RDF terms only for explicit
debugging/compatibility paths, and replace Python vocabulary alignment rather
than layering another adapter over it.  Every Phase C benchmark should split
parser, schema extraction/compiler, ABox lowering, and KGraph construction.

1. **Complete:** define a versioned `native_schema_v1` export from the same global fastkg
   store as the ABox: stable role-aware node/property/class/datatype IDs,
   COO/type/literal/provenance arrays, and indexed OWL/RDFS schema assertions.
   It must include TBox-only vocabulary, preserve blank-node file scoping and
   RDF 1.1 literal normalization, and make COO canonical rather than requiring
   Python to re-expand CSR.  The C++ payload now supplies structural
   `schema_edge_ids`/`schema_type_ids`, while `NativeRDFStore.native_schema_view()`
   filters those rows by file provenance without remapping IDs.  Schema-only
   properties retain empty CSR slots; OWL2EL-1 vocabulary coverage has no
   missing schema property, class, or datatype relative to the current RDFLib
   schema cache.
2. **Complete:** implement native collection/list traversal and schema maps: class/property
   hierarchy, domains/ranges, inverses, chains, transitivity, reflexivity,
   sameAs/HasKey metadata, and dependency closure inputs.  `native_schema.py`
   now builds these maps over global integer IDs from `native_schema_view()`;
   `assert_native_schema_maps_parity()` matches its supported maps to the
   RDFLib cache on the target-role toy and OWL2EL schema. Anonymous class
   expression semantics and final dependency/DAG compilation are supplied by
   C.4's native schema-reader path.
3. **Complete:** export structural negative-property assertions as semantic
   `source`/`property`/`target`/`file_id` integer records—not the synthetic DAG
   helper predicate—and let lowering choose that helper only at its final
   compatibility boundary.  `native_schema_v1` now provides aligned
   `negative_assertion_*` arrays; normal fastkg lowering filters them by data
   provenance and never graph-walks RDFLib's structural blank nodes.  The
   RDFLib collector remains only as the legacy/no-provenance fallback.
   Record-level and final native-ABox parity pass on the negative-assertion
   toy fixture.
4. **Complete:** port the supported class-expression compiler behind a
   read-only schema-reader protocol so RDFLib and native schema readers can be
   compared side by side.  `NativeSchemaReader` traverses indexed native
   schema COO/type rows (including RDF lists) without constructing an RDFLib
   graph, and `compile_native_class_to_dag()` reuses the established compiler
   with that reader.  The parity harness compares full DAG node fields and
   layers using a shared global mapping; union, inverse/property-chain
   restriction, datatype/nominal, and qualified-cardinality toy cases pass.
   This is intentionally a compatibility compiler that still decodes terms at
   lookup boundaries; eliminating that work is C.5's direct payload path.
5. **Complete:** make `fastkg_payload_to_native_abox()` consume the Phase C
   payload directly and remove `_extend_native_abox_vocabulary()` from normal
   combined fastkg lowering.  The production path now keeps the shared
   store's mapping and global assertion IDs unchanged; vocabulary extension is
   retained only for legacy/no-provenance sidecars and synthetic
   negative-property helper predicates.  A direct-mapping-identity check and
   combined-loader ABox parity pass on native fixtures.  Remaining
   RDFLib-mutation fallbacks are explicit preprocessing feature gaps, not
   vocabulary-alignment work.

**Post-C measurement checkpoint (2026-09-17, one fresh-process run per
profile):** matched `native_preprocessing_benchmark` runs preserve the Phase B
benefit. On OWL2EL-1, fastkg/RDFLib end-to-end times were 4.24/10.32 s (base),
4.66/12.97 s (hierarchy), and 4.89/10.57 s (atomic domain/range); the native
hierarchy and atomic kernels were 71/66 ms versus RDFLib's 1.49 s/347 ms. On
OWL2EL-2, fastkg base was 8.91 s and 609 MiB peak RSS versus RDFLib's 20.46 s
and 703 MiB; hierarchy was 9.39 s and 609 MiB versus 27.13 s and 869 MiB,
with kernels of 153 ms versus 2.91 s. These single-run figures are
directional; retain the Phase B multi-run methodology for any performance
claim intended to be stable across machines.

**Phase status:** **complete.** The reusable
`assert_phase_c_native_schema_acceptance()` matrix now verifies native schema
maps and full constraint DAGs against RDFLib for OWL2Bench `Student`, punned
`Football`, and `PGStudent`, plus final native-ABox/KGraph parity for a mixed
schema-individual/data fixture. The production combined-store path also
preserves mapping identity, so normal fastkg lowering performs no
assertion-array reindexing. Its performance portion is supported by the
checkpoint above.

**Follow-up (in progress):** `NativeSchemaMaps` now also has a parallel
structural-ID sufficient-rule compiler, `compile_native_sufficient_rule_specs()`.
It recursively walks native expression/list IDs and emits normalized positive
rule specifications, including deterministic virtual IDs for union helper
classes. `assert_native_sufficient_rule_spec_parity()` compares these specs to
the existing RDFLib rule compiler before any production dispatch is changed;
the target-role, nested-intersection, and disjunction-chain toys currently
pass. The gate now also covers a numeric datatype-facet toy; fastkg retains
XSD facet rows (`minInclusive`, `minExclusive`, `maxInclusive`, and
`maxExclusive`, plus the other standard lexical facets) in its structural
schema payload. This compiler is intentionally not the production DAG source
yet: remaining complex-expression shapes must first be covered by the same
spec-level gate.

The companion unsupported-shape gate compares the reference compiler's
intentional skips with explicit native structural markers. It currently covers
datatype range consequents, complements, universal restrictions, and
maximum/exact cardinalities on OWL2EL-1, OWL2DL-1, and the negative-conclusion
toy. These are completeness markers, not executable positive rules; adding
their semantics requires a corresponding reference-compiler and DAG-evaluator
extension.

Direct lowering of supported `NativeSufficientRuleSpec` conditions into
`ConstraintDAG` nodes is now implemented in parallel with the reader compiler.
It performs inverse, subproperty, property-chain, and transitive-role expansion
over integer maps and is DAG-parity checked for target-role, datatype-facet,
nested-intersection, and union-helper toys.  The graph-free EL stratified
materializer and the shared fastkg positive-stratified loop now use this
ID-spec lowering by default for each supported consequent.  A per-target
unsupported-expression marker, or a missing concrete synthetic-helper
vocabulary entry, selects the established reader compiler as a narrow
validation fallback; unrelated unsupported axioms do not globally disable the
native path. `compile_dataset_class_to_dag(...,
native_direct_sufficient_rules=True)` remains an explicit API for callers that
want sufficient-rule semantics, while ordinary full class-expression
compilation remains on its existing reader route.

**Structural-compiler measurement (2026-10-16):** on the local completed
OWL2Bench runs, `compile_native_sufficient_rule_specs()` took a median
11.0 ms for OWL2EL-1 (16,639 nodes; 1.76 s combined fastkg load/lower) and
11.9 ms for OWL2EL-5 (100,249 nodes; 13.86 s combined load/lower). The fixed
schema view—not ABox scale—dominates this traversal. Direct per-target DAG
lowering was about 0.19 ms for a representative OWL2EL-1 target. The current
reader rule extraction remains much larger (277–315 ms), but is still needed
for dependency closure during the migration. Therefore C++ expression
compilation is not presently justified as a performance task: retain the
Python ID compiler, cache/reuse its result, and revisit native migration only
if a schema-heavy corpus shows it materially in profiles.

**Native dependency closure (in progress):** the ID-spec layer now builds
consequent, atomic-class dependency, and property indexes without RDF terms
and computes target closures over integer IDs. The graph-free EL stratified
materializer uses that closure by default when every reachable consequent is
covered by the native compiler; it constructs the reader extraction/index
fallback only for a target-local unsupported marker or unresolved helper
vocabulary. Reader/native closure parity is covered for target-role and
anonymous-union-helper toys, and the graph-free runtime smoke remains green.
The shared GPU-DL positive-stratified loop now uses the same target-local
native closure selection and reports it separately in the timing profile. It
does not perform the redundant reader dependency walk for fastkg candidates;
focused sameAs, HasKey, datatype-facet, and union-helper GPU-DL stratified
toys remain in parity. Reader rule extraction/indexing remains for super-DAG
planning and unsupported-shape compatibility, which is the next TBox-side
reader dependency to replace for fully supported schema targets.

The shared fastkg GPU-DL initial dataset now imports the complete native
schema-individual assertion closure, not only schema individuals already
referenced from a data-file seed. This preserves ontology-file ABox facts such
as OWL2Bench's schema-side `FootBall owl:sameAs Football` component while
still filtering out TBox expression syntax. The resulting three-target
OWL2EL-1 fastkg/RDFLib GPU-DL stratified comparison is exact (1,192 members
on both routes); this closes the previously observed alias-reporting gap.

**Acceptance gate:** supported TBox compilation produces equivalent DAGs and
schema maps from native and RDFLib inputs, including mixed schema/ABox files
and punned identifiers; normal fastkg lowering performs no assertion-array
remap or RDF-term decode/reintern loop.

### Phase D — Remove RDFLib from normal production execution

**Goal:** a fastkg-only installation can execute supported TensorKG workflows.

1. **Substantially complete:** make fastkg the default parser and native
   schema compiler for supported syntaxes. `load_reasoning_dataset()` and the
   public `TensorKG.load_files()` API now use `load_fastkg_combined_graphs()`
   under `auto`/`fastkg`: schema and data are parsed once into one global
   store, then exposed only as compatibility graph views. File-backed standard
   DAG queries dispatch through `compile_dataset_class_to_dag()` to the native
   schema reader. Explicit per-file syntax overrides and the remaining
   benchmark/oracle compatibility loaders still use their RDFLib paths pending
   D.2/D.3 cleanup. The public `TensorKG.load_files()` API now additionally
   prefers the bounded graph-free route under its normal
   `data_loader="auto"` / `rdf_compatibility="auto"` defaults for supported
   `gpu-el-lite`, `gpu-el`, and `gpu-el-full` modes; callers retain the legacy
   graph route with `rdf_compatibility="required"`, and auto safely falls back
   when fastkg is unavailable.
   The shared GPU-DL `required` route no longer invokes
   `native_abox_to_rdflib_graph()` for its schema/data pair: it receives two
   provenance-filtered `NativeRDFReader` views over the one parser-global
   store, and their aggregate stays a native read-only view.  This removes the
   eager RDFLib `Graph.add()`/store rebuild that previously dominated this
   hand-off.  OWL2EL-1 GPU-DL stratified parity remains exact for Student,
   Football, and PGStudent (991/2/199), and a converter fail-fast guard plus
   profiler both report zero conversion calls.  The readers still decode RDF
   terms into a small read-only Python traversal surface for legacy consumers;
   replacing those consumers with fully ID-native interfaces remains D.3 work.
2. **In progress:** keep RDFLib as an optional validation/development
   dependency only. `requirements-runtime.txt` now describes the core runtime
   without RDFLib, while `requirements.txt`/`requirements-validation.txt`
   preserve the existing compatibility and parity environment. The remaining
   blocker is code-level: normal fastkg routing still materializes RDFLib
   compatibility graphs and term objects. D.3 will turn unsupported routes
   into explicit feature errors while that boundary is removed.
3. **In progress:** define an explicit `rdf_compatibility` policy
   (`auto`, `required`, or `forbid`) rather than introducing compatibility
   plugins prematurely. `forbid` now raises `NativeRuntimeFeatureError` before
   a file-backed fastkg workflow enters the remaining RDFLib graph layer; its
   message identifies the operation and the validation environment needed.
   The first bounded `forbid` capability is now implemented: combined fastkg
   schema/data input with all graph-mutation preprocessing disabled lowers to
   `KGraph` without constructing schema, data, or ontology compatibility
   graphs, compiles supported class DAGs from the native store, and evaluates
   explicitly supplied targets through `evaluate_native_runtime_targets()`.
   `TensorKG.load_files(..., rdf_compatibility="forbid")` now exposes that
   path publicly for explicit-target `admissibility` and
   `scored_semantic_alignment` queries, and native schema type rows now power
   its default named-class target discovery. Positive class and property
   hierarchy closure, atomic and Horn-safe domain/range closure,
   target-scoped role closure, schema-individual import closure,
   reflexive-property closure, and explicit `owl:sameAs` closure are also
   available in this route when explicitly requested:
   `NativeSchemaMaps` supplies parser-global integer supertype/superproperty
   atomic domain/range maps, and reflexive-property IDs directly to the mutable
   ABox arrays, without a compatibility Graph or RDF-term-to-ID translation.
   Atomic domain/range is property-indexed and excludes literal range objects;
   when hierarchy is enabled it immediately re-closes the newly added type
   rows. Horn-safe domain/range walks the indexed `NativeSchemaReader` to
   extract the existing supported named-class consequences, then lowers those
   consequences through the same global-ID array kernel; it creates no
   compatibility graph. Target-scoped role closure derives its seed properties
   from native DAG dependency reports at `run()` time, then applies the
   existing integer/CSR inverse, subproperty, chain, and transitivity
   saturation over the native reader's RBox view. Schema-individual import
   starts from data-referenced `owl:NamedIndividual` IDs, follows aliases and
   schema-individual links through the shared store, and adds only logical
   assertion rows to the mutable ABox—never TBox/list structure. SameAs uses the
   established native array/union-find closure with the parser-global
   `owl:sameAs` property ID; it propagates positive types/edges over a component
   and completes its directed equality edges after earlier positive passes.
   Singleton `owl:oneOf` consequences also join a typed member with its nominal
   in that same union-find pass, so ordinary positive assertions propagate to
   the nominal without a compatibility graph.  Native schema extraction covers
   direct declarations plus the established `C rdfs:subClassOf [ owl:oneOf
   (a) ]` and either orientation of `owl:equivalentClass` forms.
   HasKey-derived equality is also available through the same native pass:
   complete multi-property value-set signatures use canonical literal IDs and
   evolving union-find representatives for object values, iterating to a
   fixpoint and respecting explicit `differentFrom`/`AllDifferent` pairs.
   (Replicating an input `sameAs` edge may also yield its self edge, matching
   the established compatibility closure.) Reflexive closure uses only nodes active in the logical ABox and
   native literal metadata, so schema-only expression nodes never become
   instance edges. `TensorKG(...,
   native_materialize_hierarchy=True,
   # Choose one domain/range policy:
   native_materialize_atomic_domain_range=True,
   # native_materialize_horn_safe_domain_range=True,
   native_materialize_reflexive_properties=True,
   native_materialize_sameas=True,
   native_materialize_haskey_equality=True,
   native_materialize_target_roles=True,
   native_import_schema_individuals=True,
   rdf_compatibility="forbid")` exposes the same bounded options publicly;
   atomic and Horn-safe domain/range are mutually exclusive alternatives.
   When those native pass switches are omitted, the graph-free API now inherits
   the selected EL profile: `gpu-el-lite` leaves identity closure off,
   `gpu-el` enables sameAs, and `gpu-el-full` enables sameAs plus HasKey.
   Passing an explicit native switch remains an override.
   Graph-free `stratified` mode now also runs the positive sufficient-condition
   fixpoint for `gpu-el-lite`, `gpu-el`, and `gpu-el-full`: rule dependency
   closure still uses the compatibility reader during migration, but supported
   per-target DAG lowering uses native structural ID specs and class rows are
   updated directly in the KGraph until stable.  Negative
   verification/materialization is deliberately excluded from that bounded
   route. Graph-free `filtered_admissibility` now also implements its positive
   stage: native admissibility candidates are fed back as target type rows,
   re-evaluated, and intersected to a necessary-condition fixpoint. Its
   Native blocker recheck now covers the currently supported complete fragment
   without a compatibility graph: named disjoint/complement blockers,
   `differentFrom` against nominal requirements, functional data mismatches,
   and structural negative-property assertion records emitted by fastkg.
   The first native GPU-DL negative-type materialization wrapper also now
   reuses the established closure compiler with a native schema reader and
   native assertion records.  Fastkg-backed GPU-DL stratified execution now
   selects that wrapper automatically while RDFLib/in-memory callers retain
   the reference materializer. Its supported negative fixpoint now runs over
   parser-global integer node/class IDs and KGraph tensor columns.
   `NativeSchemaMaps` now precompiles its supported disjoint, complement,
   atomic/contrapositive, intersection, and De Morgan rule sets as IDs, so
   runtime closure does not instantiate a `NativeSchemaReader`; RDF terms are
   retained only for final diagnostics. `native_schema_v2` additionally emits
   normalized negative-type source/class/file records for structural negative
   property assertions and anonymous complement type assertions; the runtime
   filters these records by provenance without scanning ABox structure.
   Native schema maps are cached per store/file-view selection across repeated
   GPU-DL closures. Fastkg-backed GPU-DL stratified execution also routes its
   supported negative-verification blocker stage through the native runtime
   adapter, retaining the RDFLib blocker materializer only for fallback.
   Its parity matrix covers contrapositive,
   one-sided, disjoint-only, explicit negative-property, anonymous
   `rdf:type`-complement, and De Morgan fixtures.  Multi-file fastkg payloads
   canonicalize blank-node spellings consistently in both node and class
   vocabularies, which is required to join an anonymous class used in a type
   row to the structural expression that defines it.
   Incomplete/disjunctive negative fragments conservatively emit no filtered
   candidates, matching the existing completeness policy. Full negative-type
   materialization and broader conflict reporting remain separate work.
   The graph-free runtime smoke matrix compares public fastkg-only results to
   the RDFLib runner for positive stratified sufficient closure, filtered
   necessary-condition stabilization, and an explicitly enabled disjoint-class
   blocker recheck; all three fixture-level result sets currently match.
   Graph-free target evaluation also materializes the native schema dependency
   closure directly into `KGraph.node_types` before its final query. This
   preserves cases such as `A ⊓ ∃r.B` where `B` is an inferred named class,
   including singleton nominal definitions. The loop compiles only
   dependency-relevant named classes, applies tensor updates on the evaluator
   device, and iterates to a bounded fixpoint. All other requested
   passes/options fail explicitly. The Python mapping/term layer
   still imports RDFLib, so this is a no-compatibility-*graph* milestone—not
   yet a package-installable fastkg-only runtime. Expand the gate
   feature-by-feature as native-only paths replace that term layer.
4. **In progress:** update packaging, documentation, and CI. The
   `native-runtime-smoke` workflow now runs the Phase C parity matrix in the
   validation compatibility environment and separately verifies the bounded
   no-compatibility-Graph runtime path. It also runs a genuinely
   RDFLib-uninstalled `fastkg-parser-runtime` job that parses a fixture using
   only `requirements-runtime.txt` and fastkg. A genuinely RDFLib-uninstalled
   *TensorKG* job is intentionally deferred until D.2 removes RDFLib
   term-layer imports; naming the current job `native-graph-free` prevents
   overstating that coverage.

**Acceptance gate:** benchmark, oracle, and API CLIs run supported gpu-el
workloads without importing RDFLib at runtime.

### Phase E — Broader native ecosystem cleanup

**Goal:** eliminate incidental RDFLib coupling outside graph lowering.

- Replace RDFLib-only export/manipulation helpers where they are on production
  paths.
- Keep adapters only as test fixtures or optional interoperability layers.
- Review third-party oracle/harness tooling separately; those tools may retain
  RDFLib by design without affecting TensorKG runtime dependencies.

## Parity and benchmark protocol

Every native pass needs a named checkpoint using identical inputs:

1. initial logical ABox extraction;
2. schema-individual closure and alias expansion;
3. sameAs components and closure;
4. hierarchy;
5. atomic and Horn-safe domain/range;
6. reflexive properties;
7. targeted role closure;
8. final KGraph semantics and literal metadata.

For each checkpoint, record assertion differences by predicate/class and
separate parser-local blank nodes from semantic differences.  Run toy fixtures
first, then OWL2Bench, then timing/memory comparisons only after parity passes.

## Signed structural expression compiler (GPU-DL follow-on)

**Status:** in progress.  The native negative closure already maintains
monotone positive and negative Boolean planes over a selected named-class
closure.  It now covers exact complements, bounded contraposition,
De Morgan-style named-union bridges, deterministic all-but-one union
elimination, and decomposable anonymous `complementOf NamedClass` routing.
The next stages must retain that sound under-approximation contract: conflicts
are recorded, never resolved by retracting a fact or by explosion.

1. **Virtual signed expression IDs for nested Boolean expressions.** **Initial
   implementation complete.**  The shared compiler now canonicalizes
   anonymous complement, intersection, and union expressions to structural
   virtual IDs, compiles their signed propagation clauses, and evaluates only
   the backwards-reachable signed literals for requested targets.  These IDs
   are currently local tensor columns for the materialization pass rather than
   permanent KGraph vocabulary entries.  Named positive conclusions are
   written back to KGraph; negative conclusions are reported as blockers or
   conflicts.  The same compiler consumes either an RDFLib graph or the
   read-only fastkg `NativeSchemaReader`, so the fastkg GPU-DL path does not
   rebuild an RDFLib schema graph for this feature.  **The production fastkg
   path now compiles these rules directly from native COO/list IDs**, retaining
   structural virtual IDs and avoiding the reader entirely.  Named endpoints
   are translated once at the current-KGraph boundary; anonymous expressions
   remain opaque integer IDs throughout compilation and evaluation.
   A focused parity gate compares the RDFLib and native rule programs modulo
   virtual-ID renaming before inference, and is exercised by the signed toy
   fixtures.
2. **Target-scoped closure only.** Seed the signed compiler from requested
   GPU-DL targets and traverse just their positive/negative dependency
   closure. The working tensors must remain proportional to active
   nodes-by-expression-atoms, not all ontology expressions.
3. **Keep symbolic existentials separate.** Reuse the existing positive
   anonymous-existential helper for witness-free class routing. A signed
   expression ID must not be treated as a fresh ABox individual, an edge, a
   cardinality witness, or an equality participant.
4. **Monotone two-plane execution and conflict reporting.** Run `P(E)` and
   `N(E)` as independent increasing planes; record `P(E) & N(E)` as a
   conflict/blocker status. **The ID-native signed-expression planes now run
   on the requested evaluator device** and transfer results back to CPU only
   after their fixed point for KGraph/reporting updates. CPU/CUDA parity has
   passed on the signed fixtures. Explicit negative type assertions now seed
   this same native signed program, so production fastkg GPU-DL no longer
   chains a separate named negative-ID closure before anonymous-expression
   reasoning. The retired helper remains only as unused compatibility code
   pending its removal after the wider native-runtime smoke matrix.
5. **Only then evaluate restricted existential/universal duality.** In
   particular, `not exists r.E` entails a universal negative condition, not a
   local child negation. Add it only with explicit edge-completeness and
   open-world guards; unrestricted universal, cardinality, and witness
   reasoning remain outside this phase.

The signed toy matrix records both supported behavior and boundaries:
contraposition, anonymous simple complement routing, binary/n-ary union
elimination, intersection propagation, compound nested complements, and
`not exists`/`forall not` duality. Boundary fixtures remain expected-sound-
incomplete until the corresponding stage is complete.

## Near-term next action

Complete multi-scale Phase B measurements, then build the shared native schema
view in Phase C; add reverse-CSR indexing only if inverse-heavy workloads show
it is worthwhile.
