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

1. Store mutable type/edge deltas in ID form; avoid Python RDF-term sets in
   operational passes.
2. Implement semi-naive deltas for sameAs and target-role saturation.
3. Add indexed domain/range and inverse/chain joins using CSR and reverse CSR
   where beneficial.
4. Benchmark each pass separately, including memory allocation and fallback
   rates.

**Acceptance gate:** demonstrate end-to-end speed and memory improvement over
the RDFLib lowering baseline on multiple OWL2Bench scales, with parity tests
still enabled in CI/smoke mode.

### Phase C — Native TBox/RBox representation

**Goal:** RDFLib is no longer required to compile the supported schema
fragment.

1. Extend fastkg exports or add a native schema view for OWL/RDFS triples,
   lists, restrictions, property axioms, and annotations needed by the
   supported compiler.
2. Implement native collection/list traversal and schema maps: class/property
   hierarchy, domains/ranges, inverses, chains, transitivity, reflexivity,
   sameAs/HasKey metadata, and dependency closure inputs.
3. Port the supported class-expression compiler behind a schema protocol so
   RDFLib and native schema readers can be compared side by side.

**Acceptance gate:** supported TBox compilation produces equivalent DAGs and
schema maps from native and RDFLib inputs, including mixed schema/ABox files
and punned identifiers.

### Phase D — Remove RDFLib from normal production execution

**Goal:** a fastkg-only installation can execute supported TensorKG workflows.

1. Make fastkg the default parser and native schema compiler for supported
   syntaxes.
2. Keep RDFLib as an optional validation/development dependency only.
3. Define clear feature errors or optional compatibility plugins for RDFLib-only
   constructs until native support exists.
4. Update packaging, documentation, and CI to test both `fastkg-only` and
   `fastkg + rdflib validation` environments.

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

## Near-term next action

Make the final vocabulary alignment conditional on the eventual native schema
view, benchmark each native pass independently, and add reverse-CSR indexing
only if inverse-heavy workloads show it is worthwhile.
