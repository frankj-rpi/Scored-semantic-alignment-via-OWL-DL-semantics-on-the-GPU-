"""Pass-level rdflib/native ABox parity helpers.

The comparison is deliberately over RDF terms, rather than native IDs.  It is
therefore a stable boundary check for every preprocessing pass while the native
store retains its own compact, implementation-specific vocabulary.
"""
from __future__ import annotations

from collections import defaultdict
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import OWL, RDF, RDFS

from .rdf_adapter import NativeABoxAdapter
from .native_rdf_store import _DECLARATION_TYPES, _SCHEMA_PREDICATES


@dataclass(frozen=True)
class SameAsComponentReport:
    """Compact equality diagnostic which never materializes the closure."""
    asserted_edges: int
    nontrivial_components: int
    largest_component: int
    implied_sameas_edges: int
    propagated_type_upper_bound: int
    propagated_edge_upper_bound: int


@dataclass(frozen=True)
class NativeLoweringMatrixReport:
    """Result of the supported native-lowering acceptance matrix."""
    profiles: tuple[str, ...]
    native_profiles: tuple[str, ...]

def rdflib_abox_assertions(graph: Graph) -> set[tuple]:
    return {(s, p, o) for s, p, o in graph
            if p not in _SCHEMA_PREDICATES and not (p == RDF.type and o in _DECLARATION_TYPES)}


def native_abox_assertions(native_abox) -> set[tuple]:
    adapter = NativeABoxAdapter(native_abox)
    edges = adapter.edge_triples()
    return {(s, RDF.type, c) for s, c in adapter.type_pairs()} | set(zip(edges.subjects, edges.predicates, edges.objects))


def assertions_graph(assertions: set[tuple]) -> Graph:
    graph = Graph()
    for triple in assertions:
        graph.add(triple)
    return graph


def _assertion_sets_match(expected: set[tuple], actual: set[tuple]) -> bool:
    """Use exact equality whenever RDF bnode alpha-renaming is irrelevant."""
    contains_bnode = any(
        isinstance(term, BNode)
        for triple in expected | actual
        for term in triple
    )
    return expected == actual if not contains_bnode else isomorphic(
        assertions_graph(expected), assertions_graph(actual)
    )


def _without_bnode_assertions(assertions: set[tuple]) -> set[tuple]:
    """Keep the hierarchy checkpoint linear despite parser-local bnode IDs.

    Negative-property assertion records require a separate negative-helper
    path and cannot take the native hierarchy fast path.  Their bnode-shaped
    records are therefore intentionally outside this static hierarchy check.
    """
    return {
        triple for triple in assertions
        if not any(isinstance(term, BNode) for term in triple)
    }


def assert_initial_abox_parity(graph: Graph, native_abox) -> None:
    expected, actual = rdflib_abox_assertions(graph), native_abox_assertions(native_abox)
    # A parser is free to mint different blank-node identifiers.  The role
    # view must therefore agree modulo bnode renaming, not by Python identity.
    if not _assertion_sets_match(expected, actual):
        missing = sorted(expected - actual, key=repr)
        extra = sorted(actual - expected, key=repr)
        def preview(rows: list[tuple]) -> str:
            return "; ".join(repr(row) for row in rows[:3]) or "none"
        raise AssertionError(
            "initial ABox parity failed: "
            f"rdflib-only={len(missing)} ({preview(missing)}); "
            f"native-only={len(extra)} ({preview(extra)})"
        )


def assert_combined_file_initial_parity(schema_paths, data_paths) -> None:
    """Parse a schema+ABox once natively and validate its logical ABox view.

    This is intentionally the first checkpoint in the pass-by-pass harness:
    later mismatches can only be attributed to preprocessing, not parsing,
    provenance, term conversion, or schema/ABox role selection.
    """
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import load_rdflib_graph

    paths = [*schema_paths, *data_paths]
    reference = load_rdflib_graph(paths)
    native_view = NativeRDFStore.from_fastkg_payload(load_files(paths)).abox_view()
    assert_initial_abox_parity(reference, native_view)


def assert_explicit_sameas_parity(graph: Graph, native_abox) -> None:
    """Compare the explicit-``owl:sameAs`` closure at a pass boundary.

    Singleton nominal and ``hasKey`` equality sources deliberately remain out
    of this checkpoint: they require compiled TBox information and will get
    their own named checkpoint.  This makes a failure here unambiguously an
    equality-edge propagation bug.
    """
    from .ontology_parse import _copy_graph, _materialize_sameas_closure_in_place

    expected = _copy_graph(assertions_graph(rdflib_abox_assertions(graph)))
    # This checkpoint deliberately covers only asserted owl:sameAs.  Build a
    # minimal equality schema rather than passing ``expected`` itself, because
    # the latter may also contain functional/inverse-functional declarations
    # whose independent equality sources belong to a later checkpoint.
    explicit_sameas_schema = Graph()
    for triple in expected.triples((None, OWL.sameAs, None)):
        explicit_sameas_schema.add(triple)
    _materialize_sameas_closure_in_place(
        expected,
        ontology_graph=explicit_sameas_schema,
        singleton_nominals={},
        has_key_axioms={},
    )
    actual_abox = deepcopy(native_abox)
    NativeABoxAdapter(actual_abox).materialize_sameas()
    actual = assertions_graph(native_abox_assertions(actual_abox))
    if not _assertion_sets_match(set(expected), set(actual)):
        raise AssertionError(
            "explicit owl:sameAs parity failed: "
            f"rdflib assertions={len(expected)}, native assertions={len(actual)}"
        )


def assert_combined_file_explicit_sameas_parity(schema_paths, data_paths) -> None:
    """Run the explicit equality checkpoint after combined-file role filtering."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import load_rdflib_graph

    paths = [*schema_paths, *data_paths]
    reference = load_rdflib_graph(paths)
    native_view = NativeRDFStore.from_fastkg_payload(load_files(paths)).abox_view()
    assert_explicit_sameas_parity(reference, native_view)


def _sameas_components(assertions: set[tuple]) -> tuple[set[frozenset], SameAsComponentReport]:
    """Return non-singleton components and conservative closure work bounds."""
    parent: dict[object, object] = {}

    def find(term):
        parent.setdefault(term, term)
        while parent[term] != term:
            parent[term] = parent[parent[term]]
            term = parent[term]
        return term

    def union(left, right) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    sameas_edges = 0
    for subject, predicate, obj in assertions:
        if predicate == OWL.sameAs and not isinstance(subject, Literal) and not isinstance(obj, Literal):
            union(subject, obj)
            sameas_edges += 1
    grouped: dict[object, set[object]] = defaultdict(set)
    for term in parent:
        grouped[find(term)].add(term)
    components = {frozenset(members) for members in grouped.values() if len(members) > 1}

    types_by_subject: dict[object, set[object]] = defaultdict(set)
    outgoing_by_subject: dict[object, set[tuple[object, object]]] = defaultdict(set)
    incoming_by_object: dict[object, set[tuple[object, object]]] = defaultdict(set)
    for subject, predicate, obj in assertions:
        if predicate == RDF.type:
            types_by_subject[subject].add(obj)
        elif predicate != OWL.sameAs:
            outgoing_by_subject[subject].add((predicate, obj))
            incoming_by_object[obj].add((subject, predicate))
    type_bound = edge_bound = 0
    for members in components:
        size = len(members)
        type_bound += size * len(set().union(*(types_by_subject[member] for member in members)))
        # Each side of an ordinary edge can expand independently; this is an
        # upper bound, not a request to construct all those triples.
        edge_bound += size * len(set().union(*(outgoing_by_subject[member] for member in members)))
        edge_bound += size * len(set().union(*(incoming_by_object[member] for member in members)))
    return components, SameAsComponentReport(
        asserted_edges=sameas_edges,
        nontrivial_components=len(components),
        largest_component=max((len(component) for component in components), default=0),
        implied_sameas_edges=sum(len(component) * (len(component) - 1) for component in components),
        propagated_type_upper_bound=type_bound,
        propagated_edge_upper_bound=edge_bound,
    )


def assert_explicit_sameas_component_parity(graph: Graph, native_abox) -> SameAsComponentReport:
    """Validate equality discovery and report its bounded downstream impact.

    Unlike :func:`assert_explicit_sameas_parity`, this stays linear in the
    input assertions plus the size of the equality components.  It is the
    appropriate OWL2Bench-scale diagnostic.
    """
    expected_components, expected_report = _sameas_components(rdflib_abox_assertions(graph))
    actual_components, actual_report = _sameas_components(native_abox_assertions(native_abox))
    if expected_components != actual_components:
        missing = sorted(expected_components - actual_components, key=lambda component: tuple(sorted(map(str, component))))
        extra = sorted(actual_components - expected_components, key=lambda component: tuple(sorted(map(str, component))))
        raise AssertionError(
            "explicit owl:sameAs component parity failed: "
            f"rdflib-only-components={len(missing)}, native-only-components={len(extra)}"
        )
    if expected_report != actual_report:
        raise AssertionError(f"sameAs component impact differs: rdflib={expected_report}, native={actual_report}")
    return actual_report


def assert_combined_file_sameas_component_parity(schema_paths, data_paths) -> SameAsComponentReport:
    """Run the linear equality diagnostic for a combined native RDF store."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import load_rdflib_graph

    paths = [*schema_paths, *data_paths]
    reference = load_rdflib_graph(paths)
    native_view = NativeRDFStore.from_fastkg_payload(load_files(paths)).abox_view()
    return assert_explicit_sameas_component_parity(reference, native_view)


def assert_hierarchy_parity(schema_graph: Graph, abox_graph: Graph, native_abox) -> None:
    """Compare the static class/property hierarchy preprocessing pass.

    Domain/range, equality, reflexivity, and target-role materialization are
    intentionally excluded.  A failure is consequently localized to the two
    closed maps consumed by the fastkg native hierarchy path.
    """
    from .ontology_parse import (
        _copy_graph,
        _align_source_native_abox_vocabulary,
        _materialize_hierarchy_closure_in_place,
        _materialize_native_abox_hierarchy,
        build_reasoning_build_cache,
    )

    cache = build_reasoning_build_cache(schema_graph)
    expected = _copy_graph(assertions_graph(rdflib_abox_assertions(abox_graph)))
    _materialize_hierarchy_closure_in_place(
        expected,
        subclass_supers=cache.preprocessing_class_supers,
        subproperty_supers=cache.subproperty_supers,
    )
    aligned_abox = _align_source_native_abox_vocabulary(
        deepcopy(native_abox),
        schema_property_terms=cache.schema_property_terms,
        schema_class_terms=cache.schema_class_terms,
        schema_datatype_terms=cache.schema_datatype_terms,
    )
    actual_abox = _materialize_native_abox_hierarchy(
        aligned_abox,
        subclass_supers=cache.preprocessing_class_supers,
        subproperty_supers=cache.subproperty_supers,
    )
    actual = assertions_graph(native_abox_assertions(actual_abox))
    expected_assertions = _without_bnode_assertions(set(expected))
    actual_assertions = _without_bnode_assertions(set(actual))
    if not _assertion_sets_match(expected_assertions, actual_assertions):
        raise AssertionError(
            "hierarchy parity failed: "
            f"rdflib-only={len(expected_assertions - actual_assertions)}, "
            f"native-only={len(actual_assertions - expected_assertions)}"
        )


def assert_combined_file_hierarchy_parity(schema_paths, data_paths) -> None:
    """Run the static hierarchy checkpoint for a combined native RDF store."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import load_rdflib_graph

    paths = [*schema_paths, *data_paths]
    schema = load_rdflib_graph(schema_paths)
    reference = load_rdflib_graph(paths)
    native_view = NativeRDFStore.from_fastkg_payload(load_files(paths)).abox_view()
    assert_hierarchy_parity(schema, reference, native_view)


def assert_domain_range_parity(
    schema_graph: Graph,
    abox_graph: Graph,
    native_abox,
    *,
    consequence_mode: str,
) -> None:
    """Compare hierarchy → domain/range → class-hierarchy preprocessing.

    ``atomic`` and ``horn`` select the exact cached schema consequence maps
    used by the existing rdflib pass.  Reapplying hierarchy to all native type
    assertions is equivalent to seeding only newly-added domain/range types,
    while keeping this checkpoint compact and declarative.
    """
    from .ontology_parse import (
        _align_source_native_abox_vocabulary,
        _copy_graph,
        _materialize_domain_range_closure_in_place,
        _materialize_hierarchy_closure_in_place,
        _materialize_native_abox_hierarchy,
        build_reasoning_build_cache,
    )

    cache = build_reasoning_build_cache(schema_graph)
    maps = {
        "atomic": (cache.atomic_domain_consequents, cache.atomic_range_consequents),
        "horn": (cache.horn_domain_consequents, cache.horn_range_consequents),
    }
    try:
        domains, ranges = maps[consequence_mode]
    except KeyError as exc:
        raise ValueError("consequence_mode must be 'atomic' or 'horn'") from exc

    expected = _copy_graph(assertions_graph(rdflib_abox_assertions(abox_graph)))
    _materialize_hierarchy_closure_in_place(
        expected,
        subclass_supers=cache.preprocessing_class_supers,
        subproperty_supers=cache.subproperty_supers,
    )
    _materialize_domain_range_closure_in_place(
        expected,
        domain_consequents=domains,
        range_consequents=ranges,
    )
    _materialize_hierarchy_closure_in_place(
        expected,
        subclass_supers=cache.preprocessing_class_supers,
    )

    aligned = _align_source_native_abox_vocabulary(
        deepcopy(native_abox),
        schema_property_terms=cache.schema_property_terms,
        schema_class_terms=cache.schema_class_terms,
        schema_datatype_terms=cache.schema_datatype_terms,
    )
    actual_abox = _materialize_native_abox_hierarchy(
        aligned,
        subclass_supers=cache.preprocessing_class_supers,
        subproperty_supers=cache.subproperty_supers,
    )
    NativeABoxAdapter(actual_abox).materialize_domain_range(domains=domains, ranges=ranges)
    actual_abox = _materialize_native_abox_hierarchy(
        actual_abox,
        subclass_supers=cache.preprocessing_class_supers,
        subproperty_supers={},
    )
    expected_assertions = _without_bnode_assertions(set(expected))
    actual_assertions = _without_bnode_assertions(native_abox_assertions(actual_abox))
    if not _assertion_sets_match(expected_assertions, actual_assertions):
        raise AssertionError(
            f"{consequence_mode} domain/range parity failed: "
            f"rdflib-only={len(expected_assertions - actual_assertions)}, "
            f"native-only={len(actual_assertions - expected_assertions)}"
        )


def assert_combined_file_domain_range_parity(schema_paths, data_paths, *, consequence_mode: str) -> None:
    """Run one domain/range checkpoint against a combined native RDF store."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import load_rdflib_graph

    paths = [*schema_paths, *data_paths]
    schema = load_rdflib_graph(schema_paths)
    reference = load_rdflib_graph(paths)
    native_view = NativeRDFStore.from_fastkg_payload(load_files(paths)).abox_view()
    assert_domain_range_parity(schema, reference, native_view, consequence_mode=consequence_mode)


def _kgraph_semantics(kg, mapping) -> tuple[set[tuple], dict[Literal, tuple[object | None, float | None]]]:
    """Decode CSR/type tensors to RDF terms for index-independent comparison."""
    assertions: set[tuple] = set()
    for node_idx, class_idx in kg.node_types.nonzero(as_tuple=False).tolist():
        triple = (mapping.node_terms[node_idx], RDF.type, mapping.class_terms[class_idx])
        if not any(isinstance(term, BNode) for term in triple):
            assertions.add(triple)
    for prop_idx, (offsets, neighbors) in enumerate(zip(kg.offsets_p, kg.neighbors_p)):
        offsets_list, neighbors_list = offsets.tolist(), neighbors.tolist()
        for source_idx in range(kg.num_nodes):
            for edge_idx in range(offsets_list[source_idx], offsets_list[source_idx + 1]):
                triple = (mapping.node_terms[source_idx], mapping.prop_terms[prop_idx], mapping.node_terms[neighbors_list[edge_idx]])
                if not any(isinstance(term, BNode) for term in triple):
                    assertions.add(triple)
    literal_metadata: dict[Literal, tuple[object | None, float | None]] = {}
    for node_idx, term in enumerate(mapping.node_terms):
        if not isinstance(term, Literal):
            continue
        datatype_idx = int(kg.literal_datatype_idx[node_idx])
        # A global-ID native store can retain inert schema-only literal nodes.
        # They have no assertion row or literal metadata and are outside the
        # logical ABox semantics being compared here.
        if datatype_idx < 0:
            continue
        datatype = mapping.datatype_terms[datatype_idx] if datatype_idx >= 0 else None
        numeric = float(kg.literal_numeric_value[node_idx])
        literal_metadata[term] = (datatype, None if numeric != numeric else numeric)
    return assertions, literal_metadata


def assert_kgraph_lowering_parity(expected_abox, actual_abox) -> None:
    """Validate type matrix, property CSR, and literal tensor metadata."""
    from .ontology_parse import native_abox_to_kgraph

    expected_kg = native_abox_to_kgraph(expected_abox)
    actual_kg = native_abox_to_kgraph(actual_abox)
    expected_assertions, expected_literals = _kgraph_semantics(expected_kg, expected_abox.mapping)
    actual_assertions, actual_literals = _kgraph_semantics(actual_kg, actual_abox.mapping)
    # RDFLib's hierarchy preprocessor expands owl:AllDifferent into explicit
    # owl:differentFrom edges.  Native lowering keeps the same semantic pairs
    # in KGraph's dedicated cardinality field instead of duplicating edges.
    expected_assertions = {triple for triple in expected_assertions if triple[1] != OWL.differentFrom}
    actual_assertions = {triple for triple in actual_assertions if triple[1] != OWL.differentFrom}
    if expected_assertions != actual_assertions:
        raise AssertionError(
            "KGraph lowering assertion parity failed: "
            f"rdflib-only={len(expected_assertions - actual_assertions)}, "
            f"native-only={len(actual_assertions - expected_assertions)}"
        )
    if expected_literals != actual_literals:
        raise AssertionError(
            "KGraph literal metadata parity failed: "
            f"rdflib-only={len(expected_literals.items() - actual_literals.items())}, "
            f"native-only={len(actual_literals.items() - expected_literals.items())}"
        )
    def different_pairs(kg, mapping):
        return {
            (mapping.node_terms[left], mapping.node_terms[right])
            for left, right in (kg.different_from_pairs or ())
        }
    if different_pairs(expected_kg, expected_abox.mapping) != different_pairs(actual_kg, actual_abox.mapping):
        raise AssertionError("KGraph differentFrom-pair parity failed")


def assert_owl2bench_native_lowering_matrix(
    schema_paths,
    data_paths,
    *,
    target_class: str = "http://benchmark/OWL2Bench#Student",
) -> NativeLoweringMatrixReport:
    """Acceptance matrix for each independently supported native EL pass.

    Profiles intentionally enable one native preprocessing family at a time:
    this tests every supported lowering kernel without silently treating an
    unsupported multi-pass composition as part of the native contract.
    """
    from .ontology_parse import (
        attach_fastkg_native_store_if_available,
        build_reasoning_dataset_from_graphs,
        load_data_graph,
        load_rdflib_graph,
    )

    schema_list, data_list = list(schema_paths), list(data_paths)
    schema_graph = load_rdflib_graph(schema_list)
    reference_data_graph = load_data_graph(data_list, data_loader="rdflib")
    native_data_graph = load_data_graph(data_list, data_loader="fastkg")
    attach_fastkg_native_store_if_available(
        native_data_graph,
        schema_paths=schema_list,
        data_paths=data_list,
        data_loader="fastkg",
    )
    base = dict(
        materialize_hierarchy=False,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    profiles = {
        "base": {},
        "hierarchy": {"materialize_hierarchy": True},
        "atomic_domain_range": {"materialize_atomic_domain_range": True},
        "horn_domain_range": {"materialize_horn_safe_domain_range": True},
        "sameas": {"materialize_sameas": True},
        "reflexive": {"materialize_reflexive_properties": True},
        "target_roles": {"materialize_target_roles": True, "target_classes": [URIRef(target_class)]},
    }
    passed: list[str] = []
    for name, overrides in profiles.items():
        options = {**base, **overrides}
        reference = build_reasoning_dataset_from_graphs(
            schema_graph=schema_graph,
            data_graph=reference_data_graph,
            **options,
        )
        native = build_reasoning_dataset_from_graphs(
            schema_graph=schema_graph,
            data_graph=native_data_graph,
            **options,
        )
        if not native.preprocessing_timings.used_native_abox_lowering:
            raise AssertionError(
                f"OWL2Bench native matrix profile {name!r} fell back: "
                + "; ".join(native.preprocessing_timings.native_abox_fallback_reasons)
            )
        try:
            assert_kgraph_lowering_parity(reference.native_abox, native.native_abox)
        except AssertionError as exc:
            raise AssertionError(f"OWL2Bench native matrix profile {name!r}: {exc}") from exc
        passed.append(name)
    return NativeLoweringMatrixReport(tuple(profiles), tuple(passed))


def assert_native_schema_maps_parity(schema_paths) -> None:
    """Compare the Phase C.2 ID schema maps with the RDFLib reference cache."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .native_schema import build_native_schema_maps
    from .ontology_parse import (
        _collect_all_different_pairs,
        _collect_has_key_axioms,
        _collect_inverse_properties,
        _collect_property_chains,
        _collect_singleton_nominal_axiom_consequents,
        _collect_transitive_properties,
        build_reasoning_build_cache,
        collect_property_expression_axioms,
        load_rdflib_graph,
    )

    paths = list(schema_paths)
    graph = load_rdflib_graph(paths)
    store = NativeRDFStore.from_fastkg_payload(load_files(paths))
    native = build_native_schema_maps(store, schema_file_ids=range(len(paths)))
    mapping = store.abox.mapping

    def props(values):
        return {mapping.prop_terms[key]: tuple(mapping.prop_terms[value] for value in vals) for key, vals in values.items()}

    def classes(values):
        return {mapping.class_terms[key]: tuple(mapping.class_terms[value] for value in vals) for key, vals in values.items()}

    def expressions(values):
        return {mapping.prop_terms[key]: tuple(mapping.node_terms[value] for value in vals) for key, vals in values.items()}

    cache = build_reasoning_build_cache(graph)
    expected_direct_classes: dict[Identifier, set[Identifier]] = defaultdict(set)
    expected_direct_props: dict[URIRef, set[URIRef]] = defaultdict(set)
    for child, _pred, parent in graph.triples((None, RDFS.subClassOf, None)):
        expected_direct_classes[child].add(parent)
    for child, _pred, parent in graph.triples((None, RDFS.subPropertyOf, None)):
        if isinstance(child, URIRef) and isinstance(parent, URIRef):
            expected_direct_props[child].add(parent)

    if {key: set(value) for key, value in classes(native.direct_class_supers).items()} != expected_direct_classes:
        raise AssertionError("native direct class hierarchy parity failed")
    if {key: set(value) for key, value in props(native.direct_property_supers).items()} != expected_direct_props:
        raise AssertionError("native direct property hierarchy parity failed")
    expected_property_supers = {key: value for key, value in cache.subproperty_supers.items() if value}
    if {key: set(value) for key, value in props(native.property_supers).items()} != expected_property_supers:
        raise AssertionError("native transitive property hierarchy parity failed")

    axioms = collect_property_expression_axioms(graph)
    expected_domains = {prop: tuple(axiom.domain_expressions) for prop, axiom in axioms.items() if axiom.domain_expressions}
    expected_ranges = {prop: tuple(axiom.range_expressions) for prop, axiom in axioms.items() if axiom.range_expressions}
    if expressions(native.domain_expressions) != expected_domains:
        raise AssertionError("native domain-expression parity failed")
    if expressions(native.range_expressions) != expected_ranges:
        raise AssertionError("native range-expression parity failed")

    expected_inverses = _collect_inverse_properties(graph)
    if {key: set(value) for key, value in props(native.inverses).items()} != expected_inverses:
        raise AssertionError("native inverse-property parity failed")
    expected_chains = _collect_property_chains(graph)
    actual_chains = {
        mapping.prop_terms[key]: [tuple(mapping.prop_terms[item] for item in chain) for chain in chains]
        for key, chains in native.property_chains.items()
    }
    if actual_chains != expected_chains:
        raise AssertionError("native property-chain parity failed")
    if {mapping.prop_terms[item] for item in native.transitive_properties} != _collect_transitive_properties(graph):
        raise AssertionError("native transitive-property parity failed")
    expected_reflexive = {
        prop for prop, _pred, _obj in graph.triples((None, RDF.type, OWL.ReflexiveProperty)) if isinstance(prop, URIRef)
    }
    if {mapping.prop_terms[item] for item in native.reflexive_properties} != expected_reflexive:
        raise AssertionError("native reflexive-property parity failed")

    expected_nominals = _collect_singleton_nominal_axiom_consequents(graph)
    actual_nominals = {mapping.class_terms[key]: mapping.node_terms[value] for key, value in native.singleton_nominals.items()}
    if actual_nominals != expected_nominals:
        raise AssertionError("native singleton-nominal parity failed")
    expected_keys = _collect_has_key_axioms(graph)
    actual_keys = {mapping.class_terms[key]: tuple(mapping.prop_terms[value] for value in vals) for key, vals in native.has_key_axioms.items()}
    if actual_keys != expected_keys:
        raise AssertionError("native HasKey parity failed")
    expected_sameas = {
        (left, right) for left, _pred, right in graph.triples((None, OWL.sameAs, None))
    }
    actual_sameas = {
        (mapping.node_terms[left], mapping.node_terms[right])
        for left, right in native.explicit_sameas_pairs
    }
    if actual_sameas != expected_sameas:
        raise AssertionError("native explicit sameAs parity failed")
    expected_different = {tuple(sorted(pair, key=str)) for pair in _collect_all_different_pairs(graph)}
    actual_different = {tuple(sorted((mapping.node_terms[left], mapping.node_terms[right]), key=str)) for left, right in native.all_different_pairs}
    if actual_different != expected_different:
        raise AssertionError("native AllDifferent parity failed")


def assert_native_negative_property_records_parity(schema_paths, data_paths) -> None:
    """Ensure fastkg semantic negative records match RDFLib structural decoding."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import _collect_negative_property_assertions, load_rdflib_graph

    schema_list, data_list = list(schema_paths), list(data_paths)
    expected = _collect_negative_property_assertions(load_rdflib_graph(data_list))
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    mapping = store.abox.mapping
    data_file_ids = set(range(len(schema_list), len(schema_list) + len(data_list)))
    actual = {
        (
            mapping.node_terms[int(source)],
            mapping.prop_terms[int(prop)],
            mapping.node_terms[int(target)],
        )
        for source, prop, target, file_id in zip(
            store.negative_assertion_sources,
            store.negative_assertion_properties,
            store.negative_assertion_targets,
            store.negative_assertion_file_ids,
        )
        if int(file_id) in data_file_ids
    }
    if actual != expected:
        raise AssertionError(
            "native negative-property record parity failed: "
            f"rdflib-only={len(expected - actual)}, native-only={len(actual - expected)}"
        )


def assert_native_class_expression_dag_parity(schema_paths, data_paths, target_classes) -> None:
    """Compare the RDFLib and native-schema readers through one DAG compiler.

    Both compilations intentionally share fastkg's global mapping: this makes
    a mismatch in an actual constraint field observable, rather than hiding it
    behind independently allocated vocabulary IDs.
    """
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import (
        compile_class_to_dag,
        compile_native_class_to_dag,
        load_rdflib_graph,
    )

    schema_list, data_list = list(schema_paths), list(data_paths)
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    reference_graph = load_rdflib_graph(schema_list)

    def signature(dag):
        return (
            dag.root_idx,
            tuple(tuple(layer) for layer in dag.layers),
            tuple(
                (
                    node.ctype, node.class_idx, node.node_idx, node.datatype_idx,
                    node.numeric_min, node.numeric_max, node.min_inclusive,
                    node.max_inclusive, node.prop_idx, node.prop_direction,
                    node.cardinality_target, node.cardinality_delta,
                    node.cardinality_agg,
                    tuple(node.child_indices or ()), node.intersection_agg,
                    node.scale_factor,
                )
                for node in dag.nodes
            ),
        )

    for target_class in target_classes:
        expected = compile_class_to_dag(reference_graph, store.abox.mapping, target_class)
        actual = compile_native_class_to_dag(
            store,
            target_class,
            schema_file_ids=range(len(schema_list)),
        )
        if signature(actual) != signature(expected):
            raise AssertionError(f"native class-expression DAG parity failed for {target_class!r}")


def assert_native_sufficient_rule_spec_parity(schema_paths, data_paths=()) -> None:
    """Compare reference normalized rules with the new ID-native compiler.

    This is the migration gate for the structural compiler.  It deliberately
    compares rule *specifications*, before any DAG lowering or production
    dispatch changes can hide an extraction mismatch.
    """
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .native_schema import compile_native_sufficient_rule_specs
    from .ontology_parse import collect_normalized_sufficient_condition_rules, load_rdflib_graph

    schema_list, data_list = list(schema_paths), list(data_paths)
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    mapping = store.abox.mapping
    actual = compile_native_sufficient_rule_specs(store, schema_file_ids=range(len(schema_list)))
    expected = collect_normalized_sufficient_condition_rules(load_rdflib_graph(schema_list))

    helper_ids = actual.synthetic_helper_class_ids

    def condition_signature(condition):
        kind = condition.kind.value
        class_id = None
        if condition.class_term is not None:
            class_id = mapping.class_to_idx.get(condition.class_term, helper_ids.get(condition.class_term))
        node_id = mapping.node_to_idx.get(condition.node_term) if condition.node_term is not None else None
        datatype_id = mapping.datatype_to_idx.get(condition.datatype_term) if condition.datatype_term is not None else None
        prop_id = mapping.prop_to_idx.get(condition.prop_term) if condition.prop_term is not None else None
        return (
            kind, class_id, node_id, datatype_id, condition.numeric_min,
            condition.numeric_max, condition.min_inclusive, condition.max_inclusive, prop_id,
            condition.prop_direction.value, condition.cardinality_target,
            tuple(condition_signature(child) for child in condition.children),
        )

    expected_rows = {
        (
            mapping.class_to_idx.get(rule.consequent_class, helper_ids.get(rule.consequent_class)),
            condition_signature(rule.antecedent),
            rule.source_kind,
            tuple(sorted(rule.tags)),
        )
        for rule in expected.rules
    }
    actual_rows = {
        (
            rule.consequent_class_id,
            (
                rule.antecedent.kind, rule.antecedent.class_id, rule.antecedent.node_id,
                rule.antecedent.datatype_id, rule.antecedent.numeric_min,
                rule.antecedent.numeric_max, rule.antecedent.min_inclusive,
                rule.antecedent.max_inclusive, rule.antecedent.prop_id,
                rule.antecedent.prop_direction, rule.antecedent.cardinality_target,
                tuple(condition_signature_from_native(child) for child in rule.antecedent.children),
            ),
            rule.source_kind,
            tuple(sorted(rule.tags)),
        )
        for rule in actual.rules
    }
    if expected_rows != actual_rows:
        def preview(rows):
            return "; ".join(repr(row) for row in sorted(rows, key=repr)[:2]) or "none"
        raise AssertionError(
            "native sufficient-rule spec parity failed: "
            f"rdflib-only={len(expected_rows - actual_rows)} ({preview(expected_rows - actual_rows)}), "
            f"native-only={len(actual_rows - expected_rows)} ({preview(actual_rows - expected_rows)})"
        )


def assert_native_signed_expression_rule_parity(schema_paths, data_paths=()) -> None:
    """Compare signed Boolean programs modulo anonymous virtual-ID renaming.

    Named atoms must agree by parser-global class ID.  Anonymous structural
    atoms deliberately have independent virtual-ID allocation in the RDFLib
    and fastkg compilers, so this performs the small graph-isomorphism check
    needed to make their rule programs directly comparable.
    """
    from itertools import permutations

    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .native_schema import compile_native_signed_boolean_expression_rules
    from .ontology_parse import compile_signed_boolean_expression_rules, load_rdflib_graph

    schema_list, data_list = list(schema_paths), list(data_paths)
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    mapping = store.abox.mapping
    reference = compile_signed_boolean_expression_rules(load_rdflib_graph(schema_list))
    native = compile_native_signed_boolean_expression_rules(
        store, schema_file_ids=range(len(schema_list))
    )
    # The native program may additionally retain virtual atoms which occur
    # solely inside a NativeSignedRestrictionSpec (for example the ``oneOf``
    # filler of an existential data restriction).  The reader compiler still
    # represents that restriction as one opaque expression atom, so those
    # internal evaluation-only atoms have no reader-program counterpart.  This
    # checkpoint compares the shared Boolean implication program; restriction
    # execution is covered by the materialization toys.
    reference_rule_atoms = {
        item.atom
        for rule in reference.rules
        for item in (*rule.body, rule.head)
    }
    native_rule_atoms = {
        item.atom_id
        for rule in native.rules
        for item in (*rule.body, rule.head)
    }
    reference_virtual = tuple(sorted(
        (atom for atom in reference.virtual_atoms if atom in reference_rule_atoms),
        key=str,
    ))
    native_virtual = tuple(sorted(
        atom for atom in native.virtual_atom_ids if atom in native_rule_atoms
    ))
    if len(reference_virtual) != len(native_virtual):
        raise AssertionError(
            "native signed-rule virtual-atom parity failed: "
            f"rdflib={len(reference_virtual)}, native={len(native_virtual)}"
        )
    if len(native_virtual) > 8:
        raise AssertionError("signed-rule parity fixture has too many anonymous atoms for exhaustive renaming")
    reference_virtual_index = {term: index for index, term in enumerate(reference_virtual)}
    native_virtual_index = {atom_id: index for index, atom_id in enumerate(native_virtual)}

    def reference_atom(term):
        class_id = mapping.class_to_idx.get(term)
        return ("named", class_id) if class_id is not None else ("virtual", reference_virtual_index[term])

    expected = {
        (
            tuple(sorted((reference_atom(item.atom), item.positive) for item in rule.body)),
            (reference_atom(rule.head.atom), rule.head.positive),
            rule.source_kind,
        )
        for rule in reference.rules
    }

    def native_rows(permutation):
        virtual_remap = {native_virtual[index]: permutation[index] for index in range(len(native_virtual))}
        def atom(atom_id):
            return ("virtual", virtual_remap[atom_id]) if atom_id in virtual_remap else ("named", atom_id)
        return {
            (
                tuple(sorted((atom(item.atom_id), item.positive) for item in rule.body)),
                (atom(rule.head.atom_id), rule.head.positive),
                rule.source_kind,
            )
            for rule in native.rules
        }

    for permutation in permutations(range(len(native_virtual))):
        if native_rows(permutation) == expected:
            return
    raise AssertionError(
        "native signed-expression rule parity failed: "
        f"rdflib-rules={len(expected)}, native-rules={len(native.rules)}"
    )


def assert_native_unsupported_sufficient_shape_parity(schema_paths, data_paths=()) -> None:
    """Check that both compilers explicitly classify the same skipped shapes."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .native_schema import compile_native_sufficient_rule_specs
    from .ontology_parse import collect_normalized_sufficient_condition_rules, load_rdflib_graph

    schema_list, data_list = list(schema_paths), list(data_paths)
    reference = collect_normalized_sufficient_condition_rules(load_rdflib_graph(schema_list))
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    native = compile_native_sufficient_rule_specs(store, schema_file_ids=range(len(schema_list)))

    def reference_marker(text: str) -> tuple[str, str]:
        source_kind = text.split("(", 1)[0]
        if "forall(" in text:
            reason = "all_values_from"
        elif "maxCardinality(" in text or "maxQualifiedCardinality(" in text:
            reason = "max_cardinality"
        elif "cardinality(" in text or "qualifiedCardinality(" in text:
            reason = "exact_cardinality"
        elif "not(" in text:
            reason = "complement"
        elif "http://www.w3.org/2001/XMLSchema#" in text:
            reason = "datatype_consequent"
        else:
            reason = "unsupported_expression"
        return source_kind, reason

    expected = Counter(reference_marker(text) for text in reference.skipped_axioms)
    actual = Counter(
        (spec.source_kind, reason)
        for spec in native.unsupported_axioms
        for reason in spec.reasons
    )
    if expected != actual:
        raise AssertionError(
            "native unsupported sufficient-shape parity failed: "
            f"rdflib-only={dict(expected - actual)}, native-only={dict(actual - expected)}"
        )


def assert_native_sufficient_rule_dag_parity(schema_paths, data_paths, target_classes) -> None:
    """Compare reader-based and direct-ID DAG lowering for selected targets."""
    from fastkg import load_files
    from rdflib import URIRef
    from .native_rdf_store import NativeRDFStore
    from .native_schema import (
        compile_native_sufficient_rule_specs,
        compile_native_sufficient_rule_specs_to_dag,
        get_native_schema_maps,
        native_schema_reader,
    )
    from .ontology_parse import (
        _extend_native_abox_vocabulary,
        build_ontology_compile_context,
        collect_normalized_sufficient_condition_rules,
        compile_sufficient_condition_dag,
    )

    schema_list, data_list = list(schema_paths), list(data_paths)
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    schema_ids = tuple(range(len(schema_list)))
    reader = native_schema_reader(store, schema_file_ids=schema_ids)
    reference_rules = collect_normalized_sufficient_condition_rules(reader)
    context = build_ontology_compile_context(reader)
    native_rules = compile_native_sufficient_rule_specs(store, schema_file_ids=schema_ids)
    maps = get_native_schema_maps(store, schema_file_ids=schema_ids)
    mapping = _extend_native_abox_vocabulary(
        store.abox,
        schema_property_terms=(),
        schema_class_terms=native_rules.synthetic_helper_terms,
        schema_datatype_terms=(),
    ).mapping

    def signature(dag):
        return (
            dag.root_idx,
            tuple(tuple(layer) for layer in dag.layers),
            tuple(
                (
                    node.ctype, node.class_idx, node.node_idx, node.datatype_idx,
                    node.numeric_min, node.numeric_max, node.min_inclusive,
                    node.max_inclusive, node.prop_idx, node.prop_direction,
                    node.cardinality_target, node.cardinality_delta,
                    node.cardinality_agg, tuple(node.child_indices or ()),
                    node.intersection_agg, node.scale_factor,
                )
                for node in dag.nodes
            ),
        )

    for target in target_classes:
        target_term = URIRef(str(target))
        expected = compile_sufficient_condition_dag(
            reader, mapping, target_term,
            rule_set=reference_rules, compile_context=context,
        )
        actual = compile_native_sufficient_rule_specs_to_dag(
            mapping, native_rules, maps,
            mapping.class_to_idx[target_term],
        )
        if signature(actual) != signature(expected):
            raise AssertionError(f"native sufficient-rule DAG parity failed for {target_term!r}")


def assert_native_sufficient_rule_closure_parity(schema_paths, data_paths, target_classes) -> None:
    """Compare reader and ID-native sufficient-rule dependency closures."""
    from fastkg import load_files
    from rdflib import URIRef
    from .native_rdf_store import NativeRDFStore
    from .native_schema import (
        compile_native_sufficient_rule_specs,
        compute_native_sufficient_rule_dependency_closure,
        index_native_sufficient_rule_specs,
        native_schema_reader,
    )
    from .ontology_parse import (
        _extend_native_abox_vocabulary,
        collect_normalized_sufficient_condition_rules,
        compute_sufficient_rule_dependency_closure,
    )

    schema_list, data_list = list(schema_paths), list(data_paths)
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    schema_ids = tuple(range(len(schema_list)))
    native_rules = compile_native_sufficient_rule_specs(store, schema_file_ids=schema_ids)
    mapping = _extend_native_abox_vocabulary(
        store.abox,
        schema_property_terms=(),
        schema_class_terms=native_rules.synthetic_helper_terms,
        schema_datatype_terms=(),
    ).mapping
    targets = [URIRef(str(target)) for target in target_classes]
    expected = compute_sufficient_rule_dependency_closure(
        collect_normalized_sufficient_condition_rules(
            native_schema_reader(store, schema_file_ids=schema_ids)
        ),
        targets,
    )
    actual = compute_native_sufficient_rule_dependency_closure(
        native_rules,
        [mapping.class_to_idx[target] for target in targets],
        rule_index=index_native_sufficient_rule_specs(native_rules),
    )
    helper_by_id = {value: key for key, value in native_rules.synthetic_helper_class_ids.items()}

    def term_for(class_id):
        if 0 <= class_id < len(mapping.class_terms):
            return mapping.class_terms[class_id]
        return helper_by_id[class_id]

    def compare(label, expected_terms, actual_ids):
        expected_set, actual_set = set(expected_terms), {term_for(value) for value in actual_ids}
        if expected_set != actual_set:
            raise AssertionError(
                f"native sufficient-rule {label} closure parity failed: "
                f"reader-only={sorted(map(str, expected_set - actual_set))[:3]}, "
                f"native-only={sorted(map(str, actual_set - expected_set))[:3]}"
            )

    compare("target", expected.target_classes, actual.target_class_ids)
    compare("referenced class", expected.referenced_named_classes, actual.referenced_class_ids)
    compare("inferable class", expected.inferable_named_classes, actual.inferable_class_ids)
    expected_properties = set(expected.referenced_properties)
    actual_properties = {mapping.prop_terms[value] for value in actual.referenced_property_ids}
    if expected_properties != actual_properties:
        raise AssertionError(
            "native sufficient-rule property closure parity failed: "
            f"reader-only={sorted(map(str, expected_properties - actual_properties))[:3]}, "
            f"native-only={sorted(map(str, actual_properties - expected_properties))[:3]}"
        )


def condition_signature_from_native(condition):
    """Stable tuple form for an ID-native sufficient-condition spec."""
    return (
        condition.kind, condition.class_id, condition.node_id,
        condition.datatype_id, condition.numeric_min, condition.numeric_max,
        condition.min_inclusive, condition.max_inclusive, condition.prop_id, condition.prop_direction,
        condition.cardinality_target,
        tuple(condition_signature_from_native(child) for child in condition.children),
    )


def assert_phase_c_native_schema_acceptance(
    schema_paths,
    data_paths,
    target_classes,
    *,
    mixed_schema_paths=(),
    mixed_data_paths=(),
) -> None:
    """Run Phase C's native-schema acceptance checks at stable boundaries.

    The primary inputs should include an ontology with punned terms among
    ``target_classes``.  The optional mixed pair verifies that a schema file
    containing explicit individuals can contribute its selected ABox closure
    without disturbing the shared native vocabulary.
    """
    from .ontology_parse import load_reasoning_dataset

    assert_native_schema_maps_parity(schema_paths)
    assert_native_class_expression_dag_parity(schema_paths, data_paths, target_classes)

    if mixed_schema_paths or mixed_data_paths:
        if not mixed_schema_paths or not mixed_data_paths:
            raise ValueError("mixed schema acceptance requires both schema and data paths")
        options = dict(
            schema_paths=list(mixed_schema_paths),
            data_paths=list(mixed_data_paths),
            materialize_hierarchy=False,
            materialize_atomic_domain_range=False,
            materialize_horn_safe_domain_range=False,
            materialize_sameas=False,
            materialize_haskey_equality=False,
            materialize_reflexive_properties=False,
            materialize_target_roles=False,
        )
        reference = load_reasoning_dataset(data_loader="rdflib", **options)
        native = load_reasoning_dataset(data_loader="fastkg", **options)
        if not native.preprocessing_timings.used_native_abox_lowering:
            raise AssertionError(
                "Phase C mixed-file native lowering fell back: "
                + "; ".join(native.preprocessing_timings.native_abox_fallback_reasons)
            )
        assert_kgraph_lowering_parity(reference.native_abox, native.native_abox)


def assert_combined_file_kgraph_lowering_parity(schema_paths, data_paths) -> None:
    """Check the production-aligned hierarchy path through final KGraph CSR lowering."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import (
        _align_source_native_abox_vocabulary,
        _copy_graph,
        _materialize_hierarchy_closure_in_place,
        _materialize_native_abox_hierarchy,
        aggregate_rdflib_graphs,
        build_reasoning_build_cache,
        load_rdflib_graph,
        rdflib_graph_to_native_abox,
    )

    paths = [*schema_paths, *data_paths]
    schema = load_rdflib_graph(schema_paths)
    cache = build_reasoning_build_cache(schema)
    reference = _copy_graph(assertions_graph(rdflib_abox_assertions(load_rdflib_graph(paths))))
    _materialize_hierarchy_closure_in_place(
        reference,
        subclass_supers=cache.preprocessing_class_supers,
        subproperty_supers=cache.subproperty_supers,
    )
    expected_abox = rdflib_graph_to_native_abox(
        reference,
        vocab_graph=aggregate_rdflib_graphs((schema, reference)),
        vocab_source=aggregate_rdflib_graphs((schema, reference)),
        include_negative_helpers=False,
        schema_property_terms=cache.schema_property_terms,
        schema_class_terms=cache.schema_class_terms,
        schema_datatype_terms=cache.schema_datatype_terms,
    )
    native_view = NativeRDFStore.from_fastkg_payload(load_files(paths)).abox_view()
    actual_abox = _align_source_native_abox_vocabulary(
        native_view,
        schema_property_terms=cache.schema_property_terms,
        schema_class_terms=cache.schema_class_terms,
        schema_datatype_terms=cache.schema_datatype_terms,
    )
    actual_abox = _materialize_native_abox_hierarchy(
        actual_abox,
        subclass_supers=cache.preprocessing_class_supers,
        subproperty_supers=cache.subproperty_supers,
    )
    assert_kgraph_lowering_parity(expected_abox, actual_abox)


def assert_schema_individual_import_parity(schema_graph: Graph, data_graph: Graph, native_schema_abox, native_data_abox) -> int:
    """Compare the schema-individual overlay selected for a data ABox."""
    from .ontology_parse import (
        _import_referenced_schema_individual_closure,
        _select_native_schema_individual_closure,
        build_reasoning_build_cache,
    )

    cache = build_reasoning_build_cache(schema_graph)
    _effective, imported = _import_referenced_schema_individual_closure(
        data_graph,
        schema_individual_terms=cache.schema_individual_terms,
        schema_individual_triples_by_subject=cache.schema_individual_triples_by_subject,
    )
    selected = _select_native_schema_individual_closure(
        native_schema_abox,
        seed_terms=set(native_data_abox.mapping.node_terms),
        schema_individual_terms=cache.schema_individual_terms,
        triples_by_subject=cache.schema_individual_triples_by_subject,
        imported_triples=imported,
    )
    # The native selector intentionally keeps only assertions.  Compare it to
    # the same role-filtered rdflib overlay, rather than raw TBox/list syntax.
    expected = rdflib_abox_assertions(assertions_graph(set(imported)))
    actual = native_abox_assertions(selected)
    if not _assertion_sets_match(expected, actual):
        raise AssertionError(
            "schema-individual import parity failed: "
            f"rdflib-only={len(expected - actual)}, native-only={len(actual - expected)}"
        )
    return len(expected)


def assert_combined_file_schema_individual_import_parity(schema_paths, data_paths) -> int:
    """Check global-ID schema imports against the rdflib reference overlay."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .ontology_parse import (
        _import_referenced_schema_individual_closure,
        build_reasoning_build_cache,
        load_rdflib_graph,
    )

    schema_list, data_list = list(schema_paths), list(data_paths)
    payload = load_files([*schema_list, *data_list])
    store = NativeRDFStore.from_fastkg_payload(payload)
    split = len(schema_list)
    schema_graph = load_rdflib_graph(schema_list)
    data_graph = load_rdflib_graph(data_list)
    cache = build_reasoning_build_cache(schema_graph)
    _effective, imported = _import_referenced_schema_individual_closure(
        data_graph,
        schema_individual_terms=cache.schema_individual_terms,
        schema_individual_triples_by_subject=cache.schema_individual_triples_by_subject,
    )
    overlay = store.mutable_abox_view(range(split, split + len(data_list)))
    before = native_abox_assertions(overlay.native_abox())
    seed_node_ids = (
        store.abox.mapping.node_to_idx[term]
        for subj, _pred, obj in data_graph
        for term in (subj, obj)
        if term in store.abox.mapping.node_to_idx
    )
    overlay.add_schema_individual_closure(range(split), seed_node_ids=seed_node_ids)
    actual = native_abox_assertions(overlay.native_abox()) - before
    expected = rdflib_abox_assertions(assertions_graph(set(imported)))
    if not _assertion_sets_match(expected, actual):
        raise AssertionError(
            "global-ID schema-individual import parity failed: "
            f"rdflib-only={len(expected - actual)}, native-only={len(actual - expected)}"
        )
    return len(expected)
