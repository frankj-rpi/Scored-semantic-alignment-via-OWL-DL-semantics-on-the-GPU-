"""Manifest-driven coverage and soundness checks for the W3C OWL 2 suite.

This intentionally measures the TensorKG fragment rather than claiming full
OWL 2 conformance.  Positive entailment cases compare named type assertions,
ordinary property assertions, and ``owl:sameAs`` assertions.  Optional OWLAPI
checks currently confirm engine-positive *type* assertions only.  Consistency
and inconsistency cases report conflict *detection* only, since TensorKG's
conflict materialization is deliberately incomplete.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
from collections import Counter
from dataclasses import asdict, dataclass, field
import csv
from pathlib import Path
from time import perf_counter
from typing import Iterable, Sequence

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.term import BNode, Identifier, Literal

from .oracle_compare import (
    DEFAULT_OWLAPI_HOME,
    apply_engine_profile,
    normalize_engine_profile_name,
    run_engine_queries,
    run_elk_queries,
    run_konclude_realization_queries,
    run_owlapi_reasoner_queries,
    run_owlapi_reasoner_assertion_consistency_checks,
    run_owlapi_reasoner_assertion_entailment_checks,
    validate_owlapi_reasoner_backend,
)
from .native_schema import get_native_schema_maps, native_schema_reader
from .ontology_parse import (
    _materialize_native_abox_reflexive_ids,
    attach_fastkg_native_store_if_available,
    load_fastkg_combined_graphs,
    materialize_native_target_role_closure,
)


@dataclass(frozen=True)
class W3Case:
    identifier: str
    directory: Path
    types: tuple[str, ...]
    profile: tuple[str, ...]
    status: str | None
    semantics: tuple[str, ...]
    species: tuple[str, ...]
    files: dict[str, tuple[str, ...]]


@dataclass
class W3Summary:
    selected: int = 0
    executed: int = 0
    declined: int = 0
    errors: int = 0
    positive_cases: int = 0
    positive_expected_pairs: int = 0
    positive_found_pairs: int = 0
    negative_cases: int = 0
    # A negative-entailment conclusion is a graph/conjunction; matching one
    # atom is diagnostic evidence only, not a proof that it was entailed.
    negative_observed_atom_hits: int = 0
    negative_violations: int = 0
    expected_edge_assertions: int = 0
    found_edge_assertions: int = 0
    engine_positive_pairs: int = 0
    confirmed_pairs: int = 0
    refuted_pairs: int = 0
    unverified_pairs: int = 0
    type_materialization_eligible_cases: int = 0
    type_materialization_sound_complete_cases: int = 0
    type_materialization_sound_incomplete_cases: int = 0
    type_materialization_unsound_cases: int = 0
    type_materialization_unverified_cases: int = 0
    conflict_detected: int = 0
    conflicts_expected: int = 0
    rows: list[dict] = field(default_factory=list)
    oracle_summary: dict = field(default_factory=dict)
    common_case_recall: dict = field(default_factory=dict)


class _ProgressHeartbeat:
    """Emit useful progress while a parser, engine, or external oracle blocks."""

    def __init__(self, *, ordinal: int, total: int, case: W3Case, interval_seconds: float) -> None:
        self.ordinal, self.total, self.case = ordinal, total, case
        self.interval_seconds = interval_seconds
        self.started = perf_counter()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        kinds = ",".join(kind.replace("Test", "") for kind in self.case.types)
        print(f"[W3 {self.ordinal}/{self.total}] starting {self.case.identifier} ({kinds})", file=sys.stderr, flush=True)
        if self.interval_seconds <= 0:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            elapsed = perf_counter() - self.started
            print(f"[W3 {self.ordinal}/{self.total}] still running {self.case.identifier} ({elapsed:.1f}s elapsed)", file=sys.stderr, flush=True)

    def finish(self, outcome: str) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.1)
        elapsed = perf_counter() - self.started
        print(f"[W3 {self.ordinal}/{self.total}] finished {self.case.identifier}: {outcome} ({elapsed:.2f}s)", file=sys.stderr, flush=True)


def _load_cases(root: Path) -> list[W3Case]:
    payload = json.loads((root / "cases" / "index.json").read_text(encoding="utf-8"))
    return [
        W3Case(
            identifier=item["identifier"], directory=root / "cases" / item["dir"],
            types=tuple(item.get("types", ())), profile=tuple(item.get("profile", ())),
            status=item.get("status"), semantics=tuple(item.get("semantics", ())),
            species=tuple(item.get("species", ())),
            files={key: tuple(value) for key, value in item.get("files", {}).items()},
        )
        for item in payload
    ]


def _rdf_path(case: W3Case, kind: str) -> Path | None:
    return case.directory / f"{kind}.rdf" if "rdf" in case.files.get(kind, ()) else None


def _type_pairs(graph: Graph) -> set[tuple[Identifier, URIRef]]:
    """Ground named type assertions only.

    As with property assertions, W3C conclusion blank nodes are existentially
    quantified variables.  Their parser-local labels cannot be compared with
    concrete TensorKG node identities.
    """
    return {
        (subject, class_term)
        for subject, _predicate, class_term in graph.triples((None, RDF.type, None))
        if isinstance(subject, URIRef) and isinstance(class_term, URIRef)
        and class_term not in _DECLARATION_TYPES
    }


def _named_classes(graph: Graph) -> list[URIRef]:
    classes = {
        term for term in graph.subjects(RDF.type, OWL.Class) if isinstance(term, URIRef)
    }
    classes.update(term for term in graph.subjects(RDFS.subClassOf, None) if isinstance(term, URIRef))
    classes.update(term for term in graph.objects(None, RDFS.subClassOf) if isinstance(term, URIRef))
    return sorted(classes, key=str)


def _is_ground_named_type_only_conclusion(graph: Graph, expected: set[tuple[Identifier, URIRef]], expected_edges: set[tuple[Identifier, URIRef, Identifier]]) -> bool:
    """Whether a positive conclusion can receive a type-materialization grade.

    The grade is deliberately narrow.  It excludes property conclusions,
    blank-node/existential conclusions, and schema-expression conclusions;
    those need their own entailment comparators before they can contribute to
    a sound-and-complete percentage.
    """
    if not expected or expected_edges:
        return False
    for subject, predicate, obj in graph:
        # RDF/XML commonly serializes an empty ontology as a blank node.  It
        # is metadata, not a conclusion about an individual.
        if predicate == RDF.type and obj in _DECLARATION_TYPES:
            continue
        if isinstance(subject, (BNode, Literal)) or isinstance(obj, BNode):
            return False
        if predicate != RDF.type:
            return False
    return True


def _edge_assertions(graph: Graph) -> set[tuple[Identifier, URIRef, Identifier]]:
    """Ground assertion-shaped conclusion triples supported by the harness.

    A blank node in a W3C conclusion is existential syntax, not the identity
    of a particular native node.  Matching it by its parser-local blank-node
    label would turn a valid existential entailment into a spurious miss.
    """
    return {
        (subject, predicate, obj)
        for subject, predicate, obj in graph
        if isinstance(predicate, URIRef)
        and predicate != RDF.type
        and (predicate == OWL.sameAs or predicate not in _STRUCTURAL_PREDICATES)
        and isinstance(subject, URIRef)
        and isinstance(obj, (URIRef, Literal))
    }


def _engine_edge_assertions(result) -> set[tuple[Identifier, URIRef, Identifier]]:
    dataset = result.dataset
    if dataset is None or dataset.native_abox is None:
        return set()
    mapping, abox = dataset.mapping, dataset.native_abox
    edges = {
        (mapping.node_terms[int(source)], mapping.prop_terms[int(predicate)], mapping.node_terms[int(target)])
        for source, predicate, target in zip(abox.edge_src, abox.edge_prop, abox.edge_dst)
    }
    # Native equality may use canonical representatives rather than retaining
    # every explicitly expanded owl:sameAs edge.  Reconstitute the logical
    # equivalence pairs for W3C sameAs conclusions.
    for aliases in dataset.sameas_members_by_canonical.values():
        for left in aliases:
            for right in aliases:
                if left != right:
                    edges.add((left, OWL.sameAs, right))
    return edges


def _materialize_native_edge_closure(
    result,
    seed_properties: set[URIRef],
    *,
    include_reflexive: bool,
) -> None:
    """Saturate the RBox needed to inspect an edge-only W3 conclusion.

    The public engine is deliberately class-target driven: ordinarily it finds
    relevant roles from target-class DAGs.  Some valid W3C entailments (a bare
    property-chain or reflexive-property conclusion) have no class target at
    all.  This harness supplies the conclusion predicate(s) as explicit RBox
    seeds, then uses the same ID/CSR native saturation kernel as the runtime.
    """
    dataset = result.dataset
    if not seed_properties or dataset is None:
        return
    if (
        dataset.native_abox is None
        or dataset.native_schema_store is None
        or dataset.native_schema_file_ids is None
    ):
        return
    reader = native_schema_reader(
        dataset.native_schema_store,
        schema_file_ids=dataset.native_schema_file_ids,
    )
    if include_reflexive:
        schema_maps = get_native_schema_maps(
            dataset.native_schema_store,
            schema_file_ids=dataset.native_schema_file_ids,
            include_negative=False,
        )
        dataset.native_abox = _materialize_native_abox_reflexive_ids(
            dataset.native_abox,
            property_ids=schema_maps.reflexive_properties,
        )
    materialize_native_target_role_closure(
        dataset.native_abox,
        reader,
        seed_properties=sorted(seed_properties, key=str),
    )


_STRUCTURAL_PREDICATES = {
    RDF.type, RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range,
    OWL.equivalentClass, OWL.equivalentProperty, OWL.disjointWith,
    OWL.complementOf, OWL.inverseOf, OWL.propertyChainAxiom, OWL.imports,
    OWL.sameAs, OWL.differentFrom, RDF.first, RDF.rest,
}

# Equality/inequality are assertion-level facts in the W3C cases.  Preserve
# them in the mutable ABox so native sameAs and differentFrom preprocessing can
# consume them; they remain structural for conclusion filtering.
_SCHEMA_SPLIT_PREDICATES = (_STRUCTURAL_PREDICATES - {OWL.sameAs, OWL.differentFrom}) | {
    OWL.disjointUnionOf,
    OWL.intersectionOf, OWL.unionOf, OWL.oneOf, OWL.onProperty,
    OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue, OWL.hasSelf,
    OWL.onClass, OWL.onDataRange, OWL.minCardinality, OWL.maxCardinality,
    OWL.cardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality,
    OWL.qualifiedCardinality,
}
_SCHEMA_DECLARATION_TYPES = {
    OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.Ontology,
    OWL.Restriction, OWL.ReflexiveProperty, OWL.IrreflexiveProperty,
    OWL.FunctionalProperty, OWL.InverseFunctionalProperty,
    OWL.TransitiveProperty, OWL.SymmetricProperty, OWL.AsymmetricProperty,
}
_DECLARATION_TYPES = _SCHEMA_DECLARATION_TYPES | {
    OWL.NamedIndividual, OWL.AnnotationProperty, RDFS.Class, RDFS.Datatype,
    RDF.Property, OWL.DeprecatedClass, OWL.DeprecatedProperty,
}


def _load_premise(case: W3Case) -> Graph:
    """Resolve the transitive import closure from this case's bundled RDF files."""
    premise = Graph().parse(_rdf_path(case, "premise"))
    if not any(premise.triples((None, OWL.imports, None))):
        return premise
    bundled = {}
    for path in sorted(case.directory.glob("import*.rdf")):
        imported = Graph().parse(path)
        for iri in imported.subjects(RDF.type, OWL.Ontology):
            if isinstance(iri, URIRef):
                bundled[iri] = imported
    loaded = set()
    pending = list(premise.triples((None, OWL.imports, None)))
    while pending:
        triple = pending.pop()
        iri = triple[2]
        if iri not in bundled:
            continue
        if iri not in loaded:
            loaded.add(iri)
            imported = bundled[iri]
            premise += imported
            pending.extend(imported.triples((None, OWL.imports, None)))
        # The axioms are now in the premise sent to the engine and oracles.
        premise.remove(triple)
    return premise


def _split_premise(premise: Graph) -> tuple[Graph, Graph]:
    """Split a W3C single-file premise into disjoint schema and ABox files.

    The fastkg parser records a deduplicated global triple table with file
    provenance.  Copying the whole ontology into ``schema`` and its ABox facts
    into ``data`` therefore silently assigns duplicated assertions to the
    schema file, leaving the native ABox empty.  Keep TBox/RBox/list structure
    only in the schema view and ordinary assertions only in the data view.
    """
    schema = Graph()
    data = Graph()
    for subject, predicate, obj in premise:
        is_schema_type = predicate == RDF.type and obj in _SCHEMA_DECLARATION_TYPES
        if (predicate != RDF.type and predicate in _SCHEMA_SPLIT_PREDICATES) or is_schema_type:
            schema.add((subject, predicate, obj))
        if predicate not in _SCHEMA_SPLIT_PREDICATES or (
            predicate == RDF.type and obj not in _SCHEMA_DECLARATION_TYPES
        ):
            data.add((subject, predicate, obj))
    # Keep the definition of each asserted anonymous type in the same file
    # as its assertion. Fastkg scopes blank node IDs to each input file.
    pending = [obj for _, _, obj in data.triples((None, RDF.type, None))
               if isinstance(obj, BNode)]
    seen = set()
    while pending:
        expression = pending.pop()
        if expression in seen:
            continue
        seen.add(expression)
        for triple in premise.triples((expression, None, None)):
            data.add(triple)
            if isinstance(triple[2], BNode):
                pending.append(triple[2])
    return schema, data


def _fastkg_graphs(schema: Graph, data: Graph):
    with tempfile.TemporaryDirectory(prefix="tensorkg-w3-") as directory:
        root = Path(directory)
        schema_path, data_path = root / "schema.ttl", root / "data.ttl"
        schema.serialize(destination=schema_path, format="turtle")
        data.serialize(destination=data_path, format="turtle")
        yield load_fastkg_combined_graphs([schema_path], [data_path])


def _compare_types(name, premise, expected, found, owlapi_home, konclude_command, timeout_seconds,
                   *, cache=None, case_id=None):
    """Compare on the W3C conclusion's named individuals × target classes."""
    individuals = {node for node, _ in expected}
    targets = {target: target for target in sorted({cls for _, cls in expected}, key=str)}
    options = dict(owlapi_home=owlapi_home, timeout_seconds=timeout_seconds)
    started = perf_counter()
    key = (case_id, name)

    def query():
        if name == "konclude":
            return run_konclude_realization_queries(
                premise, list(targets), individuals, konclude_command=konclude_command, **options)
        if name == "elk":
            return run_elk_queries(premise, targets, individuals, **options)
        return run_owlapi_reasoner_queries(
            premise, targets, individuals, backend_name=name, reasoner_name=name, **options)

    cached = cache is not None and key in cache
    if cached:
        result, metrics = cache[key]
    else:
        try:
            result = query()
            metrics = dict(status=result.status)
        except Exception as exc:
            result = None
            metrics = dict(status="error", error=str(exc))
        metrics["elapsed_ms"] = round((perf_counter() - started) * 1000, 3)
        if cache is not None:
            cache[key] = (result, metrics)
    metrics = dict(metrics, cache_hit=cached)
    if result is None:
        return metrics
    if result.status != "ok":
        return dict(metrics, error=result.error)
    realized = {(node, target) for target, members in result.members_by_target.items()
                for node in members if node in individuals and target in targets}
    engine = {(node, target) for node, target in found if node in individuals and target in targets}
    return dict(metrics, expected=len(expected), found=len(expected & realized),
                missing_from_engine=sorted((str(node), str(cls)) for node, cls in (expected & realized) - engine),
                engine_found=len(expected & engine), complete=int(expected <= realized),
                shared=len(engine & realized), engine_only=len(engine - realized),
                oracle_only=len(realized - engine), type_recall=len(expected & realized) / len(expected),
                engine_recall_vs_oracle=len(engine & realized) / len(realized) if realized else None)


def _summarize_comparisons(rows, name):
    attempts = [row["oracles"][name] for row in rows if name in row.get("oracles", {})]
    ok = [entry for entry in attempts if entry["status"] == "ok"]
    totals = {key: sum(entry[key] for entry in ok) for key in
              ("expected", "found", "engine_found", "complete", "shared", "engine_only", "oracle_only")}
    expected = totals["expected"]
    realized = totals["shared"] + totals["oracle_only"]
    timeouts = sum(entry["status"] == "timeout" for entry in attempts)
    return dict(totals, attempted=len(attempts), succeeded=len(ok), timeouts=timeouts,
                errors=len(attempts) - timeouts - len(ok),
                successful_elapsed_ms=sum(entry["elapsed_ms"] for entry in ok),
                type_recall=totals["found"] / expected if expected else None,
                engine_type_recall=totals["engine_found"] / expected if expected else None,
                engine_recall_vs_oracle=totals["shared"] / realized if realized else None)


def run_w3_conformance_harness(
    *, root: str = "data/w3-conformance", profile: str = "gpu-dl",
    mode: str = "stratified", data_loader: str = "fastkg", device: str = "cpu",
    approved_only: bool = True, el_only: bool = False, limit: int | None = None,
    case_ids: Sequence[str] | None = None,
    type_materialization_only: bool = False,
    confirm_engine_positives: bool = False, oracle_reasoner: str = "hermit",
    confirm_consistency: bool = False,
    oracles: Sequence[str] = (), konclude_command: str | None = None,
    _oracle_cache: dict | None = None,
    owlapi_home: str | None = None, timeout_seconds: float = 60.0,
    progress: bool = True, heartbeat_seconds: float = 30.0,
) -> W3Summary:
    root_path = Path(root)
    loader = data_loader.lower()
    if loader not in {"rdflib", "fastkg"}:
        raise ValueError("data_loader must be rdflib or fastkg")
    normalized_profile = normalize_engine_profile_name(profile)
    if confirm_engine_positives or confirm_consistency:
        ok, error, _ = validate_owlapi_reasoner_backend(reasoner_name=oracle_reasoner, owlapi_home=owlapi_home)
        if not ok:
            raise RuntimeError(f"{oracle_reasoner} preflight failed: {error}")
    options = apply_engine_profile(
        profile=normalized_profile, materialize_hierarchy=None,
        materialize_horn_safe_domain_range=None, materialize_reflexive_properties=None,
        materialize_sameas=None, materialize_haskey_equality=None,
        materialize_target_roles=None, augment_property_domain_range=None,
        enable_negative_verification=None,
    )
    engine_options = asdict(options)
    selected_ids = set(case_ids or ())
    cases = []
    for case in _load_cases(root_path):
        if selected_ids and case.identifier not in selected_ids:
            continue
        if approved_only and case.status != "Approved":
            continue
        if "DIRECT" not in case.semantics or "DL" not in case.species:
            continue
        if el_only and "EL" not in case.profile:
            continue
        if _rdf_path(case, "premise") is None:
            continue
        if type_materialization_only:
            conclusion_path = _rdf_path(case, "conclusion")
            if "PositiveEntailmentTest" not in case.types or conclusion_path is None:
                continue
            conclusion = Graph().parse(conclusion_path)
            expected = _type_pairs(conclusion)
            expected_edges = _edge_assertions(conclusion)
            if not _is_ground_named_type_only_conclusion(conclusion, expected, expected_edges):
                continue
        cases.append(case)
    if limit is not None:
        cases = cases[:limit]
    summary = W3Summary(selected=len(cases))
    for ordinal, case in enumerate(cases, start=1):
        started = perf_counter()
        row = {"id": case.identifier, "types": list(case.types), "status": "ok"}
        heartbeat = _ProgressHeartbeat(
            ordinal=ordinal, total=len(cases), case=case,
            interval_seconds=heartbeat_seconds,
        ) if progress else None
        if heartbeat is not None:
            heartbeat.start()
        try:
            premise = _load_premise(case)
            schema, data = _split_premise(premise)
            conclusion_path = _rdf_path(case, "conclusion")
            nonconclusion_path = _rdf_path(case, "nonconclusion")
            conclusion = Graph().parse(conclusion_path) if conclusion_path else Graph()
            nonconclusion = Graph().parse(nonconclusion_path) if nonconclusion_path else Graph()
            expected = _type_pairs(conclusion)
            forbidden = _type_pairs(nonconclusion)
            expected_edges = _edge_assertions(conclusion)
            forbidden_edges = _edge_assertions(nonconclusion)
            is_negative = "NegativeEntailmentTest" in case.types
            type_materialization_eligible = (
                not is_negative
                and _is_ground_named_type_only_conclusion(conclusion, expected, expected_edges)
            )
            query_pairs = forbidden if is_negative else expected
            query_edges = forbidden_edges if is_negative else expected_edges
            targets = sorted({class_term for _individual, class_term in query_pairs}, key=str)
            if not targets and query_edges:
                targets = _named_classes(schema)
            if not targets and not query_edges:
                summary.executed += 1
                summary.conflicts_expected += int("InconsistencyTest" in case.types)
                # Run only the named classes already present in the premise.
                # This is an observation of TensorKG's supported conflict
                # materialization, not an attempt to decide OWL consistency.
                conflict_targets = _named_classes(schema)
                engine_conflicts = None
                if conflict_targets:
                    if loader == "fastkg":
                        with tempfile.TemporaryDirectory(prefix="tensorkg-w3-") as directory:
                            base = Path(directory)
                            schema_path, data_path = base / "schema.ttl", base / "data.ttl"
                            schema.serialize(destination=schema_path, format="turtle")
                            data.serialize(destination=data_path, format="turtle")
                            schema_run, data_run = load_fastkg_combined_graphs([schema_path], [data_path])
                            result = run_engine_queries(schema_graph=schema_run, data_graph=data_run, target_classes=conflict_targets, device=device, engine_mode=mode, threshold=0.999, include_literals=True, include_type_edges=False, **engine_options)
                    else:
                        result = run_engine_queries(schema_graph=schema, data_graph=data, target_classes=conflict_targets, device=device, engine_mode=mode, threshold=0.999, include_literals=True, include_type_edges=False, **engine_options)
                    statuses = result.stratified_result.assignment_statuses if result.stratified_result else ()
                    engine_conflicts = sum(status.conflicted for status in statuses)
                    if engine_conflicts:
                        summary.conflict_detected += 1
                oracle_consistent = None
                oracle_status = "not_requested"
                if confirm_consistency:
                    oracle = run_owlapi_reasoner_assertion_consistency_checks(
                        premise, [], backend_name=oracle_reasoner,
                        reasoner_name=oracle_reasoner, owlapi_home=owlapi_home,
                        timeout_seconds=timeout_seconds, batch_mode=True,
                    )
                    oracle_status = oracle.status
                    oracle_consistent = oracle.batch_consistent if oracle.status == "ok" else None
                row.update(
                    kind="consistency",
                    conflict_detected=engine_conflicts,
                    oracle_consistent=oracle_consistent,
                    oracle_status=oracle_status,
                    expected_consistent=("InconsistencyTest" not in case.types),
                    note="conflict counts are supported-fragment observations; only the oracle decides consistency",
                    type_materialization_eligible=False,
                )
            else:
                if loader == "fastkg":
                    # Context manager is avoided so the native sidecars remain
                    # available through the synchronous engine call.
                    with tempfile.TemporaryDirectory(prefix="tensorkg-w3-") as directory:
                        base = Path(directory)
                        schema_path, data_path = base / "schema.ttl", base / "data.ttl"
                        schema.serialize(destination=schema_path, format="turtle")
                        data.serialize(destination=data_path, format="turtle")
                        schema_run, data_run = load_fastkg_combined_graphs([schema_path], [data_path])
                        result = run_engine_queries(
                            schema_graph=schema_run, data_graph=data_run, target_classes=targets,
                            device=device, engine_mode=mode, threshold=0.999,
                            include_literals=True, include_type_edges=False,
                            **engine_options,
                        )
                else:
                    attach_fastkg_native_store_if_available(data, schema_paths=[], data_paths=[], data_loader="rdflib")
                    result = run_engine_queries(schema_graph=schema, data_graph=data, target_classes=targets, device=device, engine_mode=mode, threshold=0.999, include_literals=True, include_type_edges=False, **engine_options)
                row["engine_elapsed_ms"] = round(result.elapsed_ms, 3)
                found = {(individual, target) for target, members in result.members_by_target.items() for individual in members}
                if type_materialization_eligible and oracles:
                    row["oracles"] = {}
                    for name in dict.fromkeys(oracles):
                        if progress:
                            print(f"[W3 {ordinal}/{len(cases)}] {case.identifier} querying {name}", file=sys.stderr, flush=True)
                        comparison = _compare_types(
                            name, premise, expected, found, owlapi_home, konclude_command, timeout_seconds,
                            cache=_oracle_cache, case_id=case.identifier)
                        row["oracles"][name] = comparison
                        if progress:
                            print(f"[W3 {ordinal}/{len(cases)}] {name} {comparison['status']} "
                                  f"({comparison['elapsed_ms']:.0f} ms)", file=sys.stderr, flush=True)
                # Edge-only conclusions have no class expression from which
                # the normal target-scoped runtime can discover RBox seeds.
                # Ask the same native closure to seed directly from the
                # conclusion predicate(s) before reading materialized edges.
                _materialize_native_edge_closure(
                    result,
                    {predicate for _subject, predicate, _object in query_edges},
                    include_reflexive=options.materialize_reflexive_properties,
                )
                found_edges = _engine_edge_assertions(result)
                found_expected = found & expected
                forbidden_hits = found & forbidden
                found_expected_edges = found_edges & expected_edges
                forbidden_edge_hits = found_edges & forbidden_edges
                summary.executed += 1; summary.positive_cases += 1
                if is_negative:
                    summary.positive_cases -= 1; summary.negative_cases += 1
                    summary.negative_observed_atom_hits += len(forbidden_hits) + len(forbidden_edge_hits)
                else:
                    summary.positive_expected_pairs += len(expected); summary.positive_found_pairs += len(found_expected)
                    summary.expected_edge_assertions += len(expected_edges)
                    summary.found_edge_assertions += len(found_expected_edges)
                summary.engine_positive_pairs += len(found)
                row.update(
                    kind=("negative_entailment" if is_negative else "positive_entailment"),
                    expected=len(expected), found=len(found_expected),
                    expected_edges=len(expected_edges), found_edges=len(found_expected_edges),
                    forbidden=len(forbidden), forbidden_hits=len(forbidden_hits),
                    forbidden_edges=len(forbidden_edges), forbidden_edge_hits=len(forbidden_edge_hits),
                    note=(
                        "forbidden atom hits are diagnostic only; negative-entailment "
                        "graphs require whole-graph matching before they can be violations"
                        if is_negative else None
                    ),
                    engine_positive=len(found), missing=len(expected - found),
                    type_materialization_eligible=type_materialization_eligible,
                )
                confirmation_status = "not_requested"
                confirmed = 0
                refuted = 0
                unverified = len(found)
                if confirm_engine_positives and found:
                    check = run_owlapi_reasoner_assertion_entailment_checks(premise, sorted(found, key=lambda pair: (str(pair[0]), str(pair[1]))), backend_name=oracle_reasoner, reasoner_name=oracle_reasoner, owlapi_home=owlapi_home, timeout_seconds=timeout_seconds)
                    confirmation_status = check.status
                    if check.status == "ok" and check.per_assertion_entailed is not None:
                        decisions = check.per_assertion_entailed
                        confirmed = sum(decisions.values())
                        refuted = sum(not entailed for entailed in decisions.values())
                        # A malformed/partial helper response must not turn
                        # absent decisions into apparent refutations.
                        unverified = max(0, len(found) - len(decisions))
                    row.update(
                        confirmation_status=confirmation_status,
                        confirmed=confirmed,
                        refuted=refuted,
                        unverified=unverified,
                    )
                summary.confirmed_pairs += confirmed
                summary.refuted_pairs += refuted
                summary.unverified_pairs += unverified
                if type_materialization_eligible:
                    summary.type_materialization_eligible_cases += 1
                    if refuted:
                        type_status = "unsound"
                        summary.type_materialization_unsound_cases += 1
                    elif unverified:
                        type_status = "unverified"
                        summary.type_materialization_unverified_cases += 1
                    elif expected <= found:
                        type_status = "sound_complete"
                        summary.type_materialization_sound_complete_cases += 1
                    else:
                        type_status = "sound_incomplete"
                        summary.type_materialization_sound_incomplete_cases += 1
                    row["type_materialization_status"] = type_status
        except Exception as exc:
            summary.errors += 1; row.update(status="error", error=f"{type(exc).__name__}: {exc}")
        row["elapsed_ms"] = round((perf_counter() - started) * 1000.0, 3)
        summary.rows.append(row)
        if heartbeat is not None:
            heartbeat.finish(row["status"])
    summary.oracle_summary = {name: _summarize_comparisons(summary.rows, name) for name in oracles}
    if oracles:
        common = [row for row in summary.rows if row["status"] == "ok" and
                  all(row.get("oracles", {}).get(name, {}).get("status") == "ok"
                      for name in oracles)]
        expected_count = sum(row["expected"] for row in common)
        found_counts = {"tensorkg": sum(row["found"] for row in common)}
        found_counts.update({name: sum(row["oracles"][name]["found"] for row in common)
                             for name in oracles})
        summary.common_case_recall = {
            "case_ids": [row["id"] for row in common],
            "expected": expected_count,
            "found": found_counts,
            "recall": {name: count / expected_count if expected_count else None
                       for name, count in found_counts.items()},
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TensorKG coverage checks over W3C OWL 2 RDF/XML cases.")
    parser.add_argument("--root", default="data/w3-conformance")
    profiles = ("gpu-el-lite", "gpu-el", "gpu-el-full", "gpu-dl")
    parser.add_argument("--profile", choices=profiles, help="Run a single profile. Defaults to all four.")
    parser.add_argument("--profiles", nargs="+", choices=profiles, help="Run only the listed profiles.")
    parser.add_argument("--exclude-case", action="append", default=[], help="Skip this case ID (repeatable).")
    parser.add_argument("--mode", default="stratified")
    parser.add_argument("--data-loader", choices=("rdflib", "fastkg"), default="fastkg")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--el-only", action="store_true")
    parser.add_argument("--include-unapproved", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--case", action="append", dest="case_ids",
                        help="Run only this W3C case identifier (repeatable).")
    parser.add_argument("--type-materialization-only", action="store_true",
                        help="Restrict to positive entailment cases with a fully ground, named type-only conclusion.")
    parser.add_argument("--confirm-engine-positives", action="store_true")
    parser.add_argument("--oracles", nargs="+", choices=("hermit", "elk", "konclude", "openllet"), default=[],
                        help="Compare realization on named individuals and classes in each positive type-only conclusion.")
    parser.add_argument("--konclude-command", help="Path to the Konclude executable.")
    parser.add_argument("--confirm-consistency", action="store_true",
                        help="Ask the selected OWLAPI oracle for each conclusion-less premise's consistency.")
    parser.add_argument("--oracle-reasoner", choices=("hermit", "openllet"), default="hermit")
    parser.add_argument("--owlapi-home", default=str(DEFAULT_OWLAPI_HOME))
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--heartbeat-seconds", type=float, default=30.0,
                        help="Emit a still-running heartbeat at this interval; 0 disables repeated heartbeats.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-case progress lines on stderr.")
    parser.add_argument("--json-output")
    parser.add_argument("--csv-output", help="Write per-case coverage, timing, and confirmation counts.")
    args = parser.parse_args()
    if args.profile and args.profiles:
        parser.error("Use either --profile or --profiles.")
    if args.exclude_case:
        args.case_ids = [case.identifier for case in _load_cases(Path(args.root))
                         if case.identifier not in args.exclude_case
                         and (not args.case_ids or case.identifier in args.case_ids)]
        if not args.case_ids:
            parser.error("No cases remain after applying case filters.")
    reports = {}
    oracle_cache = {}
    for profile in (args.profile,) if args.profile else dict.fromkeys(args.profiles or profiles):
        if not args.quiet:
            print(f"[W3] Running {profile} with {args.data_loader}", file=sys.stderr, flush=True)
        summary = run_w3_conformance_harness(oracles=args.oracles, konclude_command=args.konclude_command, root=args.root, profile=profile, _oracle_cache=oracle_cache, mode=args.mode, data_loader=args.data_loader, device=args.device, approved_only=not args.include_unapproved, el_only=args.el_only, limit=args.limit, case_ids=args.case_ids, type_materialization_only=args.type_materialization_only, confirm_engine_positives=args.confirm_engine_positives, confirm_consistency=args.confirm_consistency, oracle_reasoner=args.oracle_reasoner, owlapi_home=args.owlapi_home, timeout_seconds=args.timeout_seconds, progress=not args.quiet, heartbeat_seconds=args.heartbeat_seconds)
        reports[profile] = _summary_payload(summary)
    payload = reports[args.profile] if args.profile else {
        "data_loader": args.data_loader,
        "profiles": reports,
    }
    print(json.dumps(payload, indent=2, default=str))
    if args.json_output:
        Path(args.json_output).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    if args.csv_output:
        _write_case_csv(Path(args.csv_output), reports, args.oracles)


def _write_case_csv(path, reports, oracles):
    cases = {}
    fields = ["case", "expected"]
    for profile, report in reports.items():
        columns = ("status", "found", "engine_elapsed_ms", "confirmed", "refuted", "unverified")
        fields.extend(f"{profile}_{column}" for column in columns)
        for result in report["rows"]:
            row = cases.setdefault(result["id"], {"case": result["id"]})
            if "expected" in result:
                row["expected"] = result["expected"]
            for column in columns:
                row[f"{profile}_{column}"] = result.get(column)
            for oracle, comparison in result.get("oracles", {}).items():
                for column in ("status", "found", "elapsed_ms"):
                    row[f"{oracle}_{column}"] = comparison.get(column)
    for oracle in dict.fromkeys(oracles):
        fields.extend(f"{oracle}_{column}" for column in ("status", "found", "elapsed_ms"))
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(cases.values())


def _summary_payload(summary: W3Summary) -> dict:
    expected_assertions = summary.positive_expected_pairs + summary.expected_edge_assertions
    found_assertions = summary.positive_found_pairs + summary.found_edge_assertions
    return {
        **summary.__dict__,
        "type_recall": (
            summary.positive_found_pairs / summary.positive_expected_pairs
            if summary.positive_expected_pairs else None
        ),
        "assertion_recall": (
            found_assertions / expected_assertions if expected_assertions else None
        ),
        "type_materialization_case_rates": {
            "denominator": summary.type_materialization_eligible_cases,
            "sound_complete": (
                summary.type_materialization_sound_complete_cases / summary.type_materialization_eligible_cases
                if summary.type_materialization_eligible_cases else None
            ),
            "sound_incomplete": (
                summary.type_materialization_sound_incomplete_cases / summary.type_materialization_eligible_cases
                if summary.type_materialization_eligible_cases else None
            ),
            "unsound": (
                summary.type_materialization_unsound_cases / summary.type_materialization_eligible_cases
                if summary.type_materialization_eligible_cases else None
            ),
            "unverified": (
                summary.type_materialization_unverified_cases / summary.type_materialization_eligible_cases
                if summary.type_materialization_eligible_cases else None
            ),
        },
    }


if __name__ == "__main__":
    main()
