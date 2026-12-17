"""Native-ID schema extraction over :class:`NativeRDFStore`.

This is the Phase C.2 counterpart to the RDFLib schema cache.  It deliberately
uses only the parser's indexed COO/type arrays once the small vocabulary lookup
table has been compiled; RDF terms remain useful solely for diagnostics and
parity tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import hashlib
from typing import Iterable, Iterator, Protocol

import numpy as np
from rdflib import Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

from .native_rdf_store import NativeRDFStore


class SchemaReader(Protocol):
    """Read-only RDF surface required by the class-expression compiler.

    ``rdflib.Graph`` satisfies this protocol.  ``NativeSchemaReader`` supplies
    the same traversal operations from fastkg's indexed schema rows, so the
    compiler can be exercised without reparsing or materializing an RDFLib
    graph.
    """

    def triples(self, pattern): ...
    def objects(self, subject=None, predicate=None) -> Iterator: ...
    def subjects(self, predicate=None, object=None) -> Iterator: ...
    def value(self, subject=None, predicate=None, object=None, default=None, any=True): ...
    def list_members(self, head) -> tuple: ...


class NativeSchemaReader:
    """Read-only graph traversal backed by one native schema view.

    IDs and row filtering remain native; RDF terms are decoded only when the
    existing compatibility compiler asks for one.  This intentionally is not
    an ``rdflib.Graph`` subclass: normal fastkg execution must not acquire an
    RDFLib graph dependency merely to compile a schema.
    """

    def __init__(self, store: NativeRDFStore, *, schema_file_ids: Iterable[int] | None = None):
        mapping = store.abox.mapping
        view = store.native_schema_view()
        triples: set[tuple] = set()
        for src, prop, dst in view.edge_rows(schema_file_ids):
            triples.add((
                mapping.node_terms[int(src)],
                mapping.prop_terms[int(prop)],
                mapping.node_terms[int(dst)],
            ))
        for node, cls in view.type_rows(schema_file_ids):
            triples.add((mapping.node_terms[int(node)], RDF.type, mapping.class_terms[int(cls)]))
        self._triples = tuple(sorted(triples, key=lambda row: tuple(str(term) for term in row)))
        self._by_subject: dict[object, list[tuple[object, object]]] = {}
        self._by_predicate: dict[object, list[tuple[object, object]]] = {}
        self._by_object: dict[object, list[tuple[object, object]]] = {}
        self._list_first: dict[object, object] = {}
        self._list_rest: dict[object, object] = {}
        for subject, predicate, obj in self._triples:
            self._by_subject.setdefault(subject, []).append((predicate, obj))
            self._by_predicate.setdefault(predicate, []).append((subject, obj))
            self._by_object.setdefault(obj, []).append((subject, predicate))
            if predicate == RDF.first:
                self._list_first[subject] = obj
            elif predicate == RDF.rest:
                self._list_rest[subject] = obj

    def __iter__(self):
        return iter(self._triples)

    def __len__(self) -> int:
        return len(self._triples)

    def triples(self, pattern):
        subject, predicate, obj = pattern
        # Keep common graph-walks local to the selected native view.  The
        # compatibility surface intentionally deals in RDF terms, but it must
        # not turn every `(s, p, ?o)` query into a scan of the whole view.
        if subject is not None:
            for candidate_predicate, candidate_object in self._by_subject.get(subject, ()):
                if ((predicate is None or candidate_predicate == predicate)
                        and (obj is None or candidate_object == obj)):
                    yield subject, candidate_predicate, candidate_object
            return
        if predicate is not None:
            for candidate_subject, candidate_object in self._by_predicate.get(predicate, ()):
                if obj is None or candidate_object == obj:
                    yield candidate_subject, predicate, candidate_object
            return
        if obj is not None:
            for candidate_subject, candidate_predicate in self._by_object.get(obj, ()):
                yield candidate_subject, candidate_predicate, obj
            return
        yield from self._triples

    def objects(self, subject=None, predicate=None):
        for _subject, _predicate, obj in self.triples((subject, predicate, None)):
            yield obj

    def subjects(self, predicate=None, object=None):
        for subject, _predicate, _object in self.triples((None, predicate, object)):
            yield subject

    def value(self, subject=None, predicate=None, object=None, default=None, any=True):
        for row in self.triples((subject, predicate, object)):
            if subject is None:
                return row[0]
            if predicate is None:
                return row[1]
            return row[2]
        return default

    def list_members(self, head) -> tuple:
        values: list[object] = []
        seen: set[object] = set()
        current = head
        while current != RDF.nil and current not in seen:
            seen.add(current)
            member = self._list_first.get(current)
            successor = self._list_rest.get(current)
            if member is None or successor is None:
                return ()
            values.append(member)
            current = successor
        return tuple(values) if current == RDF.nil else ()

    def items(self, list_head):
        """Compatibility spelling used by ``rdflib.collection.Collection``."""
        yield from self.list_members(list_head)


class NativeRDFReader:
    """Read-only RDF graph protocol over one native file-provenance view.

    Unlike :class:`NativeSchemaReader`, this reader exposes every parsed RDF
    assertion in the selected files, including ordinary schema-side ABox
    assertions.  It is intentionally *not* an ``rdflib.Graph``: fastkg's
    shared GPU-DL path must not rebuild two compatibility stores merely to
    satisfy read-only graph walks.
    """

    def __init__(self, store: NativeRDFStore, *, file_ids: Iterable[int] | None = None):
        mapping = store.abox.mapping
        view = store.assertion_overlay(file_ids=file_ids, abox_only=False)
        triples: set[tuple] = set()
        type_src = store.abox.type_src[view.type_mask]
        type_cls = store.abox.type_cls[view.type_mask]
        edge_src = store.abox.edge_src[view.edge_mask]
        edge_prop = store.abox.edge_prop[view.edge_mask]
        edge_dst = store.abox.edge_dst[view.edge_mask]
        for node, cls in zip(type_src, type_cls):
            triples.add((mapping.node_terms[int(node)], RDF.type, mapping.class_terms[int(cls)]))
        for src, prop, dst in zip(edge_src, edge_prop, edge_dst):
            triples.add((
                mapping.node_terms[int(src)],
                mapping.prop_terms[int(prop)],
                mapping.node_terms[int(dst)],
            ))
        self._install_triples(triples)

    @classmethod
    def combine(cls, readers: Iterable["NativeRDFReader"]) -> "NativeRDFReader":
        """Union native read-only views without constructing an RDFLib store."""
        result = cls.__new__(cls)
        result._install_triples({triple for reader in readers for triple in reader})
        return result

    def _install_triples(self, triples: Iterable[tuple]) -> None:
        self._triples = tuple(sorted(set(triples), key=lambda row: tuple(str(term) for term in row)))
        self._by_subject: dict[object, list[tuple[object, object]]] = {}
        self._by_predicate: dict[object, list[tuple[object, object]]] = {}
        self._by_object: dict[object, list[tuple[object, object]]] = {}
        self._list_first: dict[object, object] = {}
        self._list_rest: dict[object, object] = {}
        for subject, predicate, obj in self._triples:
            self._by_subject.setdefault(subject, []).append((predicate, obj))
            self._by_predicate.setdefault(predicate, []).append((subject, obj))
            self._by_object.setdefault(obj, []).append((subject, predicate))
            if predicate == RDF.first:
                self._list_first[subject] = obj
            elif predicate == RDF.rest:
                self._list_rest[subject] = obj

    def __iter__(self):
        return iter(self._triples)

    def __len__(self) -> int:
        return len(self._triples)

    def triples(self, pattern):
        subject, predicate, obj = pattern
        # These indexes keep compatibility graph-walks proportional to their
        # selected native bucket rather than all parsed assertions.
        if subject is not None:
            for candidate_predicate, candidate_object in self._by_subject.get(subject, ()):
                if ((predicate is None or candidate_predicate == predicate)
                        and (obj is None or candidate_object == obj)):
                    yield subject, candidate_predicate, candidate_object
            return
        if predicate is not None:
            for candidate_subject, candidate_object in self._by_predicate.get(predicate, ()):
                if obj is None or candidate_object == obj:
                    yield candidate_subject, predicate, candidate_object
            return
        if obj is not None:
            for candidate_subject, candidate_predicate in self._by_object.get(obj, ()):
                yield candidate_subject, candidate_predicate, obj
            return
        yield from self._triples

    def objects(self, subject=None, predicate=None):
        for _subject, _predicate, obj in self.triples((subject, predicate, None)):
            yield obj

    def subjects(self, predicate=None, object=None):
        for subject, _predicate, _object in self.triples((None, predicate, object)):
            yield subject

    def value(self, subject=None, predicate=None, object=None, default=None, any=True):
        for row in self.triples((subject, predicate, object)):
            if subject is None:
                return row[0]
            if predicate is None:
                return row[1]
            return row[2]
        return default

    def list_members(self, head) -> tuple:
        values: list[object] = []
        seen: set[object] = set()
        current = head
        while current != RDF.nil and current not in seen:
            seen.add(current)
            member = self._list_first.get(current)
            successor = self._list_rest.get(current)
            if member is None or successor is None:
                return ()
            values.append(member)
            current = successor
        return tuple(values) if current == RDF.nil else ()

    def items(self, list_head):
        yield from self.list_members(list_head)


def native_schema_reader(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
) -> NativeSchemaReader:
    """Return the native-backed schema-reader protocol implementation."""
    return NativeSchemaReader(store, schema_file_ids=schema_file_ids)


@dataclass(frozen=True)
class NativeNegativeBlockerSpec:
    """One target's blocker program, entirely in parser-global IDs."""

    target_class_id: int
    blocker_class_ids: tuple[int, ...]
    nominal_member_ids: tuple[int, ...]
    functional_data_requirements: tuple[tuple[int, int], ...]
    exact_property_requirements: tuple[tuple[int, int], ...]
    unsupported: bool = False
    disjunctive: bool = False


@dataclass(frozen=True)
class NativeSufficientConditionSpec:
    """A normalized positive condition expressed solely in parser-global IDs.

    ``kind`` deliberately uses the stable string values of the reference
    compiler's ``SufficientConditionKind`` enum.  Keeping this module free of
    an ``ontology_parse`` import prevents a circular dependency while giving
    the parity harness one structural vocabulary to compare.
    """

    kind: str
    class_id: int | None = None
    node_id: int | None = None
    datatype_id: int | None = None
    numeric_min: float | None = None
    numeric_max: float | None = None
    min_inclusive: bool = True
    max_inclusive: bool = True
    prop_id: int | None = None
    prop_direction: str = "forward"
    cardinality_target: int | None = None
    children: tuple["NativeSufficientConditionSpec", ...] = ()


@dataclass(frozen=True)
class NativeSufficientRuleSpec:
    """One normalized sufficient rule over global class/node/property IDs."""

    consequent_class_id: int
    antecedent: NativeSufficientConditionSpec
    source_kind: str
    source_node_id: int | None
    source_structural_key: str | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class NativeUnsupportedSufficientAxiomSpec:
    """A reference-unsupported positive axiom retained for completeness gates."""

    source_kind: str
    source_node_id: int
    consequent_class_id: int | None
    expression_node_id: int
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class NativeSufficientRuleSpecSet:
    """ID-native sufficient-rule compilation result.

    Synthetic helper IDs occupy a deterministic virtual extension immediately
    after the store's class vocabulary.  The caller that lowers a KGraph can
    materialize those terms into its vocabulary using the existing extension
    path; until then, the IDs remain an unambiguous structural planning key.
    """

    rules: tuple[NativeSufficientRuleSpec, ...]
    skipped_axiom_node_ids: tuple[int, ...]
    synthetic_helper_terms: tuple[URIRef, ...]
    synthetic_helper_class_ids: dict[URIRef, int]
    unsupported_axioms: tuple[NativeUnsupportedSufficientAxiomSpec, ...]


@dataclass(frozen=True)
class NativeSufficientRuleIndex:
    """Integer-only indexes derived from a sufficient-rule specification set."""

    antecedents_by_consequent: dict[int, tuple[NativeSufficientConditionSpec, ...]]
    dependencies_by_consequent: dict[int, tuple[int, ...]]
    properties_by_consequent: dict[int, tuple[int, ...]]


@dataclass(frozen=True)
class NativeSufficientDependencyClosure:
    """Target dependency closure expressed entirely in class/property IDs."""

    target_class_ids: tuple[int, ...]
    referenced_class_ids: tuple[int, ...]
    inferable_class_ids: tuple[int, ...]
    referenced_property_ids: tuple[int, ...]


@dataclass(frozen=True)
class NativeSignedExpressionLiteral:
    """One positive or negative fact over a native class/expression atom ID."""

    atom_id: int
    positive: bool


@dataclass(frozen=True)
class NativeSignedExpressionRule:
    """A monotone signed Boolean implication expressed entirely as integers."""

    body: tuple[NativeSignedExpressionLiteral, ...]
    head: NativeSignedExpressionLiteral
    source_kind: str


@dataclass(frozen=True)
class NativeSignedRestrictionSpec:
    """A primitive signed-program restriction atom.

    ``filler_positive`` selects the P/N plane of ``filler_atom_id``.  The
    signed compiler deliberately has no universal constructor: an
    ``allValuesFrom`` expression is normalized to the negative polarity of an
    existential atom with the negated filler.
    """

    atom_id: int
    prop_id: int
    filler_atom_id: int
    filler_positive: bool
    minimum_cardinality: int = 1


@dataclass(frozen=True)
class NativeSignedExpressionRuleSet:
    """Native signed Boolean program with virtual IDs above class vocabulary."""

    rules: tuple[NativeSignedExpressionRule, ...]
    virtual_atom_ids: tuple[int, ...]
    restriction_specs: tuple[NativeSignedRestrictionSpec, ...] = ()


@dataclass(frozen=True)
class NativeSchemaMaps:
    """Supported schema facts keyed exclusively by global integer IDs."""

    direct_class_supers: dict[int, tuple[int, ...]]
    class_supers: dict[int, tuple[int, ...]]
    direct_property_supers: dict[int, tuple[int, ...]]
    property_supers: dict[int, tuple[int, ...]]
    domain_expressions: dict[int, tuple[int, ...]]
    range_expressions: dict[int, tuple[int, ...]]
    atomic_domains: dict[int, tuple[int, ...]]
    atomic_ranges: dict[int, tuple[int, ...]]
    inverses: dict[int, tuple[int, ...]]
    property_chains: dict[int, tuple[tuple[int, ...], ...]]
    transitive_properties: tuple[int, ...]
    reflexive_properties: tuple[int, ...]
    functional_properties: tuple[int, ...]
    inverse_functional_properties: tuple[int, ...]
    irreflexive_properties: tuple[int, ...]
    singleton_nominals: dict[int, int]
    has_key_axioms: dict[int, tuple[int, ...]]
    explicit_sameas_pairs: tuple[tuple[int, int], ...]
    all_different_pairs: tuple[tuple[int, int], ...]
    negative_disjoint_pairs: tuple[tuple[int, int], ...]
    negative_complement_pairs: tuple[tuple[int, int], ...]
    negative_atomic_rules: tuple[tuple[int, int], ...]
    negative_intersection_rules: tuple[tuple[tuple[int, ...], int], ...]
    negative_union_bridges: tuple[tuple[int, int], ...]
    negative_union_reverse_bridges: tuple[tuple[tuple[int, ...], int], ...]
    signed_union_resolution_rules: tuple[tuple[int, tuple[int, ...], int], ...]
    signed_positive_to_negative_rules: tuple[tuple[int, int], ...]
    signed_negative_to_positive_rules: tuple[tuple[int, int], ...]
    negative_blocker_specs: dict[int, NativeNegativeBlockerSpec]


@dataclass(frozen=True)
class NativeRoleSchemaMaps:
    """The RBox subset required by positive sufficient-rule DAG lowering.

    The complete :class:`NativeSchemaMaps` also compiles identity, domain,
    negative/blocker, and signed-expression programs.  Those walks are
    intentionally deferred until a preprocessing pass requests them: the
    normal positive fastkg path needs only role expansion for existential
    restrictions.
    """

    property_supers: dict[int, tuple[int, ...]]
    inverses: dict[int, tuple[int, ...]]
    property_chains: dict[int, tuple[tuple[int, ...], ...]]
    transitive_properties: tuple[int, ...]


def _native_condition_class_ids(condition: NativeSufficientConditionSpec) -> set[int]:
    """Collect atomic class references without decoding any RDF terms."""
    result = {condition.class_id} if condition.kind == "atomic_class" and condition.class_id is not None else set()
    for child in condition.children:
        result.update(_native_condition_class_ids(child))
    return result


def _native_condition_property_ids(condition: NativeSufficientConditionSpec) -> set[int]:
    """Collect role references without decoding any RDF terms."""
    result = {condition.prop_id} if condition.prop_id is not None else set()
    for child in condition.children:
        result.update(_native_condition_property_ids(child))
    return result


def index_native_sufficient_rule_specs(
    rule_specs: NativeSufficientRuleSpecSet,
) -> NativeSufficientRuleIndex:
    """Index native sufficient rules and their ID-native dependencies once."""
    antecedents: dict[int, list[NativeSufficientConditionSpec]] = {}
    dependencies: dict[int, set[int]] = {}
    properties: dict[int, set[int]] = {}
    for rule in rule_specs.rules:
        consequent = rule.consequent_class_id
        antecedents.setdefault(consequent, []).append(rule.antecedent)
        dependencies.setdefault(consequent, set()).update(_native_condition_class_ids(rule.antecedent))
        properties.setdefault(consequent, set()).update(_native_condition_property_ids(rule.antecedent))
    return NativeSufficientRuleIndex(
        antecedents_by_consequent={key: tuple(value) for key, value in antecedents.items()},
        dependencies_by_consequent={key: tuple(sorted(value)) for key, value in dependencies.items()},
        properties_by_consequent={key: tuple(sorted(value)) for key, value in properties.items()},
    )


def compute_native_sufficient_rule_dependency_closure(
    rule_specs: NativeSufficientRuleSpecSet,
    target_class_ids: Iterable[int],
    *,
    rule_index: NativeSufficientRuleIndex | None = None,
) -> NativeSufficientDependencyClosure:
    """Compute sufficient-rule target closure solely over parser/global IDs."""
    rule_index = rule_index or index_native_sufficient_rule_specs(rule_specs)
    targets = tuple(sorted(set(int(value) for value in target_class_ids)))
    closure: set[int] = set()
    referenced_classes: set[int] = set()
    referenced_properties: set[int] = set()
    stack = list(targets)
    while stack:
        class_id = stack.pop()
        if class_id in closure:
            continue
        closure.add(class_id)
        referenced_classes.add(class_id)
        for dependency in rule_index.dependencies_by_consequent.get(class_id, ()):
            referenced_classes.add(dependency)
            if dependency not in closure and dependency in rule_index.antecedents_by_consequent:
                stack.append(dependency)
        referenced_properties.update(rule_index.properties_by_consequent.get(class_id, ()))
    return NativeSufficientDependencyClosure(
        target_class_ids=targets,
        referenced_class_ids=tuple(sorted(referenced_classes)),
        inferable_class_ids=tuple(sorted(closure)),
        referenced_property_ids=tuple(sorted(referenced_properties)),
    )


def _transitive_supers(direct: dict[int, set[int]]) -> dict[int, tuple[int, ...]]:
    result: dict[int, tuple[int, ...]] = {}
    for start in direct:
        seen: set[int] = set()
        pending = list(direct[start])
        while pending:
            current = pending.pop()
            if current in seen or current == start:
                continue
            seen.add(current)
            pending.extend(direct.get(current, ()))
        if seen:
            result[start] = tuple(sorted(seen))
    return result


def build_native_role_schema_maps(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
) -> NativeRoleSchemaMaps:
    """Compile only the role facts required by positive native DAGs."""
    mapping = store.abox.mapping
    view = store.native_schema_view()
    edges = view.edge_rows(schema_file_ids)
    types = view.type_rows(schema_file_ids)

    def prop_id(term) -> int | None:
        return mapping.prop_to_idx.get(term)

    def property_id_for_node(node_id: int) -> int | None:
        return mapping.prop_to_idx.get(mapping.node_terms[int(node_id)])

    first_id, rest_id = prop_id(RDF.first), prop_id(RDF.rest)
    list_first: dict[int, int] = {}
    list_rest: dict[int, int] = {}
    for src, prop, dst in edges:
        if int(prop) == first_id:
            list_first[int(src)] = int(dst)
        elif int(prop) == rest_id:
            list_rest[int(src)] = int(dst)
    nil_id = mapping.node_to_idx.get(RDF.nil)

    def rdf_list(head: int) -> tuple[int, ...]:
        values: list[int] = []
        seen: set[int] = set()
        while head != nil_id and head not in seen:
            seen.add(head)
            member = list_first.get(head)
            successor = list_rest.get(head)
            if member is None or successor is None:
                return ()
            values.append(member)
            head = successor
        return tuple(values) if head == nil_id else ()

    subproperty_id = prop_id(RDFS.subPropertyOf)
    direct_properties: dict[int, set[int]] = {}
    if subproperty_id is not None:
        for src, prop, dst in edges:
            if int(prop) != subproperty_id:
                continue
            source, target = property_id_for_node(int(src)), property_id_for_node(int(dst))
            if source is not None and target is not None:
                direct_properties.setdefault(source, set()).add(target)

    inverse_id = prop_id(OWL.inverseOf)
    inverses: dict[int, set[int]] = {}
    if inverse_id is not None:
        for src, prop, dst in edges:
            if int(prop) != inverse_id:
                continue
            left, right = property_id_for_node(int(src)), property_id_for_node(int(dst))
            if left is not None and right is not None:
                inverses.setdefault(left, set()).add(right)
                inverses.setdefault(right, set()).add(left)

    chain_id = prop_id(OWL.propertyChainAxiom)
    chains: dict[int, set[tuple[int, ...]]] = {}
    if chain_id is not None:
        for src, prop, dst in edges:
            if int(prop) != chain_id:
                continue
            conclusion = property_id_for_node(int(src))
            members = rdf_list(int(dst))
            properties = tuple(
                property_id_for_node(member) for member in members
            )
            if conclusion is not None and len(properties) >= 2 and all(value is not None for value in properties):
                chains.setdefault(conclusion, set()).add(tuple(int(value) for value in properties))

    transitive_type = mapping.class_to_idx.get(OWL.TransitiveProperty)
    transitive = ()
    if transitive_type is not None:
        transitive = tuple(sorted(
            prop
            for node, cls in types
            if int(cls) == transitive_type
            and (prop := property_id_for_node(int(node))) is not None
        ))
    return NativeRoleSchemaMaps(
        property_supers=_transitive_supers(direct_properties),
        inverses={key: tuple(sorted(value)) for key, value in inverses.items()},
        property_chains={key: tuple(sorted(value)) for key, value in chains.items()},
        transitive_properties=transitive,
    )


def get_native_role_schema_maps(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
) -> NativeRoleSchemaMaps:
    """Return the cached lightweight RBox view for positive DAG lowering."""
    key = None if schema_file_ids is None else tuple(sorted(set(schema_file_ids)))
    cached = store.role_schema_maps_cache.get(key)
    if cached is None:
        cached = build_native_role_schema_maps(store, schema_file_ids=key)
        store.role_schema_maps_cache[key] = cached
    return cached


def build_native_schema_maps(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
    include_negative: bool = True,
) -> NativeSchemaMaps:
    """Compile supported TBox/RBox maps from C++-indexed schema assertions.

    ``schema_file_ids`` selects a logical schema view without reparsing or
    copying the global store.  All returned values are parser-global IDs.
    """
    mapping = store.abox.mapping
    view = store.native_schema_view()
    edges = view.edge_rows(schema_file_ids)
    types = view.type_rows(schema_file_ids)

    def prop_id(term) -> int | None:
        return mapping.prop_to_idx.get(term)

    def class_id_for_node(node_id: int) -> int | None:
        return mapping.class_to_idx.get(mapping.node_terms[int(node_id)])

    def property_id_for_node(node_id: int) -> int | None:
        term = mapping.node_terms[int(node_id)]
        return mapping.prop_to_idx.get(term)

    def edge_buckets(predicate) -> dict[int, list[tuple[int, int]]]:
        wanted = prop_id(predicate)
        buckets: dict[int, list[tuple[int, int]]] = {}
        if wanted is None:
            return buckets
        for src, prop, dst in edges:
            if int(prop) == wanted:
                buckets.setdefault(int(src), []).append((int(prop), int(dst)))
        return buckets

    first_id, rest_id = prop_id(RDF.first), prop_id(RDF.rest)
    list_first: dict[int, int] = {}
    list_rest: dict[int, int] = {}
    if first_id is not None or rest_id is not None:
        for src, prop, dst in edges:
            if int(prop) == first_id:
                list_first[int(src)] = int(dst)
            elif int(prop) == rest_id:
                list_rest[int(src)] = int(dst)
    nil_id = mapping.node_to_idx.get(RDF.nil)

    def rdf_list(head: int) -> tuple[int, ...]:
        values: list[int] = []
        seen: set[int] = set()
        current = head
        while current != nil_id and current not in seen:
            seen.add(current)
            member = list_first.get(current)
            if member is None:
                return ()
            values.append(member)
            current = list_rest.get(current, -1)
            if current < 0:
                return ()
        return tuple(values) if current == nil_id else ()

    def relation(predicate, left, right) -> dict[int, set[int]]:
        wanted = prop_id(predicate)
        result: dict[int, set[int]] = {}
        if wanted is None:
            return result
        for src, prop, dst in edges:
            if int(prop) != wanted:
                continue
            source, target = left(int(src)), right(int(dst))
            if source is not None and target is not None:
                result.setdefault(source, set()).add(target)
        return result

    direct_classes = relation(RDFS.subClassOf, class_id_for_node, class_id_for_node)
    direct_properties = relation(RDFS.subPropertyOf, property_id_for_node, property_id_for_node)
    domain_expr_nodes = relation(RDFS.domain, property_id_for_node, lambda node: node)
    range_expr_nodes = relation(RDFS.range, property_id_for_node, lambda node: node)
    atomic_domains = relation(RDFS.domain, property_id_for_node, class_id_for_node)
    atomic_ranges = relation(RDFS.range, property_id_for_node, class_id_for_node)

    inverse_direct = relation(OWL.inverseOf, property_id_for_node, property_id_for_node)
    inverses: dict[int, set[int]] = {}
    for left, rights in inverse_direct.items():
        for right in rights:
            inverses.setdefault(left, set()).add(right)
            inverses.setdefault(right, set()).add(left)

    chain_predicate = prop_id(OWL.propertyChainAxiom)
    chains: dict[int, list[tuple[int, ...]]] = {}
    if chain_predicate is not None:
        for src, prop, dst in edges:
            if int(prop) != chain_predicate:
                continue
            conclusion = property_id_for_node(int(src))
            members = tuple(
                prop for member in rdf_list(int(dst))
                if (prop := property_id_for_node(member)) is not None
            )
            if conclusion is not None and len(members) >= 2 and len(members) == len(rdf_list(int(dst))):
                chains.setdefault(conclusion, []).append(members)

    type_members: dict[int, set[int]] = {}
    for node, cls in types:
        type_members.setdefault(int(cls), set()).add(int(node))

    def typed_properties(kind) -> tuple[int, ...]:
        kind_id = mapping.class_to_idx.get(kind)
        if kind_id is None:
            return ()
        return tuple(sorted(
            prop for node in type_members.get(kind_id, ())
            if (prop := property_id_for_node(node)) is not None
        ))

    # Match the established preprocessor's singleton-nominal rule.  The
    # ``owl:oneOf`` normally belongs to an anonymous class expression, which
    # becomes a consequence of a named class through ``subClassOf`` or either
    # orientation of ``equivalentClass``.  Keep the direct form too: it is a
    # useful normalized input and costs nothing once expressions are indexed.
    one_of_id = prop_id(OWL.oneOf)
    subclass_id = prop_id(RDFS.subClassOf)
    equivalent_class_id = prop_id(OWL.equivalentClass)
    singleton_by_expression: dict[int, int] = {}
    if one_of_id is not None:
        for src, prop, dst in edges:
            if int(prop) == one_of_id:
                members = rdf_list(int(dst))
                if len(members) == 1:
                    singleton_by_expression[int(src)] = members[0]
    singleton_nominals: dict[int, int] = {}
    for cls, nominal in singleton_by_expression.items():
        class_id = class_id_for_node(cls)
        if class_id is not None:
            singleton_nominals[class_id] = nominal
    if singleton_by_expression:
        for src, prop, dst in edges:
            if int(prop) not in {subclass_id, equivalent_class_id}:
                continue
            source_class = class_id_for_node(int(src))
            target_class = class_id_for_node(int(dst))
            if source_class is not None and int(dst) in singleton_by_expression:
                singleton_nominals[source_class] = singleton_by_expression[int(dst)]
            if int(prop) == equivalent_class_id and target_class is not None and int(src) in singleton_by_expression:
                singleton_nominals[target_class] = singleton_by_expression[int(src)]

    has_key_id = prop_id(OWL.hasKey)
    has_key_axioms: dict[int, tuple[int, ...]] = {}
    if has_key_id is not None:
        for src, prop, dst in edges:
            if int(prop) != has_key_id:
                continue
            cls = class_id_for_node(int(src))
            props = tuple(
                prop for member in rdf_list(int(dst))
                if (prop := property_id_for_node(member)) is not None
            )
            if cls is not None and props and len(props) == len(rdf_list(int(dst))):
                has_key_axioms[cls] = props

    same_as_id = prop_id(OWL.sameAs)
    sameas_pairs = tuple(sorted({
        (int(src), int(dst))
        for src, prop, dst in edges
        if int(prop) == same_as_id
    })) if same_as_id is not None else ()

    all_different_type = mapping.class_to_idx.get(OWL.AllDifferent)
    members_id = prop_id(OWL.members)
    distinct_members_id = prop_id(OWL.distinctMembers)
    all_different_pairs: set[tuple[int, int]] = set()
    if all_different_type is not None:
        all_different_nodes = type_members.get(all_different_type, set())
        for src, prop, dst in edges:
            if int(src) in all_different_nodes and int(prop) in {members_id, distinct_members_id}:
                all_different_pairs.update(tuple(sorted(pair)) for pair in combinations(rdf_list(int(dst)), 2))

    if not include_negative:
        # Positive preprocessing and positive DAG lowering do not consume the
        # blocker/signed program.  Building it requires recursive expression
        # walks for every named class, so defer that work until GPU-DL actually
        # asks for negative reasoning.
        return NativeSchemaMaps(
            direct_class_supers={key: tuple(sorted(value)) for key, value in direct_classes.items()},
            class_supers=_transitive_supers(direct_classes),
            direct_property_supers={key: tuple(sorted(value)) for key, value in direct_properties.items()},
            property_supers=_transitive_supers(direct_properties),
            domain_expressions={key: tuple(sorted(value)) for key, value in domain_expr_nodes.items()},
            range_expressions={key: tuple(sorted(value)) for key, value in range_expr_nodes.items()},
            atomic_domains={key: tuple(sorted(value)) for key, value in atomic_domains.items()},
            atomic_ranges={key: tuple(sorted(value)) for key, value in atomic_ranges.items()},
            inverses={key: tuple(sorted(value)) for key, value in inverses.items()},
            property_chains={key: tuple(sorted(set(value))) for key, value in chains.items()},
            transitive_properties=typed_properties(OWL.TransitiveProperty),
            reflexive_properties=typed_properties(OWL.ReflexiveProperty),
            functional_properties=typed_properties(OWL.FunctionalProperty),
            inverse_functional_properties=typed_properties(OWL.InverseFunctionalProperty),
            irreflexive_properties=typed_properties(OWL.IrreflexiveProperty),
            singleton_nominals=singleton_nominals,
            has_key_axioms=has_key_axioms,
            explicit_sameas_pairs=sameas_pairs,
            all_different_pairs=tuple(sorted(all_different_pairs)),
            negative_disjoint_pairs=(),
            negative_complement_pairs=(),
            negative_atomic_rules=(),
            negative_intersection_rules=(),
            negative_union_bridges=(),
            negative_union_reverse_bridges=(),
            signed_union_resolution_rules=(),
            signed_positive_to_negative_rules=(),
            signed_negative_to_positive_rules=(),
            negative_blocker_specs={},
        )

    # GPU-DL negative fragment.  These are intentionally compiled as the
    # same parser-global IDs as the rest of this cache so runtime closure does
    # not need a NativeSchemaReader or RDF term conversion.
    def named_class(node_id: int) -> int | None:
        class_id = class_id_for_node(node_id)
        if class_id is None or not isinstance(mapping.class_terms[class_id], URIRef):
            return None
        return class_id

    disjoint_id, complement_id = prop_id(OWL.disjointWith), prop_id(OWL.complementOf)
    negative_disjoint: set[tuple[int, int]] = set()
    negative_complements: set[tuple[int, int]] = set()
    atomic_rules: set[tuple[int, int]] = set()
    intersection_rules: set[tuple[tuple[int, ...], int]] = set()
    union_definitions: dict[int, tuple[int, ...]] = {}
    signed_union_resolution: set[tuple[int, tuple[int, ...], int]] = set()
    signed_positive_to_negative: set[tuple[int, int]] = set()
    signed_negative_to_positive: set[tuple[int, int]] = set()
    intersection_id, union_id = prop_id(OWL.intersectionOf), prop_id(OWL.unionOf)

    def complement_member(expression_node: int) -> int | None:
        heads = [
            int(dst)
            for raw_src, raw_prop, dst in edges
            if int(raw_src) == expression_node and int(raw_prop) == complement_id
        ]
        return named_class(heads[0]) if len(heads) == 1 else None

    def add_signed_complement_rules(left_node: int, right_node: int) -> None:
        left, right = named_class(left_node), named_class(right_node)
        right_complement = complement_member(right_node)
        left_complement = complement_member(left_node)
        if left is not None and right_complement is not None:
            signed_positive_to_negative.add((left, right_complement))
        if left_complement is not None and right is not None:
            signed_negative_to_positive.add((left_complement, right))

    def add_signed_union_resolution(source_node: int, expression_node: int) -> None:
        source = named_class(source_node)
        if source is None or union_id is None:
            return
        heads = [
            int(dst)
            for raw_src, raw_prop, dst in edges
            if int(raw_src) == expression_node and int(raw_prop) == union_id
        ]
        if len(heads) != 1:
            return
        members = tuple(named_class(member) for member in rdf_list(heads[0]))
        if len(members) < 2 or any(member is None for member in members):
            return
        member_ids = tuple(int(member) for member in members if member is not None)
        for consequent in member_ids:
            exclusions = tuple(member for member in member_ids if member != consequent)
            signed_union_resolution.add((source, exclusions, consequent))

    for src, prop, dst in edges:
        src, prop, dst = int(src), int(prop), int(dst)
        left, right = named_class(src), named_class(dst)
        if prop == disjoint_id and left is not None and right is not None and left != right:
            negative_disjoint.add(tuple(sorted((left, right))))
        if prop == complement_id and left is not None and right is not None and left != right:
            negative_complements.add(tuple(sorted((left, right))))
        if prop == subclass_id and left is not None and right is not None:
            atomic_rules.add((left, right))
        if prop == subclass_id:
            add_signed_union_resolution(src, dst)
            add_signed_complement_rules(src, dst)
        if prop == equivalent_class_id:
            if left is not None and right is not None:
                atomic_rules.update(((left, right), (right, left)))
            # Named class equivalent to an anonymous complement/union/intersection.
            if left is not None:
                expression, named = dst, left
            elif right is not None:
                expression, named = src, right
            else:
                expression = named = None
            if expression is not None:
                for expr_src, expr_prop, expr_dst in edges:
                    if int(expr_src) != expression:
                        continue
                    if int(expr_prop) == complement_id:
                        partner = named_class(int(expr_dst))
                        if partner is not None and partner != named:
                            negative_complements.add(tuple(sorted((named, partner))))
                    elif int(expr_prop) in {intersection_id, union_id}:
                        member_ids = tuple(named_class(member) for member in rdf_list(int(expr_dst)))
                        if member_ids and all(member is not None for member in member_ids):
                            if int(expr_prop) == intersection_id:
                                intersection_rules.add((tuple(sorted(member_ids)), named))
                            else:
                                union_definitions[named] = tuple(sorted(member_ids))
            add_signed_union_resolution(src, dst)
            add_signed_union_resolution(dst, src)
            add_signed_complement_rules(src, dst)
            add_signed_complement_rules(dst, src)

    complement_partner: dict[int, int] = {}
    for left, right in negative_complements:
        complement_partner[left] = right
        complement_partner[right] = left
    contrapositives = {
        (complement_partner[right], complement_partner[left])
        for left, right in atomic_rules
        if left in complement_partner and right in complement_partner
    }
    atomic_rules.update(contrapositives)
    union_bridges: set[tuple[int, int]] = set()
    union_reverse: set[tuple[tuple[int, ...], int]] = set()
    for union_class, members in union_definitions.items():
        witness = complement_partner.get(union_class)
        if witness is None or any(member not in complement_partner for member in members):
            continue
        union_bridges.update((witness, member) for member in members)
        union_reverse.add((tuple(sorted(complement_partner[member] for member in members)), witness))

    # Compile recursive named blockers over expression-node IDs.  This mirrors
    # the reference walk's complement/intersection/subclass/equivalence core
    # without ever materializing RDF terms.
    blockers_by_target: dict[int, set[int]] = {}
    for left, right in negative_disjoint | negative_complements:
        blockers_by_target.setdefault(left, set()).add(right)
        blockers_by_target.setdefault(right, set()).add(left)
    outgoing: dict[int, list[tuple[int, int]]] = {}
    incoming_equivalent: dict[int, list[int]] = {}
    for src, prop, dst in edges:
        outgoing.setdefault(int(src), []).append((int(prop), int(dst)))
        if int(prop) == equivalent_class_id:
            incoming_equivalent.setdefault(int(dst), []).append(int(src))

    def visit_blockers(expr: int, seen: set[int], output: set[int]) -> None:
        if expr in seen:
            return
        seen.add(expr)
        for prop, dst in outgoing.get(expr, ()):
            if prop == complement_id:
                blocker = named_class(dst)
                if blocker is not None:
                    output.add(blocker)
                continue
            if prop == intersection_id:
                for member in rdf_list(dst):
                    visit_blockers(member, seen, output)
                continue
            if prop in {subclass_id, equivalent_class_id}:
                visit_blockers(dst, seen, output)
        for source in incoming_equivalent.get(expr, ()):
            visit_blockers(source, seen, output)

    for target in range(len(mapping.class_terms)):
        if not isinstance(mapping.class_terms[target], URIRef):
            continue
        expression = mapping.node_to_idx.get(mapping.class_terms[target])
        if expression is None:
            continue
        blockers = blockers_by_target.setdefault(target, set())
        visit_blockers(expression, set(), blockers)
        blockers.discard(target)

    restriction_type = mapping.class_to_idx.get(OWL.Restriction)
    functional_type = mapping.class_to_idx.get(OWL.FunctionalProperty)
    on_property_id, has_value_id = prop_id(OWL.onProperty), prop_id(OWL.hasValue)
    some_values_id, one_of_id = prop_id(OWL.someValuesFrom), prop_id(OWL.oneOf)
    typed_nodes_by_class: dict[int, set[int]] = {}
    for node, cls in types:
        typed_nodes_by_class.setdefault(int(cls), set()).add(int(node))
    functional_properties = {
        property_id_for_node(node) for node in typed_nodes_by_class.get(functional_type, set())
        if property_id_for_node(node) is not None
    }

    def singleton_one_of(expr: int) -> int | None:
        for prop, head in outgoing.get(expr, ()):
            if prop == one_of_id:
                members = rdf_list(head)
                return members[0] if len(members) == 1 else None
        return None

    def visit_requirements(expr: int, seen: set[int], nominals: set[int], functional: set[tuple[int, int]], exact: set[tuple[int, int]], flags: set[str]) -> None:
        if expr in seen:
            return
        seen.add(expr)
        nominal = singleton_one_of(expr)
        if nominal is not None:
            nominals.add(nominal)
        for prop, head in outgoing.get(expr, ()):
            if prop == intersection_id:
                for member in rdf_list(head): visit_requirements(member, seen, nominals, functional, exact, flags)
            elif prop == union_id:
                flags.add("disjunctive")
            elif prop in {subclass_id, equivalent_class_id}:
                visit_requirements(head, seen, nominals, functional, exact, flags)
        for source in incoming_equivalent.get(expr, ()):
            visit_requirements(source, seen, nominals, functional, exact, flags)
        if restriction_type not in {cls for node, cls in types if int(node) == expr}:
            return
        on_property = next((property_id_for_node(dst) for prop, dst in outgoing.get(expr, ()) if prop == on_property_id), None)
        value = next((dst for prop, dst in outgoing.get(expr, ()) if prop == has_value_id), None)
        if value is None:
            filler = next((dst for prop, dst in outgoing.get(expr, ()) if prop == some_values_id), None)
            value = singleton_one_of(filler) if filler is not None else None
        if on_property is None or value is None:
            return
        exact.add((on_property, value))
        if on_property in functional_properties and isinstance(mapping.node_terms[value], Literal):
            functional.add((on_property, value))

    requirements_by_target: dict[int, tuple[set[int], set[tuple[int, int]], set[tuple[int, int]], set[str]]] = {}
    for target in blockers_by_target:
        expr = mapping.node_to_idx.get(mapping.class_terms[target])
        if expr is None: continue
        nominals, functional, exact, flags = set(), set(), set(), set()
        visit_requirements(expr, set(), nominals, functional, exact, flags)
        requirements_by_target[target] = (nominals, functional, exact, flags)
    negative_blocker_specs = {
        target: NativeNegativeBlockerSpec(
            target_class_id=target,
            blocker_class_ids=tuple(sorted(blockers)),
            nominal_member_ids=tuple(sorted(requirements_by_target.get(target, (set(), set(), set(), set()))[0])),
            functional_data_requirements=tuple(sorted(requirements_by_target.get(target, (set(), set(), set(), set()))[1])),
            exact_property_requirements=tuple(sorted(requirements_by_target.get(target, (set(), set(), set(), set()))[2])),
            unsupported="unsupported" in requirements_by_target.get(target, (set(), set(), set(), set()))[3],
            disjunctive="disjunctive" in requirements_by_target.get(target, (set(), set(), set(), set()))[3],
        )
        for target, blockers in blockers_by_target.items()
    }

    return NativeSchemaMaps(
        direct_class_supers={key: tuple(sorted(value)) for key, value in direct_classes.items()},
        class_supers=_transitive_supers(direct_classes),
        direct_property_supers={key: tuple(sorted(value)) for key, value in direct_properties.items()},
        property_supers=_transitive_supers(direct_properties),
        domain_expressions={key: tuple(sorted(value)) for key, value in domain_expr_nodes.items()},
        range_expressions={key: tuple(sorted(value)) for key, value in range_expr_nodes.items()},
        atomic_domains={key: tuple(sorted(value)) for key, value in atomic_domains.items()},
        atomic_ranges={key: tuple(sorted(value)) for key, value in atomic_ranges.items()},
        inverses={key: tuple(sorted(value)) for key, value in inverses.items()},
        property_chains={key: tuple(sorted(set(value))) for key, value in chains.items()},
        transitive_properties=typed_properties(OWL.TransitiveProperty),
        reflexive_properties=typed_properties(OWL.ReflexiveProperty),
        functional_properties=typed_properties(OWL.FunctionalProperty),
        inverse_functional_properties=typed_properties(OWL.InverseFunctionalProperty),
        irreflexive_properties=typed_properties(OWL.IrreflexiveProperty),
        singleton_nominals=singleton_nominals,
        has_key_axioms=has_key_axioms,
        explicit_sameas_pairs=sameas_pairs,
        all_different_pairs=tuple(sorted(all_different_pairs)),
        negative_disjoint_pairs=tuple(sorted(negative_disjoint)),
        negative_complement_pairs=tuple(sorted(negative_complements)),
        negative_atomic_rules=tuple(sorted(atomic_rules)),
        negative_intersection_rules=tuple(sorted(intersection_rules)),
        negative_union_bridges=tuple(sorted(union_bridges)),
        negative_union_reverse_bridges=tuple(sorted(union_reverse)),
        signed_union_resolution_rules=tuple(sorted(signed_union_resolution)),
        signed_positive_to_negative_rules=tuple(sorted(signed_positive_to_negative)),
        signed_negative_to_positive_rules=tuple(sorted(signed_negative_to_positive)),
        negative_blocker_specs=negative_blocker_specs,
    )


def get_native_schema_maps(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
    include_negative: bool = True,
) -> NativeSchemaMaps:
    """Return a store-lifetime cached ID schema map for one logical view."""
    file_key = None if schema_file_ids is None else tuple(sorted(set(schema_file_ids)))
    key = (file_key, bool(include_negative))
    cached = store.schema_maps_cache.get(key)
    if cached is None:
        cached = build_native_schema_maps(
            store,
            schema_file_ids=file_key,
            include_negative=include_negative,
        )
        store.schema_maps_cache[key] = cached
    return cached


def compile_native_signed_boolean_expression_rules(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
) -> NativeSignedExpressionRuleSet:
    """Compile the bounded signed Boolean fragment without RDF term walks.

    Named atoms retain parser-global class IDs.  Anonymous expressions receive
    deterministic virtual IDs, keyed by a recursive structural signature over
    native node/property/list IDs.  The result is deliberately a compact IR:
    target scoping and tensor allocation happen at runtime.
    """
    mapping = store.abox.mapping
    edges = store.native_schema_view().edge_rows(schema_file_ids)
    outgoing: dict[int, list[tuple[int, int]]] = {}
    for raw_src, raw_prop, raw_dst in edges:
        outgoing.setdefault(int(raw_src), []).append((int(raw_prop), int(raw_dst)))

    def prop_id(term) -> int | None:
        return mapping.prop_to_idx.get(term)

    first_id, rest_id = prop_id(RDF.first), prop_id(RDF.rest)
    nil_id = mapping.node_to_idx.get(RDF.nil)
    subclass_id, equivalent_id = prop_id(RDFS.subClassOf), prop_id(OWL.equivalentClass)
    disjoint_id, complement_id = prop_id(OWL.disjointWith), prop_id(OWL.complementOf)
    disjoint_union_id = prop_id(OWL.disjointUnionOf)
    intersection_id, union_id = prop_id(OWL.intersectionOf), prop_id(OWL.unionOf)
    on_property_id = prop_id(OWL.onProperty)
    some_values_id, all_values_id = prop_id(OWL.someValuesFrom), prop_id(OWL.allValuesFrom)
    on_class_id = prop_id(OWL.onClass)
    min_cardinality_id, min_qualified_id = prop_id(OWL.minCardinality), prop_id(OWL.minQualifiedCardinality)
    max_cardinality_id, max_qualified_id = prop_id(OWL.maxCardinality), prop_id(OWL.maxQualifiedCardinality)
    list_first = {
        src: dst for src, pairs in outgoing.items() for prop, dst in pairs if prop == first_id
    }
    list_rest = {
        src: dst for src, pairs in outgoing.items() for prop, dst in pairs if prop == rest_id
    }

    def values(node: int, predicate: int | None) -> tuple[int, ...]:
        return tuple(dst for prop, dst in outgoing.get(node, ()) if prop == predicate)

    def rdf_list(head: int) -> tuple[int, ...]:
        members: list[int] = []
        seen: set[int] = set()
        while head != nil_id and head not in seen:
            seen.add(head)
            member, successor = list_first.get(head), list_rest.get(head)
            if member is None or successor is None:
                return ()
            members.append(member)
            head = successor
        return tuple(members) if head == nil_id else ()

    def named_class(node: int) -> int | None:
        class_id = mapping.class_to_idx.get(mapping.node_terms[node])
        if class_id is None or not isinstance(mapping.class_terms[class_id], URIRef):
            return None
        return class_id

    def literal_int(node: int) -> int | None:
        term = mapping.node_terms[node]
        if not isinstance(term, Literal):
            return None
        try:
            value = int(term.toPython())
        except (TypeError, ValueError):
            return None
        return value if value >= 0 else None

    def property_term_id(node: int) -> int | None:
        """Translate an ``owl:onProperty`` object node to a property ID."""
        return mapping.prop_to_idx.get(mapping.node_terms[node])

    signatures: dict[int, tuple] = {}
    def signature(node: int, stack: set[int] | None = None) -> tuple:
        named = named_class(node)
        if named is not None:
            return ("named", named)
        if node in signatures:
            return signatures[node]
        stack = set() if stack is None else stack
        if node in stack:
            return ("cycle", node)
        stack.add(node)
        complement = values(node, complement_id)
        if len(complement) == 1:
            result = ("complement", signature(complement[0], stack))
        else:
            result = None
            for predicate, label in ((intersection_id, "intersection"), (union_id, "union")):
                heads = values(node, predicate)
                if len(heads) == 1:
                    members = rdf_list(heads[0])
                    if members:
                        result = (label, tuple(signature(member, stack) for member in members))
                        break
            if result is None:
                properties = values(node, on_property_id)
                some_fillers = values(node, some_values_id)
                all_fillers = values(node, all_values_id)
                min_values = values(node, min_qualified_id) or values(node, min_cardinality_id)
                max_values = values(node, max_qualified_id) or values(node, max_cardinality_id)
                qualified_fillers = values(node, on_class_id)
                filler = (
                    some_fillers[0] if len(some_fillers) == 1 else
                    all_fillers[0] if len(all_fillers) == 1 else
                    qualified_fillers[0] if len(qualified_fillers) == 1 else None
                )
                prop = property_term_id(properties[0]) if len(properties) == 1 else None
                if prop is not None and filler is not None and len(some_fillers) == 1:
                    result = ("exists", prop, signature(filler, stack))
                elif prop is not None and filler is not None and len(all_fillers) == 1:
                    # A universal is represented by the negative literal of
                    # exists(r, not filler), not by a FORALL atom.
                    result = ("forall", prop, signature(filler, stack))
                elif prop is not None and filler is not None and len(min_values) == 1 and (value := literal_int(min_values[0])) is not None:
                    result = ("min", prop, value, signature(filler, stack))
                elif prop is not None and filler is not None and len(max_values) == 1 and (value := literal_int(max_values[0])) is not None:
                    result = ("max", prop, value, signature(filler, stack))
            if result is None:
                # Unsupported anonymous shapes are still stable atoms, but
                # emit no Boolean rules until a supported constructor reaches
                # them.  Node ID makes malformed/cyclic shapes unambiguous.
                result = ("opaque", node)
        stack.remove(node)
        signatures[node] = result
        return result

    virtual_by_signature: dict[tuple, int] = {}
    next_virtual = len(mapping.class_terms)
    def atom_for_signature(key: tuple) -> int:
        nonlocal next_virtual
        if key not in virtual_by_signature:
            virtual_by_signature[key] = next_virtual
            next_virtual += 1
        return virtual_by_signature[key]

    def atom(node: int) -> int:
        named = named_class(node)
        return named if named is not None else atom_for_signature(signature(node))

    restriction_specs: dict[int, NativeSignedRestrictionSpec] = {}

    def restriction_atom(
        prop: int,
        filler_node: int,
        filler_positive: bool,
        minimum_cardinality: int = 1,
    ) -> int:
        filler = literal(filler_node, filler_positive)
        key = ("signed-min", prop, filler.atom_id, filler.positive, minimum_cardinality)
        result = atom_for_signature(key)
        restriction_specs[result] = NativeSignedRestrictionSpec(
            atom_id=result,
            prop_id=prop,
            filler_atom_id=filler.atom_id,
            filler_positive=filler.positive,
            minimum_cardinality=minimum_cardinality,
        )
        return result

    def literal(node: int, positive: bool = True) -> NativeSignedExpressionLiteral:
        """Return the signed-NNF literal for one RDF class expression.

        Universals and maxima are eliminated before rule generation.  Exact
        cardinality intentionally remains opaque here: its conjunction of a
        lower and upper bound needs a multi-literal expression lowering, not
        a single signed atom.
        """
        complements = values(node, complement_id)
        if len(complements) == 1:
            return literal(complements[0], not positive)
        properties = values(node, on_property_id)
        some_fillers = values(node, some_values_id)
        all_fillers = values(node, all_values_id)
        min_values = values(node, min_qualified_id) or values(node, min_cardinality_id)
        max_values = values(node, max_qualified_id) or values(node, max_cardinality_id)
        qualified_fillers = values(node, on_class_id)
        filler = (
            some_fillers[0] if len(some_fillers) == 1 else
            all_fillers[0] if len(all_fillers) == 1 else
            qualified_fillers[0] if len(qualified_fillers) == 1 else None
        )
        if len(properties) == 1 and filler is not None:
            prop = property_term_id(properties[0])
            if prop is None:
                return NativeSignedExpressionLiteral(atom(node), positive)
            if len(some_fillers) == 1:
                return NativeSignedExpressionLiteral(restriction_atom(prop, filler, True), positive)
            if len(all_fillers) == 1:
                # P(forall r.C) = N(exists r.N(C)); flip again for N(forall).
                return NativeSignedExpressionLiteral(restriction_atom(prop, filler, False), not positive)
            if len(min_values) == 1 and (minimum := literal_int(min_values[0])) is not None:
                return NativeSignedExpressionLiteral(restriction_atom(prop, filler, True, minimum), positive)
            if len(max_values) == 1 and (maximum := literal_int(max_values[0])) is not None:
                # P(<= n r.C) = N(>= n+1 r.C), and conversely under N.
                return NativeSignedExpressionLiteral(restriction_atom(prop, filler, True, maximum + 1), not positive)
        result = atom(node)
        compile_expr(node)
        return NativeSignedExpressionLiteral(result, positive)

    rules: set[NativeSignedExpressionRule] = set()
    compiled: set[tuple] = set()
    def add(body, head, kind: str) -> None:
        rules.add(NativeSignedExpressionRule(
            tuple(sorted(set(body), key=lambda item: (item.atom_id, item.positive))), head, kind
        ))

    def compile_expr(node: int) -> int:
        result = atom(node)
        key = signature(node)
        if key in compiled:
            return result
        compiled.add(key)
        complement = values(node, complement_id)
        if len(complement) == 1:
            child = compile_expr(complement[0])
            add((NativeSignedExpressionLiteral(result, True),), NativeSignedExpressionLiteral(child, False), "complement")
            add((NativeSignedExpressionLiteral(result, False),), NativeSignedExpressionLiteral(child, True), "complement")
            add((NativeSignedExpressionLiteral(child, True),), NativeSignedExpressionLiteral(result, False), "complement")
            add((NativeSignedExpressionLiteral(child, False),), NativeSignedExpressionLiteral(result, True), "complement")
        for predicate, kind in ((intersection_id, "intersection"), (union_id, "union")):
            heads = values(node, predicate)
            if len(heads) != 1:
                continue
            children = tuple(literal(member) for member in rdf_list(heads[0]))
            if not children:
                continue
            if kind == "intersection":
                add(children, NativeSignedExpressionLiteral(result, True), kind)
                for child in children:
                    add((NativeSignedExpressionLiteral(result, True),), child, kind)
                    add((NativeSignedExpressionLiteral(child.atom_id, not child.positive),), NativeSignedExpressionLiteral(result, False), kind)
            else:
                for child in children:
                    add((child,), NativeSignedExpressionLiteral(result, True), kind)
                    add((NativeSignedExpressionLiteral(result, False),), NativeSignedExpressionLiteral(child.atom_id, not child.positive), kind)
                add(tuple(NativeSignedExpressionLiteral(child.atom_id, not child.positive) for child in children), NativeSignedExpressionLiteral(result, False), kind)
                for child in children:
                    add((NativeSignedExpressionLiteral(result, True),) + tuple(NativeSignedExpressionLiteral(other.atom_id, not other.positive) for other in children if other != child), child, kind)
        return result

    for src, pairs in outgoing.items():
        # RDF can attach an intersection list directly to a named class.
        # Compile its introduction and elimination rules even if the class
        # never appears in an explicit subclass or equivalence axiom.
        if named_class(src) is not None and values(src, intersection_id):
            compile_expr(src)
        for predicate, dst in pairs:
            if predicate not in {subclass_id, equivalent_id}:
                continue
            left, right = literal(src), literal(dst)
            add((left,), right, "subclass")
            add((NativeSignedExpressionLiteral(right.atom_id, not right.positive),), NativeSignedExpressionLiteral(left.atom_id, not left.positive), "contrapositive")
            if predicate == equivalent_id:
                add((right,), left, "equivalent")
                add((NativeSignedExpressionLiteral(left.atom_id, not left.positive),), NativeSignedExpressionLiteral(right.atom_id, not right.positive), "equivalent-contrapositive")

    for src, pairs in outgoing.items():
        for predicate, dst in pairs:
            if predicate == disjoint_id:
                left, right = literal(src), literal(dst)
                add((left,), NativeSignedExpressionLiteral(right.atom_id, not right.positive), "disjoint")
                add((right,), NativeSignedExpressionLiteral(left.atom_id, not left.positive), "disjoint")
            elif predicate == disjoint_union_id:
                # ``C disjointUnionOf (A ... B)`` entails pairwise
                # disjointness of all listed members.  The signed program
                # needs those direct P(A) -> N(B) consequences to route a
                # named disjointness fact through a complement equivalence.
                children = tuple(compile_expr(member) for member in rdf_list(dst))
                parent = literal(src)
                for left in children:
                    member = NativeSignedExpressionLiteral(left, True)
                    add((member,), parent, "disjoint-union-member")
                    add(
                        (parent,) + tuple(
                            NativeSignedExpressionLiteral(other, False)
                            for other in children if other != left
                        ),
                        member,
                        "disjoint-union-cover",
                    )
                    for right in children:
                        if left != right:
                            add(
                                (NativeSignedExpressionLiteral(left, True),),
                                NativeSignedExpressionLiteral(right, False),
                                "disjoint-union",
                            )
    return NativeSignedExpressionRuleSet(
        rules=tuple(sorted(rules, key=repr)),
        virtual_atom_ids=tuple(sorted(virtual_by_signature.values())),
        restriction_specs=tuple(sorted(restriction_specs.values(), key=repr)),
    )


def compile_native_sufficient_rule_specs(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
) -> NativeSufficientRuleSpecSet:
    """Compile supported positive schema rules directly from native IDs.

    This is intentionally a *parallel* compiler during migration.  It never
    instantiates ``NativeSchemaReader`` or an RDFLib graph: list traversal,
    expression recursion, and rule deduplication all operate on the parser's
    global COO IDs.  The existing reader-based compiler remains the production
    source until ``assert_native_sufficient_rule_spec_parity`` is enabled for
    the supported corpus.
    """
    mapping = store.abox.mapping
    edges = store.native_schema_view().edge_rows(schema_file_ids)
    types = store.native_schema_view().type_rows(schema_file_ids)

    def prop_id(term) -> int | None:
        return mapping.prop_to_idx.get(term)

    def class_id(node_id: int) -> int | None:
        return mapping.class_to_idx.get(mapping.node_terms[int(node_id)])

    def named_class_id(node_id: int) -> int | None:
        value = class_id(node_id)
        if value is None or not isinstance(mapping.class_terms[value], URIRef):
            return None
        return None if mapping.class_terms[value] in mapping.datatype_to_idx else value

    first_id, rest_id = prop_id(RDF.first), prop_id(RDF.rest)
    nil_id = mapping.node_to_idx.get(RDF.nil)
    outgoing: dict[int, list[tuple[int, int]]] = {}
    incoming: dict[tuple[int, int], list[int]] = {}
    list_first: dict[int, int] = {}
    list_rest: dict[int, int] = {}
    for raw_src, raw_prop, raw_dst in edges:
        src, prop, dst = int(raw_src), int(raw_prop), int(raw_dst)
        outgoing.setdefault(src, []).append((prop, dst))
        incoming.setdefault((prop, dst), []).append(src)
        if prop == first_id:
            list_first[src] = dst
        elif prop == rest_id:
            list_rest[src] = dst

    def values(node_id: int, predicate_id: int | None) -> tuple[int, ...]:
        if predicate_id is None:
            return ()
        return tuple(dst for prop, dst in outgoing.get(node_id, ()) if prop == predicate_id)

    def rdf_list(head: int) -> tuple[int, ...]:
        members: list[int] = []
        seen: set[int] = set()
        current = head
        while current != nil_id and current not in seen:
            seen.add(current)
            member, successor = list_first.get(current), list_rest.get(current)
            if member is None or successor is None:
                return ()
            members.append(member)
            current = successor
        return tuple(members) if current == nil_id else ()

    subclass_id = prop_id(RDFS.subClassOf)
    equivalent_id = prop_id(OWL.equivalentClass)
    one_of_id = prop_id(OWL.oneOf)
    union_id = prop_id(OWL.unionOf)
    intersection_id = prop_id(OWL.intersectionOf)
    complement_id = prop_id(OWL.complementOf)
    restriction_id = mapping.class_to_idx.get(OWL.Restriction)
    on_property_id = prop_id(OWL.onProperty)
    inverse_id = prop_id(OWL.inverseOf)
    some_values_id = prop_id(OWL.someValuesFrom)
    has_value_id = prop_id(OWL.hasValue)
    has_self_id = prop_id(OWL.hasSelf)
    min_cardinality_id = prop_id(OWL.minCardinality)
    min_qualified_id = prop_id(OWL.minQualifiedCardinality)
    max_cardinality_id = prop_id(OWL.maxCardinality)
    max_qualified_id = prop_id(OWL.maxQualifiedCardinality)
    cardinality_id = prop_id(OWL.cardinality)
    qualified_cardinality_id = prop_id(OWL.qualifiedCardinality)
    all_values_id = prop_id(OWL.allValuesFrom)
    on_class_id = prop_id(OWL.onClass)
    on_datatype_id = prop_id(OWL.onDatatype)
    with_restrictions_id = prop_id(OWL.withRestrictions)
    min_inclusive_id, min_exclusive_id = prop_id(XSD.minInclusive), prop_id(XSD.minExclusive)
    max_inclusive_id, max_exclusive_id = prop_id(XSD.maxInclusive), prop_id(XSD.maxExclusive)
    domain_id, range_id = prop_id(RDFS.domain), prop_id(RDFS.range)

    typed_by_node: dict[int, set[int]] = {}
    for node, cls in types:
        typed_by_node.setdefault(int(node), set()).add(int(cls))

    def literal_int(node_id: int) -> int | None:
        term = mapping.node_terms[node_id]
        if not isinstance(term, Literal):
            return None
        try:
            value = int(term.toPython())
        except (TypeError, ValueError):
            return None
        return value if value >= 0 else None

    def literal_bool(node_id: int) -> bool | None:
        term = mapping.node_terms[node_id]
        if not isinstance(term, Literal):
            return None
        value = str(term.toPython()).strip().lower()
        return True if value in {"true", "1"} else False if value in {"false", "0"} else None

    def literal_float(node_id: int) -> float | None:
        term = mapping.node_terms[node_id]
        if not isinstance(term, Literal):
            return None
        try:
            return float(term.toPython())
        except (TypeError, ValueError):
            return None

    def datatype_condition(expr: int) -> NativeSufficientConditionSpec | None:
        datatype_nodes = values(expr, on_datatype_id)
        if len(datatype_nodes) != 1:
            return None
        datatype_id = mapping.datatype_to_idx.get(mapping.node_terms[datatype_nodes[0]])
        if datatype_id is None:
            return None
        numeric_min = numeric_max = None
        min_inclusive = max_inclusive = True
        heads = values(expr, with_restrictions_id)
        if len(heads) > 1:
            return None
        if heads:
            for restriction in rdf_list(heads[0]):
                for predicate, inclusive, is_min in (
                    (min_inclusive_id, True, True), (min_exclusive_id, False, True),
                    (max_inclusive_id, True, False), (max_exclusive_id, False, False),
                ):
                    entries = values(restriction, predicate)
                    if len(entries) > 1:
                        return None
                    if entries:
                        value = literal_float(entries[0])
                        if value is None:
                            return None
                        if is_min:
                            numeric_min, min_inclusive = value, inclusive
                        else:
                            numeric_max, max_inclusive = value, inclusive
        return NativeSufficientConditionSpec(
            kind="datatype_constraint", datatype_id=datatype_id,
            numeric_min=numeric_min, numeric_max=numeric_max,
            min_inclusive=min_inclusive, max_inclusive=max_inclusive,
        )

    def property_expression(node_id: int) -> tuple[int, str] | None:
        direct = mapping.prop_to_idx.get(mapping.node_terms[node_id])
        if direct is not None:
            return direct, "forward"
        inverse_targets = values(node_id, inverse_id)
        if len(inverse_targets) != 1:
            return None
        inverse_prop = mapping.prop_to_idx.get(mapping.node_terms[inverse_targets[0]])
        return (inverse_prop, "backward") if inverse_prop is not None else None

    def flatten(kind: str, children: tuple[NativeSufficientConditionSpec, ...]) -> tuple[NativeSufficientConditionSpec, ...]:
        result: list[NativeSufficientConditionSpec] = []
        for child in children:
            result.extend(child.children if child.kind == kind else (child,))
        return tuple(result)

    def normalize(expr: int, visiting: set[int] | None = None) -> tuple[NativeSufficientConditionSpec, ...] | None:
        visiting = set() if visiting is None else visiting
        if expr in visiting:
            return None
        term = mapping.node_terms[expr]
        if isinstance(term, URIRef):
            if term == OWL.Thing:
                return (NativeSufficientConditionSpec(kind="top"),)
            datatype = mapping.datatype_to_idx.get(term)
            if datatype is not None:
                return (NativeSufficientConditionSpec(kind="datatype_constraint", datatype_id=datatype),)
            cls = named_class_id(expr)
            return (NativeSufficientConditionSpec(kind="atomic_class", class_id=cls),) if cls is not None else None
        if isinstance(term, Literal):
            return (NativeSufficientConditionSpec(kind="nominal", node_id=expr),)
        visiting.add(expr)
        datatype = datatype_condition(expr)
        if datatype is not None:
            return (datatype,)
        one_of_heads = values(expr, one_of_id)
        if len(one_of_heads) == 1:
            members = rdf_list(one_of_heads[0])
            return tuple(NativeSufficientConditionSpec(kind="nominal", node_id=member) for member in members) or None
        for predicate, kind in ((union_id, "union"), (intersection_id, "intersection")):
            heads = values(expr, predicate)
            if len(heads) == 1:
                members = rdf_list(heads[0])
                children: list[NativeSufficientConditionSpec] = []
                for member in members:
                    normalized = normalize(member, visiting)
                    if normalized is None or len(normalized) != 1:
                        return None
                    children.append(normalized[0])
                flattened = flatten(kind, tuple(children))
                if not flattened:
                    return (NativeSufficientConditionSpec(kind="top"),)
                return flattened if len(flattened) == 1 else (NativeSufficientConditionSpec(kind=kind, children=flattened),)
        if values(expr, complement_id) or restriction_id not in typed_by_node.get(expr, set()):
            return None
        property_nodes = values(expr, on_property_id)
        prop = property_expression(property_nodes[0]) if len(property_nodes) == 1 else None
        if prop is None:
            return None
        prop_id_value, direction = prop
        fillers = values(expr, some_values_id)
        if len(fillers) == 1:
            child = normalize(fillers[0], visiting)
            return (NativeSufficientConditionSpec(kind="exists", prop_id=prop_id_value, prop_direction=direction, children=child),) if child and len(child) == 1 else None
        values_to_match = values(expr, has_value_id)
        if len(values_to_match) == 1:
            return (NativeSufficientConditionSpec(kind="exists", prop_id=prop_id_value, prop_direction=direction, children=(NativeSufficientConditionSpec(kind="nominal", node_id=values_to_match[0]),)),)
        self_values = values(expr, has_self_id)
        if len(self_values) == 1 and literal_bool(self_values[0]) is True:
            return (NativeSufficientConditionSpec(kind="has_self", prop_id=prop_id_value, prop_direction=direction),)
        cardinality_values = values(expr, min_qualified_id) or values(expr, min_cardinality_id)
        if len(cardinality_values) == 1:
            cardinality = literal_int(cardinality_values[0])
            if cardinality is None:
                return None
            fillers = values(expr, on_class_id)
            child = (NativeSufficientConditionSpec(kind="top"),) if not fillers else normalize(fillers[0], visiting)
            return (NativeSufficientConditionSpec(kind="min_cardinality", prop_id=prop_id_value, prop_direction=direction, cardinality_target=cardinality, children=child),) if child and len(child) == 1 else None
        # For positive sufficient-condition lowering, an exact cardinality of
        # one safely contributes its existential lower bound.  Do not encode
        # the upper-bound/equality side here: that requires separate negative
        # or equality reasoning and must not weaken the soundness contract.
        exact_values = values(expr, qualified_cardinality_id) or values(expr, cardinality_id)
        if len(exact_values) == 1 and literal_int(exact_values[0]) == 1:
            fillers = values(expr, on_class_id)
            child = (NativeSufficientConditionSpec(kind="top"),) if not fillers else normalize(fillers[0], visiting)
            return (NativeSufficientConditionSpec(kind="exists", prop_id=prop_id_value, prop_direction=direction, children=child),) if child and len(child) == 1 else None
        return None

    def unsupported_reasons(expr: int, seen: set[int] | None = None) -> tuple[str, ...]:
        """Classify shapes the reference sufficient-rule compiler declines.

        These markers are intentionally not executable rules.  They preserve
        completeness information so a future compiler cannot accidentally
        treat an unsupported expression as an empty/true antecedent.
        """
        seen = set() if seen is None else seen
        if expr in seen:
            return ()
        seen.add(expr)
        reasons: set[str] = set()
        term = mapping.node_terms[expr]
        if isinstance(term, URIRef) and term in mapping.datatype_to_idx:
            reasons.add("datatype_consequent")
        if values(expr, complement_id):
            reasons.add("complement")
        if values(expr, all_values_id):
            reasons.add("all_values_from")
        if values(expr, max_qualified_id) or values(expr, max_cardinality_id):
            reasons.add("max_cardinality")
        exact_values = values(expr, qualified_cardinality_id) or values(expr, cardinality_id)
        if exact_values and not (len(exact_values) == 1 and literal_int(exact_values[0]) == 1):
            reasons.add("exact_cardinality")
        for predicate in (union_id, intersection_id):
            for head in values(expr, predicate):
                for member in rdf_list(head):
                    reasons.update(unsupported_reasons(member, seen))
        if restriction_id in typed_by_node.get(expr, set()) and not reasons:
            reasons.add("unsupported_restriction")
        return tuple(sorted(reasons))

    def canonical(condition: NativeSufficientConditionSpec) -> tuple:
        return (condition.kind, condition.class_id, condition.node_id, condition.datatype_id, condition.numeric_min, condition.numeric_max, condition.min_inclusive, condition.max_inclusive, condition.prop_id, condition.prop_direction, condition.cardinality_target, tuple(canonical(child) for child in condition.children))

    helper_terms: set[URIRef] = set()
    helper_bridges: list[tuple[int, URIRef, str, int]] = []

    def render_expression(expr: int, seen: set[int] | None = None) -> str:
        """Match the reference helper identity rendering without Graph walks."""
        seen = set() if seen is None else seen
        if expr in seen:
            return mapping.node_terms[expr].n3()
        term = mapping.node_terms[expr]
        if not hasattr(term, "n3"):
            return repr(term)
        if not isinstance(term, URIRef) and not isinstance(term, Literal):
            seen.add(expr)
            for predicate, label in ((one_of_id, "oneOf"), (union_id, "union"), (intersection_id, "intersection")):
                heads = values(expr, predicate)
                if len(heads) == 1:
                    return label + "(" + ", ".join(render_expression(member, seen) for member in rdf_list(heads[0])) + ")"
            # Keep the helper identity for an anonymous existential aligned
            # with describe_owl_expression() in the reader compiler.  This
            # structural key is intentionally about a class expression, not
            # an ABox witness individual.
            if restriction_id in typed_by_node.get(expr, set()):
                property_nodes = values(expr, on_property_id)
                fillers = values(expr, some_values_id)
                if len(property_nodes) == 1 and len(fillers) == 1:
                    property_term = mapping.node_terms[property_nodes[0]]
                    if isinstance(property_term, URIRef):
                        rendered_property = property_term.n3()
                    else:
                        inverse_targets = values(property_nodes[0], inverse_id)
                        if len(inverse_targets) != 1:
                            return term.n3()
                        inverse_term = mapping.node_terms[inverse_targets[0]]
                        if not isinstance(inverse_term, URIRef):
                            return term.n3()
                        rendered_property = inverse_term.n3() + "^-1"
                    return f"exists({rendered_property}, {render_expression(fillers[0], seen)})"
        return term.n3()

    def helper_for(expr: int) -> URIRef | None:
        conditions = normalize(expr)
        if conditions is None or len(conditions) != 1:
            return None
        kind = conditions[0].kind
        is_intermediate_exists = False
        if kind == "exists":
            # Match structurally equal restriction blank nodes as well as a
            # literally shared one.  RDF permits separate bnode spellings for
            # the two appearances of the same OWL class expression.
            structural_key = render_expression(expr)
            peers = [
                candidate
                for candidate in outgoing
                if (candidate_conditions := normalize(candidate)) is not None
                and len(candidate_conditions) == 1
                and candidate_conditions[0].kind == "exists"
                and render_expression(candidate) == structural_key
            ]
            # A single ``NamedClass equivalentClass restriction`` is enough
            # to compile the restriction's direct sufficient rule, but it is
            # *not* an intermediate dependency.  Treating that one axiom as
            # both an incoming and outgoing edge created a synthetic helper
            # for every named equivalence.  Once helpers were included in a
            # multi-target native run, their bridge rules could activate a
            # structurally different restriction's runtime column (notably
            # data ``someValuesFrom`` / ``hasValue`` restrictions).  Apart
            # from being unnecessary, that leaked assertions across helpers.
            #
            # An equivalence edge supplies both directions only when the
            # expression has another semantic link: a subclass edge on either
            # side, or a second distinct equivalent-class peer.  This retains
            # the actual intermediate cases (A -> E -> B and A == E == B)
            # while leaving a standalone NamedClass == E as a direct rule.
            incoming_subclass = any(
                bool(incoming.get((subclass_id, peer), ()))
                for peer in peers
            )
            outgoing_subclass = any(
                bool(values(peer, subclass_id))
                for peer in peers
            )
            equivalent_peers = {
                other
                for peer in peers
                for other in (*incoming.get((equivalent_id, peer), ()), *values(peer, equivalent_id))
                if other not in peers
            }
            has_equivalence_chain = len(equivalent_peers) > 1
            has_rhs = incoming_subclass or has_equivalence_chain or (
                bool(equivalent_peers) and outgoing_subclass
            )
            has_lhs = outgoing_subclass or has_equivalence_chain or (
                bool(equivalent_peers) and incoming_subclass
            )
            is_intermediate_exists = has_rhs and has_lhs
        if kind != "union" and not is_intermediate_exists:
            return None
        digest = hashlib.sha1(render_expression(expr).encode("utf-8")).hexdigest()
        term = URIRef(f"urn:dag:anon-class:{digest}")
        helper_terms.add(term)
        return term

    # Allocate virtual helper IDs before compiling rules.  Besides existing
    # union helpers, this includes only existential restrictions that are
    # genuinely intermediate RHS/LHS dependency nodes.
    for expression in outgoing:
        helper_for(expression)
    ordered_helpers = tuple(sorted(helper_terms, key=str))
    helper_ids = {term: len(mapping.class_terms) + offset for offset, term in enumerate(ordered_helpers)}

    rules: dict[tuple, NativeSufficientRuleSpec] = {}
    skipped: set[int] = set()
    unsupported_axioms: set[NativeUnsupportedSufficientAxiomSpec] = set()

    def mark_unsupported(source_kind: str, source: int, consequent: int | None, expression: int) -> None:
        unsupported_axioms.add(NativeUnsupportedSufficientAxiomSpec(
            source_kind=source_kind,
            source_node_id=source,
            consequent_class_id=consequent,
            expression_node_id=expression,
            reasons=unsupported_reasons(expression) or ("unsupported_expression",),
        ))
    def add(consequent: int, antecedent: NativeSufficientConditionSpec, source_kind: str, source: int | None, tags: tuple[str, ...]) -> None:
        key = (consequent, canonical(antecedent), source_kind, tuple(sorted(set(tags))))
        rules[key] = NativeSufficientRuleSpec(
            consequent, antecedent, source_kind, source,
            render_expression(source) if source is not None else None,
            tuple(sorted(set(tags))),
        )

    named_nodes = {mapping.node_to_idx[term]: index for index, term in enumerate(mapping.class_terms) if isinstance(term, URIRef) and term in mapping.node_to_idx}
    for consequent_node, consequent_id in named_nodes.items():
        sources = [(src, "subClassOf") for src in incoming.get((subclass_id, consequent_node), ())]
        sources += [(dst, "equivalentClass") for _prop, dst in outgoing.get(consequent_node, ()) if _prop == equivalent_id]
        sources += [(src, "equivalentClass") for src in incoming.get((equivalent_id, consequent_node), ())]
        for source, source_kind in sources:
            if source == consequent_node:
                continue
            normalized = normalize(source)
            if normalized is None:
                skipped.add(source)
                mark_unsupported(source_kind, source, consequent_id, source)
                continue
            for antecedent in normalized:
                add(consequent_id, antecedent, source_kind, source, (antecedent.kind,))
            helper = helper_for(source)
            # The reference compiler emits this bridge for the direct
            # subClassOf pass; equivalentClass bridges are emitted only by
            # its Horn-safe consequent pass below.
            if helper is not None and source_kind == "subClassOf":
                helper_bridges.append((consequent_id, helper, source_kind, source))

    def horn_consequents(expr: int) -> tuple[int, ...] | None:
        direct = named_class_id(expr)
        if direct is not None:
            return (direct,)
        helper = helper_for(expr)
        if helper is not None:
            return (helper_ids[helper],)
        heads = values(expr, intersection_id)
        if len(heads) != 1:
            return None
        result: list[int] = []
        for member in rdf_list(heads[0]):
            nested = horn_consequents(member)
            if nested is None:
                return None
            result.extend(nested)
        return tuple(dict.fromkeys(result)) or None

    # Keep the reference compiler's Horn-safe consequent pass distinct from
    # the direct named-consequent pass above.  The duplicate-looking rules are
    # intentional: their source-kind tags drive dependency diagnostics.
    for raw_left, raw_prop, raw_right in edges:
        left, prop, right = int(raw_left), int(raw_prop), int(raw_right)
        if prop == subclass_id:
            normalized = normalize(left)
            consequents = horn_consequents(right)
            if normalized is None or consequents is None:
                continue
            for consequent in consequents:
                for antecedent in normalized:
                    add(consequent, antecedent, "subClassOfHornSafeConsequent", right, (antecedent.kind, "horn-safe-consequent"))
        elif prop == equivalent_id:
            for antecedent_expr, consequent_expr in ((left, right), (right, left)):
                normalized = normalize(antecedent_expr)
                consequents = horn_consequents(consequent_expr)
                if normalized is None or consequents is None:
                    continue
                for consequent in consequents:
                    for antecedent in normalized:
                        add(consequent, antecedent, "equivalentClassHornSafeConsequent", consequent_expr, (antecedent.kind, "horn-safe-consequent"))
                helper = helper_for(antecedent_expr)
                if helper is not None:
                    for consequent in consequents:
                        helper_bridges.append((consequent, helper, "equivalentClassHornSafeConsequent", antecedent_expr))

    # Domain/range rules are structural rules too, and must share the same
    # positive-condition vocabulary as subclass/equivalence rules.
    for src, prop, dst in edges:
        prop_id_value = mapping.prop_to_idx.get(mapping.node_terms[int(src)])
        if prop_id_value is None or int(prop) not in {domain_id, range_id}:
            continue
        # A datatype range constrains literal values, not membership in an
        # OWL class.  Keep its structural row in NativeSchemaMaps for
        # datatype-aware GPU-DL consumers, but do not turn it into an
        # unsupported *positive sufficient-rule* marker: GPU-EL's Boolean
        # score plane has no class consequence to materialize from it.
        if int(prop) == range_id and isinstance(mapping.node_terms[int(dst)], URIRef) and mapping.node_terms[int(dst)] in mapping.datatype_to_idx:
            continue
        consequents = horn_consequents(int(dst))
        if consequents is None:
            skipped.add(int(dst))
            mark_unsupported("domain" if int(prop) == domain_id else "range", int(src), None, int(dst))
            continue
        direction = "forward" if int(prop) == domain_id else "backward"
        for consequent in consequents:
            add(consequent, NativeSufficientConditionSpec(kind="exists", prop_id=prop_id_value, prop_direction=direction, children=(NativeSufficientConditionSpec(kind="top"),)), "domain" if direction == "forward" else "range", int(src), ("domain" if direction == "forward" else "range", "exists"))

    for consequent, helper, source_kind, source in helper_bridges:
        add(
            consequent,
            NativeSufficientConditionSpec(kind="atomic_class", class_id=helper_ids[helper]),
            source_kind + "HelperBridge",
            source,
            ("anonymous-helper-bridge", "atomic_class"),
        )
    return NativeSufficientRuleSpecSet(
        rules=tuple(sorted(rules.values(), key=lambda rule: (rule.consequent_class_id, repr(canonical(rule.antecedent)), rule.source_kind))),
        skipped_axiom_node_ids=tuple(sorted(skipped)),
        synthetic_helper_terms=ordered_helpers,
        synthetic_helper_class_ids=helper_ids,
        unsupported_axioms=tuple(sorted(
            unsupported_axioms,
            key=lambda spec: (spec.source_kind, spec.consequent_class_id or -1, spec.expression_node_id),
        )),
    )


def compile_native_sufficient_rule_specs_to_dag(
    mapping,
    rule_specs: NativeSufficientRuleSpecSet,
    schema_maps: NativeSchemaMaps,
    target_class_id: int,
    *,
    source_node_terms=None,
    include_atomic_seed: bool = True,
    intersection_agg=None,
    cardinality_agg=None,
    allow_extended_cardinality: bool = True,
):
    """Lower ID-native sufficient-rule specs directly into a ``ConstraintDAG``.

    This is the direct counterpart to ``compile_sufficient_condition_dag``.
    It uses no RDF terms while traversing rules or RBox closure.  Synthetic
    helper IDs are intentionally rejected until the caller has extended the
    concrete KGraph class vocabulary with the matching helper terms.
    """
    from .constraints import (
        CardinalityAgg,
        ConstraintDAG,
        ConstraintNode,
        ConstraintType,
        IntersectionAgg,
        TraversalDirection,
    )

    intersection_agg = intersection_agg or IntersectionAgg.MIN
    cardinality_agg = cardinality_agg or CardinalityAgg.STRICT
    # Sufficient-rule specs retain parser-global node IDs so they can be
    # cached independently of each compact ABox/KGraph vocabulary.  Most
    # structural IDs are class/property IDs and have dedicated translation;
    # nominals must likewise resolve through the source store's node table
    # before looking them up in the concrete mapping.
    source_node_terms = mapping.node_terms if source_node_terms is None else source_node_terms
    helper_concrete_ids = {
        virtual_id: mapping.class_to_idx[term]
        for term, virtual_id in rule_specs.synthetic_helper_class_ids.items()
        if term in mapping.class_to_idx
    }
    def concrete_class_id(class_id: int) -> int:
        if class_id in rule_specs.synthetic_helper_class_ids.values():
            if class_id not in helper_concrete_ids:
                raise ValueError(
                    "Synthetic helper class IDs require vocabulary extension before DAG lowering."
                )
            return helper_concrete_ids[class_id]
        return class_id

    antecedents = [
        rule.antecedent
        for rule in rule_specs.rules
        if helper_concrete_ids.get(rule.consequent_class_id, rule.consequent_class_id) == target_class_id
    ]
    if include_atomic_seed:
        # Antecedents use source IDs. A concrete helper ID can also be the
        # virtual ID of a different helper when vocabulary was appended.
        seed_class_id = next(
            (virtual_id for virtual_id, concrete_id in helper_concrete_ids.items()
             if concrete_id == target_class_id),
            target_class_id,
        )
        antecedents.insert(0, NativeSufficientConditionSpec(
            kind="atomic_class", class_id=seed_class_id,
        ))
    if not antecedents:
        raise ValueError(f"No native sufficient-rule antecedents found for class ID {target_class_id}.")

    nodes: list[ConstraintNode] = []
    memo: dict[NativeSufficientConditionSpec, int] = {}
    restriction_memo: dict[tuple[str, int, str, int], int] = {}
    subproperties_by_super: dict[int, tuple[int, ...]] = {}
    for subproperty, supers in schema_maps.property_supers.items():
        for superproperty in supers:
            subproperties_by_super.setdefault(superproperty, tuple())
            subproperties_by_super[superproperty] = tuple(sorted(
                set(subproperties_by_super[superproperty]) | {subproperty}
            ))
    transitive = set(schema_maps.transitive_properties)

    def new_node(**kwargs) -> int:
        idx = len(nodes)
        nodes.append(ConstraintNode(idx=idx, **kwargs))
        return idx

    def direction(value: str) -> TraversalDirection:
        return TraversalDirection.BACKWARD if value == "backward" else TraversalDirection.FORWARD

    def direct_exists(prop_id: int, prop_direction: TraversalDirection, child_idx: int) -> int:
        return new_node(
            ctype=(
                ConstraintType.EXISTS_TRANSITIVE_RESTRICTION
                if prop_id in transitive else ConstraintType.EXISTS_RESTRICTION
            ),
            prop_idx=prop_id,
            prop_direction=prop_direction,
            child_indices=[child_idx],
        )

    def compile_exists(prop_id: int, prop_direction: TraversalDirection, child_idx: int, stack=None) -> int:
        key = ("exists", prop_id, prop_direction.value, child_idx)
        if key in restriction_memo:
            return restriction_memo[key]
        active = set() if stack is None else set(stack)
        cycle_key = (prop_id, prop_direction.value)
        if cycle_key in active:
            result = direct_exists(prop_id, prop_direction, child_idx)
            restriction_memo[key] = result
            return result
        active.add(cycle_key)
        branches = [direct_exists(prop_id, prop_direction, child_idx)]
        for subproperty in subproperties_by_super.get(prop_id, ()):
            branches.append(compile_exists(subproperty, prop_direction, child_idx, active))
        for inverse in schema_maps.inverses.get(prop_id, ()):
            inverted = (
                TraversalDirection.BACKWARD
                if prop_direction == TraversalDirection.FORWARD
                else TraversalDirection.FORWARD
            )
            branches.append(compile_exists(inverse, inverted, child_idx, active))
        for chain in schema_maps.property_chains.get(prop_id, ()):
            ordered = chain if prop_direction == TraversalDirection.FORWARD else tuple(reversed(chain))
            nested = child_idx
            for chain_prop in reversed(ordered):
                nested = compile_exists(chain_prop, prop_direction, nested, active)
            branches.append(nested)
        branches = list(dict.fromkeys(branches))
        result = branches[0] if len(branches) == 1 else new_node(
            ctype=ConstraintType.UNION, child_indices=branches,
        )
        restriction_memo[key] = result
        return result

    def compile_condition(condition: NativeSufficientConditionSpec) -> int:
        cached = memo.get(condition)
        if cached is not None:
            return cached
        prop_direction = direction(condition.prop_direction)
        if condition.kind == "top":
            result = new_node(ctype=ConstraintType.CONST)
        elif condition.kind == "atomic_class":
            if condition.class_id is None:
                raise ValueError("Atomic sufficient condition is missing its class ID.")
            class_id = concrete_class_id(condition.class_id)
            if class_id >= len(mapping.class_terms):
                raise ValueError("Class ID is absent from the concrete DAG vocabulary.")
            result = new_node(ctype=ConstraintType.ATOMIC_CLASS, class_idx=class_id)
        elif condition.kind == "nominal":
            if condition.node_id is None:
                raise ValueError("Nominal sufficient condition is missing its node ID.")
            if not 0 <= condition.node_id < len(source_node_terms):
                raise ValueError("Nominal sufficient condition references an unknown source node ID.")
            term = source_node_terms[condition.node_id]
            canonical = mapping.sameas_canonical_map.get(term, term)
            if canonical not in mapping.node_to_idx:
                raise ValueError("Nominal sufficient condition is absent from the concrete DAG vocabulary.")
            result = new_node(ctype=ConstraintType.NOMINAL, node_idx=mapping.node_to_idx[canonical])
        elif condition.kind == "datatype_constraint":
            result = new_node(
                ctype=ConstraintType.DATATYPE_CONSTRAINT,
                datatype_idx=condition.datatype_id,
                numeric_min=condition.numeric_min,
                numeric_max=condition.numeric_max,
                min_inclusive=condition.min_inclusive,
                max_inclusive=condition.max_inclusive,
            )
        elif condition.kind == "has_self":
            if condition.prop_id is None:
                raise ValueError("hasSelf sufficient condition is missing its property ID.")
            result = new_node(
                ctype=ConstraintType.HAS_SELF_RESTRICTION,
                prop_idx=condition.prop_id,
                prop_direction=prop_direction,
            )
        elif condition.kind == "exists":
            if condition.prop_id is None or len(condition.children) != 1:
                raise ValueError("EXISTS sufficient condition must have one child and a property ID.")
            result = compile_exists(condition.prop_id, prop_direction, compile_condition(condition.children[0]))
        elif condition.kind in {"union", "intersection"}:
            children = [compile_condition(child) for child in condition.children]
            result = new_node(
                ctype=ConstraintType.UNION if condition.kind == "union" else ConstraintType.INTERSECTION,
                child_indices=children,
                intersection_agg=intersection_agg if condition.kind == "intersection" else None,
            )
        elif condition.kind == "min_cardinality":
            if condition.prop_id is None or condition.cardinality_target is None or len(condition.children) != 1:
                raise ValueError("MIN_CARDINALITY sufficient condition is incomplete.")
            child_idx = compile_condition(condition.children[0])
            if condition.cardinality_target <= 1:
                result = compile_exists(condition.prop_id, prop_direction, child_idx)
            elif not allow_extended_cardinality:
                raise ValueError("Extended cardinality is disabled for the native sufficient-rule compiler.")
            else:
                result = new_node(
                    ctype=ConstraintType.MIN_CARDINALITY_RESTRICTION,
                    prop_idx=condition.prop_id,
                    prop_direction=prop_direction,
                    cardinality_target=condition.cardinality_target,
                    cardinality_agg=cardinality_agg,
                    child_indices=[child_idx],
                )
        else:
            raise ValueError(f"Unsupported native sufficient condition kind: {condition.kind}")
        memo[condition] = result
        return result

    roots = list(dict.fromkeys(compile_condition(condition) for condition in antecedents))
    root_idx = roots[0] if len(roots) == 1 else new_node(
        ctype=ConstraintType.UNION, child_indices=roots,
    )
    pending = {index: set(node.child_indices or ()) for index, node in enumerate(nodes)}
    layers: list[list[int]] = []
    while pending:
        ready = sorted(index for index, dependencies in pending.items() if not dependencies)
        if not ready:
            raise ValueError("Native sufficient-rule DAG contains a dependency cycle.")
        layers.append(ready)
        ready_set = set(ready)
        pending = {
            index: dependencies - ready_set
            for index, dependencies in pending.items()
            if index not in ready_set
        }
    return ConstraintDAG(nodes=nodes, root_idx=root_idx, layers=layers)
