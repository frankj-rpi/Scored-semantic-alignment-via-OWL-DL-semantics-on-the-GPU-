"""Native-ID schema extraction over :class:`NativeRDFStore`.

This is the Phase C.2 counterpart to the RDFLib schema cache.  It deliberately
uses only the parser's indexed COO/type arrays once the small vocabulary lookup
table has been compiled; RDF terms remain useful solely for diagnostics and
parity tests.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable, Iterator, Protocol

import numpy as np
from rdflib import Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS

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
        for row in self._triples:
            if ((subject is None or row[0] == subject)
                    and (predicate is None or row[1] == predicate)
                    and (obj is None or row[2] == obj)):
                yield row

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
    negative_blocker_specs: dict[int, NativeNegativeBlockerSpec]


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


def build_native_schema_maps(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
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
    intersection_id, union_id = prop_id(OWL.intersectionOf), prop_id(OWL.unionOf)
    for src, prop, dst in edges:
        src, prop, dst = int(src), int(prop), int(dst)
        left, right = named_class(src), named_class(dst)
        if prop == disjoint_id and left is not None and right is not None and left != right:
            negative_disjoint.add(tuple(sorted((left, right))))
        if prop == complement_id and left is not None and right is not None and left != right:
            negative_complements.add(tuple(sorted((left, right))))
        if prop == subclass_id and left is not None and right is not None:
            atomic_rules.add((left, right))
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
        negative_blocker_specs=negative_blocker_specs,
    )


def get_native_schema_maps(
    store: NativeRDFStore,
    *,
    schema_file_ids: Iterable[int] | None = None,
) -> NativeSchemaMaps:
    """Return a store-lifetime cached ID schema map for one logical view."""
    key = None if schema_file_ids is None else tuple(sorted(set(schema_file_ids)))
    cached = store.schema_maps_cache.get(key)
    if cached is None:
        cached = build_native_schema_maps(store, schema_file_ids=key)
        store.schema_maps_cache[key] = cached
    return cached
