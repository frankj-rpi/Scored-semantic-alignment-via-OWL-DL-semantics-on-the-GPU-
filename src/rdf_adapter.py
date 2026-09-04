"""Small bulk RDF protocol used to migrate preprocessing off rdflib."""
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
from typing import Iterable, Optional, Sequence

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF
from rdflib.term import Identifier
import numpy as np

from .ontology_parse import NativeABox


@dataclass(frozen=True)
class TripleBatch:
    subjects: tuple[Identifier, ...]
    predicates: tuple[URIRef, ...]
    objects: tuple[Identifier, ...]


class RDFLibABoxAdapter:
    """Bulk, mutation-oriented façade over an rdflib graph.

    This is deliberately narrower than ``rdflib.Graph``; native adapters only
    need to implement these operations to share preprocessing semantics.
    """
    def __init__(self, graph: Graph): self.graph = graph

    def type_pairs(self) -> tuple[tuple[Identifier, Identifier], ...]:
        return tuple(self.graph.subject_objects(RDF.type))

    def edge_triples(self, predicate: Optional[URIRef] = None) -> TripleBatch:
        triples = ((s, p, o) for s, p, o in self.graph if p != RDF.type and (predicate is None or p == predicate))
        rows = tuple(triples)
        return TripleBatch(tuple(r[0] for r in rows), tuple(r[1] for r in rows), tuple(r[2] for r in rows))

    def add_types(self, pairs: Iterable[tuple[Identifier, Identifier]]) -> int:
        before = len(self.graph)
        for subject, cls in pairs: self.graph.add((subject, RDF.type, cls))
        return len(self.graph) - before

    def add_edges(self, triples: Iterable[tuple[Identifier, URIRef, Identifier]]) -> int:
        before = len(self.graph)
        for triple in triples: self.graph.add(triple)
        return len(self.graph) - before

    def contains(self, triple: tuple[Identifier, URIRef, Identifier]) -> bool:
        return triple in self.graph

    def sameas_pairs(self) -> tuple[tuple[Identifier, Identifier], ...]:
        return tuple(self.graph.subject_objects(OWL.sameAs))


class NativeABoxAdapter:
    """Term-level façade over ``NativeABox`` for adapter parity testing."""
    def __init__(self, abox: NativeABox): self.abox = abox

    def type_pairs(self) -> tuple[tuple[Identifier, Identifier], ...]:
        m = self.abox.mapping
        return tuple((m.node_terms[s], m.class_terms[c]) for s, c in zip(self.abox.type_src, self.abox.type_cls))

    def edge_triples(self, predicate: Optional[URIRef] = None) -> TripleBatch:
        m = self.abox.mapping
        rows = [(m.node_terms[s], m.prop_terms[p], m.node_terms[o]) for s, p, o in zip(self.abox.edge_src, self.abox.edge_prop, self.abox.edge_dst) if predicate is None or m.prop_terms[p] == predicate]
        return TripleBatch(tuple(r[0] for r in rows), tuple(r[1] for r in rows), tuple(r[2] for r in rows))

    def objects(self, subjects: Iterable[Identifier], predicate: URIRef) -> tuple[Identifier, ...]:
        """Return deduplicated predicate-neighbors for a batch of subjects."""
        source_ids = {self.abox.mapping.node_to_idx[s] for s in subjects if s in self.abox.mapping.node_to_idx}
        prop_id = self.abox.mapping.prop_to_idx.get(predicate)
        if prop_id is None: return ()
        return tuple(sorted({self.abox.mapping.node_terms[o] for s, p, o in zip(self.abox.edge_src, self.abox.edge_prop, self.abox.edge_dst) if int(s) in source_ids and int(p) == prop_id}, key=str))

    def subjects(self, predicate: URIRef, objects: Iterable[Identifier]) -> tuple[Identifier, ...]:
        """Return deduplicated reverse predicate-neighbors for a batch."""
        object_ids = {self.abox.mapping.node_to_idx[o] for o in objects if o in self.abox.mapping.node_to_idx}
        prop_id = self.abox.mapping.prop_to_idx.get(predicate)
        if prop_id is None: return ()
        return tuple(sorted({self.abox.mapping.node_terms[s] for s, p, o in zip(self.abox.edge_src, self.abox.edge_prop, self.abox.edge_dst) if int(o) in object_ids and int(p) == prop_id}, key=str))

    def contains(self, triple: tuple[Identifier, URIRef, Identifier]) -> bool:
        s, p, o = triple; m = self.abox.mapping
        if p == RDF.type: return (m.node_to_idx.get(s), m.class_to_idx.get(o)) in set(zip(self.abox.type_src.tolist(), self.abox.type_cls.tolist()))
        key = (m.node_to_idx.get(s), m.prop_to_idx.get(p), m.node_to_idx.get(o))
        return key in set(zip(self.abox.edge_src.tolist(), self.abox.edge_prop.tolist(), self.abox.edge_dst.tolist()))

    def add_types(self, pairs: Iterable[tuple[Identifier, Identifier]]) -> int:
        m = self.abox.mapping
        rows = {(int(s), int(c)) for s, c in zip(self.abox.type_src, self.abox.type_cls)}
        before = len(rows)
        for subject, cls in pairs:
            if subject not in m.node_to_idx or cls not in m.class_to_idx:
                raise KeyError("NativeABoxAdapter cannot grow vocabulary yet")
            rows.add((m.node_to_idx[subject], m.class_to_idx[cls]))
        values = np.asarray(sorted(rows), dtype=np.int64)
        self.abox.type_src, self.abox.type_cls = values[:, 0], values[:, 1]
        return len(rows) - before

    def add_edges(self, triples: Iterable[tuple[Identifier, URIRef, Identifier]]) -> int:
        m = self.abox.mapping
        rows = {(int(s), int(p), int(o)) for s, p, o in zip(self.abox.edge_src, self.abox.edge_prop, self.abox.edge_dst)}
        before = len(rows)
        for subject, prop, obj in triples:
            if subject not in m.node_to_idx or prop not in m.prop_to_idx or obj not in m.node_to_idx:
                raise KeyError("NativeABoxAdapter cannot grow vocabulary yet")
            rows.add((m.node_to_idx[subject], m.prop_to_idx[prop], m.node_to_idx[obj]))
        values = np.asarray(sorted(rows), dtype=np.int32)
        self.abox.edge_src, self.abox.edge_prop, self.abox.edge_dst = values[:, 0], values[:, 1], values[:, 2]
        return len(rows) - before

    def sameas_pairs(self) -> tuple[tuple[Identifier, Identifier], ...]:
        return tuple(zip(self.edge_triples(OWL.sameAs).subjects, self.edge_triples(OWL.sameAs).objects))

    def materialize_sameas(self) -> dict[Identifier, Identifier]:
        """Propagate assertions across owl:sameAs components in bulk."""
        m = self.abox.mapping
        parent = list(range(len(m.node_terms)))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        def union(a, b):
            a, b = find(a), find(b)
            if a != b: parent[max(a, b)] = min(a, b)
        sameas = m.prop_to_idx.get(OWL.sameAs)
        if sameas is None: return {}
        for s, p, o in zip(self.abox.edge_src, self.abox.edge_prop, self.abox.edge_dst):
            if int(p) == sameas: union(int(s), int(o))
        groups: dict[int, list[int]] = {}
        for node in range(len(parent)): groups.setdefault(find(node), []).append(node)
        types = [(m.node_terms[s], m.class_terms[c]) for s, c in zip(self.abox.type_src, self.abox.type_cls)]
        edges = [(m.node_terms[s], m.prop_terms[p], m.node_terms[o]) for s, p, o in zip(self.abox.edge_src, self.abox.edge_prop, self.abox.edge_dst)]
        for members in groups.values():
            member_terms = [m.node_terms[i] for i in members]
            # rdflib closure materializes symmetric/transitive sameAs facts.
            edges.extend((left, OWL.sameAs, right) for left in member_terms for right in member_terms if left != right)
            for subject, cls in tuple(types):
                if subject in member_terms: types.extend((member, cls) for member in member_terms)
            for subject, prop, obj in tuple(edges):
                if subject in member_terms: edges.extend((member, prop, obj) for member in member_terms)
                if obj in member_terms: edges.extend((subject, prop, member) for member in member_terms)
        self.add_types(types); self.add_edges(edges)
        return {m.node_terms[node]: m.node_terms[find(node)] for node in range(len(parent)) if find(node) != node}

    def materialize_hierarchy(self, *, class_supers: dict[URIRef, set[URIRef]], prop_supers: dict[URIRef, set[URIRef]]) -> int:
        """Apply already-transitively-closed class/property hierarchy maps."""
        added = self.add_types((subject, super_cls) for subject, cls in self.type_pairs() for super_cls in class_supers.get(cls, ()))
        edges = self.edge_triples()
        added += self.add_edges((subject, super_prop, obj) for subject, prop, obj in zip(edges.subjects, edges.predicates, edges.objects) for super_prop in prop_supers.get(prop, ()))
        return added

    def materialize_domain_range(self, *, domains: dict[URIRef, tuple[URIRef, ...]], ranges: dict[URIRef, tuple[URIRef, ...]]) -> int:
        """Materialize atomic property domain/range consequences in bulk."""
        edges = self.edge_triples()
        additions = []
        for subject, prop, obj in zip(edges.subjects, edges.predicates, edges.objects):
            additions.extend((subject, cls) for cls in domains.get(prop, ()))
            if not isinstance(obj, Literal): additions.extend((obj, cls) for cls in ranges.get(prop, ()))
        return self.add_types(additions)

    def materialize_reflexive(self, properties: Iterable[URIRef]) -> int:
        """Add self edges for schema-declared reflexive properties."""
        # Match rdflib preprocessing: literals are values, never members of
        # the object-property reflexive domain.
        terms = tuple(term for term in self.abox.mapping.node_terms if not isinstance(term, Literal))
        return self.add_edges((term, prop, term) for prop in properties for term in terms)

    def materialize_target_roles(
        self,
        *,
        relevant_properties: Sequence[URIRef],
        direct_supers: dict[URIRef, set[URIRef]],
        inverses: dict[URIRef, set[URIRef]],
        chains_by_conclusion: dict[URIRef, Sequence[tuple[URIRef, ...]]],
        max_iterations: int = 20,
    ) -> int:
        """Native delta saturation for the targeted RBox closure.

        The caller derives the small schema maps from the TBox.  Only ABox
        edges are read and written here, so no rdflib graph mutation is needed.
        """
        relevant = tuple(relevant_properties)
        relevant_set = set(relevant)
        edges = self.edge_triples()
        known: dict[URIRef, set[tuple[Identifier, Identifier]]] = {prop: set() for prop in relevant}
        for subject, prop, obj in zip(edges.subjects, edges.predicates, edges.objects):
            if prop in relevant_set and not isinstance(obj, Literal):
                known[prop].add((subject, obj))
        delta = {prop: set(rows) for prop, rows in known.items()}
        additions_to_graph: list[tuple[Identifier, URIRef, Identifier]] = []

        def forward(rows: set[tuple[Identifier, Identifier]]) -> dict[Identifier, set[Identifier]]:
            result: dict[Identifier, set[Identifier]] = defaultdict(set)
            for subject, obj in rows:
                result[subject].add(obj)
            return result

        def compose(maps: Sequence[dict[Identifier, set[Identifier]]]) -> set[tuple[Identifier, Identifier]]:
            if not maps:
                return set()
            pairs = {(subject, obj) for subject, objs in maps[0].items() for obj in objs}
            for edge_map in maps[1:]:
                pairs = {(start, dst) for start, mid in pairs for dst in edge_map.get(mid, ())}
                if not pairs:
                    break
            return pairs

        for _iteration in range(max_iterations):
            if not any(delta.values()):
                break
            known_forward = {prop: forward(rows) for prop, rows in known.items() if rows}
            delta_forward = {prop: forward(rows) for prop, rows in delta.items() if rows}
            additions = {prop: set() for prop in relevant}
            for child, supers in direct_supers.items():
                for super_prop in supers:
                    additions[super_prop].update(delta.get(child, ()))
            for prop, inverse_props in inverses.items():
                reversed_rows = {(obj, subject) for subject, obj in delta.get(prop, ())}
                for inverse_prop in inverse_props:
                    additions[inverse_prop].update(reversed_rows)
            for conclusion, chains in chains_by_conclusion.items():
                for chain in chains:
                    for changed_idx, changed_prop in enumerate(chain):
                        if not delta.get(changed_prop):
                            continue
                        maps = [
                            (delta_forward if idx == changed_idx else known_forward).get(prop, {})
                            for idx, prop in enumerate(chain)
                        ]
                        if all(maps):
                            additions[conclusion].update(compose(maps))
            next_delta = {prop: set() for prop in relevant}
            for prop, candidates in additions.items():
                fresh = candidates - known[prop]
                if fresh:
                    known[prop].update(fresh)
                    next_delta[prop] = fresh
                    additions_to_graph.extend((subject, prop, obj) for subject, obj in fresh)
            delta = next_delta
        return self.add_edges(additions_to_graph)
