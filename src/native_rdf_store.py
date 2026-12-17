"""Canonical fastkg RDF store: one term-ID space, logical schema/ABox views."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable
import numpy as np
import torch
from rdflib.namespace import OWL, RDF, RDFS

from .fastkg_bridge import fastkg_payload_to_native_abox
from .ontology_parse import NativeABox, subset_native_abox


# RDF predicates which describe a class/property expression, rather than an
# assertion about individuals.  Keep ABox relations such as ``sameAs`` and
# ``differentFrom`` out of this set: their closure is a preprocessing pass.
_SCHEMA_PREDICATES = {
    RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range,
    OWL.equivalentClass, OWL.equivalentProperty, OWL.disjointWith,
    OWL.propertyDisjointWith, OWL.inverseOf, OWL.propertyChainAxiom,
    OWL.intersectionOf, OWL.unionOf, OWL.complementOf, OWL.oneOf,
    OWL.onProperty, OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue,
    OWL.onClass, OWL.onDataRange, OWL.minCardinality, OWL.maxCardinality,
    OWL.cardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality,
    OWL.qualifiedCardinality, OWL.hasSelf, OWL.hasKey, OWL.members,
    OWL.distinctMembers, RDF.first, RDF.rest,
    OWL.sourceIndividual, OWL.assertionProperty, OWL.targetIndividual, OWL.targetValue,
}

# ``owl:NamedIndividual(a)`` is an ABox fact, not a schema declaration for
# lowering purposes: an otherwise isolated declared individual must remain an
# active node so reflexive properties can materialize ``r(a, a)``.
_DECLARATION_TYPES = {
    OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty,
    RDF.Property, OWL.Restriction, OWL.AllDifferent,
    OWL.AllDisjointClasses, OWL.AllDisjointProperties, OWL.NegativePropertyAssertion,
}


@dataclass
class NativeAssertionDelta:
    """Deduplicated mutable ABox consequences in compact integer arrays."""
    type_rows: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.int64))
    edge_rows: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.int32))

    @staticmethod
    def _rows(values: Iterable[tuple], width: int, dtype) -> np.ndarray:
        rows = np.asarray(list(values), dtype=dtype)
        return rows.reshape((-1, width)) if rows.size else np.empty((0, width), dtype=dtype)

    def add_types(self, pairs: Iterable[tuple[int, int]]) -> int:
        rows = self._rows(pairs, 2, np.int64)
        if not rows.size:
            return 0
        before = self.type_rows.shape[0]
        self.type_rows = np.unique(np.concatenate((self.type_rows, rows), axis=0), axis=0)
        return self.type_rows.shape[0] - before

    def add_edges(self, triples: Iterable[tuple[int, int, int]]) -> int:
        rows = self._rows(triples, 3, np.int32)
        if not rows.size:
            return 0
        before = self.edge_rows.shape[0]
        self.edge_rows = np.unique(np.concatenate((self.edge_rows, rows), axis=0), axis=0)
        return self.edge_rows.shape[0] - before


@dataclass
class NativeAssertionOverlay:
    """Mutable assertion view retaining the store's original global IDs.

    Base assertions are selected by boolean masks; preprocessing consequences
    are recorded as ID triples in the overlay.  Unlike the transitional
    sidecar path, this never decodes terms, merges vocabularies, or remaps
    node/property/class IDs.
    """
    store: "NativeRDFStore"
    type_mask: np.ndarray
    edge_mask: np.ndarray
    delta: NativeAssertionDelta = field(default_factory=NativeAssertionDelta)

    def add_type_ids(self, pairs: Iterable[tuple[int, int]]) -> int:
        return self.delta.add_types(pairs)

    def add_edge_ids(self, triples: Iterable[tuple[int, int, int]]) -> int:
        return self.delta.add_edges(triples)

    def add_rdf_assertions(self, triples: Iterable[tuple], *, strict: bool = True) -> int:
        """Add logical RDF assertions using the existing global vocabulary.

        This is the transitional bridge from the RDFLib TBox compiler's
        schema-individual selection to the native overlay.  No term is
        interned here: an unknown term is a store-vocabulary bug.
        """
        mapping = self.store.abox.mapping
        type_pairs: list[tuple[int, int]] = []
        edge_rows: list[tuple[int, int, int]] = []
        missing: list[tuple] = []
        for subject, predicate, obj in triples:
            if predicate == RDF.type:
                node, cls = mapping.node_to_idx.get(subject), mapping.class_to_idx.get(obj)
                if node is None or cls is None:
                    missing.append((subject, predicate, obj))
                else:
                    type_pairs.append((node, cls))
            else:
                src = mapping.node_to_idx.get(subject)
                prop = mapping.prop_to_idx.get(predicate)
                dst = mapping.node_to_idx.get(obj)
                if src is None or prop is None or dst is None:
                    missing.append((subject, predicate, obj))
                else:
                    edge_rows.append((src, prop, dst))
        if missing and strict:
            raise KeyError(f"{len(missing)} imported assertions are absent from the NativeRDFStore vocabulary")
        return self.add_type_ids(type_pairs) + self.add_edge_ids(edge_rows)

    def add_schema_individual_closure(
        self,
        schema_file_ids: Iterable[int],
        *,
        seed_node_ids: Iterable[int] = (),
        include_all_schema_individuals: bool = False,
    ) -> int:
        """Import referenced schema individuals using only the shared IDs.

        This mirrors the RDFLib reference rule: an explicit
        ``owl:NamedIndividual`` referenced by the data ABox brings in its
        assertion rows; schema ``sameAs`` aliases contribute rows rewritten to
        the referenced alias; links to another schema individual recurse.
        """
        base = self.store.abox
        mapping = base.mapping
        named_individual = mapping.class_to_idx.get(OWL.NamedIndividual)
        if named_individual is None:
            return 0
        file_ids = np.asarray(tuple(schema_file_ids), dtype=np.int32)
        type_mask = np.isin(self.store.type_file_ids, file_ids)
        edge_mask = np.isin(self.store.edge_file_ids, file_ids)
        schema_individuals = {
            int(node)
            for node, cls in zip(base.type_src[type_mask], base.type_cls[type_mask])
            if int(cls) == named_individual
        }
        if not schema_individuals:
            return 0

        # Build aliases and assertion rows once from the schema view.
        aliases = {node: {node} for node in schema_individuals}
        same_as = mapping.prop_to_idx.get(OWL.sameAs)
        if same_as is not None:
            for src, prop, dst in zip(base.edge_src[edge_mask], base.edge_prop[edge_mask], base.edge_dst[edge_mask]):
                src, prop, dst = int(src), int(prop), int(dst)
                if prop != same_as or src not in schema_individuals or dst not in schema_individuals:
                    continue
                left, right = aliases[src], aliases[dst]
                if left is not right:
                    merged = left | right
                    for member in merged:
                        aliases[member] = merged

        type_rows: dict[int, list[int]] = {}
        for src, cls in zip(base.type_src[type_mask], base.type_cls[type_mask]):
            src, cls = int(src), int(cls)
            if mapping.class_terms[cls] not in _DECLARATION_TYPES:
                type_rows.setdefault(src, []).append(cls)
        edge_rows: dict[int, list[tuple[int, int]]] = {}
        for src, prop, dst in zip(base.edge_src[edge_mask], base.edge_prop[edge_mask], base.edge_dst[edge_mask]):
            src, prop, dst = int(src), int(prop), int(dst)
            if mapping.prop_terms[prop] not in _SCHEMA_PREDICATES:
                edge_rows.setdefault(src, []).append((prop, dst))

        data_nodes = set(map(int, base.type_src[self.type_mask]))
        data_nodes.update(map(int, base.edge_src[self.edge_mask]))
        data_nodes.update(map(int, base.edge_dst[self.edge_mask]))
        data_nodes.update(map(int, self.delta.type_rows[:, 0]))
        data_nodes.update(map(int, self.delta.edge_rows[:, 0]))
        data_nodes.update(map(int, self.delta.edge_rows[:, 2]))
        # A fact duplicated in a schema and data file may retain only the
        # schema provenance after fastkg deduplicates it.  The RDF data view
        # still establishes that its individual is a seed.
        data_nodes.update(map(int, seed_node_ids))
        if include_all_schema_individuals:
            # A schema/data split is only file provenance: OWL permits
            # ordinary individual assertions in ontology files.  Callers
            # evaluating the complete logical ABox must therefore seed every
            # declared schema individual, while preserving the same native
            # assertion/TBox filter used by the selective mode.
            data_nodes.update(schema_individuals)
        pending = sorted(data_nodes & schema_individuals)
        selected: set[int] = set()
        type_additions: list[tuple[int, int]] = []
        edge_additions: list[tuple[int, int, int]] = []
        while pending:
            subject = pending.pop()
            if subject in selected:
                continue
            selected.add(subject)
            for alias in aliases[subject]:
                type_additions.extend((subject, cls) for cls in type_rows.get(alias, ()))
                for prop, obj in edge_rows.get(alias, ()):
                    edge_additions.append((subject, prop, obj))
                    if obj in schema_individuals and obj not in selected:
                        pending.append(obj)
        return self.add_type_ids(type_additions) + self.add_edge_ids(edge_additions)

    def native_abox(self) -> NativeABox:
        """Expose the current view without compacting the global vocabulary."""
        base = self.store.abox
        base_types = np.column_stack((base.type_src[self.type_mask], base.type_cls[self.type_mask]))
        base_edges = np.column_stack((base.edge_src[self.edge_mask], base.edge_prop[self.edge_mask], base.edge_dst[self.edge_mask]))
        types = np.unique(np.concatenate((base_types, self.delta.type_rows), axis=0), axis=0)
        edges = np.unique(np.concatenate((base_edges, self.delta.edge_rows), axis=0), axis=0)
        active_nodes = set(map(int, types[:, 0]))
        active_nodes.update(map(int, edges[:, 0]))
        active_nodes.update(map(int, edges[:, 2]))
        literal_datatype_idx = base.literal_datatype_idx.clone()
        literal_numeric_value = base.literal_numeric_value.clone()
        inactive = torch.ones(len(base.mapping.node_terms), dtype=torch.bool)
        if active_nodes:
            inactive[torch.as_tensor(sorted(active_nodes), dtype=torch.long)] = False
        literal_datatype_idx[inactive] = -1
        literal_numeric_value[inactive] = float("nan")
        return NativeABox(
            mapping=base.mapping,
            type_src=types[:, 0], type_cls=types[:, 1],
            edge_src=edges[:, 0], edge_prop=edges[:, 1], edge_dst=edges[:, 2],
            literal_datatype_idx=literal_datatype_idx,
            literal_numeric_value=literal_numeric_value,
        )


@dataclass(frozen=True)
class NativeSchemaView:
    """Indexed structural facts over the store's unchanged global IDs.

    The C++ parser emits candidate OWL/RDFS/RDF structural rows directly.  A
    later native schema compiler may refine their role; this view intentionally
    does not copy, decode, or compact the underlying assertion arrays.
    """
    store: "NativeRDFStore"
    type_indices: np.ndarray
    edge_indices: np.ndarray

    def _filter_file_ids(self, indices: np.ndarray, provenance: np.ndarray, file_ids: Iterable[int] | None) -> np.ndarray:
        if file_ids is None:
            return indices
        requested = np.asarray(tuple(file_ids), dtype=np.int32)
        return indices[np.isin(provenance[indices], requested)]

    def type_rows(self, file_ids: Iterable[int] | None = None) -> np.ndarray:
        indices = self._filter_file_ids(self.type_indices, self.store.type_file_ids, file_ids)
        base = self.store.abox
        return np.column_stack((base.type_src[indices], base.type_cls[indices]))

    def edge_rows(self, file_ids: Iterable[int] | None = None) -> np.ndarray:
        indices = self._filter_file_ids(self.edge_indices, self.store.edge_file_ids, file_ids)
        base = self.store.abox
        return np.column_stack((base.edge_src[indices], base.edge_prop[indices], base.edge_dst[indices]))


@dataclass(frozen=True)
class NativeRDFStore:
    """Combined parsed RDF facts with stable IDs across every source file."""
    abox: NativeABox
    type_file_ids: np.ndarray
    edge_file_ids: np.ndarray
    schema_type_ids: np.ndarray
    schema_edge_ids: np.ndarray
    negative_assertion_sources: np.ndarray
    negative_assertion_properties: np.ndarray
    negative_assertion_targets: np.ndarray
    negative_assertion_file_ids: np.ndarray
    negative_type_sources: np.ndarray
    negative_type_class_ids: np.ndarray
    negative_type_file_ids: np.ndarray
    payload_version: str = "legacy"
    schema_maps_cache: dict[object, object] = field(
        default_factory=dict, compare=False, repr=False
    )
    role_schema_maps_cache: dict[tuple[int, ...] | None, object] = field(
        default_factory=dict, compare=False, repr=False
    )

    @classmethod
    def from_fastkg_payload(cls, payload) -> "NativeRDFStore":
        abox = fastkg_payload_to_native_abox(payload)
        type_files = np.asarray(payload["type_file_ids"], dtype=np.int32)
        edge_files = np.asarray(payload["edge_file_ids"], dtype=np.int32)
        if len(type_files) != len(abox.type_src) or len(edge_files) != len(abox.edge_src):
            raise ValueError("fastkg provenance arrays are not aligned with assertions")
        mapping = abox.mapping
        schema_type_ids = np.asarray(payload.get("schema_type_ids", [
            index for index, cls_idx in enumerate(abox.type_cls)
            if mapping.class_terms[int(cls_idx)] in _DECLARATION_TYPES
        ]), dtype=np.int32)
        schema_edge_ids = np.asarray(payload.get("schema_edge_ids", [
            index for index, prop_idx in enumerate(abox.edge_prop)
            if mapping.prop_terms[int(prop_idx)] in _SCHEMA_PREDICATES
        ]), dtype=np.int32)
        if (schema_type_ids.size and (schema_type_ids.min() < 0 or schema_type_ids.max() >= len(abox.type_src))) or (
            schema_edge_ids.size and (schema_edge_ids.min() < 0 or schema_edge_ids.max() >= len(abox.edge_src))
        ):
            raise ValueError("fastkg schema indexes are out of range")
        negative_sources = np.asarray(payload.get("negative_assertion_sources", ()), dtype=np.int32)
        negative_properties = np.asarray(payload.get("negative_assertion_properties", ()), dtype=np.int32)
        negative_targets = np.asarray(payload.get("negative_assertion_targets", ()), dtype=np.int32)
        negative_files = np.asarray(payload.get("negative_assertion_file_ids", ()), dtype=np.int32)
        if not (len(negative_sources) == len(negative_properties) == len(negative_targets) == len(negative_files)):
            raise ValueError("fastkg negative-property arrays are not aligned")
        negative_type_sources = np.asarray(payload.get("negative_type_sources", ()), dtype=np.int32)
        negative_type_classes = np.asarray(payload.get("negative_type_class_ids", ()), dtype=np.int32)
        negative_type_files = np.asarray(payload.get("negative_type_file_ids", ()), dtype=np.int32)
        if not (len(negative_type_sources) == len(negative_type_classes) == len(negative_type_files)):
            raise ValueError("fastkg negative-type arrays are not aligned")
        if negative_sources.size and (
            negative_sources.min() < 0 or negative_sources.max() >= len(abox.mapping.node_terms) or
            negative_targets.min() < 0 or negative_targets.max() >= len(abox.mapping.node_terms) or
            negative_properties.min() < 0 or negative_properties.max() >= len(abox.mapping.prop_terms)
        ):
            raise ValueError("fastkg negative-property arrays contain out-of-range IDs")
        return cls(
            abox, type_files, edge_files, schema_type_ids, schema_edge_ids,
            negative_sources, negative_properties, negative_targets, negative_files,
            negative_type_sources, negative_type_classes, negative_type_files,
            str(payload.get("payload_version", "legacy")),
        )

    def assertions_from_files(self, file_ids: Iterable[int]) -> NativeABox:
        ids = np.asarray(tuple(file_ids), dtype=np.int32)
        return subset_native_abox(
            self.abox,
            type_mask=np.isin(self.type_file_ids, ids),
            edge_mask=np.isin(self.edge_file_ids, ids),
        )

    def assertion_overlay(
        self,
        *,
        file_ids: Iterable[int] | None = None,
        abox_only: bool = True,
    ) -> NativeAssertionOverlay:
        """Create a global-ID logical view suitable for native mutation."""
        if file_ids is None:
            type_mask = np.ones(self.abox.type_src.size, dtype=bool)
            edge_mask = np.ones(self.abox.edge_src.size, dtype=bool)
        else:
            ids = np.asarray(tuple(file_ids), dtype=np.int32)
            type_mask = np.isin(self.type_file_ids, ids)
            edge_mask = np.isin(self.edge_file_ids, ids)
        if abox_only:
            mapping = self.abox.mapping
            type_mask &= np.asarray([
                mapping.class_terms[cls] not in _DECLARATION_TYPES
                for cls in self.abox.type_cls
            ], dtype=bool)
            edge_mask &= np.asarray([
                mapping.prop_terms[prop] not in _SCHEMA_PREDICATES
                for prop in self.abox.edge_prop
            ], dtype=bool)
        return NativeAssertionOverlay(self, type_mask=type_mask, edge_mask=edge_mask)

    def schema_view(self, file_ids: Iterable[int] | None = None) -> NativeAssertionOverlay:
        """Global-ID schema/RBox view; callers classify/compile its facts."""
        return self.assertion_overlay(file_ids=file_ids, abox_only=False)

    def native_schema_view(self) -> NativeSchemaView:
        """Return C++-indexed structural rows for the Phase C schema compiler."""
        return NativeSchemaView(self, self.schema_type_ids, self.schema_edge_ids)

    def mutable_abox_view(self, file_ids: Iterable[int] | None = None) -> NativeAssertionOverlay:
        """Global-ID logical ABox view used by the next lowering architecture."""
        return self.assertion_overlay(file_ids=file_ids, abox_only=True)

    def abox_view(self) -> NativeABox:
        """Logical individual-assertion view; TBox/RBox stays in the store."""
        m = self.abox.mapping
        # Keep this definition aligned with ``filter_native_abox_to_assertions``.
        # In particular this must be object-only: OWL2Bench puns identifiers
        # such as Football, where ``Football rdf:type Football`` is an ABox
        # assertion but ``Football rdf:type owl:Class`` is a declaration.
        edge_mask = np.asarray([m.prop_terms[p] not in _SCHEMA_PREDICATES for p in self.abox.edge_prop])
        type_mask = np.asarray([m.class_terms[c] not in _DECLARATION_TYPES for c in self.abox.type_cls])
        return subset_native_abox(self.abox, type_mask=type_mask, edge_mask=edge_mask)
