"""Lossless handoff from :mod:`fastkg` arrays to TensorKG's native ABox.

This module deliberately does *not* import ``fastkg``.  Keeping the compiled
reader optional means the ordinary rdflib-based development and test workflow
continues to work, while production callers can install the fastkg wheel and
pass its ``load_file`` result here.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF
from rdflib.term import Identifier
from rdflib.util import from_n3

from .graph import KGraph
from .ontology_parse import NativeABox, RDFKGraphMapping


def _decode_term(rendered: str) -> Identifier:
    """Decode the N-Triples-compatible term emitted by fastkg."""
    # fastkg 0.1.0 builds made before the lossless-term update emitted bare
    # datatype URI strings.  Accept them so callers do not have to coordinate
    # a reader/bridge upgrade, while new builds always emit ``<...>``.
    if ":" in rendered and not rendered.startswith(("<", "_:", '"')):
        return URIRef(rendered)
    term = from_n3(rendered)
    if not isinstance(term, (URIRef, BNode, Literal)):
        raise ValueError(f"fastkg emitted an unsupported RDF term: {rendered!r}")
    return term


def fastkg_payload_to_native_abox(payload: Mapping[str, Any]) -> NativeABox:
    """Convert one ``fastkg.load_file`` payload into the engine's NativeABox.

    The native reader owns term and adjacency ordering.  Its term arrays use
    N-Triples representations so URI references, blank nodes, plain literals,
    language-tagged literals, and datatype literals remain distinct.
    """
    required = {
        "num_nodes", "offsets_p", "neighbors_p", "type_node_ids",
        "type_class_ids", "literal_datatype_idx", "literal_numeric_value",
        "node_terms", "property_terms", "class_terms", "datatype_terms",
    }
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"fastkg payload is missing required fields: {', '.join(missing)}")

    node_terms = [_decode_term(str(value)) for value in payload["node_terms"]]
    prop_terms = [_decode_term(str(value)) for value in payload["property_terms"]]
    class_terms = [_decode_term(str(value)) for value in payload["class_terms"]]
    datatype_terms = [_decode_term(str(value)) for value in payload["datatype_terms"]]
    if not all(isinstance(term, URIRef) for term in prop_terms):
        raise ValueError("fastkg emitted a non-URI RDF predicate.")
    if not all(isinstance(term, URIRef) for term in datatype_terms):
        raise ValueError("fastkg emitted a non-URI datatype.")
    if len(node_terms) != int(payload["num_nodes"]):
        raise ValueError("fastkg num_nodes does not match node_terms.")

    mapping = RDFKGraphMapping(
        node_terms=node_terms,
        prop_terms=prop_terms,  # type: ignore[arg-type]
        class_terms=class_terms,
        datatype_terms=datatype_terms,  # type: ignore[arg-type]
        node_to_idx={term: index for index, term in enumerate(node_terms)},
        prop_to_idx={term: index for index, term in enumerate(prop_terms)},
        class_to_idx={term: index for index, term in enumerate(class_terms)},
        datatype_to_idx={term: index for index, term in enumerate(datatype_terms)},
    )

    edge_src_parts: list[np.ndarray] = []
    edge_prop_parts: list[np.ndarray] = []
    edge_dst_parts: list[np.ndarray] = []
    num_nodes = len(node_terms)
    offsets_p = payload["offsets_p"]
    neighbors_p = payload["neighbors_p"]
    if len(offsets_p) != len(prop_terms) or len(neighbors_p) != len(prop_terms):
        raise ValueError("fastkg property arrays do not match property_terms.")
    for prop_idx, (offsets, neighbors) in enumerate(zip(offsets_p, neighbors_p)):
        offsets_arr = np.asarray(offsets, dtype=np.int64)
        neighbors_arr = np.asarray(neighbors, dtype=np.int32)
        if offsets_arr.shape != (num_nodes + 1,) or offsets_arr[0] != 0 or offsets_arr[-1] != len(neighbors_arr):
            raise ValueError(f"fastkg CSR arrays are invalid for property index {prop_idx}.")
        degrees = np.diff(offsets_arr)
        if np.any(degrees < 0):
            raise ValueError(f"fastkg CSR offsets are not monotonic for property index {prop_idx}.")
        edge_src_parts.append(np.repeat(np.arange(num_nodes, dtype=np.int32), degrees))
        edge_prop_parts.append(np.full(len(neighbors_arr), prop_idx, dtype=np.int32))
        edge_dst_parts.append(neighbors_arr)

    if {"edge_src", "edge_prop", "edge_dst"}.issubset(payload):
        edge_src = np.asarray(payload["edge_src"], dtype=np.int32)
        edge_prop = np.asarray(payload["edge_prop"], dtype=np.int32)
        edge_dst = np.asarray(payload["edge_dst"], dtype=np.int32)
        if not (edge_src.shape == edge_prop.shape == edge_dst.shape):
            raise ValueError("fastkg COO edge arrays have different lengths.")
    else:
        edge_src = np.concatenate(edge_src_parts) if edge_src_parts else np.empty(0, dtype=np.int32)
        edge_prop = np.concatenate(edge_prop_parts) if edge_prop_parts else np.empty(0, dtype=np.int32)
        edge_dst = np.concatenate(edge_dst_parts) if edge_dst_parts else np.empty(0, dtype=np.int32)

    return NativeABox(
        mapping=mapping,
        type_src=np.asarray(payload["type_node_ids"], dtype=np.int64),
        type_cls=np.asarray(payload["type_class_ids"], dtype=np.int64),
        edge_src=edge_src,
        edge_prop=edge_prop,
        edge_dst=edge_dst,
        literal_datatype_idx=torch.as_tensor(payload["literal_datatype_idx"], dtype=torch.int64),
        literal_numeric_value=torch.as_tensor(payload["literal_numeric_value"], dtype=torch.float32),
    )


def native_abox_to_rdflib_graph(native_abox: NativeABox) -> Graph:
    """Materialize a read-compatible rdflib view of an existing native ABox.

    TensorKG's TBox compiler and preprocessing code still operate on rdflib
    graphs.  This adapter avoids rdflib parsing the source file while keeping
    those well-tested graph transformations available.
    """
    mapping = native_abox.mapping
    graph = Graph()
    for src, cls in zip(native_abox.type_src.tolist(), native_abox.type_cls.tolist()):
        graph.add((mapping.node_terms[src], RDF.type, mapping.class_terms[cls]))
    for src, prop, dst in zip(
        native_abox.edge_src.tolist(),
        native_abox.edge_prop.tolist(),
        native_abox.edge_dst.tolist(),
    ):
        graph.add((mapping.node_terms[src], mapping.prop_terms[prop], mapping.node_terms[dst]))
    return graph


def fastkg_payload_to_rdflib_graph(payload: Mapping[str, Any]) -> Graph:
    """Materialize an rdflib compatibility view of a fastkg payload."""
    return native_abox_to_rdflib_graph(fastkg_payload_to_native_abox(payload))


def fastkg_payload_to_kgraph(payload: Mapping[str, Any]) -> tuple[KGraph, RDFKGraphMapping]:
    """Build a KGraph directly from native CSR arrays.

    This is the zero-resort path: the C++ CSR arrays are retained rather than
    being expanded to triples and sorted again in ``native_abox_to_kgraph``.
    Schema-derived property masks/families are intentionally left at the same
    identity/default values used before schema compilation is attached.
    """
    native_abox = fastkg_payload_to_native_abox(payload)
    mapping = native_abox.mapping
    num_nodes = len(mapping.node_terms)
    num_classes = len(mapping.class_terms)
    node_types = torch.zeros((num_nodes, num_classes), dtype=torch.float32)
    if native_abox.type_src.size:
        if native_abox.type_src.shape != native_abox.type_cls.shape:
            raise ValueError("fastkg type-node and type-class arrays have different lengths.")
        if (
            np.any(native_abox.type_src < 0)
            or np.any(native_abox.type_src >= num_nodes)
            or np.any(native_abox.type_cls < 0)
            or np.any(native_abox.type_cls >= num_classes)
        ):
            raise ValueError("fastkg type arrays contain an out-of-range index.")
        node_types[
            torch.from_numpy(native_abox.type_src),
            torch.from_numpy(native_abox.type_cls),
        ] = 1.0

    offsets_p = [torch.as_tensor(offsets, dtype=torch.int32) for offsets in payload["offsets_p"]]
    neighbors_p = [torch.as_tensor(neighbors, dtype=torch.int32) for neighbors in payload["neighbors_p"]]
    num_props = len(mapping.prop_terms)
    return KGraph(
        num_nodes=num_nodes,
        offsets_p=offsets_p,
        neighbors_p=neighbors_p,
        node_types=node_types,
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
        reflexive_prop_mask=torch.zeros(num_props, dtype=torch.bool),
        transitive_prop_families=[torch.tensor([index], dtype=torch.long) for index in range(num_props)],
        sameas_canonical_node_idx=torch.arange(num_nodes, dtype=torch.long),
        different_from_pairs=frozenset(),
    ), mapping
