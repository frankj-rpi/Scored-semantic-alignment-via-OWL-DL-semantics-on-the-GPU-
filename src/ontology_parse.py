from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from collections import defaultdict, deque
import hashlib
from itertools import repeat
import json
import pickle
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.graph import ReadOnlyGraphAggregate
from rdflib.namespace import OWL, RDF, RDFS, XSD
from rdflib.term import Identifier

from .constraints import (
    CardinalityAgg,
    ConstraintDAG,
    ConstraintNode,
    ConstraintType,
    IntersectionAgg,
    TraversalDirection,
)
from .dag_eval import eval_dag_scores
from .graph import KGraph
from .profiling import ProfileNode, ProfileRecorder


@dataclass
class RDFKGraphMapping:
    """
    Stable mappings between RDF terms and KGraph indices.

    - node_terms[i] is the RDF term for node i.
    - prop_terms[p] is the RDF predicate for property p.
    - class_terms[c] is the RDF class term for class c.
    """

    node_terms: List[Identifier]
    prop_terms: List[URIRef]
    class_terms: List[Identifier]
    datatype_terms: List[URIRef]
    node_to_idx: Dict[Identifier, int]
    prop_to_idx: Dict[URIRef, int]
    class_to_idx: Dict[Identifier, int]
    datatype_to_idx: Dict[URIRef, int]
    sameas_canonical_map: Dict[Identifier, Identifier] = field(default_factory=dict)
    sameas_members_by_canonical: Dict[Identifier, Tuple[Identifier, ...]] = field(default_factory=dict)


@dataclass
class GraphBuildScanCache:
    node_terms_set: set[Identifier]
    prop_terms_set: set[URIRef]
    class_terms_set: set[Identifier]
    datatype_terms_set: set[URIRef]
    type_src_terms: List[Identifier]
    type_class_terms: List[Identifier]
    type_edge_src_terms: List[Identifier]
    type_edge_dst_terms: List[Identifier]
    edge_src_terms: List[Identifier]
    edge_prop_terms: List[URIRef]
    edge_dst_terms: List[Identifier]
    edge_triples_by_pred: Optional[Dict[URIRef, List[Tuple[Identifier, Identifier]]]]
    negative_helper_edges: List[Tuple[URIRef, Identifier, Identifier]]

    @property
    def type_pairs(self) -> zip:
        return zip(self.type_src_terms, self.type_class_terms)

    @property
    def type_edge_triples(self) -> zip:
        return zip(
            self.type_edge_src_terms,
            repeat(RDF.type),
            self.type_edge_dst_terms,
        )

    @property
    def edge_triples(self) -> zip:
        return zip(self.edge_src_terms, self.edge_prop_terms, self.edge_dst_terms)


@dataclass
class NativeABox:
    """
    Native numeric ABox representation derived from RDF terms once, then reused.

    This is the Phase 1 boundary between rdflib-backed parsing and the native
    structures the evaluator actually wants:
    - stable term mappings
    - integer type memberships
    - integer edge triples
    - literal feature tensors
    """

    mapping: RDFKGraphMapping
    type_src: np.ndarray
    type_cls: np.ndarray
    edge_src: np.ndarray
    edge_prop: np.ndarray
    edge_dst: np.ndarray
    literal_datatype_idx: torch.Tensor
    literal_numeric_value: torch.Tensor


@dataclass
class ReasoningDataset:
    """
    Bundles a clean TBox/ABox loading workflow.

    - schema_graph: ontology / vocabulary triples
    - data_graph: instance triples that become KGraph nodes and edges
    - ontology_graph: union of schema_graph and data_graph, used for compilation
    - kg: instance-level KGraph
    - mapping: shared vocabulary mapping for the KGraph and compiler
    """

    schema_graph: Graph
    data_graph: Graph
    ontology_graph: Graph
    kg: KGraph
    mapping: RDFKGraphMapping
    native_abox: Optional[NativeABox] = None
    preprocessing_plan: Optional["PreprocessingPlan"] = None
    preprocessing_timings: Optional["PreprocessingTimings"] = None
    sameas_canonical_map: Dict[Identifier, Identifier] = field(default_factory=dict)
    sameas_members_by_canonical: Dict[Identifier, Tuple[Identifier, ...]] = field(default_factory=dict)
    native_schema_store: Optional[object] = None
    native_schema_file_ids: Optional[Tuple[int, ...]] = None


@dataclass
class NamedClassDependencyAnalysis:
    named_classes: List[URIRef]
    equivalence_members: Dict[URIRef, List[URIRef]]
    canonical_map: Dict[URIRef, URIRef]
    direct_dependencies: Dict[URIRef, List[URIRef]]
    cycle_components: List[List[URIRef]]
    cycle_component_by_class: Dict[URIRef, List[URIRef]]
    reaches_cycle_by_class: Dict[URIRef, bool]


@dataclass
class OntologyCompileContext:
    dependency_analysis: NamedClassDependencyAnalysis
    direct_subs: Dict[URIRef, set[URIRef]]
    transitive_subproperty_closure: Dict[URIRef, Tuple[URIRef, ...]]
    inverse_props: Dict[URIRef, set[URIRef]]
    chains_by_conclusion: Dict[URIRef, List[Tuple[URIRef, ...]]]
    transitive_props: set[URIRef]
    functional_props: set[URIRef]
    sameas_equivalence_map: Dict[Identifier, List[Identifier]]
    property_axioms: Dict[URIRef, PropertyExpressionAxioms]
    subclass_supers: Dict[URIRef, set[URIRef]]
    target_root_expressions_cache: Dict[URIRef, List[Identifier]] = field(default_factory=dict)
    expression_support_cache: Dict[Identifier, bool] = field(default_factory=dict)
    target_support_cache: Dict[Tuple[URIRef, bool], bool] = field(default_factory=dict)
    entailment_cache: Dict[Tuple[str, str], bool] = field(default_factory=dict)
    super_dag_cache: Dict[Tuple[Tuple[URIRef, ...], Tuple[Identifier, ...], Tuple[URIRef, ...]], "MergedConstraintDAG"] = field(default_factory=dict)
    super_dag_acyclic_cache: Dict[Tuple[URIRef, ...], bool] = field(default_factory=dict)
    super_dag_plan_cache: Dict[Tuple[URIRef, ...], "SuperDAGExecutionPlan"] = field(default_factory=dict)


@dataclass(frozen=True)
class MergedConstraintDAG:
    dag: ConstraintDAG
    target_order: Tuple[URIRef, ...]
    root_indices: Tuple[int, ...]


@dataclass(frozen=True)
class SuperDAGExecutionGroup:
    target_order: Tuple[URIRef, ...]
    is_cyclic: bool = False


@dataclass(frozen=True)
class SuperDAGExecutionPlan:
    groups: Tuple[SuperDAGExecutionGroup, ...]


@dataclass
class ClassMaterializationResult:
    dataset: ReasoningDataset
    inferred_assertions: List[Tuple[Identifier, URIRef]]
    iterations: int
    timings: Optional["PositiveMaterializationTimings"] = None
    compiled_target_dags: Optional[Dict[URIRef, ConstraintDAG]] = None
    profile_tree: Optional[ProfileNode] = None
    super_dag_plan: Optional["SuperDAGExecutionPlan"] = None


def _materialize_index_assertion_chunks(
    mapping: RDFKGraphMapping,
    chunks: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> List[Tuple[Identifier, URIRef]]:
    materialized: List[Tuple[Identifier, URIRef]] = []
    if not chunks:
        return materialized
    node_terms = mapping.node_terms
    class_terms = mapping.class_terms
    for node_idx_chunk, class_idx_chunk in chunks:
        node_indices = node_idx_chunk.detach().cpu().tolist()
        class_indices = class_idx_chunk.detach().cpu().tolist()
        materialized.extend(
            (node_terms[node_idx], class_terms[class_idx])
            for node_idx, class_idx in zip(node_indices, class_indices)
        )
    return materialized


def _mapping_cache_identity(mapping: RDFKGraphMapping) -> Tuple[int, int, int]:
    return (id(mapping), id(mapping.class_terms), id(mapping.prop_terms))


def _collect_dag_atomic_class_indices(dag: ConstraintDAG) -> frozenset[int]:
    return frozenset(
        node.class_idx
        for node in dag.nodes
        if node.ctype == ConstraintType.ATOMIC_CLASS and node.class_idx is not None
    )


@dataclass
class NegativeBlockerSpec:
    target_class: URIRef
    blocker_classes: List[URIRef]
    blocker_nominal_members: List[Identifier]
    functional_data_requirements: List[Tuple[URIRef, Literal]]
    exact_property_requirements: List[Tuple[URIRef, Identifier]]
    skipped_negative_axioms: List[str]


@dataclass
class BlockedClassAssertion:
    node_term: Identifier
    target_class: URIRef
    blocker_class: URIRef


@dataclass
class NegativeBlockerResult:
    dataset: ReasoningDataset
    blocker_specs: Dict[URIRef, NegativeBlockerSpec]
    blocked_assertions: List[BlockedClassAssertion]
    conflicting_positive_assertions: List[BlockedClassAssertion]


@dataclass
class NegativeMaterializationResult:
    dataset: ReasoningDataset
    inferred_positive_assertions: List[Tuple[Identifier, URIRef]]
    blocked_assertions: List[BlockedClassAssertion]
    conflicting_positive_assertions: List[BlockedClassAssertion]


@dataclass(frozen=True)
class NegativeFragmentSupportStatus:
    target_class: URIRef
    is_complete: bool
    reasons: Tuple[str, ...] = ()


@dataclass
class ClassAssignmentStatus:
    node_term: Identifier
    target_class: URIRef
    asserted: bool = False
    positively_derived: bool = False
    blocked: bool = False
    conflicted: bool = False
    blocker_classes: List[URIRef] = None

    def __post_init__(self) -> None:
        if self.blocker_classes is None:
            self.blocker_classes = []


class ConflictPolicy(Enum):
    REPORT_ONLY = "report_only"
    SUPPRESS_DERIVED_KEEP_ASSERTED = "suppress_derived_keep_asserted"
    STRICT_FAIL_ON_CONFLICT = "strict_fail_on_conflict"


@dataclass
class ConflictPolicyResult:
    policy: ConflictPolicy
    emitted_assignments: List[ClassAssignmentStatus]
    emitted_derived_assertions: List[Tuple[Identifier, URIRef]]
    suppressed_derived_assignments: List[ClassAssignmentStatus]
    asserted_conflicts: List[ClassAssignmentStatus]
    hard_conflicts: List[ClassAssignmentStatus]
    failed: bool = False
    failure_reason: Optional[str] = None


@dataclass
class StratifiedMaterializationResult:
    positive_result: ClassMaterializationResult
    negative_result: NegativeBlockerResult
    assignment_statuses: List[ClassAssignmentStatus]
    policy_result: ConflictPolicyResult
    timings: Optional["StratifiedMaterializationTimings"] = None
    profile_tree: Optional[ProfileNode] = None


@dataclass
class RoleSaturationResult:
    data_graph: Graph
    seed_properties: List[URIRef]
    relevant_properties: List[URIRef]
    inferred_edges: List[Tuple[Identifier, URIRef, Identifier]]
    iterations: int


@dataclass
class TargetDependencyClosure:
    target_classes: List[URIRef]
    referenced_named_classes: List[URIRef]
    inferable_named_classes: List[URIRef]
    referenced_properties: List[URIRef]


@dataclass
class DAGNodeDependency:
    idx: int
    ctype: ConstraintType
    direct_class_terms: List[Identifier]
    direct_property_terms: List[URIRef]
    subtree_class_terms: List[Identifier]
    subtree_property_terms: List[URIRef]
    subtree_inferable_named_classes: List[URIRef]


@dataclass
class DAGDependencyReport:
    target_class: URIRef
    dag: ConstraintDAG
    node_dependencies: Dict[int, DAGNodeDependency]
    referenced_named_classes: List[URIRef]
    inferable_named_classes: List[URIRef]
    referenced_properties: List[URIRef]


@dataclass
class PropertyExpressionAxioms:
    property_term: URIRef
    domain_expressions: List[Identifier]
    range_expressions: List[Identifier]


class SufficientConditionKind(Enum):
    TOP = "top"
    ATOMIC_CLASS = "atomic_class"
    NOMINAL = "nominal"
    DATATYPE_CONSTRAINT = "datatype_constraint"
    HAS_SELF = "has_self"
    EXISTS = "exists"
    UNION = "union"
    INTERSECTION = "intersection"
    MIN_CARDINALITY = "min_cardinality"


@dataclass(frozen=True)
class NormalizedSufficientCondition:
    kind: SufficientConditionKind
    class_term: Optional[URIRef] = None
    node_term: Optional[Identifier] = None
    datatype_term: Optional[URIRef] = None
    numeric_min: Optional[float] = None
    numeric_max: Optional[float] = None
    min_inclusive: bool = True
    max_inclusive: bool = True
    prop_term: Optional[URIRef] = None
    prop_direction: TraversalDirection = TraversalDirection.FORWARD
    cardinality_target: Optional[int] = None
    children: Tuple["NormalizedSufficientCondition", ...] = ()


@dataclass(frozen=True)
class NormalizedSufficientRule:
    consequent_class: URIRef
    antecedent: NormalizedSufficientCondition
    source_kind: str
    source_term: Optional[Identifier] = None
    source_rendered: Optional[str] = None
    tags: Tuple[str, ...] = ()


@dataclass
class NormalizedSufficientRuleSet:
    rules: List[NormalizedSufficientRule]
    skipped_axioms: List[str]


@dataclass(frozen=True)
class SignedExpressionLiteral:
    """One monotone fact over a canonical named or virtual expression atom."""

    atom: URIRef
    positive: bool


@dataclass(frozen=True)
class SignedExpressionRule:
    """A conjunction of established signed facts implying one signed fact."""

    body: Tuple[SignedExpressionLiteral, ...]
    head: SignedExpressionLiteral
    source_kind: str


@dataclass(frozen=True)
class SignedExpressionRuleSet:
    """Demand-closable Boolean expression program before tensor lowering.

    Virtual atom IRIs deliberately use the existing structural helper identity
    scheme.  They are expression predicates, never fresh ABox individuals.
    """

    rules: Tuple[SignedExpressionRule, ...]
    virtual_atoms: Tuple[URIRef, ...]


@dataclass
class PreprocessingPassDecision:
    name: str
    policy: str
    enabled: bool
    reason: str


@dataclass
class PreprocessingPlan:
    materialize_hierarchy: PreprocessingPassDecision
    materialize_atomic_domain_range: PreprocessingPassDecision
    materialize_horn_safe_domain_range: PreprocessingPassDecision
    materialize_sameas: PreprocessingPassDecision
    materialize_haskey_equality: PreprocessingPassDecision
    materialize_reflexive_properties: PreprocessingPassDecision
    materialize_target_roles: PreprocessingPassDecision
    augment_property_domain_range: PreprocessingPassDecision


@dataclass
class PreprocessingTimings:
    data_copy_elapsed_ms: float = 0.0
    ontology_merge_elapsed_ms: float = 0.0
    schema_cache_elapsed_ms: float = 0.0
    preprocessing_plan_elapsed_ms: float = 0.0
    hierarchy_elapsed_ms: float = 0.0
    atomic_domain_range_elapsed_ms: float = 0.0
    horn_safe_domain_range_elapsed_ms: float = 0.0
    sameas_elapsed_ms: float = 0.0
    reflexive_elapsed_ms: float = 0.0
    target_role_elapsed_ms: float = 0.0
    schema_individual_import_elapsed_ms: float = 0.0
    kgraph_build_elapsed_ms: float = 0.0
    mapping_vocab_collect_elapsed_ms: float = 0.0
    mapping_graph_scan_elapsed_ms: float = 0.0
    mapping_sort_elapsed_ms: float = 0.0
    mapping_index_elapsed_ms: float = 0.0
    kgraph_edge_bucket_elapsed_ms: float = 0.0
    kgraph_negative_helper_elapsed_ms: float = 0.0
    kgraph_literal_feature_elapsed_ms: float = 0.0
    kgraph_adjacency_elapsed_ms: float = 0.0
    native_abox_alignment_elapsed_ms: float = 0.0
    native_abox_hierarchy_elapsed_ms: float = 0.0
    native_abox_domain_range_elapsed_ms: float = 0.0
    native_abox_reflexive_elapsed_ms: float = 0.0
    native_abox_target_role_elapsed_ms: float = 0.0
    used_native_abox_lowering: bool = False
    native_abox_fallback_reasons: Tuple[str, ...] = ()
    sameas_passes_elapsed_ms: List[float] = field(default_factory=list)

    @property
    def preprocessing_elapsed_ms(self) -> float:
        return (
            self.data_copy_elapsed_ms
            +
            self.ontology_merge_elapsed_ms
            + self.schema_cache_elapsed_ms
            + self.preprocessing_plan_elapsed_ms
            + self.hierarchy_elapsed_ms
            + self.atomic_domain_range_elapsed_ms
            + self.horn_safe_domain_range_elapsed_ms
            + self.sameas_elapsed_ms
            + self.reflexive_elapsed_ms
            + self.target_role_elapsed_ms
            + self.schema_individual_import_elapsed_ms
        )

    @property
    def dataset_build_elapsed_ms(self) -> float:
        return self.preprocessing_elapsed_ms + self.kgraph_build_elapsed_ms

    @property
    def scan_cache_build_elapsed_ms(self) -> float:
        return self.mapping_vocab_collect_elapsed_ms + self.mapping_graph_scan_elapsed_ms


@dataclass
class MaterializationIterationTiming:
    iteration: int
    dataset_refresh_count: int = 0
    dataset_build_elapsed_ms: float = 0.0
    data_copy_elapsed_ms: float = 0.0
    ontology_merge_elapsed_ms: float = 0.0
    hierarchy_elapsed_ms: float = 0.0
    atomic_domain_range_elapsed_ms: float = 0.0
    horn_safe_domain_range_elapsed_ms: float = 0.0
    sameas_elapsed_ms: float = 0.0
    reflexive_elapsed_ms: float = 0.0
    target_role_elapsed_ms: float = 0.0
    schema_individual_import_elapsed_ms: float = 0.0
    kgraph_build_elapsed_ms: float = 0.0
    mapping_vocab_collect_elapsed_ms: float = 0.0
    mapping_graph_scan_elapsed_ms: float = 0.0
    mapping_sort_elapsed_ms: float = 0.0
    mapping_index_elapsed_ms: float = 0.0
    kgraph_edge_bucket_elapsed_ms: float = 0.0
    kgraph_negative_helper_elapsed_ms: float = 0.0
    kgraph_literal_feature_elapsed_ms: float = 0.0
    kgraph_adjacency_elapsed_ms: float = 0.0
    cuda_device_init_elapsed_ms: float = 0.0
    kgraph_device_prepare_elapsed_ms: float = 0.0
    reasoner_setup_elapsed_ms: float = 0.0
    dag_compile_elapsed_ms: float = 0.0
    dag_eval_elapsed_ms: float = 0.0
    assertion_update_elapsed_ms: float = 0.0
    native_abox_lowering_all_native: Optional[bool] = None
    native_abox_fallback_reasons: List[str] = field(default_factory=list)
    sameas_passes_elapsed_ms: List[float] = field(default_factory=list)

    @property
    def scan_cache_build_elapsed_ms(self) -> float:
        return self.mapping_vocab_collect_elapsed_ms + self.mapping_graph_scan_elapsed_ms


@dataclass
class ReasoningBuildCache:
    subproperty_supers: Dict[URIRef, set[URIRef]]
    property_axioms: Dict[URIRef, PropertyExpressionAxioms]
    atomic_domain_consequents: Dict[URIRef, Tuple[URIRef, ...]]
    atomic_range_consequents: Dict[URIRef, Tuple[URIRef, ...]]
    atomic_domain_range_predicates: Tuple[URIRef, ...]
    horn_domain_consequents: Dict[URIRef, Tuple[URIRef, ...]]
    horn_range_consequents: Dict[URIRef, Tuple[URIRef, ...]]
    horn_domain_range_predicates: Tuple[URIRef, ...]
    horn_safe_named_axiom_consequents: Dict[URIRef, Tuple[URIRef, ...]]
    preprocessing_class_supers: Dict[URIRef, set[URIRef]]
    singleton_nominals: Dict[URIRef, Identifier]
    has_key_axioms: Dict[URIRef, Tuple[URIRef, ...]]
    reflexive_props: Tuple[URIRef, ...]
    all_different_pairs: Tuple[Tuple[Identifier, Identifier], ...]
    schema_property_terms: frozenset[URIRef]
    schema_class_terms: frozenset[Identifier]
    schema_datatype_terms: frozenset[URIRef]
    transitive_prop_families: Dict[URIRef, Tuple[URIRef, ...]]
    schema_individual_terms: frozenset[Identifier]
    schema_individual_triples_by_subject: Dict[Identifier, Tuple[Tuple[Identifier, Identifier, Identifier], ...]]
    # Present when the schema was loaded through fastkg.  The TBox still uses
    # ``schema_graph``; this sidecar is exclusively for native ABox closure.
    schema_native_abox: Optional[NativeABox] = None


LiteralKeySignature = Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...]


@dataclass
class SameAsIncrementalState:
    relevant_classes: set[URIRef]
    members_by_class: Dict[URIRef, set[Identifier]]
    literal_only_key_classes: set[URIRef]
    object_key_classes: set[URIRef]
    property_values_by_subject_prop: Dict[Tuple[Identifier, URIRef], set[Identifier]]
    literal_signatures_by_class_subject: Dict[URIRef, Dict[Identifier, LiteralKeySignature]]
    literal_members_by_signature: Dict[URIRef, Dict[LiteralKeySignature, set[Identifier]]]


def _compute_literal_key_signature(
    subj: Identifier,
    key_props: Sequence[URIRef],
    property_values_by_subject: Dict[Tuple[Identifier, URIRef], set[Identifier]],
) -> Optional[LiteralKeySignature]:
    signature_parts: List[Tuple[str, Tuple[Tuple[str, str], ...]]] = []
    for prop in key_props:
        raw_values = property_values_by_subject.get((subj, prop), set())
        if not raw_values:
            return None
        literal_values = tuple(
            sorted(
                {
                    ("L", value.n3())
                    for value in raw_values
                    if isinstance(value, Literal)
                }
            )
        )
        signature_parts.append((str(prop), literal_values))
    return tuple(signature_parts)


def _build_sameas_incremental_state(
    materialized: Graph,
    *,
    singleton_nominals: Dict[URIRef, List[Identifier]],
    has_key_axioms: Dict[URIRef, Tuple[URIRef, ...]],
) -> SameAsIncrementalState:
    relevant_classes = set(singleton_nominals.keys()) | set(has_key_axioms.keys())
    members_by_class: Dict[URIRef, set[Identifier]] = defaultdict(set)
    for subj, _pred, obj in materialized.triples((None, RDF.type, None)):
        if isinstance(obj, URIRef) and obj in relevant_classes and not _is_datatype_term(obj):
            members_by_class[obj].add(subj)

    key_subjects: set[Identifier] = set()
    key_properties: set[URIRef] = set()
    for class_term, key_props in has_key_axioms.items():
        class_members = members_by_class.get(class_term, set())
        if len(class_members) < 2:
            continue
        key_subjects.update(class_members)
        key_properties.update(key_props)

    property_values_by_subject = _collect_property_values_by_subject(
        materialized,
        subjects=key_subjects if key_subjects else None,
        properties=key_properties if key_properties else None,
    )

    literal_only_key_classes: set[URIRef] = set()
    object_key_classes: set[URIRef] = set()
    literal_signatures_by_class_subject: Dict[URIRef, Dict[Identifier, LiteralKeySignature]] = defaultdict(dict)
    literal_members_by_signature: Dict[URIRef, Dict[LiteralKeySignature, set[Identifier]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for class_term, key_props in has_key_axioms.items():
        members = sorted(members_by_class.get(class_term, set()), key=_term_sort_key)
        if len(members) < 2:
            continue
        requires_object_iteration = False
        for subj in members:
            for prop in key_props:
                raw_values = property_values_by_subject.get((subj, prop), set())
                if any(not isinstance(value, Literal) for value in raw_values):
                    requires_object_iteration = True
                    break
            if requires_object_iteration:
                break
        if requires_object_iteration:
            object_key_classes.add(class_term)
            continue

        literal_only_key_classes.add(class_term)
        for subj in members:
            signature = _compute_literal_key_signature(subj, key_props, property_values_by_subject)
            if signature is None:
                continue
            literal_signatures_by_class_subject[class_term][subj] = signature
            literal_members_by_signature[class_term][signature].add(subj)

    return SameAsIncrementalState(
        relevant_classes=relevant_classes,
        members_by_class={class_term: set(members) for class_term, members in members_by_class.items()},
        literal_only_key_classes=literal_only_key_classes,
        object_key_classes=object_key_classes,
        property_values_by_subject_prop=property_values_by_subject,
        literal_signatures_by_class_subject={class_term: dict(subject_sigs) for class_term, subject_sigs in literal_signatures_by_class_subject.items()},
        literal_members_by_signature={
            class_term: {signature: set(subjects) for signature, subjects in sig_members.items()}
            for class_term, sig_members in literal_members_by_signature.items()
        },
    )


def _refresh_sameas_incremental_state_classes(
    materialized: Graph,
    *,
    state: SameAsIncrementalState,
    has_key_axioms: Dict[URIRef, Tuple[URIRef, ...]],
    classes: Sequence[URIRef],
) -> None:
    refresh_classes = {class_term for class_term in classes if class_term in state.relevant_classes}
    if not refresh_classes:
        return

    for class_term in refresh_classes:
        members: set[Identifier] = set()
        for subj, _pred, obj in materialized.triples((None, RDF.type, class_term)):
            members.add(subj)
        state.members_by_class[class_term] = members

    key_subjects: set[Identifier] = set()
    key_properties: set[URIRef] = set()
    for class_term in refresh_classes:
        if class_term not in has_key_axioms:
            continue
        members = state.members_by_class.get(class_term, set())
        if len(members) < 2:
            state.literal_signatures_by_class_subject.pop(class_term, None)
            state.literal_members_by_signature.pop(class_term, None)
            state.literal_only_key_classes.discard(class_term)
            state.object_key_classes.discard(class_term)
            continue
        key_subjects.update(members)
        key_properties.update(has_key_axioms[class_term])

    if key_subjects and key_properties:
        refreshed_values = _collect_property_values_by_subject(
            materialized,
            subjects=key_subjects,
            properties=key_properties,
        )
        for key, values in refreshed_values.items():
            state.property_values_by_subject_prop[key] = values

    for class_term in refresh_classes:
        key_props = has_key_axioms.get(class_term)
        if key_props is None:
            continue
        members = sorted(state.members_by_class.get(class_term, set()), key=_term_sort_key)
        if len(members) < 2:
            continue
        requires_object_iteration = False
        for subj in members:
            for prop in key_props:
                raw_values = state.property_values_by_subject_prop.get((subj, prop), set())
                if any(not isinstance(value, Literal) for value in raw_values):
                    requires_object_iteration = True
                    break
            if requires_object_iteration:
                break
        if requires_object_iteration:
            state.object_key_classes.add(class_term)
            state.literal_only_key_classes.discard(class_term)
            state.literal_signatures_by_class_subject.pop(class_term, None)
            state.literal_members_by_signature.pop(class_term, None)
            continue

        state.literal_only_key_classes.add(class_term)
        state.object_key_classes.discard(class_term)
        class_subject_signatures: Dict[Identifier, LiteralKeySignature] = {}
        class_signature_members: Dict[LiteralKeySignature, set[Identifier]] = defaultdict(set)
        for subj in members:
            signature = _compute_literal_key_signature(subj, key_props, state.property_values_by_subject_prop)
            if signature is None:
                continue
            class_subject_signatures[subj] = signature
            class_signature_members[signature].add(subj)
        state.literal_signatures_by_class_subject[class_term] = class_subject_signatures
        state.literal_members_by_signature[class_term] = {
            signature: set(subjects) for signature, subjects in class_signature_members.items()
        }


def _refresh_sameas_incremental_state_subjects(
    materialized: Graph,
    *,
    state: SameAsIncrementalState,
    has_key_axioms: Dict[URIRef, Tuple[URIRef, ...]],
    subjects: Sequence[Identifier],
    classes: Optional[Sequence[URIRef]] = None,
) -> None:
    active_class_filter = set(classes) if classes is not None else state.relevant_classes
    touched_subjects = [subj for subj in subjects if not isinstance(subj, Literal)]
    if not touched_subjects:
        return

    touched_classes: set[URIRef] = set()
    for subj in touched_subjects:
        for class_term in list(active_class_filter):
            if (subj, RDF.type, class_term) in materialized:
                state.members_by_class.setdefault(class_term, set()).add(subj)
                touched_classes.add(class_term)

    if not touched_classes:
        return

    for class_term in touched_classes:
        if class_term not in has_key_axioms:
            continue
        members = state.members_by_class.get(class_term, set())
        if len(members) < 2:
            state.literal_signatures_by_class_subject.pop(class_term, None)
            state.literal_members_by_signature.pop(class_term, None)
            state.literal_only_key_classes.discard(class_term)
            state.object_key_classes.discard(class_term)
            continue

        key_props = has_key_axioms[class_term]
        refreshed_values = _collect_property_values_by_subject(
            materialized,
            subjects=set(touched_subjects) & members,
            properties=set(key_props),
        )
        for key, values in refreshed_values.items():
            state.property_values_by_subject_prop[key] = values

        if class_term in state.object_key_classes:
            continue

        requires_object_iteration = False
        for subj in touched_subjects:
            if subj not in members:
                continue
            for prop in key_props:
                raw_values = state.property_values_by_subject_prop.get((subj, prop), set())
                if any(not isinstance(value, Literal) for value in raw_values):
                    requires_object_iteration = True
                    break
            if requires_object_iteration:
                break
        if requires_object_iteration:
            state.object_key_classes.add(class_term)
            state.literal_only_key_classes.discard(class_term)
            state.literal_signatures_by_class_subject.pop(class_term, None)
            state.literal_members_by_signature.pop(class_term, None)
            continue

        state.literal_only_key_classes.add(class_term)
        state.object_key_classes.discard(class_term)
        subject_signatures = state.literal_signatures_by_class_subject.setdefault(class_term, {})
        members_by_signature = state.literal_members_by_signature.setdefault(
            class_term,
            defaultdict(set),
        )
        for subj in touched_subjects:
            if subj not in members:
                continue
            old_signature = subject_signatures.get(subj)
            if old_signature is not None:
                existing = members_by_signature.get(old_signature)
                if existing is not None:
                    existing.discard(subj)
                    if not existing:
                        members_by_signature.pop(old_signature, None)
            new_signature = _compute_literal_key_signature(
                subj,
                key_props,
                state.property_values_by_subject_prop,
            )
            if new_signature is None:
                subject_signatures.pop(subj, None)
                continue
            subject_signatures[subj] = new_signature
            members_by_signature.setdefault(new_signature, set()).add(subj)


def _try_reuse_kgraph_with_updated_types(
    *,
    previous_dataset: ReasoningDataset,
    new_type_assertions: Optional[Sequence[Tuple[Identifier, URIRef]]] = None,
) -> Optional[KGraph]:
    """
    Reuse the previous KGraph structure when only rdf:type assertions changed.

    This is valid for the incremental stratified loop when:
    - equality was not rerun
    - non-type edges were not added or removed
    - include_type_edges is disabled, so rdf:type assertions affect only node_types
    """

    previous_mapping = previous_dataset.mapping
    previous_kg = previous_dataset.kg
    if new_type_assertions is not None:
        node_types = previous_kg.node_types.clone()
        for subj, class_term in new_type_assertions:
            subj_idx = previous_mapping.node_to_idx.get(subj)
            class_idx = previous_mapping.class_to_idx.get(class_term)
            if subj_idx is None or class_idx is None:
                return None
            node_types[subj_idx, class_idx] = 1.0
    else:
        num_nodes = len(previous_mapping.node_terms)
        num_classes = len(previous_mapping.class_terms)
        node_types = torch.zeros((num_nodes, num_classes), dtype=previous_kg.node_types.dtype)
        for subj, pred, obj in previous_dataset.data_graph:
            if pred != RDF.type:
                continue
            subj_idx = previous_mapping.node_to_idx.get(subj)
            class_idx = previous_mapping.class_to_idx.get(obj)
            if subj_idx is None or class_idx is None:
                return None
            node_types[subj_idx, class_idx] = 1.0

    return KGraph(
        num_nodes=previous_kg.num_nodes,
        offsets_p=previous_kg.offsets_p,
        neighbors_p=previous_kg.neighbors_p,
        node_types=node_types,
        literal_datatype_idx=previous_kg.literal_datatype_idx,
        literal_numeric_value=previous_kg.literal_numeric_value,
        reflexive_prop_mask=previous_kg.reflexive_prop_mask,
        transitive_prop_families=previous_kg.transitive_prop_families,
        sameas_canonical_node_idx=previous_kg.sameas_canonical_node_idx,
        different_from_pairs=previous_kg.different_from_pairs,
        different_from_pair_codes=previous_kg.different_from_pair_codes,
        unique_name_assumption_for_cardinality=previous_kg.unique_name_assumption_for_cardinality,
    )


def _native_abox_with_added_types(
    native_abox: NativeABox,
    additions: Sequence[Tuple[Identifier, URIRef]],
) -> NativeABox:
    if not additions:
        return native_abox

    mapping = native_abox.mapping
    added_src = np.fromiter(
        (mapping.node_to_idx[subj] for subj, _class_term in additions),
        dtype=np.int64,
        count=len(additions),
    )
    added_cls = np.fromiter(
        (mapping.class_to_idx[class_term] for _subj, class_term in additions),
        dtype=np.int64,
        count=len(additions),
    )
    type_src = np.concatenate((native_abox.type_src, added_src))
    type_cls = np.concatenate((native_abox.type_cls, added_cls))
    return NativeABox(
        mapping=mapping,
        type_src=type_src,
        type_cls=type_cls,
        edge_src=native_abox.edge_src,
        edge_prop=native_abox.edge_prop,
        edge_dst=native_abox.edge_dst,
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _native_abox_with_added_type_indices(
    native_abox: NativeABox,
    added_src: np.ndarray,
    added_cls: np.ndarray,
) -> NativeABox:
    if added_src.size == 0:
        return native_abox
    type_src = np.concatenate((native_abox.type_src, added_src.astype(np.int64, copy=False)))
    type_cls = np.concatenate((native_abox.type_cls, added_cls.astype(np.int64, copy=False)))
    return NativeABox(
        mapping=native_abox.mapping,
        type_src=type_src,
        type_cls=type_cls,
        edge_src=native_abox.edge_src,
        edge_prop=native_abox.edge_prop,
        edge_dst=native_abox.edge_dst,
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _select_dependency_relevant_identity_axioms(
    *,
    singleton_nominals: Dict[URIRef, Identifier],
    has_key_axioms: Dict[URIRef, Tuple[URIRef, ...]],
    dependency_closure: Optional["TargetDependencyClosure"],
    target_classes: Optional[Sequence[str | URIRef]],
) -> Tuple[Dict[URIRef, Identifier], Dict[URIRef, Tuple[URIRef, ...]]]:
    if dependency_closure is not None:
        relevant_classes = {
            class_term
            for class_term in (
                list(dependency_closure.target_classes)
                + list(dependency_closure.referenced_named_classes)
                + list(dependency_closure.inferable_named_classes)
            )
            if isinstance(class_term, URIRef)
        }
    elif target_classes:
        relevant_classes = {
            URIRef(class_term) if isinstance(class_term, str) else class_term
            for class_term in target_classes
            if isinstance(class_term, (str, URIRef))
        }
    else:
        relevant_classes = set()

    if not relevant_classes:
        return singleton_nominals, has_key_axioms

    selected_singleton_nominals = {
        class_term: member
        for class_term, member in singleton_nominals.items()
        if class_term in relevant_classes
    }
    selected_has_key_axioms = {
        class_term: key_props
        for class_term, key_props in has_key_axioms.items()
        if class_term in relevant_classes
    }
    return selected_singleton_nominals, selected_has_key_axioms


def _dataset_with_updated_native_types(
    dataset: ReasoningDataset,
    additions: Sequence[Tuple[Identifier, URIRef]],
) -> ReasoningDataset:
    if not additions or dataset.native_abox is None:
        return dataset

    mapping = dataset.mapping
    pending_indices: List[Tuple[int, int]] = []
    for subj, class_term in additions:
        subj_idx = mapping.node_to_idx.get(subj)
        class_idx = mapping.class_to_idx.get(class_term)
        if subj_idx is None or class_idx is None:
            continue
        if float(dataset.kg.node_types[subj_idx, class_idx].item()) >= 0.999:
            continue
        pending_indices.append((subj_idx, class_idx))

    if not pending_indices:
        return dataset

    node_types = dataset.kg.node_types.clone()
    for subj_idx, class_idx in pending_indices:
        node_types[subj_idx, class_idx] = 1.0

    kg = KGraph(
        num_nodes=dataset.kg.num_nodes,
        offsets_p=dataset.kg.offsets_p,
        neighbors_p=dataset.kg.neighbors_p,
        node_types=node_types,
        literal_datatype_idx=dataset.kg.literal_datatype_idx,
        literal_numeric_value=dataset.kg.literal_numeric_value,
        reflexive_prop_mask=dataset.kg.reflexive_prop_mask,
        transitive_prop_families=dataset.kg.transitive_prop_families,
        sameas_canonical_node_idx=dataset.kg.sameas_canonical_node_idx,
        different_from_pairs=dataset.kg.different_from_pairs,
        different_from_pair_codes=dataset.kg.different_from_pair_codes,
        unique_name_assumption_for_cardinality=dataset.kg.unique_name_assumption_for_cardinality,
    )
    return ReasoningDataset(
        schema_graph=dataset.schema_graph,
        data_graph=dataset.data_graph,
        ontology_graph=dataset.ontology_graph,
        kg=kg,
        mapping=mapping,
        native_abox=_native_abox_with_added_types(
            dataset.native_abox,
            [
                (mapping.node_terms[subj_idx], mapping.class_terms[class_idx])
                for subj_idx, class_idx in pending_indices
            ],
        ),
        preprocessing_plan=dataset.preprocessing_plan,
        preprocessing_timings=None,
        sameas_canonical_map=dataset.sameas_canonical_map,
        sameas_members_by_canonical=dataset.sameas_members_by_canonical,
        native_schema_store=dataset.native_schema_store,
        native_schema_file_ids=dataset.native_schema_file_ids,
    )


def _dataset_with_updated_native_type_indices(
    dataset: ReasoningDataset,
    added_node_indices: torch.Tensor,
    added_class_indices: torch.Tensor,
    *,
    update_native_abox: bool = True,
) -> ReasoningDataset:
    if added_node_indices.numel() == 0 or added_class_indices.numel() == 0:
        return dataset

    node_types = dataset.kg.node_types.clone()
    node_types[added_node_indices, added_class_indices] = 1.0

    kg = KGraph(
        num_nodes=dataset.kg.num_nodes,
        offsets_p=dataset.kg.offsets_p,
        neighbors_p=dataset.kg.neighbors_p,
        node_types=node_types,
        literal_datatype_idx=dataset.kg.literal_datatype_idx,
        literal_numeric_value=dataset.kg.literal_numeric_value,
        reflexive_prop_mask=dataset.kg.reflexive_prop_mask,
        transitive_prop_families=dataset.kg.transitive_prop_families,
        sameas_canonical_node_idx=dataset.kg.sameas_canonical_node_idx,
        different_from_pairs=dataset.kg.different_from_pairs,
        different_from_pair_codes=dataset.kg.different_from_pair_codes,
        unique_name_assumption_for_cardinality=dataset.kg.unique_name_assumption_for_cardinality,
    )
    return ReasoningDataset(
        schema_graph=dataset.schema_graph,
        data_graph=dataset.data_graph,
        ontology_graph=dataset.ontology_graph,
        kg=kg,
        mapping=dataset.mapping,
        native_abox=(
            _native_abox_with_added_type_indices(
                dataset.native_abox,
                added_node_indices.detach().cpu().numpy().astype(np.int64, copy=False),
                added_class_indices.detach().cpu().numpy().astype(np.int64, copy=False),
            )
            if update_native_abox and dataset.native_abox is not None
            else dataset.native_abox
        ),
        preprocessing_plan=dataset.preprocessing_plan,
        preprocessing_timings=None,
        sameas_canonical_map=dataset.sameas_canonical_map,
        sameas_members_by_canonical=dataset.sameas_members_by_canonical,
        native_schema_store=dataset.native_schema_store,
        native_schema_file_ids=dataset.native_schema_file_ids,
    )


def _try_reuse_kgraph_with_existing_mapping(
    *,
    effective_data_graph: Graph,
    previous_dataset: ReasoningDataset,
    include_literals: bool,
    include_type_edges: bool,
) -> Optional[KGraph]:
    """
    Rebuild adjacency against the existing mapping when node/property vocabulary
    stays stable, even if sameAs changed the edge set.
    """

    previous_mapping = previous_dataset.mapping
    previous_kg = previous_dataset.kg
    num_nodes = len(previous_mapping.node_terms)
    num_classes = len(previous_mapping.class_terms)
    node_types = torch.zeros((num_nodes, num_classes), dtype=previous_kg.node_types.dtype)
    indexed_edge_buckets: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for subj, pred, obj in effective_data_graph:
        subj_idx = previous_mapping.node_to_idx.get(subj)
        if subj_idx is None:
            return None

        if pred == RDF.type:
            class_idx = previous_mapping.class_to_idx.get(obj)
            if class_idx is None:
                return None
            node_types[subj_idx, class_idx] = 1.0
            if include_type_edges and not isinstance(obj, Literal):
                dst_idx = previous_mapping.node_to_idx.get(obj)
                prop_idx = previous_mapping.prop_to_idx.get(pred)
                if dst_idx is None or prop_idx is None:
                    return None
                indexed_edge_buckets[prop_idx].append((subj_idx, dst_idx))
            continue

        if isinstance(obj, Literal) and not include_literals:
            continue
        dst_idx = previous_mapping.node_to_idx.get(obj)
        prop_idx = previous_mapping.prop_to_idx.get(pred)
        if dst_idx is None or prop_idx is None:
            return None
        indexed_edge_buckets[prop_idx].append((subj_idx, dst_idx))

    for helper_prop, subj, obj in _collect_negative_property_assertion_edges(
        effective_data_graph,
        include_literals=include_literals,
    ):
        subj_idx = previous_mapping.node_to_idx.get(subj)
        dst_idx = previous_mapping.node_to_idx.get(obj)
        prop_idx = previous_mapping.prop_to_idx.get(helper_prop)
        if subj_idx is None or dst_idx is None or prop_idx is None:
            return None
        indexed_edge_buckets[prop_idx].append((subj_idx, dst_idx))

    offsets_p: List[torch.Tensor] = []
    neighbors_p: List[torch.Tensor] = []
    for prop_idx in range(len(previous_mapping.prop_terms)):
        edges = indexed_edge_buckets.get(prop_idx, [])
        if not edges:
            offsets_p.append(torch.zeros(num_nodes + 1, dtype=torch.int32))
            neighbors_p.append(torch.empty((0,), dtype=torch.int32))
            continue

        src_tensor = torch.tensor([src for src, _dst in edges], dtype=torch.int64)
        dst_tensor = torch.tensor([dst for _src, dst in edges], dtype=torch.int32)
        counts = torch.bincount(src_tensor, minlength=num_nodes)
        offsets = torch.zeros(num_nodes + 1, dtype=torch.int32)
        offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
        order = torch.argsort(src_tensor, stable=True)
        neighbors = dst_tensor[order]
        offsets_p.append(offsets)
        neighbors_p.append(neighbors)

    return KGraph(
        num_nodes=previous_kg.num_nodes,
        offsets_p=offsets_p,
        neighbors_p=neighbors_p,
        node_types=node_types,
        literal_datatype_idx=previous_kg.literal_datatype_idx,
        literal_numeric_value=previous_kg.literal_numeric_value,
        reflexive_prop_mask=previous_kg.reflexive_prop_mask,
        transitive_prop_families=previous_kg.transitive_prop_families,
        sameas_canonical_node_idx=previous_kg.sameas_canonical_node_idx,
        different_from_pairs=previous_kg.different_from_pairs,
        different_from_pair_codes=previous_kg.different_from_pair_codes,
        unique_name_assumption_for_cardinality=previous_kg.unique_name_assumption_for_cardinality,
    )


def _build_reasoning_dataset_from_preprocessed_graph(
    *,
    schema_graph: Graph,
    effective_data_graph: Graph,
    include_literals: bool,
    include_type_edges: bool,
    include_negative_helpers: bool = True,
    preprocessing_plan: PreprocessingPlan,
    build_cache: ReasoningBuildCache,
    rerun_sameas: bool,
    previous_dataset: Optional[ReasoningDataset] = None,
    new_type_assertions: Optional[Sequence[Tuple[Identifier, URIRef]]] = None,
    sameas_trigger_classes: Optional[Sequence[URIRef]] = None,
    build_ontology_graph: bool = True,
    sameas_state: Optional[SameAsIncrementalState] = None,
    unique_name_assumption_for_cardinality: bool = False,
) -> ReasoningDataset:
    preprocessing_timings = PreprocessingTimings()
    effective_new_type_assertions: Optional[List[Tuple[Identifier, URIRef]]] = (
        list(new_type_assertions) if new_type_assertions is not None else None
    )

    if preprocessing_plan.materialize_hierarchy.enabled:
        t0 = perf_counter()
        _materialize_hierarchy_closure_in_place(
            effective_data_graph,
            subclass_supers=build_cache.preprocessing_class_supers,
            seed_type_assertions=new_type_assertions if not rerun_sameas else None,
            new_type_assertions=effective_new_type_assertions if not rerun_sameas else None,
        )
        preprocessing_timings.hierarchy_elapsed_ms += (perf_counter() - t0) * 1000.0

    sameas_changed = False
    if preprocessing_plan.materialize_sameas.enabled and rerun_sameas:
        trigger_set = set(sameas_trigger_classes or ())
        active_has_key_axioms = (
            build_cache.has_key_axioms
            if preprocessing_plan.materialize_haskey_equality.enabled
            else {}
        )
        selected_singleton_nominals = (
            {
                class_term: build_cache.singleton_nominals[class_term]
                for class_term in trigger_set
                if class_term in build_cache.singleton_nominals
            }
            if trigger_set
            else build_cache.singleton_nominals
        )
        selected_has_key_axioms = (
            {
                class_term: active_has_key_axioms[class_term]
                for class_term in trigger_set
                if class_term in active_has_key_axioms
            }
            if trigger_set
            else active_has_key_axioms
        )
        t0 = perf_counter()
        sameas_changed = _materialize_sameas_closure_in_place(
            effective_data_graph,
            ontology_graph=schema_graph,
            singleton_nominals=selected_singleton_nominals,
            has_key_axioms=selected_has_key_axioms,
            active_classes=trigger_set if trigger_set else None,
            incremental_state=sameas_state,
            new_type_assertions=new_type_assertions,
        )
        sameas_pass_ms = (perf_counter() - t0) * 1000.0
        preprocessing_timings.sameas_elapsed_ms += sameas_pass_ms
        preprocessing_timings.sameas_passes_elapsed_ms.append(sameas_pass_ms)

    if sameas_changed:
        sameas_new_domain_range_types: List[Tuple[Identifier, URIRef]] = []
        if preprocessing_plan.materialize_reflexive_properties.enabled:
            t0 = perf_counter()
            _materialize_reflexive_property_closure_in_place(
                effective_data_graph,
                reflexive_props=build_cache.reflexive_props,
            )
            preprocessing_timings.reflexive_elapsed_ms += (perf_counter() - t0) * 1000.0

        if preprocessing_plan.materialize_hierarchy.enabled:
            t0 = perf_counter()
            _materialize_hierarchy_closure_in_place(
                effective_data_graph,
                subclass_supers=build_cache.preprocessing_class_supers,
                subproperty_supers=build_cache.subproperty_supers,
            )
            preprocessing_timings.hierarchy_elapsed_ms += (perf_counter() - t0) * 1000.0

        if preprocessing_plan.materialize_horn_safe_domain_range.enabled:
            t0 = perf_counter()
            _materialize_domain_range_closure_in_place(
                effective_data_graph,
                domain_consequents=build_cache.horn_domain_consequents,
                range_consequents=build_cache.horn_range_consequents,
                active_predicates=build_cache.horn_domain_range_predicates,
                new_type_assertions=sameas_new_domain_range_types,
            )
            preprocessing_timings.horn_safe_domain_range_elapsed_ms += (perf_counter() - t0) * 1000.0
        elif preprocessing_plan.materialize_atomic_domain_range.enabled:
            t0 = perf_counter()
            _materialize_domain_range_closure_in_place(
                effective_data_graph,
                domain_consequents=build_cache.atomic_domain_consequents,
                range_consequents=build_cache.atomic_range_consequents,
                active_predicates=build_cache.atomic_domain_range_predicates,
                new_type_assertions=sameas_new_domain_range_types,
            )
            preprocessing_timings.atomic_domain_range_elapsed_ms += (perf_counter() - t0) * 1000.0

        if preprocessing_plan.materialize_hierarchy.enabled and sameas_new_domain_range_types:
            t0 = perf_counter()
            _materialize_hierarchy_closure_in_place(
                effective_data_graph,
                subclass_supers=build_cache.preprocessing_class_supers,
                seed_type_assertions=sameas_new_domain_range_types,
            )
            preprocessing_timings.hierarchy_elapsed_ms += (perf_counter() - t0) * 1000.0

    t0 = perf_counter()
    imported_data_graph, _imported_schema_triples = _import_referenced_schema_individual_closure(
        effective_data_graph,
        schema_individual_terms=build_cache.schema_individual_terms,
        schema_individual_triples_by_subject=build_cache.schema_individual_triples_by_subject,
    )
    preprocessing_timings.schema_individual_import_elapsed_ms += (perf_counter() - t0) * 1000.0

    if build_ontology_graph:
        t0 = perf_counter()
        ontology_graph = aggregate_rdflib_graphs((schema_graph, imported_data_graph))
        preprocessing_timings.ontology_merge_elapsed_ms += (perf_counter() - t0) * 1000.0
    else:
        ontology_graph = previous_dataset.ontology_graph if previous_dataset is not None else schema_graph
    reused_kg: Optional[KGraph] = None
    mapping: Optional[RDFKGraphMapping] = None
    native_abox: Optional[NativeABox] = None
    can_attempt_reuse = (
        previous_dataset is not None
        and previous_dataset.schema_graph is schema_graph
    )
    if can_attempt_reuse and not rerun_sameas and not include_type_edges:
        t0 = perf_counter()
        reused_kg = _try_reuse_kgraph_with_updated_types(
            previous_dataset=previous_dataset,
            new_type_assertions=effective_new_type_assertions,
        )
        preprocessing_timings.kgraph_build_elapsed_ms = (perf_counter() - t0) * 1000.0
        if reused_kg is not None:
            mapping = previous_dataset.mapping
            native_abox = previous_dataset.native_abox
    if reused_kg is None and can_attempt_reuse:
        t0 = perf_counter()
        reused_kg = _try_reuse_kgraph_with_existing_mapping(
            effective_data_graph=imported_data_graph,
            previous_dataset=previous_dataset,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
        )
        preprocessing_timings.kgraph_build_elapsed_ms = (perf_counter() - t0) * 1000.0
        if reused_kg is not None:
            mapping = previous_dataset.mapping
            native_abox = previous_dataset.native_abox

    if reused_kg is not None and mapping is not None:
        kg = reused_kg
    else:
        kg_source = imported_data_graph if len(imported_data_graph) > 0 else ontology_graph
        t0 = perf_counter()
        native_abox = rdflib_graph_to_native_abox(
            kg_source,
            vocab_graph=ontology_graph,
            vocab_source=ontology_graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            include_negative_helpers=include_negative_helpers,
            preprocessing_timings=preprocessing_timings,
            schema_property_terms=build_cache.schema_property_terms,
            schema_class_terms=build_cache.schema_class_terms,
            schema_datatype_terms=build_cache.schema_datatype_terms,
        )
        kg = native_abox_to_kgraph(
            native_abox,
            reflexive_props=build_cache.reflexive_props,
            transitive_prop_families=build_cache.transitive_prop_families,
            sameas_canonical_map=(
                previous_dataset.sameas_canonical_map
                if previous_dataset is not None
                else None
            ),
            different_from_pairs=build_cache.all_different_pairs,
            unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
            preprocessing_timings=preprocessing_timings,
        )
        mapping = native_abox.mapping
        preprocessing_timings.kgraph_build_elapsed_ms = (perf_counter() - t0) * 1000.0

    return ReasoningDataset(
        schema_graph=schema_graph,
        data_graph=imported_data_graph,
        ontology_graph=ontology_graph,
        kg=kg,
        mapping=mapping,
        native_abox=native_abox,
        preprocessing_plan=preprocessing_plan,
        preprocessing_timings=preprocessing_timings,
    )


@dataclass
class PositiveMaterializationTimings:
    iterations: int = 0
    initial_data_copy_elapsed_ms: float = 0.0
    initial_ontology_merge_elapsed_ms: float = 0.0
    rule_extraction_elapsed_ms: float = 0.0
    rule_index_elapsed_ms: float = 0.0
    schema_cache_elapsed_ms: float = 0.0
    preprocessing_plan_elapsed_ms: float = 0.0
    dependency_closure_elapsed_ms: float = 0.0
    sameas_state_init_elapsed_ms: float = 0.0
    data_copy_elapsed_ms: float = 0.0
    ontology_merge_elapsed_ms: float = 0.0
    hierarchy_elapsed_ms: float = 0.0
    atomic_domain_range_elapsed_ms: float = 0.0
    horn_safe_domain_range_elapsed_ms: float = 0.0
    sameas_elapsed_ms: float = 0.0
    reflexive_elapsed_ms: float = 0.0
    target_role_elapsed_ms: float = 0.0
    schema_individual_import_elapsed_ms: float = 0.0
    kgraph_build_elapsed_ms: float = 0.0
    mapping_vocab_collect_elapsed_ms: float = 0.0
    mapping_graph_scan_elapsed_ms: float = 0.0
    mapping_sort_elapsed_ms: float = 0.0
    mapping_index_elapsed_ms: float = 0.0
    kgraph_edge_bucket_elapsed_ms: float = 0.0
    kgraph_negative_helper_elapsed_ms: float = 0.0
    kgraph_literal_feature_elapsed_ms: float = 0.0
    kgraph_adjacency_elapsed_ms: float = 0.0
    dataset_build_elapsed_ms: float = 0.0
    cuda_device_init_elapsed_ms: float = 0.0
    kgraph_device_prepare_elapsed_ms: float = 0.0
    reasoner_setup_elapsed_ms: float = 0.0
    dag_compile_elapsed_ms: float = 0.0
    dag_eval_elapsed_ms: float = 0.0
    assertion_update_elapsed_ms: float = 0.0
    total_elapsed_ms: float = 0.0
    iteration_timings: List[MaterializationIterationTiming] = field(default_factory=list)
    final_dataset_timings: Optional[PreprocessingTimings] = None
    profile_tree: Optional[ProfileNode] = None

    @property
    def avg_dataset_build_elapsed_ms(self) -> float:
        if not self.iteration_timings:
            return 0.0
        return sum(t.dataset_build_elapsed_ms for t in self.iteration_timings) / len(self.iteration_timings)

    @property
    def avg_dag_compile_elapsed_ms(self) -> float:
        if not self.iteration_timings:
            return 0.0
        return sum(t.dag_compile_elapsed_ms for t in self.iteration_timings) / len(self.iteration_timings)

    @property
    def avg_dag_eval_elapsed_ms(self) -> float:
        if not self.iteration_timings:
            return 0.0
        return sum(t.dag_eval_elapsed_ms for t in self.iteration_timings) / len(self.iteration_timings)

    @property
    def avg_reasoner_setup_elapsed_ms(self) -> float:
        if not self.iteration_timings:
            return 0.0
        return sum(t.reasoner_setup_elapsed_ms for t in self.iteration_timings) / len(self.iteration_timings)

    @property
    def avg_assertion_update_elapsed_ms(self) -> float:
        if not self.iteration_timings:
            return 0.0
        return sum(t.assertion_update_elapsed_ms for t in self.iteration_timings) / len(self.iteration_timings)

    @property
    def avg_total_elapsed_ms(self) -> float:
        if not self.iteration_timings:
            return 0.0
        return sum(
            t.dataset_build_elapsed_ms
            + t.cuda_device_init_elapsed_ms
            + t.reasoner_setup_elapsed_ms
            + t.dag_compile_elapsed_ms
            + t.dag_eval_elapsed_ms
            + t.assertion_update_elapsed_ms
            for t in self.iteration_timings
        ) / len(self.iteration_timings)

    @property
    def scan_cache_build_elapsed_ms(self) -> float:
        return self.mapping_vocab_collect_elapsed_ms + self.mapping_graph_scan_elapsed_ms


@dataclass
class StratifiedMaterializationTimings:
    positive_timings: PositiveMaterializationTimings
    negative_blocker_elapsed_ms: float = 0.0
    assignment_status_elapsed_ms: float = 0.0
    conflict_policy_elapsed_ms: float = 0.0
    total_elapsed_ms: float = 0.0
    profile_tree: Optional[ProfileNode] = None


def _accumulate_preprocessing_timings(
    totals: PositiveMaterializationTimings,
    preprocessing: PreprocessingTimings,
    *,
    iteration_timing: Optional[MaterializationIterationTiming] = None,
) -> None:
    totals.data_copy_elapsed_ms += preprocessing.data_copy_elapsed_ms
    totals.ontology_merge_elapsed_ms += preprocessing.ontology_merge_elapsed_ms
    totals.hierarchy_elapsed_ms += preprocessing.hierarchy_elapsed_ms
    totals.atomic_domain_range_elapsed_ms += preprocessing.atomic_domain_range_elapsed_ms
    totals.horn_safe_domain_range_elapsed_ms += preprocessing.horn_safe_domain_range_elapsed_ms
    totals.sameas_elapsed_ms += preprocessing.sameas_elapsed_ms
    totals.reflexive_elapsed_ms += preprocessing.reflexive_elapsed_ms
    totals.target_role_elapsed_ms += preprocessing.target_role_elapsed_ms
    totals.schema_individual_import_elapsed_ms += preprocessing.schema_individual_import_elapsed_ms
    totals.kgraph_build_elapsed_ms += preprocessing.kgraph_build_elapsed_ms
    totals.mapping_vocab_collect_elapsed_ms += preprocessing.mapping_vocab_collect_elapsed_ms
    totals.mapping_graph_scan_elapsed_ms += preprocessing.mapping_graph_scan_elapsed_ms
    totals.mapping_sort_elapsed_ms += preprocessing.mapping_sort_elapsed_ms
    totals.mapping_index_elapsed_ms += preprocessing.mapping_index_elapsed_ms
    totals.kgraph_edge_bucket_elapsed_ms += preprocessing.kgraph_edge_bucket_elapsed_ms
    totals.kgraph_negative_helper_elapsed_ms += preprocessing.kgraph_negative_helper_elapsed_ms
    totals.kgraph_literal_feature_elapsed_ms += preprocessing.kgraph_literal_feature_elapsed_ms
    totals.kgraph_adjacency_elapsed_ms += preprocessing.kgraph_adjacency_elapsed_ms
    totals.dataset_build_elapsed_ms += preprocessing.dataset_build_elapsed_ms
    if iteration_timing is not None:
        iteration_timing.dataset_refresh_count += 1
        if iteration_timing.native_abox_lowering_all_native is None:
            iteration_timing.native_abox_lowering_all_native = preprocessing.used_native_abox_lowering
        else:
            iteration_timing.native_abox_lowering_all_native &= preprocessing.used_native_abox_lowering
        for reason in preprocessing.native_abox_fallback_reasons:
            if reason not in iteration_timing.native_abox_fallback_reasons:
                iteration_timing.native_abox_fallback_reasons.append(reason)
        iteration_timing.dataset_build_elapsed_ms += preprocessing.dataset_build_elapsed_ms
        iteration_timing.data_copy_elapsed_ms += preprocessing.data_copy_elapsed_ms
        iteration_timing.ontology_merge_elapsed_ms += preprocessing.ontology_merge_elapsed_ms
        iteration_timing.hierarchy_elapsed_ms += preprocessing.hierarchy_elapsed_ms
        iteration_timing.atomic_domain_range_elapsed_ms += preprocessing.atomic_domain_range_elapsed_ms
        iteration_timing.horn_safe_domain_range_elapsed_ms += preprocessing.horn_safe_domain_range_elapsed_ms
        iteration_timing.sameas_elapsed_ms += preprocessing.sameas_elapsed_ms
        iteration_timing.reflexive_elapsed_ms += preprocessing.reflexive_elapsed_ms
        iteration_timing.target_role_elapsed_ms += preprocessing.target_role_elapsed_ms
        iteration_timing.schema_individual_import_elapsed_ms += preprocessing.schema_individual_import_elapsed_ms
        iteration_timing.kgraph_build_elapsed_ms += preprocessing.kgraph_build_elapsed_ms
        iteration_timing.mapping_vocab_collect_elapsed_ms += preprocessing.mapping_vocab_collect_elapsed_ms
        iteration_timing.mapping_graph_scan_elapsed_ms += preprocessing.mapping_graph_scan_elapsed_ms
        iteration_timing.mapping_sort_elapsed_ms += preprocessing.mapping_sort_elapsed_ms
        iteration_timing.mapping_index_elapsed_ms += preprocessing.mapping_index_elapsed_ms
        iteration_timing.kgraph_edge_bucket_elapsed_ms += preprocessing.kgraph_edge_bucket_elapsed_ms
        iteration_timing.kgraph_negative_helper_elapsed_ms += preprocessing.kgraph_negative_helper_elapsed_ms
        iteration_timing.kgraph_literal_feature_elapsed_ms += preprocessing.kgraph_literal_feature_elapsed_ms
        iteration_timing.kgraph_adjacency_elapsed_ms += preprocessing.kgraph_adjacency_elapsed_ms
        iteration_timing.sameas_passes_elapsed_ms.extend(preprocessing.sameas_passes_elapsed_ms)


def _ensure_sequence(paths: str | Path | Sequence[str | Path]) -> List[str]:
    if isinstance(paths, (str, Path)):
        return [str(paths)]
    return [str(p) for p in paths]


def _finalize_rdflib_mapping(
    *,
    node_terms_set: set[Identifier],
    prop_terms_set: set[URIRef],
    class_terms_set: set[Identifier],
    datatype_terms_set: set[URIRef],
    preprocessing_timings: Optional[PreprocessingTimings] = None,
) -> RDFKGraphMapping:
    t0 = perf_counter()
    node_terms = sorted(node_terms_set, key=_term_sort_key)
    prop_terms = sorted(prop_terms_set, key=_term_sort_key)
    class_terms = sorted(class_terms_set, key=_term_sort_key)
    datatype_terms = sorted(datatype_terms_set, key=str)
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_sort_elapsed_ms += (perf_counter() - t0) * 1000.0

    t0 = perf_counter()
    mapping = RDFKGraphMapping(
        node_terms=node_terms,
        prop_terms=prop_terms,
        class_terms=class_terms,
        datatype_terms=datatype_terms,
        node_to_idx={term: idx for idx, term in enumerate(node_terms)},
        prop_to_idx={term: idx for idx, term in enumerate(prop_terms)},
        class_to_idx={term: idx for idx, term in enumerate(class_terms)},
        datatype_to_idx={term: idx for idx, term in enumerate(datatype_terms)},
    )
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_index_elapsed_ms += (perf_counter() - t0) * 1000.0
    return mapping


def _scan_graph_build_cache(
    graph: Graph,
    *,
    include_literals: bool,
    include_type_edges: bool,
    include_negative_helpers: bool = True,
    collect_edge_triples_by_pred: bool = True,
    preprocessing_timings: Optional[PreprocessingTimings] = None,
    schema_property_terms: Optional[Sequence[URIRef]] = None,
    schema_class_terms: Optional[Sequence[Identifier]] = None,
    schema_datatype_terms: Optional[Sequence[URIRef]] = None,
    vocab_source: Optional[Graph] = None,
) -> GraphBuildScanCache:
    t0 = perf_counter()
    prop_terms_set: set[URIRef] = (
        set(schema_property_terms)
        if schema_property_terms is not None
        else _collect_property_terms(vocab_source if vocab_source is not None else graph)
    )
    class_terms_set: set[Identifier] = (
        set(schema_class_terms)
        if schema_class_terms is not None
        else _collect_named_class_terms(vocab_source if vocab_source is not None else graph)
    )
    datatype_terms_set: set[URIRef] = (
        set(schema_datatype_terms)
        if schema_datatype_terms is not None
        else _collect_datatype_terms(vocab_source if vocab_source is not None else graph)
    )
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_vocab_collect_elapsed_ms += (perf_counter() - t0) * 1000.0

    node_terms_set: set[Identifier] = set()
    type_src_terms: List[Identifier] = []
    type_class_terms: List[Identifier] = []
    type_edge_src_terms: List[Identifier] = []
    type_edge_dst_terms: List[Identifier] = []
    edge_src_terms: List[Identifier] = []
    edge_prop_terms: List[URIRef] = []
    edge_dst_terms: List[Identifier] = []
    edge_triples_by_pred: Optional[Dict[URIRef, List[Tuple[Identifier, Identifier]]]] = (
        defaultdict(list) if collect_edge_triples_by_pred else None
    )

    t0 = perf_counter()
    node_terms_add = node_terms_set.add
    class_terms_add = class_terms_set.add
    prop_terms_add = prop_terms_set.add
    datatype_terms_add = datatype_terms_set.add
    type_src_append = type_src_terms.append
    type_class_append = type_class_terms.append
    type_edge_src_append = type_edge_src_terms.append
    type_edge_dst_append = type_edge_dst_terms.append
    edge_src_append = edge_src_terms.append
    edge_prop_append = edge_prop_terms.append
    edge_dst_append = edge_dst_terms.append
    edge_triples_by_pred_local = edge_triples_by_pred
    include_type_edges_local = include_type_edges
    include_literals_local = include_literals
    rdf_type = RDF.type
    literal_type = Literal
    uri_ref_type = URIRef
    for subj, pred, obj in graph:
        node_terms_add(subj)

        if pred == rdf_type:
            class_terms_add(obj)
            type_src_append(subj)
            type_class_append(obj)
            if include_type_edges_local and not isinstance(obj, literal_type):
                node_terms_add(obj)
                prop_terms_add(pred)
                type_edge_src_append(subj)
                type_edge_dst_append(obj)
            continue

        prop_terms_add(pred)
        if isinstance(obj, literal_type):
            if include_literals_local:
                node_terms_add(obj)
                if obj.language is not None:
                    datatype_terms_add(RDF.langString)
                elif isinstance(obj.datatype, uri_ref_type):
                    datatype_terms_add(obj.datatype)
                edge_src_append(subj)
                edge_prop_append(pred)
                edge_dst_append(obj)
                if edge_triples_by_pred_local is not None:
                    edge_triples_by_pred_local[pred].append((subj, obj))
            continue

        node_terms_add(obj)
        edge_src_append(subj)
        edge_prop_append(pred)
        edge_dst_append(obj)
        if edge_triples_by_pred_local is not None:
            edge_triples_by_pred_local[pred].append((subj, obj))

    negative_helper_edges = (
        _collect_negative_property_assertion_edges(
            graph,
            include_literals=include_literals,
        )
        if include_negative_helpers
        else []
    )
    for helper_prop, subj, obj in negative_helper_edges:
        prop_terms_set.add(helper_prop)
        node_terms_set.add(subj)
        node_terms_set.add(obj)
        if isinstance(obj, Literal) and isinstance(obj.datatype, URIRef):
            datatype_terms_set.add(obj.datatype)
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_graph_scan_elapsed_ms += (perf_counter() - t0) * 1000.0

    return GraphBuildScanCache(
        node_terms_set=node_terms_set,
        prop_terms_set=prop_terms_set,
        class_terms_set=class_terms_set,
        datatype_terms_set=datatype_terms_set,
        type_src_terms=type_src_terms,
        type_class_terms=type_class_terms,
        type_edge_src_terms=type_edge_src_terms,
        type_edge_dst_terms=type_edge_dst_terms,
        edge_src_terms=edge_src_terms,
        edge_prop_terms=edge_prop_terms,
        edge_dst_terms=edge_dst_terms,
        edge_triples_by_pred=edge_triples_by_pred,
        negative_helper_edges=negative_helper_edges,
    )


def _extend_graph_build_scan_cache(
    scan_cache: GraphBuildScanCache,
    added_triples: Sequence[Tuple[Identifier, Identifier, Identifier]],
    *,
    include_literals: bool,
    include_type_edges: bool,
) -> None:
    node_terms_add = scan_cache.node_terms_set.add
    class_terms_add = scan_cache.class_terms_set.add
    prop_terms_add = scan_cache.prop_terms_set.add
    datatype_terms_add = scan_cache.datatype_terms_set.add
    type_src_append = scan_cache.type_src_terms.append
    type_class_append = scan_cache.type_class_terms.append
    type_edge_src_append = scan_cache.type_edge_src_terms.append
    type_edge_dst_append = scan_cache.type_edge_dst_terms.append
    edge_src_append = scan_cache.edge_src_terms.append
    edge_prop_append = scan_cache.edge_prop_terms.append
    edge_dst_append = scan_cache.edge_dst_terms.append
    edge_triples_by_pred_local = scan_cache.edge_triples_by_pred
    include_type_edges_local = include_type_edges
    include_literals_local = include_literals
    rdf_type = RDF.type
    literal_type = Literal
    uri_ref_type = URIRef
    for subj, pred, obj in added_triples:
        node_terms_add(subj)

        if pred == rdf_type:
            class_terms_add(obj)
            type_src_append(subj)
            type_class_append(obj)
            if include_type_edges_local and not isinstance(obj, literal_type):
                node_terms_add(obj)
                prop_terms_add(rdf_type)
                type_edge_src_append(subj)
                type_edge_dst_append(obj)
            continue

        if not isinstance(pred, uri_ref_type):
            continue
        prop_terms_add(pred)
        if isinstance(obj, literal_type):
            if include_literals_local:
                node_terms_add(obj)
                if isinstance(obj.datatype, uri_ref_type):
                    datatype_terms_add(obj.datatype)
                edge_src_append(subj)
                edge_prop_append(pred)
                edge_dst_append(obj)
                if edge_triples_by_pred_local is not None:
                    edge_triples_by_pred_local[pred].append((subj, obj))
            continue

        node_terms_add(obj)
        edge_src_append(subj)
        edge_prop_append(pred)
        edge_dst_append(obj)
        if edge_triples_by_pred_local is not None:
            edge_triples_by_pred_local[pred].append((subj, obj))


def _collect_schema_individual_index(
    schema_graph: Graph,
) -> Tuple[frozenset[Identifier], Dict[Identifier, Tuple[Tuple[Identifier, Identifier, Identifier], ...]]]:
    schema_individual_terms: set[Identifier] = set()
    for subj, _pred, _obj in schema_graph.triples((None, RDF.type, OWL.NamedIndividual)):
        schema_individual_terms.add(subj)

    union_find = _UnionFind()
    for term in schema_individual_terms:
        union_find.add(term)
    for subj, _pred, obj in schema_graph.triples((None, OWL.sameAs, None)):
        if subj in schema_individual_terms and obj in schema_individual_terms:
            union_find.union(subj, obj)
    alias_groups = union_find.groups()
    alias_members_by_term: Dict[Identifier, Tuple[Identifier, ...]] = {}
    for _root, members in alias_groups.items():
        frozen_members = tuple(members)
        for member in members:
            alias_members_by_term[member] = frozen_members

    triples_by_subject: Dict[Identifier, List[Tuple[Identifier, Identifier, Identifier]]] = defaultdict(list)
    for subj, pred, obj in schema_graph:
        if subj in schema_individual_terms:
            triples_by_subject[subj].append((subj, pred, obj))

    frozen_triples: Dict[Identifier, Tuple[Tuple[Identifier, Identifier, Identifier], ...]] = {}
    for subj in sorted(schema_individual_terms, key=_term_sort_key):
        expanded: List[Tuple[Identifier, Identifier, Identifier]] = []
        seen: set[Tuple[Identifier, Identifier, Identifier]] = set()
        for alias_member in alias_members_by_term.get(subj, (subj,)):
            for _alias_subj, pred, obj in triples_by_subject.get(alias_member, ()):
                rewritten = (subj, pred, obj)
                if rewritten in seen:
                    continue
                seen.add(rewritten)
                expanded.append(rewritten)
        if expanded:
            frozen_triples[subj] = tuple(expanded)
    return frozenset(schema_individual_terms), frozen_triples


def _import_referenced_schema_individual_closure(
    data_graph: Graph,
    *,
    schema_individual_terms: frozenset[Identifier],
    schema_individual_triples_by_subject: Dict[Identifier, Tuple[Tuple[Identifier, Identifier, Identifier], ...]],
    candidate_terms: Optional[set[Identifier]] = None,
) -> Tuple[Graph, Tuple[Tuple[Identifier, Identifier, Identifier], ...]]:
    if not schema_individual_terms:
        return data_graph, ()

    seeds: set[Identifier] = set()
    if candidate_terms is not None:
        seeds.update(term for term in candidate_terms if term in schema_individual_terms)
    else:
        for subj, _pred, obj in data_graph:
            if subj in schema_individual_terms:
                seeds.add(subj)
            if obj in schema_individual_terms:
                seeds.add(obj)
    if not seeds:
        return data_graph, ()

    imported_subjects: set[Identifier] = set()
    imported_triples: List[Tuple[Identifier, Identifier, Identifier]] = []
    queue: deque[Identifier] = deque(sorted(seeds, key=_term_sort_key))

    while queue:
        term = queue.popleft()
        if term in imported_subjects:
            continue
        imported_subjects.add(term)
        for triple in schema_individual_triples_by_subject.get(term, ()):
            imported_triples.append(triple)
            obj = triple[2]
            if obj in schema_individual_terms and obj not in imported_subjects:
                queue.append(obj)

    if not imported_triples:
        return data_graph, ()

    # Schema individuals are allowed to be punned, so their raw subject rows
    # can include class/property syntax.  The imported overlay is an ABox
    # overlay, not a copy of that TBox syntax.
    schema_predicates = {RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.equivalentClass, OWL.equivalentProperty, OWL.disjointWith, OWL.propertyDisjointWith, OWL.inverseOf, OWL.propertyChainAxiom, OWL.intersectionOf, OWL.unionOf, OWL.complementOf, OWL.oneOf, OWL.onProperty, OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue, OWL.onClass, OWL.onDataRange, OWL.minCardinality, OWL.maxCardinality, OWL.cardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.qualifiedCardinality, OWL.hasSelf, OWL.hasKey, OWL.members, OWL.distinctMembers, RDF.first, RDF.rest, OWL.sourceIndividual, OWL.assertionProperty, OWL.targetIndividual, OWL.targetValue}
    declaration_types = {OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property, OWL.Restriction, OWL.NamedIndividual, OWL.AllDifferent, OWL.AllDisjointClasses, OWL.AllDisjointProperties, OWL.NegativePropertyAssertion}
    imported_triples = [
        triple for triple in imported_triples
        if triple[1] not in schema_predicates
        and not (triple[1] == RDF.type and triple[2] in declaration_types)
    ]
    if not imported_triples:
        return data_graph, ()
    overlay_graph = Graph()
    for triple in imported_triples:
        overlay_graph.add(triple)
    return aggregate_rdflib_graphs((data_graph, overlay_graph)), tuple(imported_triples)


def _rdflib_abox_assertion_graph(graph: Graph) -> Graph:
    """Drop schema syntax/declarations before the rdflib KGraph handoff."""
    schema_predicates = {RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.equivalentClass, OWL.equivalentProperty, OWL.disjointWith, OWL.propertyDisjointWith, OWL.inverseOf, OWL.propertyChainAxiom, OWL.intersectionOf, OWL.unionOf, OWL.complementOf, OWL.oneOf, OWL.onProperty, OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue, OWL.onClass, OWL.onDataRange, OWL.minCardinality, OWL.maxCardinality, OWL.cardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.qualifiedCardinality, OWL.hasSelf, OWL.hasKey, OWL.members, OWL.distinctMembers, RDF.first, RDF.rest, OWL.sourceIndividual, OWL.assertionProperty, OWL.targetIndividual, OWL.targetValue}
    declaration_types = {OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property, OWL.Restriction, OWL.NamedIndividual, OWL.AllDifferent, OWL.AllDisjointClasses, OWL.AllDisjointProperties, OWL.NegativePropertyAssertion}
    filtered = Graph()
    for subj, pred, obj in graph:
        if pred in schema_predicates or (pred == RDF.type and obj in declaration_types):
            continue
        filtered.add((subj, pred, obj))
    return filtered


def build_reasoning_build_cache(schema_graph: Graph) -> ReasoningBuildCache:
    schema_property_terms = frozenset(_collect_property_terms(schema_graph))
    schema_class_terms = frozenset(
        _collect_named_class_terms(schema_graph)
        | _collect_supported_anonymous_class_helper_terms(schema_graph)
    )
    schema_datatype_terms = frozenset(_collect_datatype_terms(schema_graph))
    subproperty_supers = _compute_transitive_super_map(schema_graph, RDFS.subPropertyOf)
    property_axioms = collect_property_expression_axioms(schema_graph)
    atomic_domain_consequents, atomic_range_consequents = _collect_atomic_property_consequents(
        schema_graph,
        property_axioms=property_axioms,
    )
    atomic_domain_range_predicates = tuple(
        sorted(
            set(atomic_domain_consequents.keys()) | set(atomic_range_consequents.keys()),
            key=str,
        )
    )
    horn_domain_consequents, horn_range_consequents = _collect_horn_safe_property_consequents(
        schema_graph,
        property_axioms=property_axioms,
    )
    horn_domain_range_predicates = tuple(
        sorted(
            set(horn_domain_consequents.keys()) | set(horn_range_consequents.keys()),
            key=str,
        )
    )
    horn_safe_named_axiom_consequents = _collect_horn_safe_named_class_axiom_consequents(schema_graph)
    preprocessing_class_supers = _compute_transitive_super_map_from_direct(
        {
            antecedent: set(consequents)
            for antecedent, consequents in horn_safe_named_axiom_consequents.items()
        }
    )
    singleton_nominals = _collect_singleton_nominal_axiom_consequents(schema_graph)
    has_key_axioms = _collect_has_key_axioms(schema_graph)
    transitive_prop_families = _build_transitive_property_families(
        subproperty_supers,
        _collect_transitive_properties(schema_graph),
    )
    reflexive_props = tuple(
        sorted(
            {
                prop
                for prop, _pred, _obj in schema_graph.triples((None, RDF.type, OWL.ReflexiveProperty))
                if isinstance(prop, URIRef)
            },
            key=str,
        )
    )
    all_different_pairs = tuple(_collect_all_different_pairs(schema_graph))
    schema_individual_terms, schema_individual_triples_by_subject = _collect_schema_individual_index(schema_graph)
    return ReasoningBuildCache(
        subproperty_supers=subproperty_supers,
        property_axioms=property_axioms,
        atomic_domain_consequents=atomic_domain_consequents,
        atomic_range_consequents=atomic_range_consequents,
        atomic_domain_range_predicates=atomic_domain_range_predicates,
        horn_domain_consequents=horn_domain_consequents,
        horn_range_consequents=horn_range_consequents,
        horn_domain_range_predicates=horn_domain_range_predicates,
        horn_safe_named_axiom_consequents=horn_safe_named_axiom_consequents,
        preprocessing_class_supers=preprocessing_class_supers,
        singleton_nominals=singleton_nominals,
        has_key_axioms=has_key_axioms,
        reflexive_props=reflexive_props,
        all_different_pairs=all_different_pairs,
        schema_property_terms=schema_property_terms,
        schema_class_terms=schema_class_terms,
        schema_datatype_terms=schema_datatype_terms,
        transitive_prop_families=transitive_prop_families,
        schema_individual_terms=schema_individual_terms,
        schema_individual_triples_by_subject=schema_individual_triples_by_subject,
        schema_native_abox=getattr(schema_graph, "_fastkg_native_abox", None),
    )


def build_native_reasoning_build_cache(
    store,
    *,
    schema_file_ids: Sequence[int],
    schema_maps,
) -> ReasoningBuildCache:
    """Build the compatibility-shaped cache from native schema IDs.

    This deliberately exposes only the fields that the native positive path
    can consume.  The reader cache remains the fallback for unsupported
    schemas, where its richer expression/property metadata is still needed.
    """
    mapping = store.abox.mapping
    class_term = lambda idx: mapping.class_terms[int(idx)]
    prop_term = lambda idx: mapping.prop_terms[int(idx)]
    # The parsed class vocabulary contains asserted ``rdf:type`` objects, but
    # a reader-fallback DAG may also reference a named class that occurs only
    # in schema syntax (for example ``rdfs:Literal`` as a range).  Collect
    # just those structural references; importing every node URI would turn
    # ordinary ABox individuals into empty score columns.
    schema_class_values = set(mapping.class_terms)
    # ``rdfs:Literal`` can be implicit in an RDF parser's literal metadata
    # rather than present as a concrete fastkg node, yet the reference rule
    # compiler may emit it for a datatype range.
    schema_class_values.add(RDFS.Literal)
    class_expression_predicates = {
        mapping.prop_to_idx.get(RDFS.subClassOf),
        mapping.prop_to_idx.get(OWL.equivalentClass),
        mapping.prop_to_idx.get(RDFS.domain),
        mapping.prop_to_idx.get(RDFS.range),
    }
    for src, prop, dst in store.native_schema_view().edge_rows(schema_file_ids):
        if int(prop) not in class_expression_predicates:
            continue
        for node_id in (src, dst):
            term = mapping.node_terms[int(node_id)]
            if isinstance(term, URIRef):
                schema_class_values.add(term)
    schema_classes = frozenset(schema_class_values)
    schema_properties = frozenset(mapping.prop_terms)
    class_supers = {
        class_term(child): {class_term(parent) for parent in parents}
        for child, parents in schema_maps.class_supers.items()
    }
    property_supers = {
        prop_term(child): {prop_term(parent) for parent in parents}
        for child, parents in schema_maps.property_supers.items()
    }
    return ReasoningBuildCache(
        subproperty_supers=property_supers,
        property_axioms={},
        atomic_domain_consequents={
            prop_term(prop): tuple(class_term(cls) for cls in classes)
            for prop, classes in schema_maps.atomic_domains.items()
        },
        atomic_range_consequents={
            prop_term(prop): tuple(class_term(cls) for cls in classes)
            for prop, classes in schema_maps.atomic_ranges.items()
        },
        atomic_domain_range_predicates=tuple(
            sorted(
                {prop_term(prop) for prop in schema_maps.atomic_domains | schema_maps.atomic_ranges},
                key=str,
            )
        ),
        horn_domain_consequents={},
        horn_range_consequents={},
        horn_domain_range_predicates=(),
        horn_safe_named_axiom_consequents=class_supers,
        preprocessing_class_supers=class_supers,
        singleton_nominals={class_term(cls): mapping.node_terms[node] for cls, node in schema_maps.singleton_nominals.items()},
        has_key_axioms={
            class_term(cls): tuple(prop_term(prop) for prop in props)
            for cls, props in schema_maps.has_key_axioms.items()
        },
        reflexive_props=tuple(prop_term(prop) for prop in schema_maps.reflexive_properties),
        all_different_pairs=tuple(
            (mapping.node_terms[left], mapping.node_terms[right])
            for left, right in schema_maps.all_different_pairs
        ),
        schema_property_terms=schema_properties,
        schema_class_terms=schema_classes,
        schema_datatype_terms=frozenset(mapping.datatype_terms),
        transitive_prop_families={},
        schema_individual_terms=frozenset(),
        schema_individual_triples_by_subject={},
        schema_native_abox=store.abox,
    )


def build_native_ontology_compile_context(store, *, schema_maps) -> OntologyCompileContext:
    """Create the minimal native-backed compile context for positive DAGs."""
    mapping = store.abox.mapping
    class_term = lambda idx: mapping.class_terms[int(idx)]
    prop_term = lambda idx: mapping.prop_terms[int(idx)]
    named_classes = [term for term in mapping.class_terms if isinstance(term, URIRef)]
    dependency_analysis = NamedClassDependencyAnalysis(
        named_classes=named_classes,
        equivalence_members={},
        canonical_map={term: term for term in named_classes},
        direct_dependencies={},
        cycle_components=[],
        cycle_component_by_class={},
        reaches_cycle_by_class={},
    )
    return OntologyCompileContext(
        dependency_analysis=dependency_analysis,
        direct_subs={},
        transitive_subproperty_closure={
            prop_term(child): tuple(prop_term(parent) for parent in parents)
            for child, parents in schema_maps.property_supers.items()
        },
        inverse_props={
            prop_term(prop): {prop_term(inverse) for inverse in inverses}
            for prop, inverses in schema_maps.inverses.items()
        },
        chains_by_conclusion={
            prop_term(prop): [tuple(prop_term(member) for member in chain) for chain in chains]
            for prop, chains in schema_maps.property_chains.items()
        },
        transitive_props={prop_term(prop) for prop in schema_maps.transitive_properties},
        functional_props=set(),
        sameas_equivalence_map={},
        property_axioms={},
        subclass_supers={
            class_term(child): {class_term(parent) for parent in parents}
            for child, parents in schema_maps.class_supers.items()
        },
    )


def _normalize_policy(explicit_flag: Optional[bool], policy: str, *, default: str) -> str:
    if explicit_flag is True:
        return "on"
    if explicit_flag is False:
        return "off"
    normalized = (policy or default).lower()
    if normalized not in {"auto", "on", "off"}:
        raise ValueError(f"Unsupported preprocessing policy: {policy}")
    return normalized


def _has_any_triple(graph: Graph, predicate: URIRef, obj: Optional[Identifier] = None) -> bool:
    return any(True for _ in graph.triples((None, predicate, obj)))


def _has_negative_constructs(graph: Graph) -> bool:
    return _has_any_triple(graph, OWL.disjointWith) or _has_any_triple(graph, OWL.complementOf)


def _has_hierarchy_axioms(graph: Graph) -> bool:
    return _has_any_triple(graph, RDFS.subClassOf) or _has_any_triple(graph, RDFS.subPropertyOf)


def _has_domain_or_range_axioms(graph: Graph) -> bool:
    return _has_any_triple(graph, RDFS.domain) or _has_any_triple(graph, RDFS.range)


def _has_role_axioms(graph: Graph) -> bool:
    return (
        _has_any_triple(graph, RDFS.subPropertyOf)
        or _has_any_triple(graph, OWL.inverseOf)
        or _has_any_triple(graph, OWL.propertyChainAxiom)
        or _has_any_triple(graph, RDF.type, OWL.TransitiveProperty)
        or _has_any_triple(graph, RDF.type, OWL.ReflexiveProperty)
    )


def _rdf_list_length(graph: Graph, head: Identifier) -> int:
    if not isinstance(head, BNode):
        return 0
    return sum(1 for _ in Collection(graph, head))


def _has_singleton_nominal_axioms(graph: Graph) -> bool:
    return any(
        _rdf_list_length(graph, head) == 1
        for head in graph.objects(None, OWL.oneOf)
    )


def _has_sameas_constructs(graph: Graph) -> bool:
    return (
        _has_any_triple(graph, OWL.sameAs)
        or _has_any_triple(graph, OWL.differentFrom)
        or _has_any_triple(graph, RDF.type, OWL.AllDifferent)
        or _has_singleton_nominal_axioms(graph)
    )


def _has_haskey_constructs(graph: Graph) -> bool:
    return _has_any_triple(graph, OWL.hasKey)


def _has_reflexive_property_axioms(graph: Graph) -> bool:
    return _has_any_triple(graph, RDF.type, OWL.ReflexiveProperty)


def plan_reasoning_preprocessing(
    ontology_graph: Graph,
    *,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    materialize_hierarchy: Optional[bool] = None,
    materialize_hierarchy_policy: str = "auto",
    materialize_atomic_domain_range: Optional[bool] = None,
    materialize_atomic_domain_range_policy: str = "off",
    materialize_horn_safe_domain_range: Optional[bool] = None,
    materialize_horn_safe_domain_range_policy: str = "auto",
    materialize_sameas: Optional[bool] = None,
    materialize_sameas_policy: str = "auto",
    materialize_haskey_equality: Optional[bool] = None,
    materialize_haskey_equality_policy: str = "off",
    materialize_reflexive_properties: Optional[bool] = None,
    materialize_reflexive_properties_policy: str = "auto",
    materialize_target_roles: Optional[bool] = None,
    materialize_target_roles_policy: str = "auto",
    augment_property_domain_range: Optional[bool] = None,
    augment_property_domain_range_policy: str = "auto",
) -> PreprocessingPlan:
    has_hierarchy = _has_hierarchy_axioms(ontology_graph)
    has_domain_range = _has_domain_or_range_axioms(ontology_graph)
    has_negative = _has_negative_constructs(ontology_graph)
    has_sameas_constructs = _has_sameas_constructs(ontology_graph)
    has_haskey = _has_haskey_constructs(ontology_graph)
    has_reflexive_properties = _has_reflexive_property_axioms(ontology_graph)
    has_role_axioms = _has_role_axioms(ontology_graph)
    has_targets = bool(target_classes)

    hierarchy_policy = _normalize_policy(materialize_hierarchy, materialize_hierarchy_policy, default="auto")
    atomic_domain_range_policy = _normalize_policy(
        materialize_atomic_domain_range,
        materialize_atomic_domain_range_policy,
        default="off",
    )
    horn_domain_range_policy = _normalize_policy(
        materialize_horn_safe_domain_range,
        materialize_horn_safe_domain_range_policy,
        default="auto",
    )
    sameas_policy = _normalize_policy(
        materialize_sameas,
        materialize_sameas_policy,
        default="auto",
    )
    haskey_policy = _normalize_policy(
        materialize_haskey_equality,
        materialize_haskey_equality_policy,
        default="off",
    )
    reflexive_policy = _normalize_policy(
        materialize_reflexive_properties,
        materialize_reflexive_properties_policy,
        default="auto",
    )
    target_roles_policy = _normalize_policy(
        materialize_target_roles,
        materialize_target_roles_policy,
        default="auto",
    )
    augment_domain_range_policy = _normalize_policy(
        augment_property_domain_range,
        augment_property_domain_range_policy,
        default="auto",
    )

    if hierarchy_policy == "on":
        hierarchy_decision = PreprocessingPassDecision(
            name="materialize_hierarchy",
            policy=hierarchy_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif hierarchy_policy == "off":
        hierarchy_decision = PreprocessingPassDecision(
            name="materialize_hierarchy",
            policy=hierarchy_policy,
            enabled=False,
            reason="explicitly disabled",
        )
    else:
        hierarchy_decision = PreprocessingPassDecision(
            name="materialize_hierarchy",
            policy=hierarchy_policy,
            enabled=has_hierarchy,
            reason=(
                "auto: hierarchy axioms detected"
                if has_hierarchy
                else "auto: no subclass/subproperty axioms detected"
            ),
        )

    if horn_domain_range_policy == "on":
        horn_domain_range_decision = PreprocessingPassDecision(
            name="materialize_horn_safe_domain_range",
            policy=horn_domain_range_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif horn_domain_range_policy == "off":
        horn_domain_range_decision = PreprocessingPassDecision(
            name="materialize_horn_safe_domain_range",
            policy=horn_domain_range_policy,
            enabled=False,
            reason="explicitly disabled",
        )
    else:
        enable_horn_domain_range = has_domain_range
        reason = "auto: no domain/range axioms detected"
        if enable_horn_domain_range:
            if has_negative:
                reason = "auto: domain/range axioms plus negative constraints detected"
            else:
                reason = "auto: domain/range axioms detected"
        horn_domain_range_decision = PreprocessingPassDecision(
            name="materialize_horn_safe_domain_range",
            policy=horn_domain_range_policy,
            enabled=enable_horn_domain_range,
            reason=reason,
        )

    if horn_domain_range_decision.enabled:
        atomic_domain_range_decision = PreprocessingPassDecision(
            name="materialize_atomic_domain_range",
            policy=atomic_domain_range_policy,
            enabled=False,
            reason="suppressed because Horn-safe domain/range materialization is enabled",
        )
    elif atomic_domain_range_policy == "on":
        atomic_domain_range_decision = PreprocessingPassDecision(
            name="materialize_atomic_domain_range",
            policy=atomic_domain_range_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif atomic_domain_range_policy == "off":
        atomic_domain_range_decision = PreprocessingPassDecision(
            name="materialize_atomic_domain_range",
            policy=atomic_domain_range_policy,
            enabled=False,
            reason="explicitly disabled",
        )
    else:
        atomic_domain_range_decision = PreprocessingPassDecision(
            name="materialize_atomic_domain_range",
            policy=atomic_domain_range_policy,
            enabled=False,
            reason="auto: prefer Horn-safe domain/range materialization when domain/range axioms are present",
        )

    if sameas_policy == "on":
        sameas_decision = PreprocessingPassDecision(
            name="materialize_sameas",
            policy=sameas_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif sameas_policy == "off":
        sameas_decision = PreprocessingPassDecision(
            name="materialize_sameas",
            policy=sameas_policy,
            enabled=False,
            reason="explicitly disabled",
        )
    else:
        sameas_decision = PreprocessingPassDecision(
            name="materialize_sameas",
            policy=sameas_policy,
            enabled=has_sameas_constructs,
            reason=(
                "auto: sameAs-style constructs detected (sameAs, nominals, or differentFrom)"
                if has_sameas_constructs
                else "auto: no explicit sameAs-style constructs detected"
            ),
        )

    if not sameas_decision.enabled:
        haskey_decision = PreprocessingPassDecision(
            name="materialize_haskey_equality",
            policy=haskey_policy,
            enabled=False,
            reason="suppressed because sameAs materialization is off",
        )
    elif haskey_policy == "on":
        haskey_decision = PreprocessingPassDecision(
            name="materialize_haskey_equality",
            policy=haskey_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif haskey_policy == "off":
        haskey_decision = PreprocessingPassDecision(
            name="materialize_haskey_equality",
            policy=haskey_policy,
            enabled=False,
            reason="explicitly disabled or EL-friendly default",
        )
    else:
        haskey_decision = PreprocessingPassDecision(
            name="materialize_haskey_equality",
            policy=haskey_policy,
            enabled=has_haskey,
            reason=(
                "auto: hasKey axioms detected"
                if has_haskey
                else "auto: no hasKey axioms detected"
            ),
        )

    if reflexive_policy == "on":
        reflexive_decision = PreprocessingPassDecision(
            name="materialize_reflexive_properties",
            policy=reflexive_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif reflexive_policy == "off":
        reflexive_decision = PreprocessingPassDecision(
            name="materialize_reflexive_properties",
            policy=reflexive_policy,
            enabled=False,
            reason="explicitly disabled",
        )
    else:
        reflexive_decision = PreprocessingPassDecision(
            name="materialize_reflexive_properties",
            policy=reflexive_policy,
            enabled=has_reflexive_properties,
            reason=(
                "auto: reflexive object property axioms detected"
                if has_reflexive_properties
                else "auto: no reflexive object property axioms detected"
            ),
        )

    if target_roles_policy == "on":
        target_roles_decision = PreprocessingPassDecision(
            name="materialize_target_roles",
            policy=target_roles_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif target_roles_policy == "off":
        target_roles_decision = PreprocessingPassDecision(
            name="materialize_target_roles",
            policy=target_roles_policy,
            enabled=False,
            reason="explicitly disabled",
        )
    else:
        enabled = bool(has_targets and has_role_axioms)
        if not has_targets:
            reason = "auto: no target classes supplied"
        elif has_role_axioms:
            reason = "auto: relevant role axioms may affect target queries"
        else:
            reason = "auto: no role axioms detected"
        target_roles_decision = PreprocessingPassDecision(
            name="materialize_target_roles",
            policy=target_roles_policy,
            enabled=enabled,
            reason=reason,
        )

    if augment_domain_range_policy == "on":
        augment_domain_range_decision = PreprocessingPassDecision(
            name="augment_property_domain_range",
            policy=augment_domain_range_policy,
            enabled=True,
            reason="explicitly enabled",
        )
    elif augment_domain_range_policy == "off":
        augment_domain_range_decision = PreprocessingPassDecision(
            name="augment_property_domain_range",
            policy=augment_domain_range_policy,
            enabled=False,
            reason="explicitly disabled",
        )
    else:
        enabled = has_domain_range and has_targets
        if not has_targets:
            reason = "auto: no target classes supplied"
        elif has_domain_range:
            reason = "auto: domain/range axioms detected"
        else:
            reason = "auto: no domain/range axioms detected"
        augment_domain_range_decision = PreprocessingPassDecision(
            name="augment_property_domain_range",
            policy=augment_domain_range_policy,
            enabled=enabled,
            reason=reason,
        )

    return PreprocessingPlan(
        materialize_hierarchy=hierarchy_decision,
        materialize_atomic_domain_range=atomic_domain_range_decision,
        materialize_horn_safe_domain_range=horn_domain_range_decision,
        materialize_sameas=sameas_decision,
        materialize_haskey_equality=haskey_decision,
        materialize_reflexive_properties=reflexive_decision,
        materialize_target_roles=target_roles_decision,
        augment_property_domain_range=augment_domain_range_decision,
    )


def describe_preprocessing_plan(plan: Optional[PreprocessingPlan]) -> str:
    if plan is None:
        return "Preprocessing plan: (none)"

    decisions = [
        plan.materialize_hierarchy,
        plan.materialize_atomic_domain_range,
        plan.materialize_horn_safe_domain_range,
        plan.materialize_sameas,
        plan.materialize_haskey_equality,
        plan.materialize_reflexive_properties,
        plan.materialize_target_roles,
        plan.augment_property_domain_range,
    ]
    lines = ["Preprocessing plan:"]
    for decision in decisions:
        lines.append(
            f"  - {decision.name}: {'on' if decision.enabled else 'off'} "
            f"(policy={decision.policy}; {decision.reason})"
        )
    return "\n".join(lines)


def _term_sort_key(term: Identifier) -> Tuple[str, str]:
    if isinstance(term, URIRef):
        return ("U", str(term))
    if isinstance(term, BNode):
        return ("B", str(term))
    if isinstance(term, Literal):
        datatype = "" if term.datatype is None else str(term.datatype)
        language = "" if term.language is None else str(term.language)
        return ("L", f"{term}|{datatype}|{language}")
    return ("Z", str(term))


_NUMERIC_XSD_TYPES: set[URIRef] = {
    XSD.integer,
    XSD.int,
    XSD.long,
    XSD.short,
    XSD.byte,
    XSD.nonNegativeInteger,
    XSD.nonPositiveInteger,
    XSD.positiveInteger,
    XSD.negativeInteger,
    XSD.unsignedLong,
    XSD.unsignedInt,
    XSD.unsignedShort,
    XSD.unsignedByte,
    XSD.decimal,
    XSD.float,
    XSD.double,
}


def _is_datatype_term(term: Identifier) -> bool:
    if not isinstance(term, URIRef):
        return False
    if str(term).startswith(str(XSD)):
        return True
    return False


def _literal_to_float(value: Identifier | None) -> Optional[float]:
    if not isinstance(value, Literal):
        return None
    try:
        return float(value.toPython())
    except (TypeError, ValueError):
        return None


def _literal_to_bool(value: Identifier | None) -> Optional[bool]:
    if not isinstance(value, Literal):
        return None
    try:
        python_value = value.toPython()
    except Exception:
        return None
    if isinstance(python_value, bool):
        return python_value
    rendered = str(python_value).strip().lower()
    if rendered in {"true", "1"}:
        return True
    if rendered in {"false", "0"}:
        return False
    return None


def guess_rdf_format(path: str | Path) -> Optional[str]:
    """
    Guess an rdflib parser format from the file extension.

    Returns None when rdflib should infer it.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".ttl":
        return "turtle"
    if suffix == ".nt":
        return "nt"
    if suffix in {".owl", ".rdf", ".xml"}:
        return "xml"
    if suffix == ".n3":
        return "n3"
    if suffix == ".jsonld":
        return "json-ld"
    if suffix == ".trig":
        return "trig"
    return None


def canonicalize_rdf_literals(graph: Graph) -> Graph:
    """Canonicalize literals to TensorKG's RDF 1.1 term identity.

    Plain strings and explicit ``xsd:string`` values deliberately become the
    same term.  Language tags are normalized to lowercase; rdflib represents
    their datatype implicitly as ``rdf:langString``.
    """
    normalized = Graph()
    changed = False
    for subj, pred, obj in graph:
        normalized_terms: list[Identifier] = []
        for term in (subj, pred, obj):
            if isinstance(term, Literal) and term.language is not None:
                normalized_terms.append(Literal(str(term), lang=term.language.lower()))
                changed = changed or term.language != term.language.lower()
            elif isinstance(term, Literal) and term.datatype is None:
                normalized_terms.append(Literal(str(term), datatype=XSD.string))
                # rdflib may consider this equal to the original term; this is
                # a structural normalization decision, not an equality check.
                changed = True
            else:
                normalized_terms.append(term)
        normalized_triple = tuple(normalized_terms)
        normalized.add(normalized_triple)
    return normalized if changed else graph


def load_rdflib_graph(
    paths: str | Path | Sequence[str | Path],
    formats: Optional[Sequence[Optional[str]]] = None,
    *,
    cache_mode: str = "off",
    cache_dir: Optional[str | Path] = None,
) -> Graph:
    """
    Load one or more RDF files into a single rdflib.Graph.
    """
    path_list = _ensure_sequence(paths)
    if formats is not None and len(formats) != len(path_list):
        raise ValueError("formats must match the number of input paths.")

    normalized_cache_mode = str(cache_mode).strip().lower()
    if normalized_cache_mode not in {"off", "on", "refresh"}:
        raise ValueError("cache_mode must be one of: off, on, refresh.")

    effective_formats = [
        (None if formats is None else formats[i]) or guess_rdf_format(path)
        for i, path in enumerate(path_list)
    ]
    if normalized_cache_mode != "off":
        cache_root = Path(cache_dir) if cache_dir is not None else Path(".cache") / "rdflib_graphs"
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "rdflib_graph_cache_version": 1,
            "inputs": [
                {
                    "path": str(Path(path).resolve()),
                    "size": Path(path).stat().st_size,
                    "mtime_ns": Path(path).stat().st_mtime_ns,
                    "format": fmt,
                }
                for path, fmt in zip(path_list, effective_formats)
            ],
        }
        cache_key = hashlib.sha256(
            json.dumps(cache_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cache_path = cache_root / f"{cache_key}.pkl"
        if normalized_cache_mode == "on" and cache_path.exists():
            with cache_path.open("rb") as handle:
                cached_graph = pickle.load(handle)
            if isinstance(cached_graph, Graph):
                return canonicalize_rdf_literals(cached_graph)

    graph = Graph()
    payloads = []
    for path, fmt in zip(path_list, effective_formats):
        graph.parse(path, format=fmt)
    graph = canonicalize_rdf_literals(graph)
    if normalized_cache_mode != "off":
        temp_path = cache_path.with_suffix(".tmp")
        with temp_path.open("wb") as handle:
            pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)
        temp_path.replace(cache_path)
    return graph


def load_fastkg_graph(
    paths: str | Path | Sequence[str | Path],
    formats: Optional[Sequence[Optional[str]]] = None,
) -> Graph:
    """Load RDF files with optional fastkg, returning the normal rdflib Graph API.

    Raptor2 parses the source; the graph is then reconstructed only because the
    schema compiler and preprocessing passes currently consume rdflib.Graph.
    This is intentionally an input-loader swap, not a semantic change.
    """
    try:
        from fastkg import load_file
    except ImportError as exc:
        raise ImportError(
            "data_loader='fastkg' requires the optional fastkg package. "
            "Install it with 'pip install ./fastkg'."
        ) from exc

    from .fastkg_bridge import fastkg_payload_to_native_abox, native_abox_to_rdflib_graph

    path_list = _ensure_sequence(paths)
    if formats is not None and len(formats) != len(path_list):
        raise ValueError("formats must match the number of input paths.")
    graph = Graph()
    payloads = []
    parser_names = {"xml": "rdfxml", "nt": "ntriples", "n3": "turtle"}
    for index, path in enumerate(path_list):
        requested_format = None if formats is None else formats[index]
        syntax = parser_names.get(requested_format or "", requested_format or "guess")
        payload = load_file(path, syntax)
        payloads.append(payload)
        native_abox = fastkg_payload_to_native_abox(payload)
        graph += native_abox_to_rdflib_graph(native_abox)
    graph = canonicalize_rdf_literals(graph)
    if len(payloads) == 1:
        graph._fastkg_native_abox = native_abox
    return graph


def load_fastkg_graph_with_payload(
    paths: str | Path | Sequence[str | Path],
    formats: Optional[Sequence[Optional[str]]] = None,
) -> tuple[Graph, Optional[dict]]:
    """Load with fastkg once; retain a payload for the single-file native path."""
    try:
        from fastkg import load_file
    except ImportError as exc:
        raise ImportError("data_loader='fastkg' requires the optional fastkg package.") from exc
    from .fastkg_bridge import fastkg_payload_to_native_abox, native_abox_to_rdflib_graph
    path_list = _ensure_sequence(paths)
    if formats is not None and len(formats) != len(path_list):
        raise ValueError("formats must match the number of input paths.")
    parser_names = {"xml": "rdfxml", "nt": "ntriples", "n3": "turtle"}
    graph = Graph()
    payloads = []
    for index, path in enumerate(path_list):
        requested = None if formats is None else formats[index]
        payload = load_file(path, parser_names.get(requested or "", requested or "guess"))
        payloads.append(payload)
        graph += native_abox_to_rdflib_graph(fastkg_payload_to_native_abox(payload))
    return canonicalize_rdf_literals(graph), (payloads[0] if len(payloads) == 1 else None)


def load_data_graph(
    paths: str | Path | Sequence[str | Path],
    formats: Optional[Sequence[Optional[str]]] = None,
    *,
    data_loader: str = "auto",
) -> Graph:
    """Load an ABox, preferring fastkg when it is installed."""
    normalized_loader = data_loader.strip().lower()
    if normalized_loader not in {"auto", "fastkg", "rdflib"}:
        raise ValueError("data_loader must be one of: auto, fastkg, rdflib.")
    if normalized_loader == "rdflib":
        return load_rdflib_graph(paths, formats=formats)
    try:
        return load_fastkg_graph(paths, formats=formats)
    except ImportError:
        if normalized_loader == "fastkg":
            raise
        return load_rdflib_graph(paths, formats=formats)


def attach_fastkg_combined_native_sidecars(data_graph: Graph, *, schema_paths, data_paths) -> None:
    """Attach a canonical store plus transitional provenance-filtered sidecars."""
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    schema_list, data_list = _ensure_sequence(schema_paths), _ensure_sequence(data_paths)
    payload = load_files(schema_list + data_list)
    store = NativeRDFStore.from_fastkg_payload(payload)
    _attach_fastkg_combined_store(
        data_graph,
        store=store,
        schema_count=len(schema_list),
        file_count=len(schema_list) + len(data_list),
    )


def _attach_fastkg_combined_store(
    data_graph: Graph,
    *,
    store,
    schema_count: int,
    file_count: int,
) -> None:
    """Attach an already-parsed combined store without reparsing its files."""
    data_graph._fastkg_native_store = store
    data_graph._fastkg_schema_file_ids = tuple(range(schema_count))
    data_graph._fastkg_data_file_ids = tuple(range(schema_count, file_count))
    native = store.abox
    type_files, edge_files = store.type_file_ids, store.edge_file_ids
    data_graph._fastkg_native_abox = filter_native_abox_to_assertions(subset_native_abox(native, type_mask=type_files >= schema_count, edge_mask=edge_files >= schema_count))
    data_graph._fastkg_native_schema_abox = filter_native_abox_to_assertions(subset_native_abox(native, type_mask=type_files < schema_count, edge_mask=edge_files < schema_count))


def load_fastkg_combined_graphs(schema_paths, data_paths) -> tuple[Graph, Graph]:
    """Parse schema and data once with fastkg and expose read-only native views.

    The returned objects implement the narrow read-only graph protocol used by
    the shared fastkg runner.  They deliberately avoid rebuilding RDFLib
    stores through ``native_abox_to_rdflib_graph()``; the parser-global store
    remains attached for native lowering and schema compilation.
    """
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore
    from .native_schema import NativeRDFReader

    schema_list, data_list = _ensure_sequence(schema_paths), _ensure_sequence(data_paths)
    store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
    split = len(schema_list)
    schema_graph = NativeRDFReader(store, file_ids=range(split))
    data_graph = NativeRDFReader(store, file_ids=range(split, len(schema_list) + len(data_list)))
    _attach_fastkg_combined_store(
        data_graph,
        store=store,
        schema_count=split,
        file_count=len(schema_list) + len(data_list),
    )
    # Permit callers that compile the schema directly to discover the native
    # reader, while leaving Graph-based callers source-compatible.
    schema_graph._fastkg_native_store = store
    schema_graph._fastkg_schema_file_ids = tuple(range(split))
    return schema_graph, data_graph


def _load_fastkg_native_runtime_dataset(
    schema_paths=None,
    data_paths=None,
    *,
    materialize_hierarchy: bool = False,
    materialize_reflexive_properties: bool = False,
    materialize_sameas: bool = False,
    materialize_haskey_equality: bool = False,
    materialize_atomic_domain_range: bool = False,
    materialize_horn_safe_domain_range: bool = False,
    import_schema_individuals: bool = False,
    store=None,
    schema_file_ids: Optional[Sequence[int]] = None,
    data_file_ids: Optional[Sequence[int]] = None,
    materialize_identity_axioms: bool = True,
    materialize_singleton_nominals: Optional[bool] = None,
    emit_equality_edges: bool = True,
    canonicalize_identity_components: bool = False,
    extra_schema_class_terms: Sequence[Identifier] = (),
    native_sufficient_helper_terms: Optional[Sequence[Identifier]] = None,
    native_schema_maps: Optional[object] = None,
    include_literals: bool = True,
) -> ReasoningDataset:
    """Lower the bounded fastkg-only baseline without materializing Graphs.

    This is deliberately the first, narrow D.3 capability: one combined
    parser store, raw individual ABox extraction, and KGraph construction.
    Schema-driven mutation other than positive hierarchy/reflexive/domain-range
    closure,
    schema-individual imports, and query planning stay behind explicit
    compatibility errors until their native replacements exist.
    """
    from fastkg import load_files
    from .native_rdf_store import NativeRDFStore

    if store is None:
        schema_list, data_list = _ensure_sequence(schema_paths), _ensure_sequence(data_paths)
        store = NativeRDFStore.from_fastkg_payload(load_files([*schema_list, *data_list]))
        schema_file_ids = tuple(range(len(schema_list)))
        data_file_ids = tuple(range(len(schema_list), len(schema_list) + len(data_list)))
    elif schema_file_ids is None or data_file_ids is None:
        raise ValueError("A supplied fastkg store requires schema and data file IDs.")
    schema_file_ids = tuple(int(file_id) for file_id in schema_file_ids)
    data_file_ids = tuple(int(file_id) for file_id in data_file_ids)
    # The graph-free sufficient-rule compiler can introduce deterministic
    # virtual classes for supported anonymous expressions.  Discover them
    # before KGraph construction so a later stratified pass never needs to
    # rebuild its vocabulary merely to route a symbolic class-membership fact.
    # ``extra_schema_class_terms`` remains an optional caller cache; union it
    # with the authoritative ID-native extraction for correctness.
    if native_sufficient_helper_terms is None:
        from .native_schema import compile_native_sufficient_rule_specs
        native_sufficient_helper_terms = compile_native_sufficient_rule_specs(
            store,
            schema_file_ids=schema_file_ids,
        ).synthetic_helper_terms
    extra_schema_class_terms = tuple(sorted(
        set(extra_schema_class_terms) | set(native_sufficient_helper_terms),
        key=_term_sort_key,
    ))
    if materialize_singleton_nominals is None:
        materialize_singleton_nominals = materialize_identity_axioms
    timings = PreprocessingTimings(used_native_abox_lowering=True)
    overlay = store.mutable_abox_view(file_ids=data_file_ids)
    if import_schema_individuals:
        t0 = perf_counter()
        overlay.add_schema_individual_closure(
            schema_file_ids,
            include_all_schema_individuals=True,
        )
        timings.schema_individual_import_elapsed_ms = (perf_counter() - t0) * 1000.0
    native_abox = overlay.native_abox()
    if extra_schema_class_terms:
        # Normalized sufficient-rule compilation can name deterministic
        # synthetic helper classes for supported anonymous expressions. They
        # have no asserted type rows, but must live in the class vocabulary so
        # their native DAG nodes can be compiled without a compatibility
        # lowering pass or assertion-array remap.
        native_abox = _extend_native_abox_vocabulary(
            native_abox,
            schema_property_terms=(),
            schema_class_terms=extra_schema_class_terms,
            schema_datatype_terms=(),
        )
    schema_maps = native_schema_maps
    if materialize_atomic_domain_range and materialize_horn_safe_domain_range:
        raise ValueError("Choose either atomic or Horn-safe domain/range materialization in graph-free mode.")
    # The graph-free path always consults irreflexive-role and AllDifferent
    # metadata below to construct the certified-distinctness index.  Positive
    # DAG setup may hand us its lightweight ``NativeRoleSchemaMaps`` cache,
    # but that deliberately omits these identity/cardinality facts.  Upgrade
    # it here instead of assuming every caller supplied the full schema view.
    if schema_maps is None or not hasattr(schema_maps, "irreflexive_properties"):
        from .native_schema import get_native_schema_maps

        schema_maps = get_native_schema_maps(
            store,
            schema_file_ids=schema_file_ids,
            include_negative=False,
        )
    if materialize_hierarchy:
        t0 = perf_counter()
        native_abox = _materialize_native_abox_hierarchy_ids(
            native_abox,
            class_supers=schema_maps.class_supers,
            property_supers=schema_maps.property_supers,
        )
        timings.native_abox_hierarchy_elapsed_ms = (perf_counter() - t0) * 1000.0
    if materialize_reflexive_properties:
        t0 = perf_counter()
        native_abox = _materialize_native_abox_reflexive_ids(
            native_abox,
            property_ids=schema_maps.reflexive_properties,
        )
        timings.native_abox_reflexive_elapsed_ms = (perf_counter() - t0) * 1000.0
    # Every asserted edge of an irreflexive property certifies that its two
    # endpoints cannot denote the same individual.  Record that consequence
    # as native distinctness evidence before equality saturation; a self edge
    # is deliberately not encoded as ``differentFrom(x, x)`` because it is an
    # inconsistency, not a usable inequality fact.
    irreflexive_pairs = tuple(sorted({
        tuple(sorted((int(src), int(dst))))
        for src, prop, dst in zip(native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst)
        if int(prop) in set(schema_maps.irreflexive_properties) and int(src) != int(dst)
    }))
    # Equality saturation may rebuild/compact the native ABox vocabulary.
    # Preserve terms for final KGraph lowering rather than retaining the
    # transient compact IDs above (which are still needed by sameAs closure).
    irreflexive_terms = tuple(sorted(
        {
            tuple(sorted(
                (native_abox.mapping.node_terms[left], native_abox.mapping.node_terms[right]),
                key=_term_sort_key,
            ))
            for left, right in irreflexive_pairs
        },
        key=lambda pair: (_term_sort_key(pair[0]), _term_sort_key(pair[1])),
    ))
    if materialize_atomic_domain_range or materialize_horn_safe_domain_range:
        t0 = perf_counter()
        if materialize_horn_safe_domain_range:
            domains, ranges = _native_horn_safe_domain_range_ids(
                store,
                schema_file_ids=schema_file_ids,
            )
        else:
            domains, ranges = schema_maps.atomic_domains, schema_maps.atomic_ranges
        native_abox = _materialize_native_abox_domain_range_ids(
            native_abox,
            domains=domains,
            ranges=ranges,
        )
        # Domain/range only adds type rows. Re-run the class part of hierarchy
        # so its new types receive the same closure as source assertions;
        # property edges are unchanged and need no second propagation.
        if materialize_hierarchy:
            native_abox = _materialize_native_abox_hierarchy_ids(
                native_abox,
                class_supers=schema_maps.class_supers,
                property_supers={},
            )
        elapsed_ms = (perf_counter() - t0) * 1000.0
        if materialize_horn_safe_domain_range:
            timings.horn_safe_domain_range_elapsed_ms = elapsed_ms
        else:
            timings.native_abox_domain_range_elapsed_ms = elapsed_ms
    if materialize_sameas or materialize_haskey_equality:
        # Preserve the established native pass order: sameAs closes the ABox
        # after other positive mutations so aliases receive every consequence
        # already materialized for their component peers.
        singleton_nominals = (
            schema_maps.singleton_nominals
            if materialize_sameas and materialize_singleton_nominals
            else {}
        )
        has_key_axioms = (
            schema_maps.has_key_axioms
            if materialize_haskey_equality and materialize_identity_axioms
            else {}
        )
        if (
            materialize_sameas or singleton_nominals or has_key_axioms
        ) and OWL.sameAs not in native_abox.mapping.prop_to_idx:
            native_abox = _extend_native_abox_vocabulary(
                native_abox,
                schema_property_terms=(),
                schema_class_terms=(),
                schema_datatype_terms=(),
                extra_property_terms=(OWL.sameAs,),
            )
        same_as_id = native_abox.mapping.prop_to_idx.get(OWL.sameAs)
        if same_as_id is not None:
            t0 = perf_counter()
            native_abox = _materialize_native_abox_sameas_ids(
                native_abox,
                sameas_property_id=same_as_id,
                singleton_nominals=singleton_nominals,
                has_key_axioms=has_key_axioms,
                functional_object_property_ids=schema_maps.functional_properties,
                inverse_functional_object_property_ids=schema_maps.inverse_functional_properties,
                all_different_pairs=tuple(schema_maps.all_different_pairs) + irreflexive_pairs,
                # The reference HasKey closure starts from asserted sameAs
                # components as well.  Do the same whenever either identity
                # rule is requested, even if the caller did not separately
                # ask to expose an explicit-sameAs-only pass.
                materialize_explicit_sameas=(materialize_sameas or materialize_haskey_equality),
                emit_equality_edges=emit_equality_edges,
                canonicalize_components=canonicalize_identity_components,
            )
            timings.sameas_elapsed_ms = (perf_counter() - t0) * 1000.0
    # Literal values are retained through native preprocessing (notably the
    # HasKey signature pass) but Boolean EL evaluation does not need a score
    # row or CSR slot for every datatype value.  Project them out only after
    # all literal-sensitive closure has completed.  This is deliberately a
    # lowering decision, not a parser decision: ``store`` continues to hold
    # the complete RDF vocabulary for any later native preprocessing rebuild.
    if not include_literals:
        native_abox = _without_native_abox_literals(native_abox)

    t0 = perf_counter()
    # ``NativeSchemaMaps`` retains AllDifferent pairs as parser-global node
    # IDs. Convert only at this final KGraph boundary so the device cardinality
    # kernel can demand OWL-certified distinct witnesses rather than silently
    # assuming a unique-name assumption.
    all_different_terms = (
        [
            # ``NativeSchemaMaps`` uses the store's parser-global IDs;
            # ``native_abox.mapping`` is a compact vocabulary. Resolve the
            # former through the store term table before the final compact-ID
            # lookup inside ``native_abox_to_kgraph``.
            (store.abox.mapping.node_terms[left], store.abox.mapping.node_terms[right])
            for left, right in schema_maps.all_different_pairs
            if 0 <= left < len(store.abox.mapping.node_terms)
            and 0 <= right < len(store.abox.mapping.node_terms)
        ]
        if schema_maps is not None
        else ()
    )
    # ABox ``owl:differentFrom`` is equally valid certified-distinctness
    # evidence.  Keep it alongside schema ``AllDifferent`` pairs at the sole
    # KGraph lowering boundary so both the regular and signed cardinality
    # kernels consume one device-resident index.
    different_from_id = native_abox.mapping.prop_to_idx.get(OWL.differentFrom)
    asserted_different_terms = (
        [
            (native_abox.mapping.node_terms[int(src)], native_abox.mapping.node_terms[int(dst)])
            for src, prop, dst in zip(native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst)
            if int(prop) == different_from_id
        ]
        if different_from_id is not None
        else ()
    )
    kg = native_abox_to_kgraph(
        native_abox,
        different_from_pairs=(
            tuple(all_different_terms)
            + tuple(asserted_different_terms)
            + tuple(irreflexive_terms)
        ),
        preprocessing_timings=timings,
    )
    timings.kgraph_build_elapsed_ms = (perf_counter() - t0) * 1000.0
    return ReasoningDataset(
        schema_graph=None,  # type: ignore[arg-type]
        data_graph=None,  # type: ignore[arg-type]
        ontology_graph=None,  # type: ignore[arg-type]
        kg=kg,
        mapping=native_abox.mapping,
        native_abox=native_abox,
        preprocessing_timings=timings,
        native_schema_store=store,
        native_schema_file_ids=schema_file_ids,
    )


def attach_fastkg_native_store_if_available(
    data_graph: Graph,
    *,
    schema_paths,
    data_paths,
    data_loader: str = "auto",
) -> bool:
    """Attach the shared fastkg store, preserving ``auto``'s RDFLib fallback."""
    loader = data_loader.strip().lower()
    if loader == "rdflib":
        return False
    try:
        attach_fastkg_combined_native_sidecars(
            data_graph,
            schema_paths=schema_paths,
            data_paths=data_paths,
        )
    except ImportError:
        if loader == "fastkg":
            raise
        return False
    return True


def describe_rdflib_graph_load_source(
    paths: str | Path | Sequence[str | Path],
    formats: Optional[Sequence[Optional[str]]] = None,
    *,
    cache_mode: str = "off",
    cache_dir: Optional[str | Path] = None,
) -> str:
    path_list = _ensure_sequence(paths)
    if formats is not None and len(formats) != len(path_list):
        raise ValueError("formats must match the number of input paths.")

    normalized_cache_mode = str(cache_mode).strip().lower()
    if normalized_cache_mode not in {"off", "on", "refresh"}:
        raise ValueError("cache_mode must be one of: off, on, refresh.")
    if normalized_cache_mode == "off":
        return "source files (cache disabled)"

    effective_formats = [
        (None if formats is None else formats[i]) or guess_rdf_format(path)
        for i, path in enumerate(path_list)
    ]
    cache_root = Path(cache_dir) if cache_dir is not None else Path(".cache") / "rdflib_graphs"
    cache_payload = {
        "rdflib_graph_cache_version": 1,
        "inputs": [
            {
                "path": str(Path(path).resolve()),
                "size": Path(path).stat().st_size,
                "mtime_ns": Path(path).stat().st_mtime_ns,
                "format": fmt,
            }
            for path, fmt in zip(path_list, effective_formats)
        ],
    }
    cache_key = hashlib.sha256(
        json.dumps(cache_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cache_path = cache_root / f"{cache_key}.pkl"
    if normalized_cache_mode == "refresh":
        return f"source files (cache refresh -> {cache_path})"
    if cache_path.exists():
        return f"cache ({cache_path})"
    return f"source files (cache miss -> {cache_path})"


def merge_rdflib_graphs(graphs: Sequence[Graph]) -> Graph:
    merged = Graph()
    for graph in graphs:
        for triple in graph:
            merged.add(triple)
    return merged


def aggregate_rdflib_graphs(graphs: Sequence[Graph]) -> Graph:
    live_graphs = [graph for graph in graphs if graph is not None]
    if not live_graphs:
        return Graph()
    if len(live_graphs) == 1:
        return live_graphs[0]
    # The shared fastkg path supplies native read-only graph protocol views.
    # Keep their aggregate native as well: RDFLib's ReadOnlyGraphAggregate
    # asserts that every input is an actual ``Graph`` and would otherwise
    # force the compatibility-store reconstruction we are removing.
    from .native_schema import NativeRDFReader
    if all(isinstance(graph, NativeRDFReader) for graph in live_graphs):
        return NativeRDFReader.combine(live_graphs)
    return ReadOnlyGraphAggregate(live_graphs)


def _copy_graph(graph: Graph) -> Graph:
    copied = Graph()
    for triple in graph:
        copied.add(triple)
    return copied


def _ensure_mutable_graph(graph: Graph) -> Graph:
    if isinstance(graph, ReadOnlyGraphAggregate):
        return _copy_graph(graph)
    return graph


def _compute_transitive_super_map(graph: Graph, predicate: URIRef) -> Dict[URIRef, set[URIRef]]:
    direct_supers: Dict[URIRef, set[URIRef]] = defaultdict(set)
    nodes: set[URIRef] = set()

    for child, _pred, parent in graph.triples((None, predicate, None)):
        if not isinstance(child, URIRef) or not isinstance(parent, URIRef):
            continue
        direct_supers[child].add(parent)
        nodes.add(child)
        nodes.add(parent)

    closure: Dict[URIRef, set[URIRef]] = {}
    for node in nodes:
        seen = {node}
        supers: set[URIRef] = set()
        stack = list(direct_supers.get(node, ()))
        while stack:
            parent = stack.pop()
            if parent in seen:
                continue
            seen.add(parent)
            supers.add(parent)
            stack.extend(direct_supers.get(parent, ()))
        closure[node] = supers

    return closure


def _compute_transitive_super_map_from_direct(
    direct_supers: Dict[URIRef, set[URIRef]],
) -> Dict[URIRef, set[URIRef]]:
    nodes: set[URIRef] = set(direct_supers.keys())
    for supers in direct_supers.values():
        nodes.update(supers)

    closure: Dict[URIRef, set[URIRef]] = {}
    for node in nodes:
        seen = {node}
        supers: set[URIRef] = set()
        stack = list(direct_supers.get(node, ()))
        while stack:
            parent = stack.pop()
            if parent in seen:
                continue
            seen.add(parent)
            supers.add(parent)
            stack.extend(direct_supers.get(parent, ()))
        closure[node] = supers
    return closure


def materialize_hierarchy_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    subclass_supers: Optional[Dict[URIRef, set[URIRef]]] = None,
    subproperty_supers: Optional[Dict[URIRef, set[URIRef]]] = None,
    all_different_pairs: Optional[Sequence[Tuple[Identifier, Identifier]]] = None,
) -> Graph:
    """
    Materialize simple hierarchy entailments into the instance graph:
    - rdf:type propagation over rdfs:subClassOf
    - property propagation over rdfs:subPropertyOf
    """

    if subclass_supers is None:
        subclass_supers = _compute_transitive_super_map(ontology_graph, RDFS.subClassOf)
    if subproperty_supers is None:
        subproperty_supers = _compute_transitive_super_map(ontology_graph, RDFS.subPropertyOf)

    materialized = Graph()
    for triple in data_graph:
        materialized.add(triple)

    if all_different_pairs is None:
        all_different_pairs = _collect_all_different_pairs(ontology_graph)
    for left, right in all_different_pairs:
        materialized.add((left, OWL.differentFrom, right))
        materialized.add((right, OWL.differentFrom, left))

    for subj, pred, obj in data_graph:
        if pred == RDF.type and isinstance(obj, URIRef):
            for super_class in subclass_supers.get(obj, ()):
                materialized.add((subj, RDF.type, super_class))
        elif isinstance(pred, URIRef):
            for super_prop in subproperty_supers.get(pred, ()):
                materialized.add((subj, super_prop, obj))

    return materialized


def materialize_class_hierarchy_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    subclass_supers: Optional[Dict[URIRef, set[URIRef]]] = None,
) -> Graph:
    """
    Materialize only rdf:type propagation over rdfs:subClassOf.
    """

    if subclass_supers is None:
        subclass_supers = _compute_transitive_super_map(ontology_graph, RDFS.subClassOf)

    materialized = Graph()
    for triple in data_graph:
        materialized.add(triple)

    for subj, pred, obj in data_graph:
        if pred != RDF.type or not isinstance(obj, URIRef):
            continue
        for super_class in subclass_supers.get(obj, ()):
            materialized.add((subj, RDF.type, super_class))

    return materialized


def _materialize_hierarchy_closure_in_place(
    materialized: Graph,
    *,
    subclass_supers: Dict[URIRef, set[URIRef]],
    subproperty_supers: Optional[Dict[URIRef, set[URIRef]]] = None,
    all_different_pairs: Optional[Sequence[Tuple[Identifier, Identifier]]] = None,
    seed_type_assertions: Optional[Sequence[Tuple[Identifier, URIRef]]] = None,
    type_assertions: Optional[Sequence[Tuple[Identifier, Identifier]]] = None,
    property_triples: Optional[Sequence[Tuple[Identifier, URIRef, Identifier]]] = None,
    new_type_assertions: Optional[List[Tuple[Identifier, URIRef]]] = None,
    new_triples: Optional[List[Tuple[Identifier, Identifier, Identifier]]] = None,
) -> bool:
    changed = False
    if all_different_pairs is not None:
        for left, right in all_different_pairs:
            triple = (left, OWL.differentFrom, right)
            if triple not in materialized:
                materialized.add(triple)
                changed = True
                if new_triples is not None:
                    new_triples.append(triple)
            triple = (right, OWL.differentFrom, left)
            if triple not in materialized:
                materialized.add(triple)
                changed = True
                if new_triples is not None:
                    new_triples.append(triple)

    if seed_type_assertions is not None:
        for subj, class_term in seed_type_assertions:
            for super_class in subclass_supers.get(class_term, ()):
                triple = (subj, RDF.type, super_class)
                if triple not in materialized:
                    materialized.add(triple)
                    changed = True
                    if new_type_assertions is not None:
                        new_type_assertions.append((subj, super_class))
                    if new_triples is not None:
                        new_triples.append(triple)
    else:
        if type_assertions is None or (subproperty_supers is not None and property_triples is None):
            for subj, pred, obj in list(materialized):
                if pred == RDF.type and isinstance(obj, URIRef):
                    for super_class in subclass_supers.get(obj, ()):
                        triple = (subj, RDF.type, super_class)
                        if triple not in materialized:
                            materialized.add(triple)
                            changed = True
                            if new_type_assertions is not None:
                                new_type_assertions.append((subj, super_class))
                            if new_triples is not None:
                                new_triples.append(triple)
                elif subproperty_supers is not None and isinstance(pred, URIRef):
                    for super_prop in subproperty_supers.get(pred, ()):
                        triple = (subj, super_prop, obj)
                        if triple not in materialized:
                            materialized.add(triple)
                            changed = True
                            if new_triples is not None:
                                new_triples.append(triple)
        else:
            for subj, class_term in type_assertions:
                if not isinstance(class_term, URIRef):
                    continue
                for super_class in subclass_supers.get(class_term, ()):
                    triple = (subj, RDF.type, super_class)
                    if triple not in materialized:
                        materialized.add(triple)
                        changed = True
                        if new_type_assertions is not None:
                            new_type_assertions.append((subj, super_class))
                        if new_triples is not None:
                            new_triples.append(triple)
            if subproperty_supers is not None:
                for subj, pred, obj in property_triples:
                    for super_prop in subproperty_supers.get(pred, ()):
                        triple = (subj, super_prop, obj)
                        if triple not in materialized:
                            materialized.add(triple)
                            changed = True
                            if new_triples is not None:
                                new_triples.append(triple)
    return changed


def materialize_atomic_domain_range_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    property_axioms: Optional[Dict[URIRef, PropertyExpressionAxioms]] = None,
    atomic_domain_consequents: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
    atomic_range_consequents: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
) -> Graph:
    """
    Materialize only Horn-safe atomic domain/range consequences:
    - (s P o) and domain(P, C) -> (s rdf:type C)
    - (s P o) and range(P, C) -> (o rdf:type C)

    Complex expressions such as unions are intentionally left to the query-time
    augmentation path.
    """

    if property_axioms is None:
        property_axioms = collect_property_expression_axioms(ontology_graph)
    if atomic_domain_consequents is None or atomic_range_consequents is None:
        atomic_domain_consequents, atomic_range_consequents = _collect_atomic_property_consequents(
            ontology_graph,
            property_axioms=property_axioms,
        )
    materialized = Graph()
    for triple in data_graph:
        materialized.add(triple)

    for subj, pred, obj in data_graph:
        if pred == RDF.type or not isinstance(pred, URIRef):
            continue

        for class_term in atomic_domain_consequents.get(pred, ()):
            materialized.add((subj, RDF.type, class_term))

        if isinstance(obj, Literal):
            continue

        for class_term in atomic_range_consequents.get(pred, ()):
            materialized.add((obj, RDF.type, class_term))

    return materialized


def _extract_horn_safe_named_class_consequents(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[List[URIRef]]:
    if isinstance(expr, URIRef):
        if _is_datatype_term(expr):
            return None
        return [expr]

    if not isinstance(expr, BNode):
        return None

    members: List[URIRef] = []

    intersection_head = ontology_graph.value(expr, OWL.intersectionOf)
    if isinstance(intersection_head, BNode):
        for member in Collection(ontology_graph, intersection_head):
            sub_terms = _extract_horn_safe_named_class_consequents(ontology_graph, member)
            if sub_terms is None:
                return None
            members.extend(sub_terms)
        deduped = list(dict.fromkeys(members))
        return deduped if deduped else None

    helper = _supported_anonymous_class_helper_term(ontology_graph, expr)
    if helper is not None:
        return [helper]

    return None


def _collect_atomic_property_consequents(
    ontology_graph: Graph,
    *,
    property_axioms: Optional[Dict[URIRef, PropertyExpressionAxioms]] = None,
) -> Tuple[Dict[URIRef, Tuple[URIRef, ...]], Dict[URIRef, Tuple[URIRef, ...]]]:
    if property_axioms is None:
        property_axioms = collect_property_expression_axioms(ontology_graph)

    domain_consequents: Dict[URIRef, Tuple[URIRef, ...]] = {}
    range_consequents: Dict[URIRef, Tuple[URIRef, ...]] = {}
    for prop, axioms in property_axioms.items():
        domain_terms = tuple(
            sorted(
                {
                    expr
                    for expr in axioms.domain_expressions
                    if isinstance(expr, URIRef) and not _is_datatype_term(expr)
                },
                key=str,
            )
        )
        range_terms = tuple(
            sorted(
                {
                    expr
                    for expr in axioms.range_expressions
                    if isinstance(expr, URIRef) and not _is_datatype_term(expr)
                },
                key=str,
            )
        )
        if domain_terms:
            domain_consequents[prop] = domain_terms
        if range_terms:
            range_consequents[prop] = range_terms
    return domain_consequents, range_consequents


def _collect_horn_safe_property_consequents(
    ontology_graph: Graph,
    *,
    property_axioms: Optional[Dict[URIRef, PropertyExpressionAxioms]] = None,
) -> Tuple[Dict[URIRef, Tuple[URIRef, ...]], Dict[URIRef, Tuple[URIRef, ...]]]:
    if property_axioms is None:
        property_axioms = collect_property_expression_axioms(ontology_graph)

    domain_consequents: Dict[URIRef, Tuple[URIRef, ...]] = {}
    range_consequents: Dict[URIRef, Tuple[URIRef, ...]] = {}
    for prop, axioms in property_axioms.items():
        domain_terms: set[URIRef] = set()
        range_terms: set[URIRef] = set()
        for expr in axioms.domain_expressions:
            consequents = _extract_horn_safe_named_class_consequents(ontology_graph, expr)
            if consequents is not None:
                domain_terms.update(consequents)
        for expr in axioms.range_expressions:
            consequents = _extract_horn_safe_named_class_consequents(ontology_graph, expr)
            if consequents is not None:
                range_terms.update(consequents)
        if domain_terms:
            domain_consequents[prop] = tuple(sorted(domain_terms, key=str))
        if range_terms:
            range_consequents[prop] = tuple(sorted(range_terms, key=str))
    return domain_consequents, range_consequents


def materialize_horn_safe_domain_range_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    property_axioms: Optional[Dict[URIRef, PropertyExpressionAxioms]] = None,
    horn_domain_consequents: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
    horn_range_consequents: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
    horn_domain_range_predicates: Optional[Sequence[URIRef]] = None,
) -> Graph:
    """
    Materialize Horn-safe domain/range consequences into rdf:type assertions.

    Supported consequents:
    - atomic named classes
    - intersections of atomic named classes

    Unsupported consequents such as unions, complements, restrictions, and
    datatype expressions are intentionally ignored here and left to the
    query-time augmentation path.
    """

    if property_axioms is None:
        property_axioms = collect_property_expression_axioms(ontology_graph)
    if horn_domain_consequents is None or horn_range_consequents is None:
        horn_domain_consequents, horn_range_consequents = _collect_horn_safe_property_consequents(
            ontology_graph,
            property_axioms=property_axioms,
        )
    if horn_domain_range_predicates is None:
        horn_domain_range_predicates = tuple(
            sorted(
                set(horn_domain_consequents.keys()) | set(horn_range_consequents.keys()),
                key=str,
            )
        )
    materialized = Graph()
    for triple in data_graph:
        materialized.add(triple)

    for pred in horn_domain_range_predicates:
        for class_term in horn_domain_consequents.get(pred, ()):
            for subj, obj in data_graph.subject_objects(pred):
                materialized.add((subj, RDF.type, class_term))

        range_classes = horn_range_consequents.get(pred, ())
        if not range_classes:
            continue
        for subj, obj in data_graph.subject_objects(pred):
            if isinstance(obj, Literal):
                continue
            for class_term in range_classes:
                materialized.add((obj, RDF.type, class_term))

    return materialized


def _materialize_domain_range_closure_in_place(
    materialized: Graph,
    *,
    domain_consequents: Dict[URIRef, Tuple[URIRef, ...]],
    range_consequents: Dict[URIRef, Tuple[URIRef, ...]],
    active_predicates: Optional[Sequence[URIRef]] = None,
    property_triples: Optional[Sequence[Tuple[Identifier, URIRef, Identifier]]] = None,
    property_pairs_by_pred: Optional[Dict[URIRef, Sequence[Tuple[Identifier, Identifier]]]] = None,
    new_type_assertions: Optional[List[Tuple[Identifier, URIRef]]] = None,
    new_triples: Optional[List[Tuple[Identifier, Identifier, Identifier]]] = None,
) -> bool:
    changed = False
    if active_predicates is None:
        active_predicates = tuple(
            sorted(
                set(domain_consequents.keys()) | set(range_consequents.keys()),
                key=str,
            )
        )
    if property_pairs_by_pred is not None:
        for pred in active_predicates:
            pred_pairs = property_pairs_by_pred.get(pred, ())
            if not pred_pairs:
                continue
            domain_classes = domain_consequents.get(pred, ())
            range_classes = range_consequents.get(pred, ())
            for subj, obj in pred_pairs:
                for class_term in domain_classes:
                    triple = (subj, RDF.type, class_term)
                    if triple not in materialized:
                        materialized.add(triple)
                        changed = True
                        if new_type_assertions is not None:
                            new_type_assertions.append((subj, class_term))
                        if new_triples is not None:
                            new_triples.append(triple)
                if isinstance(obj, Literal):
                    continue
                for class_term in range_classes:
                    triple = (obj, RDF.type, class_term)
                    if triple not in materialized:
                        materialized.add(triple)
                        changed = True
                        if new_type_assertions is not None:
                            new_type_assertions.append((obj, class_term))
                        if new_triples is not None:
                            new_triples.append(triple)
    elif property_triples is None:
        for pred in active_predicates:
            domain_classes = domain_consequents.get(pred, ())
            range_classes = range_consequents.get(pred, ())
            if not domain_classes and not range_classes:
                continue
            for subj, obj in materialized.subject_objects(pred):
                for class_term in domain_classes:
                    triple = (subj, RDF.type, class_term)
                    if triple not in materialized:
                        materialized.add(triple)
                        changed = True
                        if new_type_assertions is not None:
                            new_type_assertions.append((subj, class_term))
                        if new_triples is not None:
                            new_triples.append(triple)
                if isinstance(obj, Literal):
                    continue
                for class_term in range_classes:
                    triple = (obj, RDF.type, class_term)
                    if triple not in materialized:
                        materialized.add(triple)
                        changed = True
                        if new_type_assertions is not None:
                            new_type_assertions.append((obj, class_term))
                        if new_triples is not None:
                            new_triples.append(triple)
    else:
        active_set = set(active_predicates)
        for subj, pred, obj in property_triples:
            if pred not in active_set:
                continue
            domain_classes = domain_consequents.get(pred, ())
            range_classes = range_consequents.get(pred, ())
            for class_term in domain_classes:
                triple = (subj, RDF.type, class_term)
                if triple not in materialized:
                    materialized.add(triple)
                    changed = True
                    if new_type_assertions is not None:
                        new_type_assertions.append((subj, class_term))
                    if new_triples is not None:
                        new_triples.append(triple)
            if isinstance(obj, Literal):
                continue
            for class_term in range_classes:
                triple = (obj, RDF.type, class_term)
                if triple not in materialized:
                    materialized.add(triple)
                    changed = True
                    if new_type_assertions is not None:
                        new_type_assertions.append((obj, class_term))
                    if new_triples is not None:
                        new_triples.append(triple)
    return changed


def _collect_horn_safe_named_class_axiom_consequents(
    ontology_graph: Graph,
) -> Dict[URIRef, List[URIRef]]:
    consequents_by_antecedent: Dict[URIRef, set[URIRef]] = defaultdict(set)

    for antecedent_class in sorted(_collect_named_class_terms(ontology_graph), key=str):
        if not isinstance(antecedent_class, URIRef) or _is_datatype_term(antecedent_class):
            continue

        for consequent_expr in ontology_graph.objects(antecedent_class, RDFS.subClassOf):
            consequents = _extract_horn_safe_named_class_consequents(ontology_graph, consequent_expr)
            if consequents is None:
                continue
            for consequent_class in consequents:
                if consequent_class != antecedent_class:
                    consequents_by_antecedent[antecedent_class].add(consequent_class)

        equivalent_exprs = set(ontology_graph.objects(antecedent_class, OWL.equivalentClass))
        equivalent_exprs.update(ontology_graph.subjects(OWL.equivalentClass, antecedent_class))
        for consequent_expr in equivalent_exprs:
            if consequent_expr == antecedent_class:
                continue
            consequents = _extract_horn_safe_named_class_consequents(ontology_graph, consequent_expr)
            if consequents is None:
                continue
            for consequent_class in consequents:
                if consequent_class != antecedent_class:
                    consequents_by_antecedent[antecedent_class].add(consequent_class)

    return {
        antecedent: sorted(consequents, key=str)
        for antecedent, consequents in consequents_by_antecedent.items()
    }


def materialize_horn_safe_named_class_axiom_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    max_iterations: int = 64,
    consequents_by_antecedent: Optional[Dict[URIRef, List[URIRef]]] = None,
) -> Graph:
    """
    Materialize Horn-safe positive named-class consequences from class axioms.

    Supported forms:
    - A ⊑ B
    - A ⊑ (B ⊓ C ...)
    - A ≡ B
    - A ≡ (B ⊓ C ...)

    This is intentionally restricted to named-class consequents so it stays a
    lightweight positive closure pass suitable for preprocessing.
    """

    if consequents_by_antecedent is None:
        consequents_by_antecedent = _collect_horn_safe_named_class_axiom_consequents(ontology_graph)
    if not consequents_by_antecedent:
        return _copy_graph(data_graph)

    materialized = Graph()
    for triple in data_graph:
        materialized.add(triple)

    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        asserted_types: Dict[Identifier, set[URIRef]] = defaultdict(set)
        for subj, _pred, obj in materialized.triples((None, RDF.type, None)):
            if isinstance(obj, URIRef) and not _is_datatype_term(obj):
                asserted_types[subj].add(obj)

        additions: List[Tuple[Identifier, URIRef]] = []
        for subj, types_for_subj in asserted_types.items():
            for antecedent_class in list(types_for_subj):
                for consequent_class in consequents_by_antecedent.get(antecedent_class, ()):
                    if consequent_class not in types_for_subj:
                        additions.append((subj, consequent_class))

        if not additions:
            break

        changed = False
        for subj, consequent_class in additions:
            triple = (subj, RDF.type, consequent_class)
            if triple not in materialized:
                materialized.add(triple)
                changed = True
        if not changed:
            break

    return materialized


def _extract_singleton_nominal_member(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[Identifier]:
    if not isinstance(expr, BNode):
        return None
    one_of_head = ontology_graph.value(expr, OWL.oneOf)
    if not isinstance(one_of_head, BNode):
        return None
    members = list(Collection(ontology_graph, one_of_head))
    if len(members) != 1:
        return None
    member = members[0]
    if isinstance(member, Literal):
        return None
    return member


def _extract_singleton_oneof_member(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[Identifier]:
    if not isinstance(expr, BNode):
        return None
    one_of_head = ontology_graph.value(expr, OWL.oneOf)
    if not isinstance(one_of_head, BNode):
        return None
    members = list(Collection(ontology_graph, one_of_head))
    if len(members) != 1:
        return None
    return members[0]


def _collect_singleton_nominal_axiom_consequents(
    ontology_graph: Graph,
) -> Dict[URIRef, List[Identifier]]:
    consequents_by_antecedent: Dict[URIRef, set[Identifier]] = defaultdict(set)

    for antecedent_class in sorted(_collect_named_class_terms(ontology_graph), key=str):
        if not isinstance(antecedent_class, URIRef) or _is_datatype_term(antecedent_class):
            continue

        for consequent_expr in ontology_graph.objects(antecedent_class, RDFS.subClassOf):
            singleton_member = _extract_singleton_nominal_member(ontology_graph, consequent_expr)
            if singleton_member is not None:
                consequents_by_antecedent[antecedent_class].add(singleton_member)

        equivalent_exprs = set(ontology_graph.objects(antecedent_class, OWL.equivalentClass))
        equivalent_exprs.update(ontology_graph.subjects(OWL.equivalentClass, antecedent_class))
        for consequent_expr in equivalent_exprs:
            if consequent_expr == antecedent_class:
                continue
            singleton_member = _extract_singleton_nominal_member(ontology_graph, consequent_expr)
            if singleton_member is not None:
                consequents_by_antecedent[antecedent_class].add(singleton_member)

    return {
        antecedent: sorted(consequents, key=_term_sort_key)
        for antecedent, consequents in consequents_by_antecedent.items()
    }


def _collect_has_key_axioms(
    ontology_graph: Graph,
) -> Dict[URIRef, Tuple[URIRef, ...]]:
    axioms: Dict[URIRef, Tuple[URIRef, ...]] = {}
    for class_term, _pred, key_head in ontology_graph.triples((None, OWL.hasKey, None)):
        if not isinstance(class_term, URIRef) or not isinstance(key_head, BNode):
            continue
        props = tuple(
            prop
            for prop in Collection(ontology_graph, key_head)
            if isinstance(prop, URIRef)
        )
        if not props:
            continue
        axioms[class_term] = tuple(sorted(dict.fromkeys(props), key=str))
    return axioms


def _collect_property_values_by_subject(
    data_graph: Graph,
    *,
    subjects: Optional[set[Identifier]] = None,
    properties: Optional[set[URIRef]] = None,
) -> Dict[Tuple[Identifier, URIRef], set[Identifier]]:
    values_by_subject_prop: Dict[Tuple[Identifier, URIRef], set[Identifier]] = defaultdict(set)
    for subj, pred, obj in data_graph:
        if pred == RDF.type or not isinstance(pred, URIRef):
            continue
        if subjects is not None and subj not in subjects:
            continue
        if properties is not None and pred not in properties:
            continue
        values_by_subject_prop[(subj, pred)].add(obj)
    return values_by_subject_prop


class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[Identifier, Identifier] = {}

    def add(self, item: Identifier) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: Identifier) -> Identifier:
        parent = self.parent.get(item)
        if parent is None:
            self.parent[item] = item
            return item
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, left: Identifier, right: Identifier) -> bool:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return False
        rep_left, rep_right = sorted((root_left, root_right), key=_term_sort_key)
        self.parent[rep_right] = rep_left
        return True

    def groups(self) -> Dict[Identifier, List[Identifier]]:
        grouped: Dict[Identifier, List[Identifier]] = defaultdict(list)
        for item in list(self.parent.keys()):
            grouped[self.find(item)].append(item)
        return {
            root: sorted(members, key=_term_sort_key)
            for root, members in grouped.items()
        }


def materialize_sameas_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    singleton_nominals: Optional[Dict[URIRef, List[Identifier]]] = None,
    has_key_axioms: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
    active_classes: Optional[Sequence[URIRef]] = None,
    incremental_state: Optional[SameAsIncrementalState] = None,
    new_type_assertions: Optional[Sequence[Tuple[Identifier, URIRef]]] = None,
) -> Graph:
    """
    Materialize a lightweight sameAs-style equality closure.

    Supported equality sources:
    - explicit `owl:sameAs`
    - singleton nominal consequences of the form `A ⊑ {a}` / `A ≡ {a}`
    - functional and inverse-functional object-property collisions

    This preserves original node identities and expands facts across each
    discovered equivalence class, rather than collapsing nodes to a single
    representative. That keeps the existing per-node query machinery intact.
    """

    materialized = Graph()
    for triple in data_graph:
        materialized.add(triple)
    _materialize_sameas_closure_in_place(
        materialized,
        ontology_graph=ontology_graph,
        singleton_nominals=singleton_nominals,
        has_key_axioms=has_key_axioms,
        active_classes=active_classes,
        incremental_state=incremental_state,
        new_type_assertions=new_type_assertions,
    )
    return materialized


def _materialize_sameas_closure_in_place(
    materialized: Graph,
    *,
    ontology_graph: Graph,
    singleton_nominals: Optional[Dict[URIRef, List[Identifier]]] = None,
    has_key_axioms: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
    active_classes: Optional[Sequence[URIRef]] = None,
    incremental_state: Optional[SameAsIncrementalState] = None,
    new_type_assertions: Optional[Sequence[Tuple[Identifier, URIRef]]] = None,
) -> bool:
    before_len = len(materialized)
    union_find = _UnionFind()
    if singleton_nominals is None:
        singleton_nominals = _collect_singleton_nominal_axiom_consequents(ontology_graph)
    if has_key_axioms is None:
        has_key_axioms = _collect_has_key_axioms(ontology_graph)

    for subj, _pred, obj in ontology_graph.triples((None, OWL.sameAs, None)):
        if isinstance(subj, Literal) or isinstance(obj, Literal):
            continue
        union_find.add(subj)
        union_find.add(obj)
        union_find.union(subj, obj)

    relevant_classes = set(active_classes) if active_classes is not None else (
        set(singleton_nominals.keys()) | set(has_key_axioms.keys())
    )
    if incremental_state is not None:
        if new_type_assertions is not None:
            for subj, class_term in new_type_assertions:
                if class_term in incremental_state.relevant_classes:
                    incremental_state.members_by_class.setdefault(class_term, set()).add(subj)
        members_by_class = {
            class_term: sorted(incremental_state.members_by_class.get(class_term, set()), key=_term_sort_key)
            for class_term in relevant_classes
        }
        for members in members_by_class.values():
            for subj in members:
                union_find.add(subj)
    else:
        members_by_class: Dict[URIRef, List[Identifier]] = defaultdict(list)
        for subj, _pred, obj in materialized.triples((None, RDF.type, None)):
            if not isinstance(obj, URIRef) or _is_datatype_term(obj):
                continue
            union_find.add(subj)
            if obj in relevant_classes:
                members_by_class[obj].append(subj)

    for class_term, members in members_by_class.items():
        for subj in members:
            for singleton_member in singleton_nominals.get(class_term, ()):
                if _has_differentfrom_pair(materialized, subj, singleton_member):
                    continue
                union_find.add(singleton_member)
                union_find.union(subj, singleton_member)

    functional_properties = {
        prop
        for prop, _pred, _kind in ontology_graph.triples((None, RDF.type, OWL.FunctionalProperty))
        if isinstance(prop, URIRef)
    }
    inverse_functional_properties = {
        prop
        for prop, _pred, _kind in ontology_graph.triples((None, RDF.type, OWL.InverseFunctionalProperty))
        if isinstance(prop, URIRef)
    }
    if functional_properties or inverse_functional_properties:
        functional_values: Dict[Tuple[Identifier, URIRef], List[Identifier]] = defaultdict(list)
        inverse_functional_subjects: Dict[Tuple[URIRef, Identifier], List[Identifier]] = defaultdict(list)
        for subj, prop, obj in materialized:
            if not isinstance(prop, URIRef) or isinstance(subj, Literal) or isinstance(obj, Literal):
                continue
            if prop in functional_properties:
                functional_values[(subj, prop)].append(obj)
            if prop in inverse_functional_properties:
                inverse_functional_subjects[(prop, obj)].append(subj)
        for values in functional_values.values():
            for other in values[1:]:
                if not _has_differentfrom_pair(materialized, values[0], other):
                    union_find.add(values[0])
                    union_find.add(other)
                    union_find.union(values[0], other)
        for subjects in inverse_functional_subjects.values():
            for other in subjects[1:]:
                if not _has_differentfrom_pair(materialized, subjects[0], other):
                    union_find.add(subjects[0])
                    union_find.add(other)
                    union_find.union(subjects[0], other)

    if has_key_axioms:
        key_subjects: set[Identifier] = set()
        key_properties: set[URIRef] = set()
        members_by_key_class: Dict[URIRef, List[Identifier]] = {}
        literal_only_key_classes: set[URIRef] = set()
        object_key_classes: set[URIRef] = set()
        for class_term, key_props in has_key_axioms.items():
            members = sorted(members_by_class.get(class_term, []), key=_term_sort_key)
            if len(members) < 2:
                continue
            members_by_key_class[class_term] = members
            key_subjects.update(members)
            key_properties.update(key_props)

        if incremental_state is not None:
            property_values_by_subject = incremental_state.property_values_by_subject_prop
            literal_only_key_classes = {
                class_term for class_term in incremental_state.literal_only_key_classes if class_term in relevant_classes
            }
            object_key_classes = {
                class_term for class_term in incremental_state.object_key_classes if class_term in relevant_classes
            }

            incremental_key_classes = {
                class_term
                for class_term in literal_only_key_classes
                if class_term in members_by_key_class
            }
            for class_term in incremental_key_classes:
                key_props = has_key_axioms[class_term]
                existing_signature_map = incremental_state.literal_signatures_by_class_subject.setdefault(class_term, {})
                existing_members_by_signature = incremental_state.literal_members_by_signature.setdefault(
                    class_term,
                    defaultdict(set),
                )
                new_subjects = [
                    subj
                    for subj in members_by_key_class.get(class_term, [])
                    if subj not in existing_signature_map
                ]
                if not new_subjects and new_type_assertions is not None:
                    new_subjects = [
                        subj
                        for subj, asserted_class in new_type_assertions
                        if asserted_class == class_term and subj in members_by_key_class.get(class_term, [])
                    ]
                if new_subjects:
                    refreshed_values = _collect_property_values_by_subject(
                        materialized,
                        subjects=set(new_subjects),
                        properties=set(key_props),
                    )
                    for key, values in refreshed_values.items():
                        property_values_by_subject[key] = values
                for subj in new_subjects:
                    union_find.add(subj)
                    signature = _compute_literal_key_signature(subj, key_props, property_values_by_subject)
                    if signature is None:
                        continue
                    existing_subjects = sorted(existing_members_by_signature.get(signature, set()), key=_term_sort_key)
                    for other in existing_subjects:
                        if _has_differentfrom_pair(materialized, subj, other):
                            continue
                        union_find.union(subj, other)
                    existing_signature_map[subj] = signature
                    existing_members_by_signature.setdefault(signature, set()).add(subj)
        else:
            property_values_by_subject = _collect_property_values_by_subject(
                materialized,
                subjects=key_subjects if key_subjects else None,
                properties=key_properties if key_properties else None,
            )

            for class_term, key_props in has_key_axioms.items():
                members = members_by_key_class.get(class_term, [])
                if len(members) < 2:
                    continue
                requires_object_iteration = False
                for subj in members:
                    for prop in key_props:
                        raw_values = property_values_by_subject.get((subj, prop), set())
                        if any(not isinstance(value, Literal) for value in raw_values):
                            requires_object_iteration = True
                            break
                    if requires_object_iteration:
                        break
                if requires_object_iteration:
                    object_key_classes.add(class_term)
                else:
                    literal_only_key_classes.add(class_term)

            for class_term in literal_only_key_classes:
                key_props = has_key_axioms[class_term]
                members = members_by_key_class.get(class_term, [])
                signatures: Dict[
                    Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...],
                    List[Identifier],
                ] = defaultdict(list)
                for subj in members:
                    union_find.add(subj)
                    signature = _compute_literal_key_signature(subj, key_props, property_values_by_subject)
                    if signature is not None:
                        signatures[signature].append(subj)

                for grouped_subjects in signatures.values():
                    if len(grouped_subjects) < 2:
                        continue
                    representative = grouped_subjects[0]
                    for other in grouped_subjects[1:]:
                        if _has_differentfrom_pair(materialized, representative, other):
                            continue
                        union_find.union(representative, other)

        changed = True
        while changed and object_key_classes:
            changed = False
            for class_term in object_key_classes:
                key_props = has_key_axioms[class_term]
                members = members_by_key_class.get(class_term, [])
                if len(members) < 2:
                    continue
                signatures: Dict[
                    Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...],
                    List[Identifier],
                ] = defaultdict(list)
                for subj in members:
                    union_find.add(subj)
                    signature_parts: List[Tuple[str, Tuple[Tuple[str, str], ...]]] = []
                    complete = True
                    for prop in key_props:
                        raw_values = property_values_by_subject.get((subj, prop), set())
                        if not raw_values:
                            complete = False
                            break
                        normalized_values: List[Tuple[str, str]] = []
                        for value in raw_values:
                            if isinstance(value, Literal):
                                normalized_values.append(("L", value.n3()))
                            else:
                                union_find.add(value)
                                representative = union_find.find(value)
                                normalized_values.append(("I", str(representative)))
                        signature_parts.append((str(prop), tuple(sorted(set(normalized_values)))))
                    if complete:
                        signatures[tuple(signature_parts)].append(subj)

                for grouped_subjects in signatures.values():
                    if len(grouped_subjects) < 2:
                        continue
                    representative = grouped_subjects[0]
                    for other in grouped_subjects[1:]:
                        if _has_differentfrom_pair(materialized, representative, other):
                            continue
                        if union_find.union(representative, other):
                            changed = True

    groups = union_find.groups()
    nontrivial_groups = [members for members in groups.values() if len(members) > 1]
    if not nontrivial_groups:
        return False

    base_triples = list(materialized)
    for subj, pred, obj in base_triples:
        subj_variants = groups.get(union_find.find(subj), [subj]) if not isinstance(subj, Literal) else [subj]
        if pred == RDF.type or isinstance(obj, Literal):
            for subj_variant in subj_variants:
                triple = (subj_variant, pred, obj)
                if triple not in materialized:
                    materialized.add(triple)
            continue

        obj_variants = groups.get(union_find.find(obj), [obj]) if not isinstance(obj, Literal) else [obj]
        for subj_variant in subj_variants:
            for obj_variant in obj_variants:
                triple = (subj_variant, pred, obj_variant)
                if triple not in materialized:
                    materialized.add(triple)

    for members in nontrivial_groups:
        representative = members[0]
        for left, right in (
            [(representative, representative)]
            + [(representative, member) for member in members[1:]]
            + [(member, representative) for member in members[1:]]
            + [(member, member) for member in members[1:]]
        ):
            triple = (left, OWL.sameAs, right)
            if triple not in materialized:
                materialized.add(triple)
    if incremental_state is not None:
        affected_subjects: List[Identifier] = []
        for members in nontrivial_groups:
            affected_subjects.extend(member for member in members if not isinstance(member, Literal))
        if new_type_assertions is not None:
            affected_subjects.extend(subj for subj, _class_term in new_type_assertions if not isinstance(subj, Literal))
        _refresh_sameas_incremental_state_subjects(
            materialized,
            state=incremental_state,
            has_key_axioms=has_key_axioms,
            subjects=list(dict.fromkeys(affected_subjects)),
            classes=list(active_classes) if active_classes is not None else list(relevant_classes),
        )
    return len(materialized) != before_len


def collect_sameas_equivalence_map(
    graph: Graph,
) -> Dict[Identifier, List[Identifier]]:
    union_find = _UnionFind()
    for subj, _pred, obj in graph.triples((None, OWL.sameAs, None)):
        if isinstance(subj, Literal) or isinstance(obj, Literal):
            continue
        union_find.add(subj)
        union_find.add(obj)
        union_find.union(subj, obj)

    groups = union_find.groups()
    equivalence_map: Dict[Identifier, List[Identifier]] = {}
    for members in groups.values():
        for member in members:
            equivalence_map[member] = members
    return equivalence_map


def collect_sameas_canonicalization(
    graph: Graph,
) -> Tuple[Dict[Identifier, Identifier], Dict[Identifier, Tuple[Identifier, ...]]]:
    union_find = _UnionFind()
    for subj, _pred, obj in graph.triples((None, OWL.sameAs, None)):
        if isinstance(subj, Literal) or isinstance(obj, Literal):
            continue
        union_find.add(subj)
        union_find.add(obj)
        union_find.union(subj, obj)

    groups = union_find.groups()
    canonical_map: Dict[Identifier, Identifier] = {}
    members_by_canonical: Dict[Identifier, Tuple[Identifier, ...]] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        canonical = members[0]
        frozen_members = tuple(members)
        members_by_canonical[canonical] = frozen_members
        for member in members:
            canonical_map[member] = canonical
    return canonical_map, members_by_canonical


def collect_native_identity_canonicalization(
    *,
    ontology_graph: Graph,
    native_abox: NativeABox,
    explicit_sameas: bool,
    has_key_axioms: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
    enable_haskey: bool = False,
    max_haskey_iterations: int = 4,
) -> Tuple[Dict[Identifier, Identifier], Dict[Identifier, Tuple[Identifier, ...]]]:
    mapping = native_abox.mapping
    union_find = _UnionFind()
    forbidden_pairs: set[Tuple[Identifier, Identifier]] = set()

    if enable_haskey:
        for left, right in _collect_all_different_pairs(ontology_graph):
            forbidden_pairs.add(tuple(sorted((left, right), key=_term_sort_key)))
        for left, _pred, right in ontology_graph.triples((None, OWL.differentFrom, None)):
            if isinstance(left, Literal) or isinstance(right, Literal):
                continue
            forbidden_pairs.add(tuple(sorted((left, right), key=_term_sort_key)))

    def _can_union(left: Identifier, right: Identifier) -> bool:
        if not forbidden_pairs:
            return True
        if left == right:
            return True
        root_left = union_find.find(left)
        root_right = union_find.find(right)
        if root_left == root_right:
            return True
        ordered = tuple(sorted((root_left, root_right), key=_term_sort_key))
        return ordered not in forbidden_pairs

    if explicit_sameas:
        sameas_prop_idx = mapping.prop_to_idx.get(OWL.sameAs)
        if sameas_prop_idx is not None and native_abox.edge_prop.size:
            edge_prop = native_abox.edge_prop.astype(np.int64, copy=False)
            edge_src = native_abox.edge_src.astype(np.int64, copy=False)
            edge_dst = native_abox.edge_dst.astype(np.int64, copy=False)
            sameas_mask = edge_prop == sameas_prop_idx
            sameas_src = edge_src[sameas_mask]
            sameas_dst = edge_dst[sameas_mask]
            node_terms = mapping.node_terms
            for src_idx, dst_idx in zip(sameas_src.tolist(), sameas_dst.tolist()):
                subj = node_terms[src_idx]
                obj = node_terms[dst_idx]
                if isinstance(subj, Literal) or isinstance(obj, Literal):
                    continue
                union_find.add(subj)
                union_find.add(obj)
                union_find.union(subj, obj)

    if enable_haskey and has_key_axioms:
        type_src = native_abox.type_src.astype(np.int64, copy=False)
        type_cls = native_abox.type_cls.astype(np.int64, copy=False)
        edge_src = native_abox.edge_src.astype(np.int64, copy=False)
        edge_prop = native_abox.edge_prop.astype(np.int64, copy=False)
        edge_dst = native_abox.edge_dst.astype(np.int64, copy=False)

        relevant_class_idx_to_key_prop_indices: Dict[int, Tuple[int, ...]] = {}
        key_prop_idx_set: set[int] = set()
        for class_term, key_props in has_key_axioms.items():
            class_idx = mapping.class_to_idx.get(class_term)
            if class_idx is None:
                continue
            prop_indices = tuple(
                mapping.prop_to_idx[prop]
                for prop in key_props
                if prop in mapping.prop_to_idx
            )
            if not prop_indices:
                continue
            relevant_class_idx_to_key_prop_indices[class_idx] = prop_indices
            key_prop_idx_set.update(prop_indices)

        members_by_class_idx: Dict[int, List[int]] = defaultdict(list)
        for subj_idx, class_idx in zip(type_src.tolist(), type_cls.tolist()):
            if class_idx in relevant_class_idx_to_key_prop_indices:
                members_by_class_idx[class_idx].append(subj_idx)

        key_subject_idx_set: set[int] = set()
        for class_idx, members in members_by_class_idx.items():
            if class_idx not in relevant_class_idx_to_key_prop_indices:
                continue
            if len(members) < 2:
                continue
            key_subject_idx_set.update(members)

        property_values_by_subject_prop_idx: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        if key_subject_idx_set and key_prop_idx_set:
            for subj_idx, prop_idx, obj_idx in zip(edge_src.tolist(), edge_prop.tolist(), edge_dst.tolist()):
                if subj_idx not in key_subject_idx_set or prop_idx not in key_prop_idx_set:
                    continue
                property_values_by_subject_prop_idx[(subj_idx, prop_idx)].append(obj_idx)

        class_key_specs: List[Tuple[int, Tuple[int, ...]]] = []
        for class_idx, prop_indices in relevant_class_idx_to_key_prop_indices.items():
            class_key_specs.append((class_idx, prop_indices))

        def _canonicalize_node_idx(node_idx: int) -> Tuple[str, str]:
            term = mapping.node_terms[node_idx]
            if isinstance(term, Literal):
                return ("L", term.n3())
            representative = union_find.find(term)
            return ("I", _render_term(representative))

        for _ in range(max_haskey_iterations):
            changed = False
            for class_idx, prop_indices in class_key_specs:
                members = members_by_class_idx.get(class_idx, [])
                if len(members) < 2:
                    continue
                grouped_subjects: Dict[Tuple[Tuple[int, Tuple[Tuple[str, str], ...]], ...], List[int]] = defaultdict(list)
                for subj_idx in members:
                    signature_parts: List[Tuple[int, Tuple[Tuple[str, str], ...]]] = []
                    complete = True
                    for prop_idx in prop_indices:
                        values = property_values_by_subject_prop_idx.get((subj_idx, prop_idx), [])
                        if not values:
                            complete = False
                            break
                        normalized_values = tuple(sorted({_canonicalize_node_idx(obj_idx) for obj_idx in values}))
                        signature_parts.append((prop_idx, normalized_values))
                    if complete:
                        grouped_subjects[tuple(signature_parts)].append(subj_idx)
                for grouped in grouped_subjects.values():
                    if len(grouped) < 2:
                        continue
                    representative_term = mapping.node_terms[grouped[0]]
                    for other_idx in grouped[1:]:
                        other_term = mapping.node_terms[other_idx]
                        if _can_union(representative_term, other_term) and union_find.union(representative_term, other_term):
                            changed = True
            if not changed:
                break

    groups = union_find.groups()
    canonical_map: Dict[Identifier, Identifier] = {}
    members_by_canonical: Dict[Identifier, Tuple[Identifier, ...]] = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        canonical = members[0]
        frozen_members = tuple(members)
        members_by_canonical[canonical] = frozen_members
        for member in members:
            canonical_map[member] = canonical
    return canonical_map, members_by_canonical


def _has_differentfrom_pair(
    graph: Graph,
    left: Identifier,
    right: Identifier,
) -> bool:
    return (
        (left, OWL.differentFrom, right) in graph
        or (right, OWL.differentFrom, left) in graph
    )


def _collect_all_different_pairs(
    graph: Graph,
) -> List[Tuple[Identifier, Identifier]]:
    pairs: set[Tuple[Identifier, Identifier]] = set()
    for all_diff in graph.subjects(RDF.type, OWL.AllDifferent):
        members_head = graph.value(all_diff, OWL.distinctMembers)
        if not isinstance(members_head, BNode):
            continue
        members = [member for member in Collection(graph, members_head) if not isinstance(member, Literal)]
        for i, left in enumerate(members):
            for right in members[i + 1 :]:
                ordered = tuple(sorted((left, right), key=_term_sort_key))
                pairs.add(ordered)
    return sorted(pairs, key=lambda pair: (_term_sort_key(pair[0]), _term_sort_key(pair[1])))


def materialize_reflexive_property_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    reflexive_props: Optional[Sequence[URIRef]] = None,
) -> Graph:
    """
    Materialize reflexive object property assertions `(x, R, x)` for every
    non-literal node term appearing in the current ABox, whenever `R` is marked
    as `owl:ReflexiveProperty`.
    """

    if reflexive_props is None:
        reflexive_props = sorted(
            {
                prop
                for prop, _pred, _obj in ontology_graph.triples((None, RDF.type, OWL.ReflexiveProperty))
                if isinstance(prop, URIRef)
            },
            key=str,
        )
    if not reflexive_props:
        return _copy_graph(data_graph)

    node_terms: set[Identifier] = set()
    for subj, pred, obj in data_graph:
        if not isinstance(subj, Literal):
            node_terms.add(subj)
        if pred == RDF.type:
            continue
        if not isinstance(obj, Literal):
            node_terms.add(obj)

    materialized = _copy_graph(data_graph)
    _materialize_reflexive_property_closure_in_place(
        materialized,
        reflexive_props=reflexive_props,
        node_terms=node_terms,
    )
    return materialized


def _materialize_reflexive_property_closure_in_place(
    materialized: Graph,
    *,
    reflexive_props: Sequence[URIRef],
    node_terms: Optional[set[Identifier]] = None,
    new_triples: Optional[List[Tuple[Identifier, Identifier, Identifier]]] = None,
) -> bool:
    if node_terms is None:
        node_terms = set()
        for subj, pred, obj in materialized:
            if not isinstance(subj, Literal):
                node_terms.add(subj)
            if pred != RDF.type and not isinstance(obj, Literal):
                node_terms.add(obj)
    changed = False
    for prop in reflexive_props:
        for node_term in sorted(node_terms, key=_term_sort_key):
            triple = (node_term, prop, node_term)
            if triple not in materialized:
                materialized.add(triple)
                changed = True
                if new_triples is not None:
                    new_triples.append(triple)
    return changed


def _extract_conjunctive_singleton_nominal_members(
    ontology_graph: Graph,
    expr: Identifier,
    *,
    visited: Optional[set[Identifier]] = None,
) -> List[Identifier]:
    if visited is None:
        visited = set()
    if expr in visited:
        return []
    visited.add(expr)

    singleton_member = _extract_singleton_nominal_member(ontology_graph, expr)
    if singleton_member is not None:
        return [singleton_member]

    if not isinstance(expr, BNode):
        return []

    members: List[Identifier] = []
    intersection_head = ontology_graph.value(expr, OWL.intersectionOf)
    if isinstance(intersection_head, BNode):
        for member in Collection(ontology_graph, intersection_head):
            members.extend(
                _extract_conjunctive_singleton_nominal_members(
                    ontology_graph,
                    member,
                    visited=visited,
                )
            )
    return list(dict.fromkeys(members))


def _collect_functional_property_terms(ontology_graph: Graph) -> set[URIRef]:
    return {
        prop
        for prop, _pred, _obj in ontology_graph.triples((None, RDF.type, OWL.FunctionalProperty))
        if isinstance(prop, URIRef)
    }


def _extract_singleton_literal_oneof_member(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[Literal]:
    member = _extract_singleton_oneof_member(ontology_graph, expr)
    if not isinstance(member, Literal):
        return None
    return member


def _extract_conjunctive_functional_data_requirements(
    ontology_graph: Graph,
    expr: Identifier,
    *,
    functional_properties: Optional[set[URIRef]] = None,
    visited: Optional[set[Identifier]] = None,
) -> List[Tuple[URIRef, Literal]]:
    if functional_properties is None:
        functional_properties = _collect_functional_property_terms(ontology_graph)
    if visited is None:
        visited = set()
    if expr in visited:
        return []
    visited.add(expr)

    if not isinstance(expr, BNode):
        return []

    requirements: List[Tuple[URIRef, Literal]] = []
    intersection_head = ontology_graph.value(expr, OWL.intersectionOf)
    if isinstance(intersection_head, BNode):
        for member in Collection(ontology_graph, intersection_head):
            requirements.extend(
                _extract_conjunctive_functional_data_requirements(
                    ontology_graph,
                    member,
                    functional_properties=functional_properties,
                    visited=visited,
                )
            )
        return sorted(
            dict.fromkeys(requirements),
            key=lambda item: (str(item[0]), item[1].n3()),
        )

    restriction_types = set(ontology_graph.objects(expr, RDF.type))
    if OWL.Restriction not in restriction_types:
        return []

    prop_expr = ontology_graph.value(expr, OWL.onProperty)
    try:
        prop_term, prop_direction = _resolve_property_expression(ontology_graph, prop_expr)
    except ValueError:
        return []
    if prop_direction != TraversalDirection.FORWARD or prop_term not in functional_properties:
        return []

    has_value = ontology_graph.value(expr, OWL.hasValue)
    if isinstance(has_value, Literal):
        requirements.append((prop_term, has_value))
        return requirements

    some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
    singleton_literal = _extract_singleton_literal_oneof_member(ontology_graph, some_filler)
    if singleton_literal is not None:
        requirements.append((prop_term, singleton_literal))

    return sorted(
        dict.fromkeys(requirements),
        key=lambda item: (str(item[0]), item[1].n3()),
    )


def _extract_conjunctive_exact_property_requirements(
    ontology_graph: Graph,
    expr: Identifier,
    *,
    visited: Optional[set[Identifier]] = None,
) -> List[Tuple[URIRef, Identifier]]:
    if visited is None:
        visited = set()
    if expr in visited:
        return []
    visited.add(expr)

    if not isinstance(expr, BNode):
        return []

    requirements: List[Tuple[URIRef, Identifier]] = []
    intersection_head = ontology_graph.value(expr, OWL.intersectionOf)
    if isinstance(intersection_head, BNode):
        for member in Collection(ontology_graph, intersection_head):
            requirements.extend(
                _extract_conjunctive_exact_property_requirements(
                    ontology_graph,
                    member,
                    visited=visited,
                )
            )
        return sorted(
            dict.fromkeys(requirements),
            key=lambda item: (str(item[0]), _term_sort_key(item[1])),
        )

    restriction_types = set(ontology_graph.objects(expr, RDF.type))
    if OWL.Restriction not in restriction_types:
        return []

    prop_expr = ontology_graph.value(expr, OWL.onProperty)
    try:
        prop_term, prop_direction = _resolve_property_expression(ontology_graph, prop_expr)
    except ValueError:
        return []
    if prop_direction != TraversalDirection.FORWARD:
        return []

    has_value = ontology_graph.value(expr, OWL.hasValue)
    if has_value is not None:
        requirements.append((prop_term, has_value))
        return requirements

    some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
    singleton_member = _extract_singleton_oneof_member(ontology_graph, some_filler)
    if singleton_member is not None:
        requirements.append((prop_term, singleton_member))

    return sorted(
        dict.fromkeys(requirements),
        key=lambda item: (str(item[0]), _term_sort_key(item[1])),
    )


def _collect_negative_property_assertions(
    graph: Graph,
) -> set[Tuple[Identifier, URIRef, Identifier]]:
    assertions: set[Tuple[Identifier, URIRef, Identifier]] = set()
    for assertion in graph.subjects(RDF.type, OWL.NegativePropertyAssertion):
        source = graph.value(assertion, OWL.sourceIndividual)
        prop = graph.value(assertion, OWL.assertionProperty)
        target_individual = graph.value(assertion, OWL.targetIndividual)
        target_value = graph.value(assertion, OWL.targetValue)
        if not isinstance(prop, URIRef) or source is None:
            continue
        if target_individual is not None:
            assertions.add((source, prop, target_individual))
        elif target_value is not None:
            assertions.add((source, prop, target_value))
    return assertions


def _collect_explicit_negative_class_assertions(
    graph: Graph,
) -> set[Tuple[Identifier, URIRef]]:
    assertions: set[Tuple[Identifier, URIRef]] = set()
    for source, prop, target in _collect_negative_property_assertions(graph):
        if prop != RDF.type or not isinstance(target, URIRef) or _is_datatype_term(target):
            continue
        assertions.add((source, target))
    for source, _pred, asserted_class in graph.triples((None, RDF.type, None)):
        complement_target = graph.value(asserted_class, OWL.complementOf)
        if not isinstance(complement_target, URIRef) or _is_datatype_term(complement_target):
            continue
        assertions.add((source, complement_target))
    return assertions


def _collect_named_disjoint_class_pairs(
    ontology_graph: Graph,
) -> List[Tuple[URIRef, URIRef]]:
    pairs: set[Tuple[URIRef, URIRef]] = set()
    for left, _pred, right in ontology_graph.triples((None, OWL.disjointWith, None)):
        if not isinstance(left, URIRef) or not isinstance(right, URIRef):
            continue
        if _is_datatype_term(left) or _is_datatype_term(right):
            continue
        if left == right:
            continue
        ordered = (left, right) if str(left) <= str(right) else (right, left)
        pairs.add(ordered)
    return sorted(pairs, key=lambda item: (str(item[0]), str(item[1])))


def _collect_named_complement_class_pairs(
    ontology_graph: Graph,
) -> List[Tuple[URIRef, URIRef]]:
    pairs: set[Tuple[URIRef, URIRef]] = set()

    def maybe_add_pair(left: Identifier, right: Identifier) -> None:
        if not isinstance(left, URIRef) or not isinstance(right, URIRef):
            return
        if _is_datatype_term(left) or _is_datatype_term(right):
            return
        if left == right:
            return
        ordered = (left, right) if str(left) <= str(right) else (right, left)
        pairs.add(ordered)

    for left, _pred, right in ontology_graph.triples((None, OWL.complementOf, None)):
        maybe_add_pair(left, right)

    for named_class, _pred, expr in ontology_graph.triples((None, OWL.equivalentClass, None)):
        if not isinstance(named_class, URIRef):
            continue
        complement_target = ontology_graph.value(expr, OWL.complementOf)
        if complement_target is not None:
            maybe_add_pair(named_class, complement_target)

    for expr, _pred, named_class in ontology_graph.triples((None, OWL.equivalentClass, None)):
        if not isinstance(named_class, URIRef):
            continue
        complement_target = ontology_graph.value(expr, OWL.complementOf)
        if complement_target is not None:
            maybe_add_pair(named_class, complement_target)

    return sorted(pairs, key=lambda item: (str(item[0]), str(item[1])))


def _collect_exact_named_complement_partner_map(
    ontology_graph: Graph,
) -> Dict[URIRef, URIRef]:
    partner_map: Dict[URIRef, URIRef] = {}
    for left, right in _collect_named_complement_class_pairs(ontology_graph):
        partner_map[left] = right
        partner_map[right] = left
    return partner_map


def _collect_safe_contrapositive_named_class_rules(
    ontology_graph: Graph,
) -> List[Tuple[URIRef, URIRef]]:
    """
    Collect a narrow contrapositive closure over already-supported sufficient
    rules.

    We only derive a rule when:
    - the original rule antecedent is an atomic named class U
    - the original rule consequent is a named class V
    - both U and V participate in exact named complement pairs

    If U == not(U_bar) and V_bar == not(V), then from U -> V we may safely
    derive V_bar -> U_bar.

    This intentionally avoids arbitrary dualization over unsupported query
    shapes. It relies only on exact named complements that already act as
    proof-carrying negative-side objects in the native fragment.
    """

    complement_partner = _collect_exact_named_complement_partner_map(ontology_graph)
    if not complement_partner:
        return []

    derived_rules: set[Tuple[URIRef, URIRef]] = set()
    rule_set = collect_normalized_sufficient_condition_rules(ontology_graph)
    for rule in rule_set.rules:
        antecedent = rule.antecedent
        if antecedent.kind != SufficientConditionKind.ATOMIC_CLASS:
            continue
        antecedent_class = antecedent.class_term
        consequent_class = rule.consequent_class
        if (
            antecedent_class is None
            or antecedent_class not in complement_partner
            or consequent_class not in complement_partner
        ):
            continue
        contraposed_antecedent = complement_partner[consequent_class]
        contraposed_consequent = complement_partner[antecedent_class]
        derived_rules.add((contraposed_antecedent, contraposed_consequent))

    return sorted(derived_rules, key=lambda item: (str(item[0]), str(item[1])))


def _collect_atomic_named_class_sufficient_rules(
    ontology_graph: Graph,
) -> List[Tuple[URIRef, URIRef]]:
    """
    Collect atomic named-class sufficient rules U -> V from the normalized
    sufficient-condition layer.

    These are safe to reuse during negative materialization because newly
    materialized positive named classes may trigger ordinary atomic subclass /
    equivalence consequences without requiring a second full RDFLib-driven pass.
    """

    derived_rules: set[Tuple[URIRef, URIRef]] = set()
    rule_set = collect_normalized_sufficient_condition_rules(ontology_graph)
    for rule in rule_set.rules:
        antecedent = rule.antecedent
        antecedent_class = antecedent.class_term
        consequent_class = rule.consequent_class
        if antecedent.kind != SufficientConditionKind.ATOMIC_CLASS:
            continue
        if not isinstance(antecedent_class, URIRef) or not isinstance(consequent_class, URIRef):
            continue
        if _is_datatype_term(antecedent_class) or _is_datatype_term(consequent_class):
            continue
        derived_rules.add((antecedent_class, consequent_class))
    return sorted(derived_rules, key=lambda item: (str(item[0]), str(item[1])))


def _extract_named_union_members(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[Tuple[URIRef, ...]]:
    union_head = ontology_graph.value(expr, OWL.unionOf)
    if not isinstance(union_head, BNode):
        return None
    members: List[URIRef] = []
    for member in Collection(ontology_graph, union_head):
        if not isinstance(member, URIRef) or _is_datatype_term(member):
            return None
        members.append(member)
    if not members:
        return None
    return tuple(dict.fromkeys(members))


def _collect_named_union_consequents(
    ontology_graph: Graph,
) -> Dict[URIRef, Tuple[URIRef, ...]]:
    """
    Collect exact named-class definitions of the form:

    - X equivalentClass union(A1, ..., An)

    restricted to named members only.
    """

    union_members_by_class: Dict[URIRef, Tuple[URIRef, ...]] = {}

    def maybe_record(named_class: Identifier, expr: Identifier) -> None:
        if not isinstance(named_class, URIRef) or _is_datatype_term(named_class):
            return
        members = _extract_named_union_members(ontology_graph, expr)
        if members is None:
            return
        union_members_by_class[named_class] = tuple(sorted(members, key=str))

    for named_class, _pred, expr in ontology_graph.triples((None, OWL.equivalentClass, None)):
        maybe_record(named_class, expr)
    for expr, _pred, named_class in ontology_graph.triples((None, OWL.equivalentClass, None)):
        maybe_record(named_class, expr)

    return union_members_by_class


def _collect_signed_union_resolution_rules(
    ontology_graph: Graph,
) -> List[Tuple[URIRef, Tuple[URIRef, ...], URIRef]]:
    """Compile deterministic signed rules from a supported RHS union.

    ``S subClassOf union(A1, ..., An)`` permits ``S(x)`` plus established
    ``not Aj(x)`` for every ``j != i`` to prove ``Ai(x)``.  This is not a
    tableau branch: every alternative but one has already been disproved.
    Keep the rule restricted to named source/member classes so the signed
    closure has stable, explicit vocabulary endpoints.
    """
    rules: set[Tuple[URIRef, Tuple[URIRef, ...], URIRef]] = set()

    def add(source: Identifier, expression: Identifier) -> None:
        if not isinstance(source, URIRef) or _is_datatype_term(source):
            return
        members = _extract_named_union_members(ontology_graph, expression)
        if members is None or len(members) < 2:
            return
        for consequent in members:
            exclusions = tuple(member for member in members if member != consequent)
            rules.add((source, exclusions, consequent))

    for left, _predicate, right in ontology_graph.triples((None, RDFS.subClassOf, None)):
        add(left, right)
    for left, _predicate, right in ontology_graph.triples((None, OWL.equivalentClass, None)):
        add(left, right)
        add(right, left)
    return sorted(
        rules,
        key=lambda rule: (str(rule[0]), tuple(map(str, rule[1])), str(rule[2])),
    )


def _collect_signed_anonymous_complement_rules(
    ontology_graph: Graph,
) -> Tuple[List[Tuple[URIRef, URIRef]], List[Tuple[URIRef, URIRef]]]:
    """Lower supported anonymous ``not NamedClass`` endpoints to signed bits.

    The two returned rule sets are ``positive -> negative`` and
    ``negative -> positive`` respectively.  A simple complement expression
    is decomposable, so allocating a synthetic class for it would add state
    without adding information.
    """
    positive_to_negative: set[Tuple[URIRef, URIRef]] = set()
    negative_to_positive: set[Tuple[URIRef, URIRef]] = set()

    def complement_member(expr: Identifier) -> Optional[URIRef]:
        target = ontology_graph.value(expr, OWL.complementOf)
        return target if isinstance(target, URIRef) and not _is_datatype_term(target) else None

    def add(left: Identifier, right: Identifier) -> None:
        left_complement = complement_member(left)
        right_complement = complement_member(right)
        if isinstance(left, URIRef) and not _is_datatype_term(left) and right_complement is not None:
            positive_to_negative.add((left, right_complement))
        if left_complement is not None and isinstance(right, URIRef) and not _is_datatype_term(right):
            negative_to_positive.add((left_complement, right))

    for left, _predicate, right in ontology_graph.triples((None, RDFS.subClassOf, None)):
        add(left, right)
    for left, _predicate, right in ontology_graph.triples((None, OWL.equivalentClass, None)):
        add(left, right)
        add(right, left)
    return (
        sorted(positive_to_negative, key=lambda item: (str(item[0]), str(item[1]))),
        sorted(negative_to_positive, key=lambda item: (str(item[0]), str(item[1]))),
    )


def _extract_named_intersection_members(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[Tuple[URIRef, ...]]:
    intersection_head = ontology_graph.value(expr, OWL.intersectionOf)
    if not isinstance(intersection_head, BNode):
        return None
    members: List[URIRef] = []
    for member in Collection(ontology_graph, intersection_head):
        if not isinstance(member, URIRef) or _is_datatype_term(member):
            return None
        members.append(member)
    if not members:
        return None
    return tuple(dict.fromkeys(members))


def _collect_named_intersection_consequents(
    ontology_graph: Graph,
) -> Dict[URIRef, Tuple[URIRef, ...]]:
    """
    Collect exact named-class definitions of the form:

    - X equivalentClass intersection(A1, ..., An)

    restricted to named members only.
    """

    intersection_members_by_class: Dict[URIRef, Tuple[URIRef, ...]] = {}

    def maybe_record(named_class: Identifier, expr: Identifier) -> None:
        if not isinstance(named_class, URIRef) or _is_datatype_term(named_class):
            return
        members = _extract_named_intersection_members(ontology_graph, expr)
        if members is None:
            return
        intersection_members_by_class[named_class] = tuple(sorted(members, key=str))

    for named_class, _pred, expr in ontology_graph.triples((None, OWL.equivalentClass, None)):
        maybe_record(named_class, expr)
    for expr, _pred, named_class in ontology_graph.triples((None, OWL.equivalentClass, None)):
        maybe_record(named_class, expr)

    return intersection_members_by_class


def _collect_safe_negative_union_bridge_rules(
    ontology_graph: Graph,
) -> List[Tuple[URIRef, URIRef]]:
    """
    Collect a narrow De Morgan-style bridge:

    If X == union(A1, ..., An) and NX == not(X) with NX named exactly, then
    derive NX -> not(Ai) for each named Ai.

    This is intentionally one-way and limited to named union members.
    """

    complement_partner = _collect_exact_named_complement_partner_map(ontology_graph)
    union_members_by_class = _collect_named_union_consequents(ontology_graph)
    bridge_rules: set[Tuple[URIRef, URIRef]] = set()
    for union_class, union_members in union_members_by_class.items():
        negative_witness = complement_partner.get(union_class)
        if negative_witness is None:
            continue
        for member in union_members:
            if member not in complement_partner:
                continue
            bridge_rules.add((negative_witness, member))
    return sorted(bridge_rules, key=lambda item: (str(item[0]), str(item[1])))


def _collect_safe_negative_union_reverse_bridge_specs(
    ontology_graph: Graph,
) -> List[Tuple[Tuple[URIRef, ...], URIRef]]:
    """
    Collect the reverse half of the narrow De Morgan bridge:

    If X == union(A1, ..., An) and NX == not(X) with NX named exactly, then
    from not(A1) & ... & not(An) we may derive NX, but only when every member
    Ai has an exact named complement witness.

    This stays within the same exact named complement fragment as the forward
    bridge and does not license arbitrary anonymous dualization.
    """

    complement_partner = _collect_exact_named_complement_partner_map(ontology_graph)
    union_members_by_class = _collect_named_union_consequents(ontology_graph)
    reverse_specs: List[Tuple[Tuple[URIRef, ...], URIRef]] = []
    for union_class, union_members in union_members_by_class.items():
        negative_witness = complement_partner.get(union_class)
        if negative_witness is None:
            continue
        negative_members: List[URIRef] = []
        for member in union_members:
            negative_member = complement_partner.get(member)
            if negative_member is None:
                negative_members = []
                break
            negative_members.append(negative_member)
        if not negative_members:
            continue
        reverse_specs.append((tuple(sorted(dict.fromkeys(negative_members), key=str)), negative_witness))
    return sorted(reverse_specs, key=lambda item: (str(item[1]), tuple(str(member) for member in item[0])))


def _negative_union_bridge_is_supported(
    ontology_graph: Graph,
    union_class: Identifier,
) -> bool:
    if not isinstance(union_class, URIRef) or _is_datatype_term(union_class):
        return False
    complement_partner = _collect_exact_named_complement_partner_map(ontology_graph)
    if union_class not in complement_partner:
        return False
    union_members = _collect_named_union_consequents(ontology_graph).get(union_class)
    if not union_members:
        return False
    return all(member in complement_partner for member in union_members)


def _negative_property_helper_term(prop_term: URIRef) -> URIRef:
    return URIRef(f"urn:dag:negative-property:{str(prop_term)}")


def _collect_negative_property_assertion_edges(
    graph: Graph,
    *,
    include_literals: bool,
) -> List[Tuple[URIRef, Identifier, Identifier]]:
    edges: List[Tuple[URIRef, Identifier, Identifier]] = []
    for source, prop_term, target in sorted(
        _collect_negative_property_assertions(graph),
        key=lambda item: (_term_sort_key(item[0]), str(item[1]), _term_sort_key(item[2])),
    ):
        if isinstance(target, Literal) and not include_literals:
            continue
        edges.append((_negative_property_helper_term(prop_term), source, target))
    return edges


def _collect_functional_property_terms_from_graph(graph: Graph) -> set[URIRef]:
    return {
        prop
        for prop, _pred, _obj in graph.triples((None, RDF.type, OWL.FunctionalProperty))
        if isinstance(prop, URIRef)
    }


def _extract_exact_restriction_filler(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[Identifier]:
    if not isinstance(expr, BNode):
        return None
    restriction_types = set(ontology_graph.objects(expr, RDF.type))
    if OWL.Restriction not in restriction_types:
        return None

    has_value = ontology_graph.value(expr, OWL.hasValue)
    if has_value is not None:
        return has_value

    some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
    if some_filler is None:
        return None
    return _extract_singleton_oneof_member(ontology_graph, some_filler)


def _collect_direct_subproperties(graph: Graph) -> Dict[URIRef, set[URIRef]]:
    super_to_subs: Dict[URIRef, set[URIRef]] = defaultdict(set)
    for child, _pred, parent in graph.triples((None, RDFS.subPropertyOf, None)):
        if not isinstance(child, URIRef) or not isinstance(parent, URIRef):
            continue
        super_to_subs[parent].add(child)
    return super_to_subs


def _collect_inverse_properties(graph: Graph) -> Dict[URIRef, set[URIRef]]:
    inverses: Dict[URIRef, set[URIRef]] = defaultdict(set)
    for left, _pred, right in graph.triples((None, OWL.inverseOf, None)):
        if not isinstance(left, URIRef) or not isinstance(right, URIRef):
            continue
        inverses[left].add(right)
        inverses[right].add(left)
    return inverses


def _collect_property_chains(graph: Graph) -> Dict[URIRef, List[Tuple[URIRef, ...]]]:
    chains: Dict[URIRef, List[Tuple[URIRef, ...]]] = defaultdict(list)
    for conclusion, _pred, list_head in graph.triples((None, OWL.propertyChainAxiom, None)):
        if not isinstance(conclusion, URIRef) or not isinstance(list_head, BNode):
            continue
        members: List[URIRef] = []
        for member in Collection(graph, list_head):
            if not isinstance(member, URIRef):
                members = []
                break
            members.append(member)
        if len(members) >= 2:
            chains[conclusion].append(tuple(members))
    return chains


def _collect_transitive_properties(graph: Graph) -> set[URIRef]:
    transitive_props: set[URIRef] = set()
    for prop, _pred, obj in graph.triples((None, RDF.type, OWL.TransitiveProperty)):
        if isinstance(prop, URIRef):
            transitive_props.add(prop)
    return transitive_props


def _build_transitive_property_families(
    subproperty_supers: Dict[URIRef, set[URIRef]],
    transitive_props: set[URIRef],
) -> Dict[URIRef, Tuple[URIRef, ...]]:
    families: Dict[URIRef, Tuple[URIRef, ...]] = {}
    if not transitive_props:
        return families

    members_by_super: Dict[URIRef, set[URIRef]] = defaultdict(set)
    for child_prop, super_props in subproperty_supers.items():
        for super_prop in super_props:
            members_by_super[super_prop].add(child_prop)

    for prop in transitive_props:
        family = set(members_by_super.get(prop, set()))
        family.add(prop)
        families[prop] = tuple(sorted(family, key=str))
    return families


def _collect_target_root_expressions(
    ontology_graph: Graph,
    target_term: URIRef,
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
    compile_context: Optional[OntologyCompileContext] = None,
) -> List[Identifier]:
    if compile_context is not None:
        cache_key = (
            dependency_analysis.canonical_map.get(target_term, target_term)
            if dependency_analysis is not None
            else target_term
        )
        cached = compile_context.target_root_expressions_cache.get(cache_key)
        if cached is not None:
            return list(cached)

    if dependency_analysis is None:
        equivalent_members = collect_named_class_equivalence_members(ontology_graph)
        canonical_map = collect_named_class_canonical_map(ontology_graph)
    else:
        equivalent_members = dependency_analysis.equivalence_members
        canonical_map = dependency_analysis.canonical_map
    target_canonical = canonical_map.get(target_term, target_term)
    target_component = equivalent_members.get(target_canonical, [target_term])

    root_exprs: List[Identifier] = []
    for member in target_component:
        root_exprs.extend(ontology_graph.objects(member, RDFS.subClassOf))
        root_exprs.extend(
            expr
            for expr in ontology_graph.objects(member, OWL.equivalentClass)
            if canonical_map.get(expr, expr) != target_canonical
        )
        root_exprs.extend(ontology_graph.objects(member, OWL.intersectionOf))
        root_exprs.extend(
            expr
            for expr in ontology_graph.objects(member, OWL.disjointWith)
            if canonical_map.get(expr, expr) != target_canonical
        )
        root_exprs.extend(
            expr
            for expr in ontology_graph.subjects(OWL.disjointWith, member)
            if canonical_map.get(expr, expr) != target_canonical
        )
    if compile_context is not None:
        compile_context.target_root_expressions_cache[target_canonical] = list(root_exprs)
    return root_exprs


def collect_referenced_named_classes_for_class(
    ontology_graph: Graph,
    target_class: str | URIRef,
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
    compile_context: Optional[OntologyCompileContext] = None,
) -> List[URIRef]:
    """
    Collect named classes reachable from the target class's query surface.

    This follows the same compiler-visible surfaces as the current DAG path and
    recursively expands through referenced named-class definitions. The result
    is useful for targeted helper materialization.
    """

    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    if dependency_analysis is None:
        canonical_map = collect_named_class_canonical_map(ontology_graph)
        equivalent_members = collect_named_class_equivalence_members(ontology_graph)
    else:
        canonical_map = dependency_analysis.canonical_map
        equivalent_members = dependency_analysis.equivalence_members
    target_canonical = canonical_map.get(target_term, target_term)

    visited: set[Identifier] = set()
    class_terms: set[URIRef] = {target_canonical}
    stack: List[Identifier] = list(
        _collect_target_root_expressions(
            ontology_graph,
            target_term,
            dependency_analysis=dependency_analysis,
            compile_context=compile_context,
        )
    ) or [target_term]

    while stack:
        expr = stack.pop()
        if expr in visited:
            continue
        visited.add(expr)

        if isinstance(expr, URIRef) and not _is_datatype_term(expr):
            canonical_expr = canonical_map.get(expr, expr)
            class_terms.add(canonical_expr)

        for head in ontology_graph.objects(expr, OWL.intersectionOf):
            if isinstance(head, BNode):
                stack.extend(Collection(ontology_graph, head))

        for head in ontology_graph.objects(expr, OWL.unionOf):
            if isinstance(head, BNode):
                stack.extend(Collection(ontology_graph, head))

        stack.extend(ontology_graph.objects(expr, OWL.complementOf))

        restriction_types = set(ontology_graph.objects(expr, RDF.type))
        if OWL.Restriction in restriction_types:
            some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
            all_filler = ontology_graph.value(expr, OWL.allValuesFrom)
            on_class = ontology_graph.value(expr, OWL.onClass)
            if some_filler is not None:
                stack.append(some_filler)
            if all_filler is not None:
                stack.append(all_filler)
            if on_class is not None:
                stack.append(on_class)

        if isinstance(expr, URIRef):
            expr_canonical = canonical_map.get(expr, expr)
            for member in equivalent_members.get(expr_canonical, [expr]):
                stack.extend(ontology_graph.objects(member, RDFS.subClassOf))
                stack.extend(
                    eq_expr
                    for eq_expr in ontology_graph.objects(member, OWL.equivalentClass)
                    if canonical_map.get(eq_expr, eq_expr) != expr_canonical
                )
                for head in ontology_graph.objects(member, OWL.intersectionOf):
                    if isinstance(head, BNode):
                        stack.extend(Collection(ontology_graph, head))
                for head in ontology_graph.objects(member, OWL.unionOf):
                    if isinstance(head, BNode):
                        stack.extend(Collection(ontology_graph, head))
                stack.extend(ontology_graph.objects(member, OWL.disjointWith))
                stack.extend(
                    disjoint_expr
                    for disjoint_expr in ontology_graph.subjects(OWL.disjointWith, member)
                    if disjoint_expr != member
                )
        elif isinstance(expr, BNode):
            stack.extend(ontology_graph.objects(expr, RDFS.subClassOf))
            stack.extend(eq_expr for eq_expr in ontology_graph.objects(expr, OWL.equivalentClass) if eq_expr != expr)
            stack.extend(ontology_graph.objects(expr, OWL.disjointWith))
            stack.extend(
                disjoint_expr
                for disjoint_expr in ontology_graph.subjects(OWL.disjointWith, expr)
                if disjoint_expr != expr
            )

    return sorted(class_terms, key=str)


def collect_referenced_named_classes_for_classes(
    ontology_graph: Graph,
    target_classes: Sequence[str | URIRef],
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
    compile_context: Optional[OntologyCompileContext] = None,
) -> List[URIRef]:
    class_terms: set[URIRef] = set()
    for target_class in target_classes:
        class_terms.update(
            collect_referenced_named_classes_for_class(
                ontology_graph,
                target_class,
                dependency_analysis=dependency_analysis,
                compile_context=compile_context,
            )
        )
    return sorted(class_terms, key=str)


def collect_referenced_properties_for_class(
    ontology_graph: Graph,
    target_class: str | URIRef,
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
) -> List[URIRef]:
    """
    Collect the properties directly referenced by a target class query.

    This follows the same definitional surfaces the current compiler uses:
    subclass/equivalent/intersection/complement/disjoint expressions and
    property restrictions reachable from the target class.
    """

    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    if dependency_analysis is None:
        canonical_map = collect_named_class_canonical_map(ontology_graph)
        equivalent_members = collect_named_class_equivalence_members(ontology_graph)
    else:
        canonical_map = dependency_analysis.canonical_map
        equivalent_members = dependency_analysis.equivalence_members
    visited: set[Identifier] = set()
    props: set[URIRef] = set()
    stack: List[Identifier] = list(
        _collect_target_root_expressions(
            ontology_graph,
            target_term,
            dependency_analysis=dependency_analysis,
        )
    ) or [target_term]

    while stack:
        expr = stack.pop()
        if expr in visited:
            continue
        visited.add(expr)

        for head in ontology_graph.objects(expr, OWL.intersectionOf):
            if isinstance(head, BNode):
                stack.extend(Collection(ontology_graph, head))

        for head in ontology_graph.objects(expr, OWL.unionOf):
            if isinstance(head, BNode):
                stack.extend(Collection(ontology_graph, head))

        stack.extend(ontology_graph.objects(expr, OWL.complementOf))

        restriction_types = set(ontology_graph.objects(expr, RDF.type))
        if OWL.Restriction in restriction_types:
            prop_expr = ontology_graph.value(expr, OWL.onProperty)
            prop, prop_direction = _resolve_property_expression(ontology_graph, prop_expr)
            if isinstance(prop, URIRef):
                props.add(prop)
            some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
            all_filler = ontology_graph.value(expr, OWL.allValuesFrom)
            if some_filler is not None:
                stack.append(some_filler)
            if all_filler is not None:
                stack.append(all_filler)

        if isinstance(expr, URIRef):
            expr_canonical = canonical_map.get(expr, expr)
            for member in equivalent_members.get(expr_canonical, [expr]):
                stack.extend(ontology_graph.objects(member, RDFS.subClassOf))
                stack.extend(
                    eq_expr
                    for eq_expr in ontology_graph.objects(member, OWL.equivalentClass)
                    if canonical_map.get(eq_expr, eq_expr) != expr_canonical
                )
                for head in ontology_graph.objects(member, OWL.intersectionOf):
                    if isinstance(head, BNode):
                        stack.extend(Collection(ontology_graph, head))
                for head in ontology_graph.objects(member, OWL.unionOf):
                    if isinstance(head, BNode):
                        stack.extend(Collection(ontology_graph, head))
                stack.extend(ontology_graph.objects(member, OWL.disjointWith))
                stack.extend(
                    disjoint_expr
                    for disjoint_expr in ontology_graph.subjects(OWL.disjointWith, member)
                    if disjoint_expr != member
                )
        elif isinstance(expr, BNode):
            stack.extend(ontology_graph.objects(expr, RDFS.subClassOf))
            stack.extend(eq_expr for eq_expr in ontology_graph.objects(expr, OWL.equivalentClass) if eq_expr != expr)
            stack.extend(ontology_graph.objects(expr, OWL.disjointWith))
            stack.extend(
                disjoint_expr
                for disjoint_expr in ontology_graph.subjects(OWL.disjointWith, expr)
                if disjoint_expr != expr
            )

    return sorted(props, key=str)


def collect_referenced_properties_for_classes(
    ontology_graph: Graph,
    target_classes: Sequence[str | URIRef],
) -> List[URIRef]:
    props: set[URIRef] = set()
    for target_class in target_classes:
        props.update(collect_referenced_properties_for_class(ontology_graph, target_class))
    return sorted(props, key=str)


def collect_direct_named_class_dependencies(
    ontology_graph: Graph,
    target_class: str | URIRef,
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
) -> List[URIRef]:
    """
    Collect only the direct named-class dependencies visible from the target
    class definition surface, without recursively expanding those dependencies.
    """

    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    if dependency_analysis is None:
        canonical_map = collect_named_class_canonical_map(ontology_graph)
        equivalent_members = collect_named_class_equivalence_members(ontology_graph)
    else:
        canonical_map = dependency_analysis.canonical_map
        equivalent_members = dependency_analysis.equivalence_members
    target_canonical = canonical_map.get(target_term, target_term)
    dependencies: set[URIRef] = set()
    visited: set[Identifier] = set()
    stack: List[Identifier] = list(
        _collect_target_root_expressions(
            ontology_graph,
            target_term,
            dependency_analysis=dependency_analysis,
        )
    ) or [target_term]

    while stack:
        expr = stack.pop()
        if expr in visited:
            continue
        visited.add(expr)

        if isinstance(expr, URIRef) and not _is_datatype_term(expr):
            expr_canonical = canonical_map.get(expr, expr)
            if expr_canonical != target_canonical:
                dependencies.add(expr_canonical)
            continue

        for head in ontology_graph.objects(expr, OWL.intersectionOf):
            if isinstance(head, BNode):
                stack.extend(Collection(ontology_graph, head))

        for head in ontology_graph.objects(expr, OWL.unionOf):
            if isinstance(head, BNode):
                stack.extend(Collection(ontology_graph, head))

        stack.extend(ontology_graph.objects(expr, OWL.complementOf))

        restriction_types = set(ontology_graph.objects(expr, RDF.type))
        if OWL.Restriction in restriction_types:
            some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
            all_filler = ontology_graph.value(expr, OWL.allValuesFrom)
            on_class = ontology_graph.value(expr, OWL.onClass)
            if some_filler is not None:
                stack.append(some_filler)
            if all_filler is not None:
                stack.append(all_filler)
            if on_class is not None:
                stack.append(on_class)

        if isinstance(expr, BNode):
            stack.extend(ontology_graph.objects(expr, RDFS.subClassOf))
            stack.extend(eq_expr for eq_expr in ontology_graph.objects(expr, OWL.equivalentClass) if eq_expr != expr)
            stack.extend(ontology_graph.objects(expr, OWL.disjointWith))
            stack.extend(
                disjoint_expr
                for disjoint_expr in ontology_graph.subjects(OWL.disjointWith, expr)
                if disjoint_expr != expr
            )
        elif isinstance(expr, URIRef):
            expr_canonical = canonical_map.get(expr, expr)
            for member in equivalent_members.get(expr_canonical, [expr]):
                stack.extend(ontology_graph.objects(member, RDFS.subClassOf))

    return sorted(dependencies, key=str)


def analyze_named_class_dependencies(
    ontology_graph: Graph,
) -> NamedClassDependencyAnalysis:
    named_classes = collect_named_class_terms(ontology_graph)

    union_find = _UnionFind()
    for class_term in named_classes:
        union_find.add(class_term)

    for subj, _pred, obj in ontology_graph.triples((None, OWL.equivalentClass, None)):
        if not isinstance(subj, URIRef) or not isinstance(obj, URIRef):
            continue
        if _is_datatype_term(subj) or _is_datatype_term(obj):
            continue
        union_find.add(subj)
        union_find.add(obj)
        union_find.union(subj, obj)

    groups: Dict[URIRef, List[URIRef]] = {}
    for class_term in named_classes:
        representative = union_find.find(class_term)
        groups.setdefault(representative, []).append(class_term)

    equivalence_members: Dict[URIRef, List[URIRef]] = {}
    for members in groups.values():
        canonical = min(members, key=str)
        equivalence_members[canonical] = sorted(members, key=str)
    canonical_map: Dict[URIRef, URIRef] = {}
    for canonical, members in equivalence_members.items():
        for member in members:
            canonical_map[member] = canonical

    partial_analysis = NamedClassDependencyAnalysis(
        named_classes=sorted({canonical_map.get(term, term) for term in named_classes}, key=str),
        equivalence_members=equivalence_members,
        canonical_map=canonical_map,
        direct_dependencies={},
        cycle_components=[],
        cycle_component_by_class={},
        reaches_cycle_by_class={},
    )

    direct_dependencies: Dict[URIRef, List[URIRef]] = {}
    reverse_adjacency: Dict[URIRef, Set[URIRef]] = {
        class_term: set() for class_term in partial_analysis.named_classes
    }
    for class_term in partial_analysis.named_classes:
        deps = collect_direct_named_class_dependencies(
            ontology_graph,
            class_term,
            dependency_analysis=partial_analysis,
        )
        direct_dependencies[class_term] = deps
        for dep in deps:
            reverse_adjacency.setdefault(dep, set()).add(class_term)

    visited: Set[URIRef] = set()
    finish_order: List[URIRef] = []
    for start in partial_analysis.named_classes:
        if start in visited:
            continue
        stack: List[Tuple[URIRef, bool]] = [(start, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                finish_order.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for neighbor in sorted(direct_dependencies.get(node, ()), key=str, reverse=True):
                if neighbor not in visited:
                    stack.append((neighbor, False))

    assigned: Set[URIRef] = set()
    cycle_components: List[List[URIRef]] = []
    cycle_component_by_class: Dict[URIRef, List[URIRef]] = {}
    for start in reversed(finish_order):
        if start in assigned:
            continue
        component: List[URIRef] = []
        stack = [start]
        assigned.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in sorted(reverse_adjacency.get(node, ()), key=str, reverse=True):
                if neighbor not in assigned:
                    assigned.add(neighbor)
                    stack.append(neighbor)

        component = sorted(component, key=str)
        if len(component) > 1 or (
            component and component[0] in set(direct_dependencies.get(component[0], ()))
        ):
            cycle_components.append(component)
            for class_term in component:
                cycle_component_by_class[class_term] = component

    reaches_cycle_by_class: Dict[URIRef, bool] = {}

    def reaches_cycle(class_term: URIRef) -> bool:
        cached = reaches_cycle_by_class.get(class_term)
        if cached is not None:
            return cached
        if class_term in cycle_component_by_class:
            reaches_cycle_by_class[class_term] = True
            return True
        reaches_cycle_by_class[class_term] = False
        result = any(reaches_cycle(dep) for dep in direct_dependencies.get(class_term, ()))
        reaches_cycle_by_class[class_term] = result
        return result

    for class_term in partial_analysis.named_classes:
        reaches_cycle(class_term)

    return NamedClassDependencyAnalysis(
        named_classes=partial_analysis.named_classes,
        equivalence_members=equivalence_members,
        canonical_map=canonical_map,
        direct_dependencies=direct_dependencies,
        cycle_components=cycle_components,
        cycle_component_by_class=cycle_component_by_class,
        reaches_cycle_by_class=reaches_cycle_by_class,
    )


def build_ontology_compile_context(
    ontology_graph: Graph,
    *,
    schema_graph: Optional[Graph] = None,
    sameas_source_graph: Optional[Graph] = None,
) -> OntologyCompileContext:
    analysis_graph = schema_graph if schema_graph is not None and len(schema_graph) > 0 else ontology_graph
    sameas_graph = sameas_source_graph if sameas_source_graph is not None else ontology_graph
    dependency_analysis = analyze_named_class_dependencies(analysis_graph)
    direct_subs = _collect_direct_subproperties(analysis_graph)
    transitive_subproperty_closure: Dict[URIRef, Tuple[URIRef, ...]] = {}
    for prop in direct_subs:
        seen: set[URIRef] = set()
        stack = list(direct_subs.get(prop, ()))
        while stack:
            child = stack.pop()
            if child in seen:
                continue
            seen.add(child)
            stack.extend(direct_subs.get(child, ()))
        transitive_subproperty_closure[prop] = tuple(sorted(seen, key=str))
    return OntologyCompileContext(
        dependency_analysis=dependency_analysis,
        direct_subs=direct_subs,
        transitive_subproperty_closure=transitive_subproperty_closure,
        inverse_props=_collect_inverse_properties(analysis_graph),
        chains_by_conclusion=_collect_property_chains(analysis_graph),
        transitive_props=_collect_transitive_properties(analysis_graph),
        functional_props=_collect_functional_property_terms_from_graph(analysis_graph),
        sameas_equivalence_map=collect_sameas_equivalence_map(sameas_graph),
        property_axioms=collect_property_expression_axioms(analysis_graph),
        subclass_supers=_compute_transitive_super_map(analysis_graph, RDFS.subClassOf),
    )


def collect_named_class_dependency_cycles(
    ontology_graph: Graph,
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
) -> List[List[URIRef]]:
    analysis = dependency_analysis or analyze_named_class_dependencies(ontology_graph)
    return analysis.cycle_components


def class_is_in_named_dependency_cycle(
    ontology_graph: Graph,
    target_class: str | URIRef,
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
) -> bool:
    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    analysis = dependency_analysis or analyze_named_class_dependencies(ontology_graph)
    canonical_map = analysis.canonical_map
    target_canonical = canonical_map.get(target_term, target_term)
    return target_canonical in analysis.cycle_component_by_class


def get_named_class_dependency_cycle_component(
    ontology_graph: Graph,
    target_class: str | URIRef,
    *,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
) -> List[URIRef]:
    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    analysis = dependency_analysis or analyze_named_class_dependencies(ontology_graph)
    canonical_map = analysis.canonical_map
    target_canonical = canonical_map.get(target_term, target_term)
    return analysis.cycle_component_by_class.get(target_canonical, [])


def compute_target_dependency_closure(
    ontology_graph: Graph,
    mapping: RDFKGraphMapping,
    target_classes: Sequence[str | URIRef],
) -> TargetDependencyClosure:
    reports = [
        build_dag_dependency_report(ontology_graph, mapping, target_class)
        for target_class in target_classes
    ]
    target_terms = sorted({report.target_class for report in reports}, key=str)
    referenced_named_classes = sorted(
        {
            class_term
            for report in reports
            for class_term in report.referenced_named_classes
        },
        key=str,
    )
    inferable_named_classes = sorted(
        {
            class_term
            for report in reports
            for class_term in report.inferable_named_classes
        },
        key=str,
    )
    referenced_properties = sorted(
        {
            prop
            for report in reports
            for prop in report.referenced_properties
        },
        key=str,
    )
    return TargetDependencyClosure(
        target_classes=target_terms,
        referenced_named_classes=referenced_named_classes,
        inferable_named_classes=inferable_named_classes,
        referenced_properties=referenced_properties,
    )


def compute_relevant_role_property_closure(
    ontology_graph: Graph,
    seed_properties: Sequence[URIRef],
) -> List[URIRef]:
    """
    Compute the backwards dependency closure of properties needed to derive the
    queried role constraints.

    If the query references property R, then the closure includes:
    - subproperties P with P ⊑ R
    - inverse-linked properties that can derive R
    - chain antecedents for any chain concluding in R
    - recursively, the dependencies of all of the above
    """

    super_to_subs = _collect_direct_subproperties(ontology_graph)
    inverses = _collect_inverse_properties(ontology_graph)
    chains_by_conclusion = _collect_property_chains(ontology_graph)
    transitive_props = _collect_transitive_properties(ontology_graph)

    relevant: set[URIRef] = {prop for prop in seed_properties if isinstance(prop, URIRef)}
    queue: List[URIRef] = list(relevant)

    while queue:
        prop = queue.pop()

        for child in super_to_subs.get(prop, ()):
            if child not in relevant:
                relevant.add(child)
                queue.append(child)

        for inverse_prop in inverses.get(prop, ()):
            if inverse_prop not in relevant:
                relevant.add(inverse_prop)
                queue.append(inverse_prop)

        for chain in chains_by_conclusion.get(prop, ()):
            for chain_prop in chain:
                if chain_prop not in relevant:
                    relevant.add(chain_prop)
                    queue.append(chain_prop)

        if prop in transitive_props and prop not in relevant:
            relevant.add(prop)
            queue.append(prop)

    return sorted(relevant, key=str)


def _edges_to_forward_index(
    edges: Iterable[Tuple[Identifier, Identifier]],
) -> Dict[Identifier, set[Identifier]]:
    forward: Dict[Identifier, set[Identifier]] = defaultdict(set)
    for subj, obj in edges:
        forward[subj].add(obj)
    return forward


def _compose_path_edge_maps(
    edge_maps: Sequence[Dict[Identifier, set[Identifier]]],
) -> set[Tuple[Identifier, Identifier]]:
    if not edge_maps:
        return set()

    current_pairs: set[Tuple[Identifier, Identifier]] = set()
    for subj, dsts in edge_maps[0].items():
        for dst in dsts:
            current_pairs.add((subj, dst))

    for edge_map in edge_maps[1:]:
        if not current_pairs:
            return set()
        next_pairs: set[Tuple[Identifier, Identifier]] = set()
        for start, mid in current_pairs:
            for dst in edge_map.get(mid, ()):
                next_pairs.add((start, dst))
        current_pairs = next_pairs

    return current_pairs


def materialize_target_role_closure(
    ontology_graph: Graph,
    data_graph: Graph,
    *,
    seed_properties: Optional[Sequence[URIRef]] = None,
    target_classes: Sequence[str | URIRef],
    max_iterations: int = 20,
) -> RoleSaturationResult:
    """
    Materialize only the role closure relevant to the queried class set.

    Supported role axioms:
    - `rdfs:subPropertyOf`
    - `owl:inverseOf`
    - `owl:propertyChainAxiom`
    - `owl:TransitiveProperty`
    """

    if seed_properties is None:
        seed_properties = collect_referenced_properties_for_classes(ontology_graph, target_classes)
    relevant_properties = compute_relevant_role_property_closure(ontology_graph, seed_properties)

    materialized_graph = _copy_graph(data_graph)
    if not relevant_properties:
        return RoleSaturationResult(
            data_graph=materialized_graph,
            seed_properties=[],
            relevant_properties=[],
            inferred_edges=[],
            iterations=0,
        )

    relevant_set = set(relevant_properties)
    direct_supers: Dict[URIRef, set[URIRef]] = defaultdict(set)
    for child, _pred, parent in ontology_graph.triples((None, RDFS.subPropertyOf, None)):
        if not isinstance(child, URIRef) or not isinstance(parent, URIRef):
            continue
        if child in relevant_set and parent in relevant_set:
            direct_supers[child].add(parent)

    inverses = _collect_inverse_properties(ontology_graph)
    filtered_inverses = {
        prop: {inv for inv in inverse_props if inv in relevant_set}
        for prop, inverse_props in inverses.items()
        if prop in relevant_set
    }

    chains_by_conclusion = _collect_property_chains(ontology_graph)
    transitive_props = _collect_transitive_properties(ontology_graph)
    filtered_chains: Dict[URIRef, List[Tuple[URIRef, ...]]] = defaultdict(list)

    for conclusion, chains in chains_by_conclusion.items():
        if conclusion not in relevant_set:
            continue
        for chain in chains:
            if all(prop in relevant_set for prop in chain):
                filtered_chains[conclusion].append(chain)

    for prop in transitive_props:
        if prop in relevant_set:
            filtered_chains[prop].append((prop, prop))

    known_edges: Dict[URIRef, set[Tuple[Identifier, Identifier]]] = {
        prop: set() for prop in relevant_properties
    }
    for subj, pred, obj in data_graph:
        if pred == RDF.type or not isinstance(pred, URIRef):
            continue
        if pred not in relevant_set or isinstance(obj, Literal):
            continue
        known_edges[pred].add((subj, obj))

    delta_edges: Dict[URIRef, set[Tuple[Identifier, Identifier]]] = {
        prop: set(edges) for prop, edges in known_edges.items()
    }
    inferred_edges: List[Tuple[Identifier, URIRef, Identifier]] = []
    iterations = 0

    while iterations < max_iterations and any(delta_edges[prop] for prop in relevant_properties):
        iterations += 1
        known_forward = {
            prop: _edges_to_forward_index(edges)
            for prop, edges in known_edges.items()
            if edges
        }
        delta_forward = {
            prop: _edges_to_forward_index(edges)
            for prop, edges in delta_edges.items()
            if edges
        }
        additions: Dict[URIRef, set[Tuple[Identifier, Identifier]]] = {
            prop: set() for prop in relevant_properties
        }

        for child, supers in direct_supers.items():
            child_delta = delta_edges.get(child, set())
            if not child_delta:
                continue
            for super_prop in supers:
                additions[super_prop].update(child_delta)

        for prop, inverse_props in filtered_inverses.items():
            prop_delta = delta_edges.get(prop, set())
            if not prop_delta:
                continue
            reversed_edges = {(obj, subj) for subj, obj in prop_delta}
            for inverse_prop in inverse_props:
                additions[inverse_prop].update(reversed_edges)

        for conclusion, chains in filtered_chains.items():
            for chain in chains:
                for idx, chain_prop in enumerate(chain):
                    if not delta_edges.get(chain_prop):
                        continue
                    edge_maps: List[Dict[Identifier, set[Identifier]]] = []
                    valid = True
                    for chain_idx, prop in enumerate(chain):
                        forward = (
                            delta_forward.get(prop)
                            if chain_idx == idx
                            else known_forward.get(prop)
                        )
                        if not forward:
                            valid = False
                            break
                        edge_maps.append(forward)
                    if not valid:
                        continue
                    additions[conclusion].update(_compose_path_edge_maps(edge_maps))

        new_delta: Dict[URIRef, set[Tuple[Identifier, Identifier]]] = {
            prop: set() for prop in relevant_properties
        }
        for prop, candidates in additions.items():
            truly_new = candidates - known_edges[prop]
            if not truly_new:
                continue
            known_edges[prop].update(truly_new)
            new_delta[prop] = truly_new
            for subj, obj in sorted(truly_new, key=lambda pair: (str(pair[0]), str(pair[1]))):
                materialized_graph.add((subj, prop, obj))
                inferred_edges.append((subj, prop, obj))

        delta_edges = new_delta

    return RoleSaturationResult(
        data_graph=materialized_graph,
        seed_properties=sorted(seed_properties, key=str),
        relevant_properties=relevant_properties,
        inferred_edges=inferred_edges,
        iterations=iterations,
    )


def materialize_native_target_role_closure(
    native_abox: NativeABox,
    ontology_graph: Graph,
    *,
    seed_properties: Sequence[URIRef],
) -> tuple[URIRef, ...]:
    """Apply targeted RBox saturation using integer property/node indexes."""

    relevant = compute_relevant_role_property_closure(ontology_graph, seed_properties)
    relevant_set = set(relevant)
    direct_supers: Dict[URIRef, set[URIRef]] = defaultdict(set)
    for child, _pred, parent in ontology_graph.triples((None, RDFS.subPropertyOf, None)):
        if isinstance(child, URIRef) and isinstance(parent, URIRef) and child in relevant_set and parent in relevant_set:
            direct_supers[child].add(parent)
    inverses = {
        prop: {inverse for inverse in inverse_props if inverse in relevant_set}
        for prop, inverse_props in _collect_inverse_properties(ontology_graph).items()
        if prop in relevant_set
    }
    chains: Dict[URIRef, List[Tuple[URIRef, ...]]] = defaultdict(list)
    for conclusion, paths in _collect_property_chains(ontology_graph).items():
        if conclusion in relevant_set:
            chains[conclusion].extend(path for path in paths if all(prop in relevant_set for prop in path))
    for prop in _collect_transitive_properties(ontology_graph):
        if prop in relevant_set:
            chains[prop].append((prop, prop))

    mapping = native_abox.mapping
    prop_ids = {prop: mapping.prop_to_idx[prop] for prop in relevant if prop in mapping.prop_to_idx}
    if not prop_ids:
        return tuple(relevant)
    # Compile the RBox once.  The saturation below never converts an integer
    # assertion back to an RDF term.
    supers_idx = {
        prop_ids[child]: {prop_ids[parent] for parent in parents if parent in prop_ids}
        for child, parents in direct_supers.items() if child in prop_ids
    }
    inverses_idx = {
        prop_ids[prop]: {prop_ids[inverse] for inverse in inverse_props if inverse in prop_ids}
        for prop, inverse_props in inverses.items() if prop in prop_ids
    }
    chains_idx = {
        prop_ids[conclusion]: [tuple(prop_ids[prop] for prop in chain) for chain in paths if all(prop in prop_ids for prop in chain)]
        for conclusion, paths in chains.items() if conclusion in prop_ids
    }
    active_props = tuple(sorted(set(prop_ids.values())))
    literal_nodes = np.fromiter(
        (isinstance(term, Literal) for term in mapping.node_terms), dtype=bool, count=len(mapping.node_terms)
    )
    empty_pairs = np.empty((0, 2), dtype=np.int32)

    def unique_pairs(rows: np.ndarray) -> np.ndarray:
        return np.unique(rows.astype(np.int32, copy=False), axis=0) if rows.size else empty_pairs

    known: dict[int, np.ndarray] = {}
    for prop in active_props:
        mask = (native_abox.edge_prop == prop) & ~literal_nodes[native_abox.edge_dst]
        known[prop] = unique_pairs(np.column_stack((native_abox.edge_src[mask], native_abox.edge_dst[mask])))
    delta = {prop: rows.copy() for prop, rows in known.items()}

    def csr(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build a compact source -> targets CSR index for one property."""
        if not rows.size:
            return (
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
                np.zeros(len(mapping.node_terms) + 1, dtype=np.int64),
            )
        values = unique_pairs(rows)
        sources, targets = values[:, 0], values[:, 1]
        counts = np.bincount(sources, minlength=len(mapping.node_terms))
        return sources, targets, np.concatenate((np.asarray([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64)))

    def compose(indexes: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> np.ndarray:
        if not indexes:
            return empty_pairs
        first_src, first_dst, _first_ptr = indexes[0]
        pairs = np.column_stack((first_src, first_dst))
        for _sources, targets, indptr in indexes[1:]:
            parts = [
                np.column_stack((np.full(indptr[mid + 1] - indptr[mid], start, dtype=np.int32), targets[indptr[mid]:indptr[mid + 1]]))
                for start, mid in pairs
                if indptr[mid + 1] > indptr[mid]
            ]
            pairs = unique_pairs(np.concatenate(parts, axis=0)) if parts else empty_pairs
            if not pairs.size:
                break
        return pairs

    addition_batches: list[np.ndarray] = []
    # A property's full CSR only changes when that property's previous delta
    # was accepted.  Retain unchanged indexes across semi-naive rounds rather
    # than rebuilding every relevant property on every iteration.
    known_forward_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for _iteration in range(20):
        if not any(rows.size for rows in delta.values()):
            break
        # These property-major CSR indexes are the join substrate for this
        # iteration.  Delta CSR keeps chain evaluation semi-naive rather than
        # recomputing fully-known joins on every round.
        for prop, rows in known.items():
            if rows.size and (prop not in known_forward_cache or delta[prop].size):
                known_forward_cache[prop] = csr(rows)
        known_forward = known_forward_cache
        delta_forward = {prop: csr(rows) for prop, rows in delta.items() if rows.size}
        candidates: dict[int, list[np.ndarray]] = {prop: [] for prop in active_props}
        for child, parents in supers_idx.items():
            for parent in parents:
                candidates[parent].append(delta.get(child, empty_pairs))
        for prop, inverse_props in inverses_idx.items():
            reversed_rows = delta.get(prop, empty_pairs)[:, ::-1]
            for inverse_prop in inverse_props:
                candidates[inverse_prop].append(reversed_rows)
        for conclusion, paths in chains_idx.items():
            for chain in paths:
                for changed_idx, changed_prop in enumerate(chain):
                    if not delta.get(changed_prop, empty_pairs).size:
                        continue
                    indexes = [
                        (delta_forward if index == changed_idx else known_forward).get(prop)
                        for index, prop in enumerate(chain)
                    ]
                    if all(index is not None and index[1].size for index in indexes):
                        candidates[conclusion].append(compose(indexes))
        next_delta = {prop: empty_pairs for prop in active_props}
        for prop, batches in candidates.items():
            candidate_rows = unique_pairs(np.concatenate([rows for rows in batches if rows.size], axis=0)) if any(rows.size for rows in batches) else empty_pairs
            known_codes = known[prop][:, 0].astype(np.int64) * len(mapping.node_terms) + known[prop][:, 1] if known[prop].size else np.empty((0,), dtype=np.int64)
            candidate_codes = candidate_rows[:, 0].astype(np.int64) * len(mapping.node_terms) + candidate_rows[:, 1] if candidate_rows.size else np.empty((0,), dtype=np.int64)
            fresh_codes = np.setdiff1d(candidate_codes, known_codes, assume_unique=False)
            if fresh_codes.size:
                fresh = np.column_stack((fresh_codes // len(mapping.node_terms), fresh_codes % len(mapping.node_terms))).astype(np.int32)
                known[prop] = unique_pairs(np.concatenate((known[prop], fresh), axis=0))
                next_delta[prop] = fresh
                addition_batches.append(np.column_stack((fresh[:, 0], np.full(fresh.shape[0], prop, dtype=np.int32), fresh[:, 1])))
        delta = next_delta
    if addition_batches:
        base = np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))
        extra = np.concatenate(addition_batches, axis=0)
        edges = np.unique(np.concatenate((base, extra), axis=0), axis=0)
        native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst = edges[:, 0], edges[:, 1], edges[:, 2]
    return tuple(relevant)


def _collect_named_class_terms(graph: Graph) -> set[Identifier]:
    class_terms: set[Identifier] = set()

    for subj, _pred, obj in graph.triples((None, RDF.type, None)):
        if isinstance(obj, URIRef):
            class_terms.add(obj)
        if obj in {OWL.Class, RDFS.Class}:
            if isinstance(subj, URIRef):
                class_terms.add(subj)

    for subj, _pred, obj in graph.triples((None, RDFS.subClassOf, None)):
        if isinstance(subj, URIRef):
            class_terms.add(subj)
        if isinstance(obj, URIRef) and not _is_datatype_term(obj):
            class_terms.add(obj)

    for subj, _pred, obj in graph.triples((None, OWL.equivalentClass, None)):
        if isinstance(subj, URIRef):
            class_terms.add(subj)
        if isinstance(obj, URIRef) and not _is_datatype_term(obj):
            class_terms.add(obj)

    for subj, _pred, obj in graph.triples((None, OWL.complementOf, None)):
        if isinstance(subj, URIRef):
            class_terms.add(subj)
        if isinstance(obj, URIRef) and not _is_datatype_term(obj):
            class_terms.add(obj)

    for subj, _pred, obj in graph.triples((None, OWL.disjointWith, None)):
        if isinstance(subj, URIRef):
            class_terms.add(subj)
        if isinstance(obj, URIRef) and not _is_datatype_term(obj):
            class_terms.add(obj)

    for subj, _pred, obj in graph.triples((None, OWL.someValuesFrom, None)):
        if isinstance(subj, URIRef):
            class_terms.add(subj)
        if isinstance(obj, URIRef) and not _is_datatype_term(obj):
            class_terms.add(obj)

    for subj, _pred, obj in graph.triples((None, OWL.allValuesFrom, None)):
        if isinstance(subj, URIRef):
            class_terms.add(subj)
        if isinstance(obj, URIRef) and not _is_datatype_term(obj):
            class_terms.add(obj)

    for subj, _pred, obj in graph.triples((None, OWL.onClass, None)):
        if isinstance(subj, URIRef):
            class_terms.add(subj)
        if isinstance(obj, URIRef) and not _is_datatype_term(obj):
            class_terms.add(obj)

    for _subj, _pred, obj in graph.triples((None, OWL.intersectionOf, None)):
        if isinstance(obj, BNode):
            for member in Collection(graph, obj):
                if isinstance(member, URIRef):
                    class_terms.add(member)

    for _subj, _pred, obj in graph.triples((None, OWL.unionOf, None)):
        if isinstance(obj, BNode):
            for member in Collection(graph, obj):
                if isinstance(member, URIRef) and not _is_datatype_term(member):
                    class_terms.add(member)

    return class_terms


def _collect_supported_anonymous_class_helper_terms(graph: Graph) -> set[URIRef]:
    helpers: set[URIRef] = set()
    seen_bnodes: set[BNode] = set()
    for subj, _pred, obj in graph:
        if isinstance(subj, BNode):
            seen_bnodes.add(subj)
        if isinstance(obj, BNode):
            seen_bnodes.add(obj)
    for expr in seen_bnodes:
        helper = _supported_anonymous_class_helper_term(graph, expr)
        if helper is not None:
            helpers.add(helper)
    return helpers


def collect_named_class_terms(ontology_graph: Graph) -> List[URIRef]:
    """
    Return all named class IRIs referenced in the ontology graph, excluding
    datatype terms.
    """
    return sorted(
        [
            class_term
            for class_term in _collect_named_class_terms(ontology_graph)
            if isinstance(class_term, URIRef) and not _is_datatype_term(class_term)
        ],
        key=str,
    )


def collect_named_class_equivalence_members(
    ontology_graph: Graph,
) -> Dict[URIRef, List[URIRef]]:
    union_find = _UnionFind()
    named_classes = collect_named_class_terms(ontology_graph)
    for class_term in named_classes:
        union_find.add(class_term)

    for subj, _pred, obj in ontology_graph.triples((None, OWL.equivalentClass, None)):
        if not isinstance(subj, URIRef) or not isinstance(obj, URIRef):
            continue
        if _is_datatype_term(subj) or _is_datatype_term(obj):
            continue
        union_find.add(subj)
        union_find.add(obj)
        union_find.union(subj, obj)

    groups: Dict[URIRef, List[URIRef]] = {}
    for class_term in named_classes:
        representative = union_find.find(class_term)
        groups.setdefault(representative, []).append(class_term)

    normalized_groups: Dict[URIRef, List[URIRef]] = {}
    for members in groups.values():
        canonical = min(members, key=str)
        normalized_groups[canonical] = sorted(members, key=str)

    return normalized_groups


def collect_named_class_canonical_map(
    ontology_graph: Graph,
) -> Dict[URIRef, URIRef]:
    canonical_map: Dict[URIRef, URIRef] = {}
    for canonical, members in collect_named_class_equivalence_members(ontology_graph).items():
        for member in members:
            canonical_map[member] = canonical
    return canonical_map


def _collect_datatype_terms(graph: Graph) -> set[URIRef]:
    datatype_terms: set[URIRef] = set()

    for _subj, _pred, obj in graph.triples((None, RDF.type, RDFS.Datatype)):
        if isinstance(_subj, URIRef):
            datatype_terms.add(_subj)

    for _subj, _pred, obj in graph.triples((None, OWL.onDatatype, None)):
        if isinstance(obj, URIRef):
            datatype_terms.add(obj)

    for _subj, _pred, obj in graph.triples((None, OWL.someValuesFrom, None)):
        if _is_datatype_term(obj):
            datatype_terms.add(obj)

    for _subj, _pred, obj in graph.triples((None, OWL.allValuesFrom, None)):
        if _is_datatype_term(obj):
            datatype_terms.add(obj)

    for _subj, _pred, obj in graph:
        if isinstance(obj, Literal) and isinstance(obj.datatype, URIRef):
            datatype_terms.add(obj.datatype)

    return datatype_terms


def _collect_property_terms(graph: Graph) -> set[URIRef]:
    prop_terms: set[URIRef] = set()

    for _subj, pred, _obj in graph:
        if isinstance(pred, URIRef) and pred != RDF.type:
            prop_terms.add(pred)

    for subj, _pred, obj in graph.triples((None, RDF.type, None)):
        if obj in {OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property} and isinstance(
            subj, URIRef
        ):
            prop_terms.add(subj)

    for subj, _pred, obj in graph.triples((None, RDFS.subPropertyOf, None)):
        if isinstance(subj, URIRef):
            prop_terms.add(subj)
        if isinstance(obj, URIRef):
            prop_terms.add(obj)

    for _subj, _pred, obj in graph.triples((None, OWL.onProperty, None)):
        if isinstance(obj, URIRef):
            prop_terms.add(obj)

    return prop_terms


def collect_property_expression_axioms(
    ontology_graph: Graph,
) -> Dict[URIRef, PropertyExpressionAxioms]:
    property_terms = _collect_property_terms(ontology_graph)
    axioms: Dict[URIRef, PropertyExpressionAxioms] = {}

    for prop in sorted(property_terms, key=str):
        domain_exprs = sorted(
            {expr for expr in ontology_graph.objects(prop, RDFS.domain)},
            key=_term_sort_key,
        )
        range_exprs = sorted(
            {expr for expr in ontology_graph.objects(prop, RDFS.range)},
            key=_term_sort_key,
        )
        if not domain_exprs and not range_exprs:
            continue
        axioms[prop] = PropertyExpressionAxioms(
            property_term=prop,
            domain_expressions=domain_exprs,
            range_expressions=range_exprs,
        )

    return axioms


def describe_property_expression_axioms(
    ontology_graph: Graph,
    axioms: PropertyExpressionAxioms,
) -> str:
    lines = [f"property={axioms.property_term.n3()}"]
    if axioms.domain_expressions:
        lines.append(
            "domains="
            + "["
            + ", ".join(describe_owl_expression(ontology_graph, expr) for expr in axioms.domain_expressions)
            + "]"
        )
    else:
        lines.append("domains=[]")
    if axioms.range_expressions:
        lines.append(
            "ranges="
            + "["
            + ", ".join(describe_owl_expression(ontology_graph, expr) for expr in axioms.range_expressions)
            + "]"
        )
    else:
        lines.append("ranges=[]")
    return "\n".join(lines)


def rdflib_graph_to_kgraph(
    graph: Graph,
    *,
    vocab_graph: Optional[Graph] = None,
    vocab_source: Optional[Graph] = None,
    include_literals: bool = True,
    include_type_edges: bool = False,
    preprocessing_timings: Optional[PreprocessingTimings] = None,
    schema_property_terms: Optional[Sequence[URIRef]] = None,
    schema_class_terms: Optional[Sequence[Identifier]] = None,
    schema_datatype_terms: Optional[Sequence[URIRef]] = None,
    scan_cache: Optional[GraphBuildScanCache] = None,
) -> tuple[KGraph, RDFKGraphMapping]:
    """
    Convert an rdflib.Graph into a KGraph.

    Conventions:
    - `rdf:type` triples populate the node type matrix.
    - Other predicates become KGraph properties.
    - Literals can optionally be lifted into graph nodes so datatype-property
      edges are preserved structurally.
    - `rdf:type` edges are excluded from the property adjacency by default,
      because the engine already models them in `node_types`.
    """
    native_abox = rdflib_graph_to_native_abox(
        graph,
        vocab_graph=vocab_graph,
        vocab_source=vocab_source,
        include_literals=include_literals,
        include_type_edges=include_type_edges,
        preprocessing_timings=preprocessing_timings,
        schema_property_terms=schema_property_terms,
        schema_class_terms=schema_class_terms,
        schema_datatype_terms=schema_datatype_terms,
        scan_cache=scan_cache,
    )
    reflexive_props: Tuple[URIRef, ...] = ()
    if vocab_source is not None:
        reflexive_props = tuple(
            sorted(
                {
                    prop
                    for prop, _pred, _obj in vocab_source.triples((None, RDF.type, OWL.ReflexiveProperty))
                    if isinstance(prop, URIRef)
                },
                key=str,
            )
        )
    kg = native_abox_to_kgraph(
        native_abox,
        reflexive_props=reflexive_props,
        transitive_prop_families=_build_transitive_property_families(
            _compute_transitive_super_map(vocab_source, RDFS.subPropertyOf),
            _collect_transitive_properties(vocab_source),
        ),
        different_from_pairs=_collect_all_different_pairs(vocab_source),
        unique_name_assumption_for_cardinality=False,
        preprocessing_timings=preprocessing_timings,
    )
    return (kg, native_abox.mapping)


def rdflib_graph_to_native_abox(
    graph: Graph,
    *,
    vocab_graph: Optional[Graph] = None,
    vocab_source: Optional[Graph] = None,
    include_literals: bool = True,
    include_type_edges: bool = False,
    include_negative_helpers: bool = True,
    preprocessing_timings: Optional[PreprocessingTimings] = None,
    schema_property_terms: Optional[Sequence[URIRef]] = None,
    schema_class_terms: Optional[Sequence[Identifier]] = None,
    schema_datatype_terms: Optional[Sequence[URIRef]] = None,
    scan_cache: Optional[GraphBuildScanCache] = None,
) -> NativeABox:
    """
    Convert an rdflib graph into a native numeric ABox representation.

    This is the Phase 1 handoff point from rdflib-backed parsing to array-based
    working state. It intentionally preserves the current semantics and mapping.
    """
    graph = canonicalize_rdf_literals(graph)
    if vocab_graph is not None:
        vocab_graph = canonicalize_rdf_literals(vocab_graph)
    if vocab_source is not None:
        vocab_source = canonicalize_rdf_literals(vocab_source)
    if vocab_source is None:
        vocab_source = graph if vocab_graph is None else aggregate_rdflib_graphs((vocab_graph, graph))
    if scan_cache is None:
        scan_cache = _scan_graph_build_cache(
            graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            include_negative_helpers=include_negative_helpers,
            preprocessing_timings=preprocessing_timings,
            schema_property_terms=schema_property_terms,
            schema_class_terms=schema_class_terms,
            schema_datatype_terms=schema_datatype_terms,
            vocab_source=vocab_source,
        )
    mapping = _finalize_rdflib_mapping(
        node_terms_set=scan_cache.node_terms_set,
        prop_terms_set=scan_cache.prop_terms_set,
        class_terms_set=scan_cache.class_terms_set,
        datatype_terms_set=scan_cache.datatype_terms_set,
        preprocessing_timings=preprocessing_timings,
    )
    node_terms = mapping.node_terms
    prop_terms = mapping.prop_terms
    class_terms = mapping.class_terms
    datatype_terms = mapping.datatype_terms

    node_to_idx = mapping.node_to_idx
    class_to_idx = mapping.class_to_idx
    datatype_to_idx = mapping.datatype_to_idx

    num_nodes = len(node_terms)
    literal_datatype_idx = torch.full((num_nodes,), -1, dtype=torch.int64)
    literal_numeric_value = torch.full((num_nodes,), float("nan"), dtype=torch.float32)

    if scan_cache.type_src_terms:
        type_src = np.fromiter(
            (node_to_idx[subj] for subj in scan_cache.type_src_terms),
            dtype=np.int64,
            count=len(scan_cache.type_src_terms),
        )
        type_cls = np.fromiter(
            (class_to_idx[class_term] for class_term in scan_cache.type_class_terms),
            dtype=np.int64,
            count=len(scan_cache.type_class_terms),
        )
    else:
        type_src = np.empty((0,), dtype=np.int64)
        type_cls = np.empty((0,), dtype=np.int64)

    edge_src_terms: List[Identifier] = []
    edge_prop_terms: List[URIRef] = []
    edge_dst_terms: List[Identifier] = []
    if scan_cache.type_edge_src_terms:
        edge_src_terms.extend(scan_cache.type_edge_src_terms)
        edge_prop_terms.extend(repeat(RDF.type, len(scan_cache.type_edge_src_terms)))
        edge_dst_terms.extend(scan_cache.type_edge_dst_terms)
    if scan_cache.edge_src_terms:
        edge_src_terms.extend(scan_cache.edge_src_terms)
        edge_prop_terms.extend(scan_cache.edge_prop_terms)
        edge_dst_terms.extend(scan_cache.edge_dst_terms)

    negative_helper_t0 = perf_counter()
    if scan_cache.negative_helper_edges:
        for helper_prop, subj, obj in scan_cache.negative_helper_edges:
            edge_src_terms.append(subj)
            edge_prop_terms.append(helper_prop)
            edge_dst_terms.append(obj)
    if preprocessing_timings is not None:
        preprocessing_timings.kgraph_negative_helper_elapsed_ms += (perf_counter() - negative_helper_t0) * 1000.0

    if edge_src_terms:
        src_arr = np.fromiter((node_to_idx[term] for term in edge_src_terms), dtype=np.int32, count=len(edge_src_terms))
        prop_arr = np.fromiter((mapping.prop_to_idx[term] for term in edge_prop_terms), dtype=np.int32, count=len(edge_prop_terms))
        dst_arr = np.fromiter((node_to_idx[term] for term in edge_dst_terms), dtype=np.int32, count=len(edge_dst_terms))
    else:
        src_arr = np.empty((0,), dtype=np.int32)
        prop_arr = np.empty((0,), dtype=np.int32)
        dst_arr = np.empty((0,), dtype=np.int32)
    literal_feature_t0 = perf_counter()
    for node_idx, term in enumerate(node_terms):
        if not isinstance(term, Literal):
            continue
        if term.language is not None:
            literal_datatype_idx[node_idx] = datatype_to_idx[RDF.langString]
        elif isinstance(term.datatype, URIRef) and term.datatype in datatype_to_idx:
            literal_datatype_idx[node_idx] = datatype_to_idx[term.datatype]
        numeric_value = None
        if isinstance(term.datatype, URIRef) and term.datatype in _NUMERIC_XSD_TYPES:
            numeric_value = _literal_to_float(term)
        elif term.datatype is None:
            numeric_value = _literal_to_float(term)
        if numeric_value is not None:
            literal_numeric_value[node_idx] = float(numeric_value)
    if preprocessing_timings is not None:
        preprocessing_timings.kgraph_literal_feature_elapsed_ms += (perf_counter() - literal_feature_t0) * 1000.0

    return NativeABox(
        mapping=mapping,
        type_src=type_src,
        type_cls=type_cls,
        edge_src=src_arr,
        edge_prop=prop_arr,
        edge_dst=dst_arr,
        literal_datatype_idx=literal_datatype_idx,
        literal_numeric_value=literal_numeric_value,
    )


def native_abox_to_kgraph(
    native_abox: NativeABox,
    *,
    reflexive_props: Optional[Sequence[URIRef]] = None,
    transitive_prop_families: Optional[Dict[URIRef, Tuple[URIRef, ...]]] = None,
    sameas_canonical_map: Optional[Dict[Identifier, Identifier]] = None,
    different_from_pairs: Optional[Sequence[Tuple[Identifier, Identifier]]] = None,
    unique_name_assumption_for_cardinality: bool = False,
    preprocessing_timings: Optional[PreprocessingTimings] = None,
) -> KGraph:
    mapping = native_abox.mapping
    num_nodes = len(mapping.node_terms)
    num_classes = len(mapping.class_terms)
    node_types = torch.zeros((num_nodes, num_classes), dtype=torch.float32)

    edge_bucket_t0 = perf_counter()
    if native_abox.type_src.size:
        node_types[
            torch.from_numpy(native_abox.type_src.astype(np.int64, copy=False)),
            torch.from_numpy(native_abox.type_cls.astype(np.int64, copy=False)),
        ] = 1.0
    if preprocessing_timings is not None:
        preprocessing_timings.kgraph_edge_bucket_elapsed_ms += (perf_counter() - edge_bucket_t0) * 1000.0

    adjacency_t0 = perf_counter()
    offsets_p: List[torch.Tensor] = []
    neighbors_p: List[torch.Tensor] = []
    if native_abox.edge_prop.size:
        order = np.lexsort((native_abox.edge_src, native_abox.edge_prop))
        sorted_props = native_abox.edge_prop[order]
        sorted_srcs = native_abox.edge_src[order]
        sorted_dsts = native_abox.edge_dst[order]
        prop_offsets = np.zeros(len(mapping.prop_terms) + 1, dtype=np.int64)
        prop_counts = np.bincount(sorted_props, minlength=len(mapping.prop_terms))
        prop_offsets[1:] = np.cumsum(prop_counts, dtype=np.int64)
    else:
        sorted_props = native_abox.edge_prop
        sorted_srcs = native_abox.edge_src
        sorted_dsts = native_abox.edge_dst
        prop_offsets = np.zeros(len(mapping.prop_terms) + 1, dtype=np.int64)

    for prop_idx, _prop_term in enumerate(mapping.prop_terms):
        start = int(prop_offsets[prop_idx])
        end = int(prop_offsets[prop_idx + 1])
        if start == end:
            offsets_p.append(torch.zeros(num_nodes + 1, dtype=torch.int32))
            neighbors_p.append(torch.empty((0,), dtype=torch.int32))
            continue

        prop_srcs = sorted_srcs[start:end]
        prop_dsts = sorted_dsts[start:end]
        count_tensor = torch.from_numpy(
            np.bincount(prop_srcs, minlength=num_nodes).astype(np.int64, copy=False)
        )
        offsets = torch.zeros(num_nodes + 1, dtype=torch.int32)
        offsets[1:] = torch.cumsum(count_tensor.to(torch.int32), dim=0)
        neighbors = torch.from_numpy(prop_dsts.astype(np.int32, copy=False))
        offsets_p.append(offsets)
        neighbors_p.append(neighbors)
    if preprocessing_timings is not None:
        preprocessing_timings.kgraph_adjacency_elapsed_ms += (perf_counter() - adjacency_t0) * 1000.0

    reflexive_prop_mask = torch.zeros(len(mapping.prop_terms), dtype=torch.bool)
    if reflexive_props:
        for prop in reflexive_props:
            prop_idx = mapping.prop_to_idx.get(prop)
            if prop_idx is not None:
                reflexive_prop_mask[prop_idx] = True

    transitive_family_tensors: List[torch.Tensor] = []
    for prop_term in mapping.prop_terms:
        family_terms = (
            transitive_prop_families.get(prop_term, (prop_term,))
            if transitive_prop_families is not None
            else (prop_term,)
        )
        family_indices = [
            mapping.prop_to_idx[family_term]
            for family_term in family_terms
            if family_term in mapping.prop_to_idx
        ]
        if not family_indices:
            family_indices = [mapping.prop_to_idx[prop_term]]
        transitive_family_tensors.append(torch.tensor(family_indices, dtype=torch.long))

    sameas_canonical_node_idx = torch.arange(num_nodes, dtype=torch.long)
    if sameas_canonical_map:
        for node_idx, term in enumerate(mapping.node_terms):
            canonical_term = sameas_canonical_map.get(term, term)
            canonical_idx = mapping.node_to_idx.get(canonical_term)
            if canonical_idx is not None:
                sameas_canonical_node_idx[node_idx] = canonical_idx

    different_from_pair_set: set[tuple[int, int]] = set()
    if different_from_pairs:
        for left, right in different_from_pairs:
            left_idx = mapping.node_to_idx.get(left)
            right_idx = mapping.node_to_idx.get(right)
            if left_idx is None or right_idx is None or left_idx == right_idx:
                continue
            ordered = (left_idx, right_idx) if left_idx < right_idx else (right_idx, left_idx)
            different_from_pair_set.add(ordered)
    different_from_pair_codes = (
        torch.tensor(
            sorted(left * num_nodes + right for left, right in different_from_pair_set),
            dtype=torch.long,
        )
        if different_from_pair_set
        else torch.empty((0,), dtype=torch.long)
    )

    kg = KGraph(
            num_nodes=num_nodes,
            offsets_p=offsets_p,
            neighbors_p=neighbors_p,
            node_types=node_types,
            literal_datatype_idx=native_abox.literal_datatype_idx,
            literal_numeric_value=native_abox.literal_numeric_value,
            reflexive_prop_mask=reflexive_prop_mask,
            transitive_prop_families=transitive_family_tensors,
            sameas_canonical_node_idx=sameas_canonical_node_idx,
            different_from_pairs=frozenset(different_from_pair_set),
            different_from_pair_codes=different_from_pair_codes,
            unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
    )
    return kg


def _rebuild_native_abox_kgraph_preserving_runtime_metadata(
    native_abox: NativeABox,
    *,
    previous_kg: KGraph,
    preprocessing_timings: Optional[PreprocessingTimings] = None,
) -> KGraph:
    """Rebuild CSR after numeric edge saturation without dropping semantics.

    Target-role closure changes only ABox edges. Equality representatives,
    certified ``differentFrom``/``AllDifferent`` witness pairs, and RBox
    annotations were already compiled into ``previous_kg`` and must survive
    the CSR rebuild. Dropping the distinct-witness index silently disables
    sound min-cardinality materialization.
    """
    rebuilt = native_abox_to_kgraph(
        native_abox,
        preprocessing_timings=preprocessing_timings,
    )
    rebuilt.reflexive_prop_mask = previous_kg.reflexive_prop_mask
    rebuilt.transitive_prop_families = previous_kg.transitive_prop_families
    rebuilt.sameas_canonical_node_idx = previous_kg.sameas_canonical_node_idx
    rebuilt.different_from_pairs = previous_kg.different_from_pairs
    rebuilt.different_from_pair_codes = previous_kg.different_from_pair_codes
    rebuilt.unique_name_assumption_for_cardinality = (
        previous_kg.unique_name_assumption_for_cardinality
    )
    return rebuilt


def _align_source_native_abox_vocabulary(
    native_abox: NativeABox,
    *,
    schema_property_terms: Sequence[URIRef],
    schema_class_terms: Sequence[Identifier],
    schema_datatype_terms: Sequence[URIRef],
) -> NativeABox:
    """Reindex a fastkg ABox into the schema-complete TensorKG vocabulary."""
    old = native_abox.mapping
    mapping = _finalize_rdflib_mapping(
        node_terms_set=set(old.node_terms),
        prop_terms_set=set(old.prop_terms) | set(schema_property_terms),
        class_terms_set=set(old.class_terms) | set(schema_class_terms),
        datatype_terms_set=set(old.datatype_terms) | set(schema_datatype_terms),
    )
    node_remap = np.asarray([mapping.node_to_idx[t] for t in old.node_terms], dtype=np.int64)
    prop_remap = np.asarray([mapping.prop_to_idx[t] for t in old.prop_terms], dtype=np.int32)
    class_remap = np.asarray([mapping.class_to_idx[t] for t in old.class_terms], dtype=np.int64)
    dtype_remap = np.asarray([mapping.datatype_to_idx[t] for t in old.datatype_terms], dtype=np.int64)
    literal_dtype = native_abox.literal_datatype_idx.clone()
    valid_dtype = literal_dtype >= 0
    if valid_dtype.any():
        literal_dtype[valid_dtype] = torch.from_numpy(dtype_remap)[literal_dtype[valid_dtype]]
    literal_dtype_reordered = torch.full((len(mapping.node_terms),), -1, dtype=literal_dtype.dtype)
    literal_numeric_reordered = torch.full(
        (len(mapping.node_terms),), float("nan"), dtype=native_abox.literal_numeric_value.dtype
    )
    literal_dtype_reordered[torch.from_numpy(node_remap)] = literal_dtype
    literal_numeric_reordered[torch.from_numpy(node_remap)] = native_abox.literal_numeric_value
    return NativeABox(
        mapping=mapping,
        type_src=node_remap[native_abox.type_src] if native_abox.type_src.size else native_abox.type_src,
        type_cls=class_remap[native_abox.type_cls] if native_abox.type_cls.size else native_abox.type_cls,
        edge_src=node_remap[native_abox.edge_src] if native_abox.edge_src.size else native_abox.edge_src,
        edge_prop=prop_remap[native_abox.edge_prop] if native_abox.edge_prop.size else native_abox.edge_prop,
        edge_dst=node_remap[native_abox.edge_dst] if native_abox.edge_dst.size else native_abox.edge_dst,
        literal_datatype_idx=literal_dtype_reordered,
        literal_numeric_value=literal_numeric_reordered,
    )


def _extend_native_abox_vocabulary(
    native_abox: NativeABox,
    *,
    schema_property_terms: Sequence[URIRef],
    schema_class_terms: Sequence[Identifier],
    schema_datatype_terms: Sequence[URIRef],
    extra_property_terms: Sequence[URIRef] = (),
) -> NativeABox:
    """Append schema vocabulary without changing a fastkg assertion ID.

    The combined fastkg store already owns all node, edge, and asserted-type
    IDs.  The RDFLib TBox compiler may additionally name a class/property only
    in schema syntax, so KGraph needs it in the vocabulary.  Appending those
    entries preserves every native index; unlike the legacy alignment helper,
    it neither decodes/reinterns assertions nor remaps their arrays.
    """
    old = native_abox.mapping
    props = list(old.prop_terms) + sorted(
        (set(schema_property_terms) | set(extra_property_terms)) - set(old.prop_terms),
        key=_term_sort_key,
    )
    classes = list(old.class_terms) + sorted(set(schema_class_terms) - set(old.class_terms), key=_term_sort_key)
    datatypes = list(old.datatype_terms) + sorted(set(schema_datatype_terms) - set(old.datatype_terms), key=_term_sort_key)
    if len(props) == len(old.prop_terms) and len(classes) == len(old.class_terms) and len(datatypes) == len(old.datatype_terms):
        return native_abox
    mapping = RDFKGraphMapping(
        node_terms=old.node_terms,
        prop_terms=props,
        class_terms=classes,
        datatype_terms=datatypes,
        node_to_idx=old.node_to_idx,
        prop_to_idx={term: index for index, term in enumerate(props)},
        class_to_idx={term: index for index, term in enumerate(classes)},
        datatype_to_idx={term: index for index, term in enumerate(datatypes)},
    )
    return NativeABox(
        mapping=mapping,
        type_src=native_abox.type_src,
        type_cls=native_abox.type_cls,
        edge_src=native_abox.edge_src,
        edge_prop=native_abox.edge_prop,
        edge_dst=native_abox.edge_dst,
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _add_native_negative_property_helpers(
    native_abox: NativeABox,
    graph: Graph,
    *,
    include_literals: bool,
) -> NativeABox:
    """Encode EL negative property assertions as native DAG helper edges."""
    assertions = _collect_negative_property_assertions(graph)
    if not assertions:
        return native_abox
    helper_props = [_negative_property_helper_term(prop) for _src, prop, _dst in assertions]
    native_abox = _extend_native_abox_vocabulary(
        native_abox,
        schema_property_terms=(),
        schema_class_terms=(),
        schema_datatype_terms=(),
        extra_property_terms=helper_props,
    )
    mapping = native_abox.mapping
    rows: list[tuple[int, int, int]] = []
    for source, prop, target in assertions:
        if isinstance(target, Literal) and not include_literals:
            continue
        source_idx = mapping.node_to_idx.get(source)
        target_idx = mapping.node_to_idx.get(target)
        helper_idx = mapping.prop_to_idx.get(_negative_property_helper_term(prop))
        if source_idx is None or target_idx is None or helper_idx is None:
            raise KeyError("negative property assertion term is absent from the fastkg global store")
        rows.append((source_idx, helper_idx, target_idx))
    if not rows:
        return native_abox
    base = np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))
    edges = np.unique(np.concatenate((base, np.asarray(rows, dtype=np.int32)), axis=0), axis=0)
    return NativeABox(
        mapping=mapping,
        type_src=native_abox.type_src,
        type_cls=native_abox.type_cls,
        edge_src=edges[:, 0], edge_prop=edges[:, 1], edge_dst=edges[:, 2],
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _add_native_negative_property_helpers_from_records(
    native_abox: NativeABox,
    native_store,
    *,
    file_ids: Sequence[int] | None,
    include_literals: bool,
) -> NativeABox:
    """Create DAG helper edges from fastkg semantic negative-assertion IDs.

    The parser exports ordinary source/property/target records; this is the
    sole compatibility boundary that chooses TensorKG's helper-predicate
    spelling.  No RDFLib graph walk or structural blank-node decoding occurs.
    """
    records = np.column_stack((
        native_store.negative_assertion_sources,
        native_store.negative_assertion_properties,
        native_store.negative_assertion_targets,
    ))
    if file_ids is not None and records.size:
        records = records[np.isin(native_store.negative_assertion_file_ids, np.asarray(tuple(file_ids), dtype=np.int32))]
    if not records.size:
        return native_abox
    mapping = native_abox.mapping
    helper_props = [
        _negative_property_helper_term(mapping.prop_terms[int(prop)])
        for _source, prop, _target in records
    ]
    native_abox = _extend_native_abox_vocabulary(
        native_abox,
        schema_property_terms=(),
        schema_class_terms=(),
        schema_datatype_terms=(),
        extra_property_terms=helper_props,
    )
    mapping = native_abox.mapping
    rows: list[tuple[int, int, int]] = []
    for source, prop, target in records:
        source, prop, target = int(source), int(prop), int(target)
        if not include_literals and isinstance(mapping.node_terms[target], Literal):
            continue
        helper = _negative_property_helper_term(mapping.prop_terms[prop])
        helper_idx = mapping.prop_to_idx.get(helper)
        if helper_idx is None:
            raise KeyError("fastkg negative-property helper is absent from the native vocabulary")
        rows.append((source, helper_idx, target))
    if not rows:
        return native_abox
    base = np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))
    edges = np.unique(np.concatenate((base, np.asarray(rows, dtype=np.int32)), axis=0), axis=0)
    return NativeABox(
        mapping=mapping,
        type_src=native_abox.type_src,
        type_cls=native_abox.type_cls,
        edge_src=edges[:, 0], edge_prop=edges[:, 1], edge_dst=edges[:, 2],
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _materialize_native_abox_hierarchy(
    native_abox: NativeABox,
    *,
    subclass_supers: Dict[URIRef, set[URIRef]],
    subproperty_supers: Dict[URIRef, set[URIRef]],
) -> NativeABox:
    """Apply the positive hierarchy closure without reconstructing RDF triples.

    ``build_reasoning_build_cache`` has already expanded both hierarchy maps.
    Consequently each input assertion needs one indexed lookup rather than an
    rdflib graph mutation/follow-up graph scan.  This intentionally covers only
    the simple, static fastkg path; callers with other graph-mutating passes
    continue through the established rdflib implementation.
    """
    mapping = native_abox.mapping
    class_supers_idx = {
        mapping.class_to_idx[term]: [
            mapping.class_to_idx[super_term]
            for super_term in supers
            if super_term in mapping.class_to_idx
        ]
        for term, supers in subclass_supers.items()
        if term in mapping.class_to_idx
    }
    prop_supers_idx = {
        mapping.prop_to_idx[term]: [
            mapping.prop_to_idx[super_term]
            for super_term in supers
            if super_term in mapping.prop_to_idx
        ]
        for term, supers in subproperty_supers.items()
        if term in mapping.prop_to_idx
    }

    # The maps are compiled once at the RDF boundary.  From here onwards the
    # closure is entirely array based: each class/property bucket is a slice
    # of the source arrays, and no RDF terms or Python assertion sets are
    # constructed.
    type_parts = [np.column_stack((native_abox.type_src, native_abox.type_cls))]
    for cls, supers in class_supers_idx.items():
        rows = native_abox.type_src[native_abox.type_cls == cls]
        for super_cls in supers:
            type_parts.append(np.column_stack((rows, np.full(rows.size, super_cls, dtype=np.int64))))
    types = np.unique(np.concatenate(type_parts, axis=0), axis=0) if type_parts else np.empty((0, 2), dtype=np.int64)
    type_src = types[:, 0] if types.size else np.empty((0,), dtype=np.int64)
    type_cls = types[:, 1] if types.size else np.empty((0,), dtype=np.int64)

    edge_parts = [np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))]
    # Property-major ordering is a compact CSR-style index: each equality mask
    # below selects one contiguous semantic bucket after parsing/lowering.
    for prop, supers in prop_supers_idx.items():
        rows = native_abox.edge_prop == prop
        for super_prop in supers:
            edge_parts.append(np.column_stack((native_abox.edge_src[rows], np.full(rows.sum(), super_prop, dtype=np.int32), native_abox.edge_dst[rows])))
    edges = np.unique(np.concatenate(edge_parts, axis=0), axis=0) if edge_parts else np.empty((0, 3), dtype=np.int32)
    edge_src = edges[:, 0] if edges.size else np.empty((0,), dtype=np.int32)
    edge_prop = edges[:, 1] if edges.size else np.empty((0,), dtype=np.int32)
    edge_dst = edges[:, 2] if edges.size else np.empty((0,), dtype=np.int32)

    return NativeABox(
        mapping=mapping,
        type_src=type_src,
        type_cls=type_cls,
        edge_src=edge_src,
        edge_prop=edge_prop,
        edge_dst=edge_dst,
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _materialize_native_abox_hierarchy_ids(
    native_abox: NativeABox,
    *,
    class_supers: Dict[int, Tuple[int, ...]],
    property_supers: Dict[int, Tuple[int, ...]],
) -> NativeABox:
    """Apply the positive hierarchy closure with fastkg's shared IDs only.

    Unlike ``_materialize_native_abox_hierarchy``, this accepts the native
    schema reader's integer maps directly.  It is the graph-free runtime
    implementation: the store's ABox and schema use one vocabulary, so there
    is no term decoding, mapping lookup, or RDFLib graph mutation at this
    boundary.
    """
    type_parts = [np.column_stack((native_abox.type_src, native_abox.type_cls))]
    for cls, supers in class_supers.items():
        sources = native_abox.type_src[native_abox.type_cls == int(cls)]
        if not sources.size:
            continue
        for super_cls in supers:
            type_parts.append(
                np.column_stack((sources, np.full(sources.size, int(super_cls), dtype=np.int64)))
            )
    types = np.unique(np.concatenate(type_parts, axis=0), axis=0)

    edge_parts = [np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))]
    for prop, supers in property_supers.items():
        mask = native_abox.edge_prop == int(prop)
        if not np.any(mask):
            continue
        for super_prop in supers:
            edge_parts.append(
                np.column_stack((
                    native_abox.edge_src[mask],
                    np.full(int(mask.sum()), int(super_prop), dtype=np.int32),
                    native_abox.edge_dst[mask],
                ))
            )
    edges = np.unique(np.concatenate(edge_parts, axis=0), axis=0)

    return NativeABox(
        mapping=native_abox.mapping,
        type_src=types[:, 0].astype(np.int64, copy=False),
        type_cls=types[:, 1].astype(np.int64, copy=False),
        edge_src=edges[:, 0].astype(np.int32, copy=False),
        edge_prop=edges[:, 1].astype(np.int32, copy=False),
        edge_dst=edges[:, 2].astype(np.int32, copy=False),
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _materialize_native_abox_domain_range(
    native_abox: NativeABox,
    *,
    domains: Dict[URIRef, Tuple[URIRef, ...]],
    ranges: Dict[URIRef, Tuple[URIRef, ...]],
) -> NativeABox:
    """Apply domain/range consequences with property-indexed numeric arrays."""
    mapping = native_abox.mapping
    domain_ids = {
        mapping.prop_to_idx[prop]: [mapping.class_to_idx[cls] for cls in classes if cls in mapping.class_to_idx]
        for prop, classes in domains.items() if prop in mapping.prop_to_idx
    }
    range_ids = {
        mapping.prop_to_idx[prop]: [mapping.class_to_idx[cls] for cls in classes if cls in mapping.class_to_idx]
        for prop, classes in ranges.items() if prop in mapping.prop_to_idx
    }
    literal_nodes = np.fromiter(
        (isinstance(term, Literal) for term in mapping.node_terms), dtype=bool, count=len(mapping.node_terms)
    )
    additions: list[np.ndarray] = []
    # Build one property-major index instead of scanning every edge once for
    # each domain/range predicate.  The resulting slices are also stable for
    # the paired domain and range lookups of a property.
    edge_order = np.argsort(native_abox.edge_prop, kind="stable")
    ordered_props = native_abox.edge_prop[edge_order]
    for prop in set(domain_ids) | set(range_ids):
        start = int(np.searchsorted(ordered_props, prop, side="left"))
        end = int(np.searchsorted(ordered_props, prop, side="right"))
        if start == end:
            continue
        rows = edge_order[start:end]
        if prop in domain_ids:
            subjects = native_abox.edge_src[rows]
            for cls in domain_ids[prop]:
                additions.append(np.column_stack((subjects, np.full(subjects.size, cls, dtype=np.int64))))
        if prop in range_ids:
            objects = native_abox.edge_dst[rows]
            objects = objects[~literal_nodes[objects]]
            for cls in range_ids[prop]:
                additions.append(np.column_stack((objects, np.full(objects.size, cls, dtype=np.int64))))
    base = np.column_stack((native_abox.type_src, native_abox.type_cls))
    types = np.unique(np.concatenate((base, *additions), axis=0), axis=0) if additions else base
    return NativeABox(
        mapping=mapping,
        type_src=types[:, 0] if types.size else np.empty((0,), dtype=np.int64),
        type_cls=types[:, 1] if types.size else np.empty((0,), dtype=np.int64),
        edge_src=native_abox.edge_src,
        edge_prop=native_abox.edge_prop,
        edge_dst=native_abox.edge_dst,
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _materialize_native_abox_domain_range_ids(
    native_abox: NativeABox,
    *,
    domains: Dict[int, Tuple[int, ...]],
    ranges: Dict[int, Tuple[int, ...]],
) -> NativeABox:
    """Apply atomic domain/range rules over parser-global integer IDs only."""
    if not domains and not ranges:
        return native_abox
    literal_nodes = native_abox.literal_datatype_idx.detach().cpu().numpy() >= 0
    additions: list[np.ndarray] = []
    edge_order = np.argsort(native_abox.edge_prop, kind="stable")
    ordered_props = native_abox.edge_prop[edge_order]
    for prop in set(domains) | set(ranges):
        start = int(np.searchsorted(ordered_props, int(prop), side="left"))
        end = int(np.searchsorted(ordered_props, int(prop), side="right"))
        if start == end:
            continue
        rows = edge_order[start:end]
        for class_id in domains.get(prop, ()):
            subjects = native_abox.edge_src[rows]
            additions.append(
                np.column_stack((subjects, np.full(subjects.size, int(class_id), dtype=np.int64)))
            )
        objects = native_abox.edge_dst[rows]
        nonliteral_objects = objects[~literal_nodes[objects]]
        for class_id in ranges.get(prop, ()):
            additions.append(
                np.column_stack((
                    nonliteral_objects,
                    np.full(nonliteral_objects.size, int(class_id), dtype=np.int64),
                ))
            )
    if not additions:
        return native_abox
    base = np.column_stack((native_abox.type_src, native_abox.type_cls))
    types = np.unique(np.concatenate((base, *additions), axis=0), axis=0)
    return NativeABox(
        mapping=native_abox.mapping,
        type_src=types[:, 0].astype(np.int64, copy=False),
        type_cls=types[:, 1].astype(np.int64, copy=False),
        edge_src=native_abox.edge_src,
        edge_prop=native_abox.edge_prop,
        edge_dst=native_abox.edge_dst,
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _native_horn_safe_domain_range_ids(
    store,
    *,
    schema_file_ids: Sequence[int],
) -> tuple[Dict[int, Tuple[int, ...]], Dict[int, Tuple[int, ...]]]:
    """Compile Horn-safe property consequences from the native schema reader.

    The structural walk is performed by ``NativeSchemaReader`` over fastkg's
    indexed schema rows.  This small bridge only turns the resulting supported
    named class/property terms into their already-existing global IDs; it does
    not construct a compatibility graph or re-intern vocabulary.
    """
    from .native_schema import native_schema_reader

    reader = native_schema_reader(store, schema_file_ids=schema_file_ids)
    property_axioms = collect_property_expression_axioms(reader)
    domain_terms, range_terms = _collect_horn_safe_property_consequents(
        reader,
        property_axioms=property_axioms,
    )
    mapping = store.abox.mapping

    def as_ids(consequents: Dict[URIRef, Tuple[URIRef, ...]]) -> Dict[int, Tuple[int, ...]]:
        return {
            mapping.prop_to_idx[prop]: tuple(
                mapping.class_to_idx[class_term]
                for class_term in classes
                if class_term in mapping.class_to_idx
            )
            for prop, classes in consequents.items()
            if prop in mapping.prop_to_idx
        }

    return as_ids(domain_terms), as_ids(range_terms)


def _materialize_native_abox_reflexive(native_abox: NativeABox, properties: Iterable[URIRef]) -> NativeABox:
    """Add reflexive object-property rows without decoding node terms."""
    prop_ids = [native_abox.mapping.prop_to_idx[prop] for prop in properties if prop in native_abox.mapping.prop_to_idx]
    if not prop_ids:
        return native_abox
    nonliteral = np.fromiter(
        (not isinstance(term, Literal) for term in native_abox.mapping.node_terms),
        dtype=bool,
        count=len(native_abox.mapping.node_terms),
    )
    nodes = np.flatnonzero(nonliteral).astype(np.int32)
    additions = [
        np.column_stack((nodes, np.full(nodes.size, prop, dtype=np.int32), nodes))
        for prop in prop_ids
    ]
    base = np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))
    edges = np.unique(np.concatenate((base, *additions), axis=0), axis=0)
    return NativeABox(
        mapping=native_abox.mapping,
        type_src=native_abox.type_src,
        type_cls=native_abox.type_cls,
        edge_src=edges[:, 0], edge_prop=edges[:, 1], edge_dst=edges[:, 2],
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _materialize_native_abox_reflexive_ids(
    native_abox: NativeABox,
    *,
    property_ids: Sequence[int],
) -> NativeABox:
    """Materialize reflexive object-property edges using numeric store IDs.

    Only nodes occurring in the current logical ABox participate.  This is
    important for the combined store: schema-only expression nodes share its
    vocabulary but must not leak into the instance graph.  Literal membership
    is read from the native literal feature tensor, rather than inspecting RDF
    term objects.
    """
    props = np.asarray(tuple(sorted(set(map(int, property_ids)))), dtype=np.int32)
    if not props.size:
        return native_abox
    active_parts = [native_abox.type_src.astype(np.int64, copy=False)]
    if native_abox.edge_src.size:
        active_parts.extend((
            native_abox.edge_src.astype(np.int64, copy=False),
            native_abox.edge_dst.astype(np.int64, copy=False),
        ))
    active_nodes = np.unique(np.concatenate(active_parts)) if active_parts else np.empty((0,), dtype=np.int64)
    if not active_nodes.size:
        return native_abox
    literal_mask = native_abox.literal_datatype_idx.detach().cpu().numpy() >= 0
    nodes = active_nodes[~literal_mask[active_nodes]].astype(np.int32, copy=False)
    if not nodes.size:
        return native_abox
    additions = [
        np.column_stack((nodes, np.full(nodes.size, prop, dtype=np.int32), nodes))
        for prop in props
    ]
    base = np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))
    edges = np.unique(np.concatenate((base, *additions), axis=0), axis=0)
    return NativeABox(
        mapping=native_abox.mapping,
        type_src=native_abox.type_src,
        type_cls=native_abox.type_cls,
        edge_src=edges[:, 0].astype(np.int32, copy=False),
        edge_prop=edges[:, 1].astype(np.int32, copy=False),
        edge_dst=edges[:, 2].astype(np.int32, copy=False),
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _materialize_native_abox_sameas(native_abox: NativeABox) -> NativeABox:
    """ID-only sameAs component saturation for the native lowering path."""
    same_as = native_abox.mapping.prop_to_idx.get(OWL.sameAs)
    if same_as is None:
        return native_abox
    return _materialize_native_abox_sameas_ids(
        native_abox,
        sameas_property_id=same_as,
    )


def _materialize_native_abox_sameas_ids(
    native_abox: NativeABox,
    *,
    sameas_property_id: int,
    singleton_nominals: Optional[Dict[int, int]] = None,
    has_key_axioms: Optional[Dict[int, tuple[int, ...]]] = None,
    functional_object_property_ids: Sequence[int] = (),
    inverse_functional_object_property_ids: Sequence[int] = (),
    all_different_pairs: Sequence[tuple[int, int]] = (),
    materialize_explicit_sameas: bool = True,
    emit_equality_edges: bool = True,
    canonicalize_components: bool = False,
) -> NativeABox:
    """Saturate explicit sameAs components using a parser-global property ID.

    The graph-free path supplies ``sameas_property_id`` from its combined
    fastkg vocabulary.  This function consequently never needs an RDF term or
    graph walk: union-find, type propagation, edge replication, and equality
    completion all operate on the existing native arrays.
    """
    same_as = int(sameas_property_id)
    parent = np.arange(len(native_abox.mapping.node_terms), dtype=np.int64)
    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node
    if materialize_explicit_sameas:
        for src, dst in zip(native_abox.edge_src[native_abox.edge_prop == same_as], native_abox.edge_dst[native_abox.edge_prop == same_as]):
            left, right = find(int(src)), find(int(dst))
            if left != right:
                parent[max(left, right)] = min(left, right)
    # Functional and inverse-functional object-property collisions are
    # equality-generating facts. The former groups fillers by (subject,
    # property); the latter is its exact dual and groups subjects by
    # (property, filler). Both stay entirely in parser-global integer IDs.
    # Preserve an explicitly certified-distinct collision for conflict
    # reporting rather than collapsing it into one inconsistent node.
    functional_props = {int(prop) for prop in functional_object_property_ids}
    inverse_functional_props = {int(prop) for prop in inverse_functional_object_property_ids}
    if functional_props or inverse_functional_props:
        blocked_pairs = {tuple(sorted((int(left), int(right)))) for left, right in all_different_pairs}
        different_from = native_abox.mapping.prop_to_idx.get(OWL.differentFrom)
        if different_from is not None:
            blocked_pairs.update(
                tuple(sorted((int(src), int(dst))))
                for src, prop, dst in zip(native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst)
                if int(prop) == different_from
            )
        literal_nodes = native_abox.literal_datatype_idx >= 0
        values_by_subject_property: dict[tuple[int, int], list[int]] = {}
        subjects_by_property_value: dict[tuple[int, int], list[int]] = {}
        for src, prop, dst in zip(native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst):
            if bool(literal_nodes[int(dst)]):
                continue
            if int(prop) in functional_props:
                values_by_subject_property.setdefault((find(int(src)), int(prop)), []).append(int(dst))
            if int(prop) in inverse_functional_props:
                subjects_by_property_value.setdefault((int(prop), find(int(dst))), []).append(int(src))
        for values in values_by_subject_property.values():
            representative = values[0]
            for other in values[1:]:
                left, right = find(representative), find(other)
                if left != right and tuple(sorted((left, right))) not in blocked_pairs:
                    parent[max(left, right)] = min(left, right)
        for subjects in subjects_by_property_value.values():
            representative = subjects[0]
            for other in subjects[1:]:
                left, right = find(representative), find(other)
                if left != right and tuple(sorted((left, right))) not in blocked_pairs:
                    parent[max(left, right)] = min(left, right)
    for src, cls in zip(native_abox.type_src, native_abox.type_cls):
        nominal = (singleton_nominals or {}).get(int(cls))
        if nominal is None:
            continue
        left, right = find(int(src)), find(int(nominal))
        if left != right:
            parent[max(left, right)] = min(left, right)
    # HasKey signatures require every key property to be present.  Literal
    # node IDs are canonical RDF literal identities; object node IDs compare
    # through the evolving equality representative, so object-valued keys run
    # to a small fixpoint just like the reference preprocessor.
    if has_key_axioms:
        values: dict[tuple[int, int], set[int]] = {}
        for src, prop, dst in zip(native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst):
            values.setdefault((int(src), int(prop)), set()).add(int(dst))
        members_by_class: dict[int, list[int]] = {}
        for src, cls in zip(native_abox.type_src, native_abox.type_cls):
            if int(cls) in has_key_axioms:
                members_by_class.setdefault(int(cls), []).append(int(src))
        blocked_pairs = {tuple(sorted((int(left), int(right)))) for left, right in all_different_pairs}
        different_from = native_abox.mapping.prop_to_idx.get(OWL.differentFrom)
        if different_from is not None:
            blocked_pairs.update(
                tuple(sorted((int(src), int(dst))))
                for src, prop, dst in zip(native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst)
                if int(prop) == different_from
            )
        literal_nodes = native_abox.literal_datatype_idx >= 0
        changed = True
        while changed:
            changed = False
            for cls, key_props in has_key_axioms.items():
                members = sorted(set(members_by_class.get(int(cls), ())))
                if len(members) < 2:
                    continue
                signatures: dict[tuple[tuple[int, tuple[tuple[int, int], ...]], ...], list[int]] = {}
                for subj in members:
                    signature: list[tuple[int, tuple[tuple[int, int], ...]]] = []
                    complete = True
                    for prop in key_props:
                        raw_values = values.get((subj, int(prop)), set())
                        if not raw_values:
                            complete = False
                            break
                        normalized = tuple(sorted({
                            (0, value) if bool(literal_nodes[value]) else (1, find(value))
                            for value in raw_values
                        }))
                        signature.append((int(prop), normalized))
                    if complete:
                        signatures.setdefault(tuple(signature), []).append(subj)
                for grouped in signatures.values():
                    representative = grouped[0]
                    for other in grouped[1:]:
                        if tuple(sorted((representative, other))) in blocked_pairs:
                            continue
                        left, right = find(representative), find(other)
                        if left != right:
                            parent[max(left, right)] = min(left, right)
                            changed = True
    groups: dict[int, np.ndarray] = {}
    for node in range(parent.size):
        root = find(node)
        groups.setdefault(root, []).append(node)
    groups = {root: np.asarray(nodes, dtype=np.int32) for root, nodes in groups.items()}
    if canonicalize_components:
        # Compatibility GPU-DL treats HasKey equality as a canonical rewrite:
        # each component's facts belong to its stable RDF-term representative,
        # rather than remaining duplicated across every member.  Preserve the
        # parser-global IDs and select that representative deterministically
        # without constructing RDF terms or a compatibility Graph.
        canonical_nodes = np.arange(parent.size, dtype=np.int32)
        for members in groups.values():
            if members.size > 1:
                representative = min(
                    members.tolist(),
                    key=lambda node: _term_sort_key(native_abox.mapping.node_terms[node]),
                )
                canonical_nodes[members] = representative
        types = np.unique(
            np.column_stack((canonical_nodes[native_abox.type_src], native_abox.type_cls)),
            axis=0,
        )
        edges = np.unique(
            np.column_stack((
                canonical_nodes[native_abox.edge_src],
                native_abox.edge_prop,
                canonical_nodes[native_abox.edge_dst],
            )),
            axis=0,
        )
        return NativeABox(
            mapping=native_abox.mapping,
            type_src=types[:, 0].astype(np.int64, copy=False),
            type_cls=types[:, 1].astype(np.int64, copy=False),
            edge_src=edges[:, 0].astype(np.int32, copy=False),
            edge_prop=edges[:, 1].astype(np.int32, copy=False),
            edge_dst=edges[:, 2].astype(np.int32, copy=False),
            literal_datatype_idx=native_abox.literal_datatype_idx,
            literal_numeric_value=native_abox.literal_numeric_value,
        )
    # Singleton components are already represented by the base arrays.  Do
    # not create a repeat/tile/column_stack batch for every ordinary edge:
    # OWL2Bench has only a few nontrivial sameAs components but many edges.
    nontrivial_groups = {
        int(node): members
        for members in groups.values()
        if members.size > 1
        for node in members
    }
    type_parts = [np.column_stack((native_abox.type_src, native_abox.type_cls))]
    for members in groups.values():
        if members.size == 1:
            continue
        rows = np.isin(native_abox.type_src, members)
        for cls in native_abox.type_cls[rows]:
            type_parts.append(np.column_stack((members, np.full(members.size, cls, dtype=np.int64))))
    edge_parts = [np.column_stack((native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst))]
    for src, prop, dst in zip(native_abox.edge_src, native_abox.edge_prop, native_abox.edge_dst):
        sources = nontrivial_groups.get(int(src))
        targets = nontrivial_groups.get(int(dst))
        if sources is None and targets is None:
            continue
        if sources is None:
            sources = np.asarray([src], dtype=np.int32)
        if targets is None:
            targets = np.asarray([dst], dtype=np.int32)
        expanded_src = np.repeat(sources, targets.size)
        expanded_dst = np.tile(targets, sources.size)
        edge_parts.append(np.column_stack((expanded_src, np.full(expanded_src.size, prop, dtype=np.int32), expanded_dst)))
    for members in groups.values():
        if emit_equality_edges and members.size > 1:
            src = np.repeat(members, members.size)
            dst = np.tile(members, members.size)
            # Equality closure is reflexive as well as symmetric/transitive.
            # The RDFLib reference pass emits these diagonal rows; keeping
            # them makes a nominal-created component observationally identical
            # to an explicit sameAs component.
            edge_parts.append(np.column_stack((src, np.full(src.size, same_as, dtype=np.int32), dst)))
    types = np.unique(np.concatenate(type_parts, axis=0), axis=0)
    edges = np.unique(np.concatenate(edge_parts, axis=0), axis=0)
    return NativeABox(
        mapping=native_abox.mapping,
        type_src=types[:, 0], type_cls=types[:, 1],
        edge_src=edges[:, 0], edge_prop=edges[:, 1], edge_dst=edges[:, 2],
        literal_datatype_idx=native_abox.literal_datatype_idx,
        literal_numeric_value=native_abox.literal_numeric_value,
    )


def _merge_native_aboxes(left: NativeABox, right: NativeABox) -> NativeABox:
    """Union two native ABoxes without falling back to a combined RDF scan."""
    left_map = left.mapping
    right_map = right.mapping
    mapping = _finalize_rdflib_mapping(
        node_terms_set=set(left_map.node_terms) | set(right_map.node_terms),
        prop_terms_set=set(left_map.prop_terms) | set(right_map.prop_terms),
        class_terms_set=set(left_map.class_terms) | set(right_map.class_terms),
        datatype_terms_set=set(left_map.datatype_terms) | set(right_map.datatype_terms),
    )

    def remap(abox: NativeABox) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
        old = abox.mapping
        node_remap = np.asarray([mapping.node_to_idx[term] for term in old.node_terms], dtype=np.int64)
        prop_remap = np.asarray([mapping.prop_to_idx[term] for term in old.prop_terms], dtype=np.int32)
        class_remap = np.asarray([mapping.class_to_idx[term] for term in old.class_terms], dtype=np.int64)
        dtype_remap = np.asarray([mapping.datatype_to_idx[term] for term in old.datatype_terms], dtype=np.int64)
        literal_dtype = abox.literal_datatype_idx.clone()
        valid_dtype = literal_dtype >= 0
        if valid_dtype.any():
            literal_dtype[valid_dtype] = torch.from_numpy(dtype_remap)[literal_dtype[valid_dtype]]
        return (
            node_remap[abox.type_src] if abox.type_src.size else np.empty((0,), dtype=np.int64),
            class_remap[abox.type_cls] if abox.type_cls.size else np.empty((0,), dtype=np.int64),
            node_remap[abox.edge_src] if abox.edge_src.size else np.empty((0,), dtype=np.int32),
            prop_remap[abox.edge_prop] if abox.edge_prop.size else np.empty((0,), dtype=np.int32),
            node_remap[abox.edge_dst] if abox.edge_dst.size else np.empty((0,), dtype=np.int32),
            literal_dtype,
            abox.literal_numeric_value,
        )

    left_type_src, left_type_cls, left_edge_src, left_edge_prop, left_edge_dst, left_dtype, left_numeric = remap(left)
    right_type_src, right_type_cls, right_edge_src, right_edge_prop, right_edge_dst, right_dtype, right_numeric = remap(right)
    type_pairs = np.unique(
        np.concatenate((
            np.stack((left_type_src, left_type_cls), axis=1) if left_type_src.size else np.empty((0, 2), dtype=np.int64),
            np.stack((right_type_src, right_type_cls), axis=1) if right_type_src.size else np.empty((0, 2), dtype=np.int64),
        )), axis=0,
    )
    edge_triples = np.unique(
        np.concatenate((
            np.stack((left_edge_src, left_edge_prop, left_edge_dst), axis=1) if left_edge_src.size else np.empty((0, 3), dtype=np.int32),
            np.stack((right_edge_src, right_edge_prop, right_edge_dst), axis=1) if right_edge_src.size else np.empty((0, 3), dtype=np.int32),
        )), axis=0,
    )
    literal_dtype = torch.full((len(mapping.node_terms),), -1, dtype=left_dtype.dtype)
    literal_numeric = torch.full((len(mapping.node_terms),), float("nan"), dtype=left_numeric.dtype)
    for abox, dtype, numeric in ((left, left_dtype, left_numeric), (right, right_dtype, right_numeric)):
        for old_idx, term in enumerate(abox.mapping.node_terms):
            node_idx = mapping.node_to_idx[term]
            if int(literal_dtype[node_idx]) < 0 and int(dtype[old_idx]) >= 0:
                literal_dtype[node_idx] = dtype[old_idx]
            if torch.isnan(literal_numeric[node_idx]) and not torch.isnan(numeric[old_idx]):
                literal_numeric[node_idx] = numeric[old_idx]
    return NativeABox(
        mapping=mapping,
        type_src=type_pairs[:, 0] if type_pairs.size else np.empty((0,), dtype=np.int64),
        type_cls=type_pairs[:, 1] if type_pairs.size else np.empty((0,), dtype=np.int64),
        edge_src=edge_triples[:, 0] if edge_triples.size else np.empty((0,), dtype=np.int32),
        edge_prop=edge_triples[:, 1] if edge_triples.size else np.empty((0,), dtype=np.int32),
        edge_dst=edge_triples[:, 2] if edge_triples.size else np.empty((0,), dtype=np.int32),
        literal_datatype_idx=literal_dtype,
        literal_numeric_value=literal_numeric,
    )


def subset_native_abox(native_abox: NativeABox, *, type_mask: Optional[np.ndarray] = None, edge_mask: Optional[np.ndarray] = None) -> NativeABox:
    """Keep selected assertions and compact every native index consistently."""
    type_mask = np.ones(native_abox.type_src.size, dtype=bool) if type_mask is None else type_mask
    edge_mask = np.ones(native_abox.edge_src.size, dtype=bool) if edge_mask is None else edge_mask
    type_src, type_cls = native_abox.type_src[type_mask], native_abox.type_cls[type_mask]
    edge_src, edge_prop, edge_dst = native_abox.edge_src[edge_mask], native_abox.edge_prop[edge_mask], native_abox.edge_dst[edge_mask]
    used = np.unique(np.concatenate((type_src, edge_src, edge_dst))) if (type_src.size or edge_src.size) else np.empty(0, dtype=np.int64)
    remap = np.full(len(native_abox.mapping.node_terms), -1, dtype=np.int64); remap[used] = np.arange(used.size)
    old = native_abox.mapping
    mapping = RDFKGraphMapping(node_terms=[old.node_terms[i] for i in used], prop_terms=old.prop_terms, class_terms=old.class_terms, datatype_terms=old.datatype_terms, node_to_idx={}, prop_to_idx=old.prop_to_idx, class_to_idx=old.class_to_idx, datatype_to_idx=old.datatype_to_idx)
    mapping.node_to_idx = {term: i for i, term in enumerate(mapping.node_terms)}
    return NativeABox(mapping=mapping, type_src=remap[type_src], type_cls=type_cls, edge_src=remap[edge_src].astype(np.int32), edge_prop=edge_prop, edge_dst=remap[edge_dst].astype(np.int32), literal_datatype_idx=native_abox.literal_datatype_idx[torch.from_numpy(used)], literal_numeric_value=native_abox.literal_numeric_value[torch.from_numpy(used)])


def _without_native_abox_literals(native_abox: NativeABox) -> NativeABox:
    """Project datatype-value terms out of an ABox after native preprocessing.

    RDF literals remain available in the parser-global ``NativeRDFStore`` for
    HasKey and other preprocessing passes.  Once those passes have completed,
    they are not individual candidates for Boolean class materialization and
    retaining them would make every score plane and property CSR array scale
    with the number of distinct datatype values.
    """
    literal_nodes = native_abox.literal_datatype_idx.detach().cpu().numpy() >= 0
    type_mask = ~literal_nodes[native_abox.type_src]
    edge_mask = ~(
        literal_nodes[native_abox.edge_src]
        | literal_nodes[native_abox.edge_dst]
    )
    return subset_native_abox(native_abox, type_mask=type_mask, edge_mask=edge_mask)


def filter_native_abox_to_assertions(native_abox: NativeABox) -> NativeABox:
    """Remove TBox/RBox syntax from a mixed RDF payload before KGraph lowering."""
    tbox_props = {RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.equivalentClass, OWL.equivalentProperty, OWL.disjointWith, OWL.propertyDisjointWith, OWL.inverseOf, OWL.propertyChainAxiom, OWL.intersectionOf, OWL.unionOf, OWL.complementOf, OWL.oneOf, OWL.onProperty, OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue, OWL.onClass, OWL.onDataRange, OWL.minCardinality, OWL.maxCardinality, OWL.cardinality, OWL.minCardinality, OWL.maxCardinality, OWL.cardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.qualifiedCardinality, OWL.hasSelf, OWL.hasKey, OWL.members, OWL.distinctMembers, RDF.first, RDF.rest, OWL.sourceIndividual, OWL.assertionProperty, OWL.targetIndividual, OWL.targetValue}
    # This is deliberately object-only.  OWL2Bench puns terms such as
    # ``Football`` as both a class and an individual: ``Football rdf:type
    # Football`` is an ABox assertion and must survive, whereas ``Football
    # rdf:type owl:Class`` is a declaration and must not enter KGraph.
    declaration_classes = {OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property, OWL.Restriction, OWL.NamedIndividual, OWL.AllDifferent, OWL.AllDisjointClasses, OWL.AllDisjointProperties, OWL.NegativePropertyAssertion}
    edge_mask = np.asarray(
        [native_abox.mapping.prop_terms[p] not in tbox_props for p in native_abox.edge_prop],
        dtype=bool,
    )
    type_mask = np.asarray(
        [native_abox.mapping.class_terms[c] not in declaration_classes for c in native_abox.type_cls],
        dtype=bool,
    )
    return subset_native_abox(native_abox, type_mask=type_mask, edge_mask=edge_mask)


def _select_native_schema_individual_closure(
    schema_abox: NativeABox,
    *,
    seed_terms: set[Identifier],
    schema_individual_terms: frozenset[Identifier],
    triples_by_subject: Dict[Identifier, Tuple[Tuple[Identifier, Identifier, Identifier], ...]],
    imported_triples: Optional[Sequence[Tuple[Identifier, Identifier, Identifier]]] = None,
) -> NativeABox:
    """Select the RDF closure's assertions from the cached native schema."""
    selected: set[Identifier] = (
        {subj for subj, _pred, _obj in imported_triples}
        if imported_triples is not None
        else set(seed_terms & set(schema_individual_terms))
    )
    queue: deque[Identifier] = deque(sorted(selected, key=_term_sort_key))
    while queue:
        term = queue.popleft()
        for _subj, _pred, obj in triples_by_subject.get(term, ()):
            if obj in schema_individual_terms and obj not in selected:
                selected.add(obj)
                queue.append(obj)
    node_ids = {schema_abox.mapping.node_to_idx[term] for term in selected if term in schema_abox.mapping.node_to_idx}
    type_mask = np.isin(schema_abox.type_src, list(node_ids))
    edge_mask = np.isin(schema_abox.edge_src, list(node_ids))
    if imported_triples is not None:
        allowed_types = {(subj, obj) for subj, pred, obj in imported_triples if pred == RDF.type}
        allowed_edges = {(subj, pred, obj) for subj, pred, obj in imported_triples if pred != RDF.type}
        type_mask = np.asarray([
            (schema_abox.mapping.node_terms[src], schema_abox.mapping.class_terms[cls]) in allowed_types
            for src, cls in zip(schema_abox.type_src, schema_abox.type_cls)
        ], dtype=bool)
        edge_mask = np.asarray([
            (schema_abox.mapping.node_terms[src], schema_abox.mapping.prop_terms[prop], schema_abox.mapping.node_terms[dst]) in allowed_edges
            for src, prop, dst in zip(schema_abox.edge_src, schema_abox.edge_prop, schema_abox.edge_dst)
        ], dtype=bool)
    # Keep assertion-level schema facts only.  OWL class-expression/list
    # structure belongs to the rdflib TBox compiler, never the native ABox.
    tbox_predicates = {RDFS.subClassOf, RDFS.subPropertyOf, RDFS.domain, RDFS.range, OWL.equivalentClass, OWL.equivalentProperty, OWL.disjointWith, OWL.propertyDisjointWith, OWL.inverseOf, OWL.propertyChainAxiom, OWL.intersectionOf, OWL.unionOf, OWL.complementOf, OWL.oneOf, OWL.onProperty, OWL.someValuesFrom, OWL.allValuesFrom, OWL.hasValue, OWL.onClass, OWL.onDataRange, OWL.minCardinality, OWL.maxCardinality, OWL.cardinality, OWL.minQualifiedCardinality, OWL.maxQualifiedCardinality, OWL.qualifiedCardinality, OWL.hasSelf, OWL.hasKey, OWL.members, OWL.distinctMembers, RDF.first, RDF.rest}
    edge_mask &= np.asarray([schema_abox.mapping.prop_terms[p] not in tbox_predicates for p in schema_abox.edge_prop], dtype=bool)
    selected_abox = NativeABox(
        mapping=schema_abox.mapping,
        type_src=schema_abox.type_src[type_mask], type_cls=schema_abox.type_cls[type_mask],
        edge_src=schema_abox.edge_src[edge_mask], edge_prop=schema_abox.edge_prop[edge_mask], edge_dst=schema_abox.edge_dst[edge_mask],
        literal_datatype_idx=schema_abox.literal_datatype_idx,
        literal_numeric_value=schema_abox.literal_numeric_value,
    )
    # ``_collect_schema_individual_index`` expands sameAs aliases and rewrites
    # their source facts onto each alias.  Those rewritten facts need not be
    # physically present in the source RDF, so a mask over raw fastkg triples
    # alone cannot recover them.  Add the selected logical assertions using
    # the existing combined-store vocabulary.
    if imported_triples is not None:
        mapping = selected_abox.mapping
        declaration_classes = {OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property, OWL.Restriction, OWL.NamedIndividual, OWL.AllDifferent, OWL.AllDisjointClasses, OWL.AllDisjointProperties}
        type_pairs = {(int(src), int(cls)) for src, cls in zip(selected_abox.type_src, selected_abox.type_cls)}
        edge_rows = {(int(src), int(prop), int(dst)) for src, prop, dst in zip(selected_abox.edge_src, selected_abox.edge_prop, selected_abox.edge_dst)}
        for subj, pred, obj in imported_triples:
            if pred == RDF.type:
                src, cls = mapping.node_to_idx.get(subj), mapping.class_to_idx.get(obj)
                if src is not None and cls is not None and obj not in declaration_classes:
                    type_pairs.add((src, cls))
            elif pred not in tbox_predicates:
                src = mapping.node_to_idx.get(subj)
                prop = mapping.prop_to_idx.get(pred)
                dst = mapping.node_to_idx.get(obj)
                if src is not None and prop is not None and dst is not None:
                    edge_rows.add((src, prop, dst))
        type_values = np.asarray(sorted(type_pairs), dtype=np.int64) if type_pairs else np.empty((0, 2), dtype=np.int64)
        edge_values = np.asarray(sorted(edge_rows), dtype=np.int32) if edge_rows else np.empty((0, 3), dtype=np.int32)
        selected_abox.type_src = type_values[:, 0]
        selected_abox.type_cls = type_values[:, 1]
        selected_abox.edge_src = edge_values[:, 0]
        selected_abox.edge_prop = edge_values[:, 1]
        selected_abox.edge_dst = edge_values[:, 2]
    return selected_abox


def canonicalize_native_abox_sameas(
    native_abox: NativeABox,
    canonical_map: Dict[Identifier, Identifier],
    members_by_canonical: Dict[Identifier, Tuple[Identifier, ...]],
) -> NativeABox:
    if not canonical_map:
        return native_abox

    old_mapping = native_abox.mapping
    old_node_terms = old_mapping.node_terms
    canonical_terms_in_order: List[Identifier] = []
    seen_terms: set[Identifier] = set()
    old_to_new = np.empty((len(old_node_terms),), dtype=np.int64)
    canonical_node_to_idx: Dict[Identifier, int] = {}

    for old_idx, term in enumerate(old_node_terms):
        canonical_term = canonical_map.get(term, term)
        new_idx = canonical_node_to_idx.get(canonical_term)
        if new_idx is None:
            new_idx = len(canonical_terms_in_order)
            canonical_node_to_idx[canonical_term] = new_idx
            if canonical_term not in seen_terms:
                canonical_terms_in_order.append(canonical_term)
                seen_terms.add(canonical_term)
        old_to_new[old_idx] = new_idx

    type_src = old_to_new[native_abox.type_src.astype(np.int64, copy=False)] if native_abox.type_src.size else np.empty((0,), dtype=np.int64)
    type_cls = native_abox.type_cls.astype(np.int64, copy=False)
    if type_src.size:
        type_pairs = np.stack((type_src, type_cls), axis=1)
        type_pairs = np.unique(type_pairs, axis=0)
        type_src = type_pairs[:, 0].astype(np.int64, copy=False)
        type_cls = type_pairs[:, 1].astype(np.int64, copy=False)

    edge_src = old_to_new[native_abox.edge_src.astype(np.int64, copy=False)] if native_abox.edge_src.size else np.empty((0,), dtype=np.int32)
    edge_prop = native_abox.edge_prop.astype(np.int32, copy=False)
    edge_dst = old_to_new[native_abox.edge_dst.astype(np.int64, copy=False)] if native_abox.edge_dst.size else np.empty((0,), dtype=np.int32)
    if edge_src.size:
        edge_triples = np.stack((edge_src, edge_prop, edge_dst), axis=1)
        edge_triples = np.unique(edge_triples, axis=0)
        edge_src = edge_triples[:, 0].astype(np.int32, copy=False)
        edge_prop = edge_triples[:, 1].astype(np.int32, copy=False)
        edge_dst = edge_triples[:, 2].astype(np.int32, copy=False)

    num_new_nodes = len(canonical_terms_in_order)
    literal_datatype_idx = torch.full((num_new_nodes,), -1, dtype=native_abox.literal_datatype_idx.dtype)
    literal_numeric_value = torch.full((num_new_nodes,), float("nan"), dtype=native_abox.literal_numeric_value.dtype)
    for old_idx, new_idx in enumerate(old_to_new.tolist()):
        old_dtype = native_abox.literal_datatype_idx[old_idx]
        old_numeric = native_abox.literal_numeric_value[old_idx]
        if int(old_dtype.item()) >= 0 and int(literal_datatype_idx[new_idx].item()) < 0:
            literal_datatype_idx[new_idx] = old_dtype
        if not torch.isnan(old_numeric) and torch.isnan(literal_numeric_value[new_idx]):
            literal_numeric_value[new_idx] = old_numeric

    new_mapping = RDFKGraphMapping(
        node_terms=canonical_terms_in_order,
        prop_terms=old_mapping.prop_terms,
        class_terms=old_mapping.class_terms,
        datatype_terms=old_mapping.datatype_terms,
        node_to_idx={term: idx for idx, term in enumerate(canonical_terms_in_order)},
        prop_to_idx=old_mapping.prop_to_idx,
        class_to_idx=old_mapping.class_to_idx,
        datatype_to_idx=old_mapping.datatype_to_idx,
        sameas_canonical_map=dict(canonical_map),
        sameas_members_by_canonical=dict(members_by_canonical),
    )

    return NativeABox(
        mapping=new_mapping,
        type_src=type_src,
        type_cls=type_cls,
        edge_src=edge_src,
        edge_prop=edge_prop,
        edge_dst=edge_dst,
        literal_datatype_idx=literal_datatype_idx,
        literal_numeric_value=literal_numeric_value,
    )


def build_rdflib_mapping(
    graph: Graph,
    *,
    vocab_graph: Optional[Graph] = None,
    vocab_source: Optional[Graph] = None,
    include_literals: bool = True,
    include_type_edges: bool = False,
    preprocessing_timings: Optional[PreprocessingTimings] = None,
    schema_property_terms: Optional[Sequence[URIRef]] = None,
    schema_class_terms: Optional[Sequence[Identifier]] = None,
    schema_datatype_terms: Optional[Sequence[URIRef]] = None,
) -> RDFKGraphMapping:
    node_terms_set: set[Identifier] = set()
    if vocab_source is None:
        vocab_source = graph if vocab_graph is None else aggregate_rdflib_graphs((vocab_graph, graph))
    t0 = perf_counter()
    prop_terms_set: set[URIRef] = (
        set(schema_property_terms)
        if schema_property_terms is not None
        else _collect_property_terms(vocab_source)
    )
    class_terms_set: set[Identifier] = (
        set(schema_class_terms)
        if schema_class_terms is not None
        else (
            _collect_named_class_terms(vocab_source)
            | _collect_supported_anonymous_class_helper_terms(vocab_source)
        )
    )
    datatype_terms_set: set[URIRef] = (
        set(schema_datatype_terms)
        if schema_datatype_terms is not None
        else _collect_datatype_terms(vocab_source)
    )
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_vocab_collect_elapsed_ms += (perf_counter() - t0) * 1000.0

    t0 = perf_counter()
    for subj, pred, obj in graph:
        node_terms_set.add(subj)

        if pred == RDF.type:
            class_terms_set.add(obj)
            if include_type_edges and not isinstance(obj, Literal):
                node_terms_set.add(obj)
                prop_terms_set.add(pred)
            continue

        prop_terms_set.add(pred)
        if isinstance(obj, Literal) and not include_literals:
            continue
        node_terms_set.add(obj)

    for helper_prop, subj, obj in _collect_negative_property_assertion_edges(
        graph,
        include_literals=include_literals,
    ):
        prop_terms_set.add(helper_prop)
        node_terms_set.add(subj)
        node_terms_set.add(obj)
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_graph_scan_elapsed_ms += (perf_counter() - t0) * 1000.0

    t0 = perf_counter()
    node_terms = sorted(node_terms_set, key=_term_sort_key)
    prop_terms = sorted(prop_terms_set, key=_term_sort_key)
    class_terms = sorted(class_terms_set, key=_term_sort_key)
    datatype_terms = sorted(datatype_terms_set, key=str)
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_sort_elapsed_ms += (perf_counter() - t0) * 1000.0

    t0 = perf_counter()
    mapping = RDFKGraphMapping(
        node_terms=node_terms,
        prop_terms=prop_terms,
        class_terms=class_terms,
        datatype_terms=datatype_terms,
        node_to_idx={term: idx for idx, term in enumerate(node_terms)},
        prop_to_idx={term: idx for idx, term in enumerate(prop_terms)},
        class_to_idx={term: idx for idx, term in enumerate(class_terms)},
        datatype_to_idx={term: idx for idx, term in enumerate(datatype_terms)},
    )
    if preprocessing_timings is not None:
        preprocessing_timings.mapping_index_elapsed_ms += (perf_counter() - t0) * 1000.0
    return mapping


def load_kgraph_from_rdf(
    paths: str | Path | Sequence[str | Path],
    *,
    formats: Optional[Sequence[Optional[str]]] = None,
    include_literals: bool = True,
    include_type_edges: bool = False,
) -> tuple[KGraph, RDFKGraphMapping, Graph]:
    """
    Convenience wrapper:
    - load one or more RDF files into an rdflib.Graph
    - convert that graph into a KGraph plus stable mappings
    """
    graph = load_rdflib_graph(paths, formats=formats)
    kg, mapping = rdflib_graph_to_kgraph(
        graph,
        vocab_graph=graph,
        include_literals=include_literals,
        include_type_edges=include_type_edges,
    )
    return kg, mapping, graph


def load_reasoning_dataset(
    *,
    schema_paths: str | Path | Sequence[str | Path] | None = None,
    data_paths: str | Path | Sequence[str | Path] | None = None,
    schema_formats: Optional[Sequence[Optional[str]]] = None,
    data_formats: Optional[Sequence[Optional[str]]] = None,
    data_loader: str = "auto",
    rdf_compatibility: str = "auto",
    include_literals: bool = True,
    include_type_edges: bool = False,
    materialize_hierarchy: Optional[bool] = None,
    materialize_hierarchy_policy: str = "auto",
    materialize_atomic_domain_range: Optional[bool] = None,
    materialize_atomic_domain_range_policy: str = "off",
    materialize_horn_safe_domain_range: Optional[bool] = None,
    materialize_horn_safe_domain_range_policy: str = "auto",
    materialize_sameas: Optional[bool] = None,
    materialize_sameas_policy: str = "auto",
    materialize_haskey_equality: Optional[bool] = None,
    materialize_haskey_equality_policy: str = "off",
    materialize_reflexive_properties: Optional[bool] = None,
    materialize_reflexive_properties_policy: str = "auto",
    materialize_target_roles: Optional[bool] = None,
    materialize_target_roles_policy: str = "auto",
    import_schema_individuals: bool = False,
    native_sameas_canonicalization: bool = False,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    dependency_closure: Optional[TargetDependencyClosure] = None,
) -> ReasoningDataset:
    """
    Clean TBox/ABox workflow:
    - schema paths contribute ontology vocabulary and compilation axioms
    - data paths contribute the instance graph that becomes the KGraph
    """

    from .native_runtime import (
        NativeRuntimeFeatureError,
        normalize_rdf_compatibility,
        require_rdf_compatibility,
    )

    normalized_loader = data_loader.strip().lower()
    if normalized_loader not in {"auto", "fastkg", "rdflib"}:
        raise ValueError("data_loader must be one of: auto, fastkg, rdflib.")
    compatibility_policy = normalize_rdf_compatibility(rdf_compatibility)
    if compatibility_policy == "forbid":
        unsupported = []
        if normalized_loader not in {"auto", "fastkg"}:
            unsupported.append("data_loader='rdflib'")
        if schema_paths is None or data_paths is None:
            unsupported.append("missing combined schema/data file inputs")
        if schema_formats is not None or data_formats is not None:
            unsupported.append("explicit per-file syntax overrides")
        if include_type_edges:
            unsupported.append("type-edge compatibility option")
        requested_passes = (
            materialize_target_roles,
        )
        if (
            materialize_hierarchy not in {False, True}
            or materialize_reflexive_properties not in {False, True}
            or materialize_sameas not in {False, True}
            or materialize_atomic_domain_range not in {False, True}
            or materialize_horn_safe_domain_range not in {False, True}
            or import_schema_individuals not in {False, True}
            or any(value is not False for value in requested_passes)
            or target_classes
            or dependency_closure
        ):
            unsupported.append("schema-driven preprocessing or query planning")
        if unsupported:
            raise NativeRuntimeFeatureError(
                "The bounded fastkg-only dataset path does not support "
                + ", ".join(unsupported)
                + ". Use rdf_compatibility='auto' for the compatibility path."
            )
        return _load_fastkg_native_runtime_dataset(
            schema_paths,
            data_paths,
            materialize_hierarchy=bool(materialize_hierarchy),
            materialize_reflexive_properties=bool(materialize_reflexive_properties),
            materialize_sameas=bool(materialize_sameas),
            materialize_haskey_equality=bool(materialize_haskey_equality),
            materialize_atomic_domain_range=bool(materialize_atomic_domain_range),
            materialize_horn_safe_domain_range=bool(materialize_horn_safe_domain_range),
            import_schema_individuals=bool(import_schema_individuals),
            include_literals=include_literals,
        )
    # The combined parser and schema reader are native, but dataset assembly
    # still supplies Graph compatibility views to preprocessing/query planning.
    # Make that remaining dependency an explicit policy decision.
    if normalized_loader in {"auto", "fastkg"}:
        require_rdf_compatibility(
            rdf_compatibility,
            operation="file-backed reasoning dataset construction",
        )
    source_native_abox: Optional[NativeABox] = None
    source_native_schema_abox: Optional[NativeABox] = None
    combined_fastkg_loaded = False
    # The normal supported path parses every file exactly once in fastkg.  An
    # explicit syntax override remains a compatibility path until load_files
    # accepts per-file syntax arguments.
    if (
        schema_paths is not None
        and data_paths is not None
        and normalized_loader in {"auto", "fastkg"}
        and schema_formats is None
        and data_formats is None
    ):
        try:
            schema_graph, data_graph = load_fastkg_combined_graphs(schema_paths, data_paths)
            source_native_abox = data_graph._fastkg_native_abox
            source_native_schema_abox = data_graph._fastkg_native_schema_abox
            combined_fastkg_loaded = True
        except ImportError:
            if normalized_loader == "fastkg":
                raise
    if not combined_fastkg_loaded:
        schema_graph = (
            load_rdflib_graph(schema_paths, formats=schema_formats)
            if schema_paths is not None
            else Graph()
        )
    if not combined_fastkg_loaded and data_paths is None:
        data_graph = Graph()
    elif not combined_fastkg_loaded and normalized_loader in {"auto", "fastkg"}:
        try:
            data_graph, payload = load_fastkg_graph_with_payload(data_paths, data_formats)
            if payload is not None:
                from .fastkg_bridge import fastkg_payload_to_native_abox
                source_native_abox = fastkg_payload_to_native_abox(payload)
        except ImportError:
            if data_loader.strip().lower() == "fastkg":
                raise
            data_graph = load_rdflib_graph(data_paths, formats=data_formats)
    else:
        if not combined_fastkg_loaded:
            data_graph = load_data_graph(data_paths, formats=data_formats, data_loader=data_loader)
    if (
        not combined_fastkg_loaded
        and normalized_loader in {"auto", "fastkg"}
        and schema_paths is not None
        and data_paths is not None
    ):
        try:
            attach_fastkg_combined_native_sidecars(
                data_graph,
                schema_paths=schema_paths,
                data_paths=data_paths,
            )
            source_native_abox = data_graph._fastkg_native_abox
            source_native_schema_abox = data_graph._fastkg_native_schema_abox
        except ImportError:
            pass
    return build_reasoning_dataset_from_graphs(
        schema_graph=schema_graph,
        data_graph=data_graph,
        include_literals=include_literals,
        include_type_edges=include_type_edges,
        materialize_hierarchy=materialize_hierarchy,
        materialize_hierarchy_policy=materialize_hierarchy_policy,
        materialize_atomic_domain_range=materialize_atomic_domain_range,
        materialize_atomic_domain_range_policy=materialize_atomic_domain_range_policy,
        materialize_horn_safe_domain_range=materialize_horn_safe_domain_range,
        materialize_horn_safe_domain_range_policy=materialize_horn_safe_domain_range_policy,
        materialize_sameas=materialize_sameas,
        materialize_sameas_policy=materialize_sameas_policy,
        materialize_haskey_equality=materialize_haskey_equality,
        materialize_haskey_equality_policy=materialize_haskey_equality_policy,
        materialize_reflexive_properties=materialize_reflexive_properties,
        materialize_reflexive_properties_policy=materialize_reflexive_properties_policy,
        materialize_target_roles=materialize_target_roles,
        materialize_target_roles_policy=materialize_target_roles_policy,
        native_sameas_canonicalization=native_sameas_canonicalization,
        target_classes=target_classes,
        dependency_closure=dependency_closure,
        unique_name_assumption_for_cardinality=False,
        source_native_abox=source_native_abox,
        source_native_schema_abox=source_native_schema_abox,
    )


def build_reasoning_dataset_from_graphs(
    *,
    schema_graph: Graph,
    data_graph: Graph,
    include_literals: bool = True,
    include_type_edges: bool = False,
    materialize_hierarchy: Optional[bool] = None,
    materialize_hierarchy_policy: str = "auto",
    materialize_atomic_domain_range: Optional[bool] = None,
    materialize_atomic_domain_range_policy: str = "off",
    materialize_horn_safe_domain_range: Optional[bool] = None,
    materialize_horn_safe_domain_range_policy: str = "auto",
    materialize_sameas: Optional[bool] = None,
    materialize_sameas_policy: str = "auto",
    materialize_haskey_equality: Optional[bool] = None,
    materialize_haskey_equality_policy: str = "off",
    materialize_reflexive_properties: Optional[bool] = None,
    materialize_reflexive_properties_policy: str = "auto",
    materialize_target_roles: Optional[bool] = None,
    materialize_target_roles_policy: str = "auto",
    native_sameas_canonicalization: bool = False,
    include_negative_helpers: bool = True,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    dependency_closure: Optional[TargetDependencyClosure] = None,
    build_cache: Optional[ReasoningBuildCache] = None,
    unique_name_assumption_for_cardinality: bool = False,
    source_native_abox: Optional[NativeABox] = None,
    source_native_schema_abox: Optional[NativeABox] = None,
) -> ReasoningDataset:
    if source_native_abox is None:
        source_native_abox = getattr(data_graph, "_fastkg_native_abox", None)
    if source_native_schema_abox is None:
        source_native_schema_abox = getattr(data_graph, "_fastkg_native_schema_abox", None)
    source_native_store = getattr(data_graph, "_fastkg_native_store", None)
    source_native_schema_file_ids = getattr(data_graph, "_fastkg_schema_file_ids", None)
    source_native_data_file_ids = getattr(data_graph, "_fastkg_data_file_ids", None)
    # Kept explicit rather than attached to the rdflib graph: a combined
    # fastkg payload has distinct data/schema provenance.
    preprocessing_timings = PreprocessingTimings()
    if build_cache is None:
        t0 = perf_counter()
        cache = build_reasoning_build_cache(schema_graph)
        preprocessing_timings.schema_cache_elapsed_ms += (perf_counter() - t0) * 1000.0
    else:
        cache = build_cache
    t0 = perf_counter()
    ontology_graph = aggregate_rdflib_graphs((schema_graph, data_graph))
    preprocessing_timings.ontology_merge_elapsed_ms += (perf_counter() - t0) * 1000.0
    subproperty_supers = cache.subproperty_supers
    property_axioms = cache.property_axioms
    atomic_domain_consequents = cache.atomic_domain_consequents
    atomic_range_consequents = cache.atomic_range_consequents
    atomic_domain_range_predicates = cache.atomic_domain_range_predicates
    horn_domain_consequents = cache.horn_domain_consequents
    horn_range_consequents = cache.horn_range_consequents
    horn_domain_range_predicates = cache.horn_domain_range_predicates
    horn_safe_named_axiom_consequents = cache.horn_safe_named_axiom_consequents
    preprocessing_class_supers = cache.preprocessing_class_supers
    singleton_nominals = cache.singleton_nominals
    has_key_axioms = cache.has_key_axioms
    reflexive_props = cache.reflexive_props
    all_different_pairs = cache.all_different_pairs
    t0 = perf_counter()
    preprocessing_plan = plan_reasoning_preprocessing(
        ontology_graph,
        target_classes=target_classes,
        materialize_hierarchy=materialize_hierarchy,
        materialize_hierarchy_policy=materialize_hierarchy_policy,
        materialize_atomic_domain_range=materialize_atomic_domain_range,
        materialize_atomic_domain_range_policy=materialize_atomic_domain_range_policy,
        materialize_horn_safe_domain_range=materialize_horn_safe_domain_range,
        materialize_horn_safe_domain_range_policy=materialize_horn_safe_domain_range_policy,
        materialize_sameas=materialize_sameas,
        materialize_sameas_policy=materialize_sameas_policy,
        materialize_haskey_equality=materialize_haskey_equality,
        materialize_haskey_equality_policy=materialize_haskey_equality_policy,
        materialize_reflexive_properties=materialize_reflexive_properties,
        materialize_reflexive_properties_policy=materialize_reflexive_properties_policy,
        materialize_target_roles=materialize_target_roles,
        materialize_target_roles_policy=materialize_target_roles_policy,
    )
    preprocessing_timings.preprocessing_plan_elapsed_ms += (perf_counter() - t0) * 1000.0
    active_has_key_axioms = (
        has_key_axioms
        if preprocessing_plan.materialize_haskey_equality.enabled
        else {}
    )
    selected_singleton_nominals, selected_has_key_axioms = _select_dependency_relevant_identity_axioms(
        singleton_nominals=singleton_nominals,
        has_key_axioms=active_has_key_axioms,
        dependency_closure=dependency_closure,
        target_classes=target_classes,
    )
    include_literals = include_literals or bool(active_has_key_axioms)
    use_native_sameas = source_native_abox is not None and preprocessing_plan.materialize_sameas.enabled
    # The fastkg source can stay numeric through the common positive EL passes.
    # Other graph-mutating preprocessors remain on the established RDF path.
    native_positive_abox_eligible = (
        source_native_abox is not None
        # Native sameAs canonicalization keeps both explicit sameAs and
        # HasKey-derived equality in the numeric ABox.  Treat it as native
        # eligibility rather than rejecting the entire initial lowering just
        # because the profile enables equality preprocessing.
        and (
            not preprocessing_plan.materialize_sameas.enabled
            or native_sameas_canonicalization
        )
        and not include_type_edges
        and (
            source_native_schema_abox is not None
            or (
                not all_different_pairs
                and not (set(source_native_abox.mapping.node_terms) & cache.schema_individual_terms)
            )
        )
    )
    use_native_abox_hierarchy = (
        native_positive_abox_eligible
        and preprocessing_plan.materialize_hierarchy.enabled
    )
    use_native_abox_domain_range = native_positive_abox_eligible and (
        preprocessing_plan.materialize_horn_safe_domain_range.enabled
        or preprocessing_plan.materialize_atomic_domain_range.enabled
    )
    use_native_abox_reflexive = (
        native_positive_abox_eligible
        and preprocessing_plan.materialize_reflexive_properties.enabled
    )
    use_native_abox_target_roles = (
        native_positive_abox_eligible
        and preprocessing_plan.materialize_target_roles.enabled
        and bool(target_classes)
    )
    can_incrementally_build_scan_cache = (
        (not preprocessing_plan.materialize_sameas.enabled or native_sameas_canonicalization)
        and not preprocessing_plan.materialize_target_roles.enabled
        and not use_native_abox_hierarchy
    )
    needs_edge_triples_by_pred = (
        preprocessing_plan.materialize_horn_safe_domain_range.enabled
        or preprocessing_plan.materialize_atomic_domain_range.enabled
    )
    graph_build_scan_cache: Optional[GraphBuildScanCache] = None
    if can_incrementally_build_scan_cache:
        graph_build_scan_cache = _scan_graph_build_cache(
            data_graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            include_negative_helpers=include_negative_helpers,
            collect_edge_triples_by_pred=needs_edge_triples_by_pred,
            preprocessing_timings=preprocessing_timings,
            schema_property_terms=cache.schema_property_terms,
            schema_class_terms=cache.schema_class_terms,
            schema_datatype_terms=cache.schema_datatype_terms,
            vocab_source=ontology_graph,
        )

    requires_mutable_data_graph = (
        (preprocessing_plan.materialize_hierarchy.enabled and not use_native_abox_hierarchy)
        or (preprocessing_plan.materialize_atomic_domain_range.enabled and not use_native_abox_domain_range)
        or (preprocessing_plan.materialize_horn_safe_domain_range.enabled and not use_native_abox_domain_range)
        or (preprocessing_plan.materialize_sameas.enabled and not native_sameas_canonicalization and not use_native_sameas)
        or (preprocessing_plan.materialize_reflexive_properties.enabled and not use_native_abox_reflexive)
        or (
            preprocessing_plan.materialize_target_roles.enabled
            and bool(target_classes)
            and not use_native_abox_target_roles
        )
    )
    if requires_mutable_data_graph:
        t0 = perf_counter()
        effective_data_graph = _copy_graph(data_graph)
        preprocessing_timings.data_copy_elapsed_ms += (perf_counter() - t0) * 1000.0
    else:
        effective_data_graph = data_graph
    def apply_positive_preprocessing_pass(
        graph: Graph,
        *,
        include_property_hierarchy: bool,
    ) -> Graph:
        new_domain_range_types: List[Tuple[Identifier, URIRef]] = []
        added_triples: Optional[List[Tuple[Identifier, Identifier, Identifier]]] = (
            [] if graph_build_scan_cache is not None else None
        )
        cached_type_assertions = (
            graph_build_scan_cache.type_pairs if graph_build_scan_cache is not None else None
        )
        cached_property_triples = (
            graph_build_scan_cache.edge_triples if graph_build_scan_cache is not None else None
        )
        cached_property_pairs_by_pred = (
            graph_build_scan_cache.edge_triples_by_pred if graph_build_scan_cache is not None else None
        )
        if preprocessing_plan.materialize_hierarchy.enabled and not use_native_abox_hierarchy:
            t0 = perf_counter()
            if include_property_hierarchy:
                _materialize_hierarchy_closure_in_place(
                    graph,
                    subclass_supers=preprocessing_class_supers,
                    subproperty_supers=subproperty_supers,
                    all_different_pairs=all_different_pairs,
                    type_assertions=cached_type_assertions,
                    property_triples=cached_property_triples,
                    new_triples=added_triples,
                )
            else:
                _materialize_hierarchy_closure_in_place(
                    graph,
                    subclass_supers=preprocessing_class_supers,
                    type_assertions=cached_type_assertions,
                    new_triples=added_triples,
                )
            preprocessing_timings.hierarchy_elapsed_ms += (perf_counter() - t0) * 1000.0

        property_triples_for_domain_range = cached_property_triples
        property_pairs_by_pred_for_domain_range = cached_property_pairs_by_pred
        if property_triples_for_domain_range is not None and added_triples:
            added_property_triples = [
                (subj, pred, obj)
                for subj, pred, obj in added_triples
                if isinstance(pred, URIRef) and pred != RDF.type
            ]
            if added_property_triples:
                property_triples_for_domain_range = list(property_triples_for_domain_range) + added_property_triples
        if property_pairs_by_pred_for_domain_range is not None and added_triples:
            added_pairs_by_pred: Dict[URIRef, List[Tuple[Identifier, Identifier]]] = defaultdict(list)
            for subj, pred, obj in added_triples:
                if isinstance(pred, URIRef) and pred != RDF.type:
                    added_pairs_by_pred[pred].append((subj, obj))
            if added_pairs_by_pred:
                property_pairs_by_pred_for_domain_range = {
                    pred: list(property_pairs_by_pred_for_domain_range.get(pred, ()))
                    for pred in property_pairs_by_pred_for_domain_range.keys() | added_pairs_by_pred.keys()
                }
                for pred, pairs in added_pairs_by_pred.items():
                    property_pairs_by_pred_for_domain_range[pred].extend(pairs)

        if preprocessing_plan.materialize_horn_safe_domain_range.enabled and not use_native_abox_domain_range:
            t0 = perf_counter()
            _materialize_domain_range_closure_in_place(
                graph,
                domain_consequents=horn_domain_consequents,
                range_consequents=horn_range_consequents,
                active_predicates=horn_domain_range_predicates,
                property_triples=property_triples_for_domain_range,
                property_pairs_by_pred=property_pairs_by_pred_for_domain_range,
                new_type_assertions=new_domain_range_types,
                new_triples=added_triples,
            )
            preprocessing_timings.horn_safe_domain_range_elapsed_ms += (perf_counter() - t0) * 1000.0
        elif preprocessing_plan.materialize_atomic_domain_range.enabled and not use_native_abox_domain_range:
            t0 = perf_counter()
            _materialize_domain_range_closure_in_place(
                graph,
                domain_consequents=atomic_domain_consequents,
                range_consequents=atomic_range_consequents,
                active_predicates=atomic_domain_range_predicates,
                property_triples=property_triples_for_domain_range,
                property_pairs_by_pred=property_pairs_by_pred_for_domain_range,
                new_type_assertions=new_domain_range_types,
                new_triples=added_triples,
            )
            preprocessing_timings.atomic_domain_range_elapsed_ms += (perf_counter() - t0) * 1000.0

        if preprocessing_plan.materialize_hierarchy.enabled and new_domain_range_types:
            t0 = perf_counter()
            _materialize_hierarchy_closure_in_place(
                graph,
                subclass_supers=preprocessing_class_supers,
                seed_type_assertions=new_domain_range_types,
                new_triples=added_triples,
            )
            preprocessing_timings.hierarchy_elapsed_ms += (perf_counter() - t0) * 1000.0
        if graph_build_scan_cache is not None and added_triples:
            _extend_graph_build_scan_cache(
                graph_build_scan_cache,
                added_triples,
                include_literals=include_literals,
                include_type_edges=include_type_edges,
            )
        return graph

    if preprocessing_plan.materialize_reflexive_properties.enabled:
        if use_native_abox_reflexive:
            # Native materialization is applied after vocabulary alignment,
            # below; retain this graph only as the schema/preprocessing view.
            pass
        else:
            reflexive_added_triples: Optional[List[Tuple[Identifier, Identifier, Identifier]]] = (
                [] if graph_build_scan_cache is not None else None
            )
            t0 = perf_counter()
            _materialize_reflexive_property_closure_in_place(
                effective_data_graph,
                reflexive_props=reflexive_props,
                new_triples=reflexive_added_triples,
            )
            preprocessing_timings.reflexive_elapsed_ms += (perf_counter() - t0) * 1000.0
            if graph_build_scan_cache is not None and reflexive_added_triples:
                _extend_graph_build_scan_cache(
                    graph_build_scan_cache,
                    reflexive_added_triples,
                    include_literals=include_literals,
                    include_type_edges=include_type_edges,
                )

    effective_data_graph = apply_positive_preprocessing_pass(
        effective_data_graph,
        include_property_hierarchy=not (
            preprocessing_plan.materialize_target_roles.enabled and target_classes and not use_native_abox_target_roles
        ),
    )

    if preprocessing_plan.materialize_sameas.enabled and not native_sameas_canonicalization and not use_native_sameas:
        max_sameas_iterations = 4
        for _ in range(max_sameas_iterations):
            before_len = len(effective_data_graph)
            t0 = perf_counter()
            _materialize_sameas_closure_in_place(
                effective_data_graph,
                ontology_graph=ontology_graph,
                singleton_nominals=selected_singleton_nominals,
                has_key_axioms=selected_has_key_axioms,
            )
            sameas_pass_ms = (perf_counter() - t0) * 1000.0
            preprocessing_timings.sameas_elapsed_ms += sameas_pass_ms
            preprocessing_timings.sameas_passes_elapsed_ms.append(sameas_pass_ms)
            if len(effective_data_graph) == before_len:
                break
            effective_data_graph = apply_positive_preprocessing_pass(
                effective_data_graph,
                include_property_hierarchy=not (
                    preprocessing_plan.materialize_target_roles.enabled and target_classes
                ),
            )
            if len(effective_data_graph) == before_len:
                break

    ontology_graph = aggregate_rdflib_graphs((schema_graph, effective_data_graph))

    if preprocessing_plan.materialize_target_roles.enabled and target_classes and not use_native_abox_target_roles:
        if dependency_closure is None:
            dependency_closure = TargetDependencyClosure(
                target_classes=sorted(
                    {
                        URIRef(target_class) if isinstance(target_class, str) else target_class
                        for target_class in target_classes
                    },
                    key=str,
                ),
                referenced_named_classes=[],
                inferable_named_classes=[],
                referenced_properties=collect_referenced_properties_for_classes(
                    ontology_graph,
                    target_classes,
                ),
            )
        t0 = perf_counter()
        role_result = materialize_target_role_closure(
            ontology_graph,
            effective_data_graph,
            seed_properties=dependency_closure.referenced_properties,
            target_classes=target_classes,
        )
        preprocessing_timings.target_role_elapsed_ms += (perf_counter() - t0) * 1000.0
        effective_data_graph = role_result.data_graph
        ontology_graph = aggregate_rdflib_graphs((schema_graph, effective_data_graph))

    t0 = perf_counter()
    effective_data_graph, imported_schema_triples = _import_referenced_schema_individual_closure(
        effective_data_graph,
        schema_individual_terms=cache.schema_individual_terms,
        schema_individual_triples_by_subject=cache.schema_individual_triples_by_subject,
        candidate_terms=(graph_build_scan_cache.node_terms_set if graph_build_scan_cache is not None else None),
    )
    preprocessing_timings.schema_individual_import_elapsed_ms += (perf_counter() - t0) * 1000.0
    # Imported schema-individual assertions are ordinary ABox facts.  Give
    # them the same hierarchy closure as their fastkg-native counterpart.
    if imported_schema_triples and preprocessing_plan.materialize_hierarchy.enabled and not use_native_abox_hierarchy:
        t0 = perf_counter()
        effective_data_graph = _copy_graph(effective_data_graph)
        _materialize_hierarchy_closure_in_place(
            effective_data_graph,
            subclass_supers=preprocessing_class_supers,
            subproperty_supers=subproperty_supers,
            type_assertions=[(subj, obj) for subj, pred, obj in imported_schema_triples if pred == RDF.type],
            property_triples=[(subj, pred, obj) for subj, pred, obj in imported_schema_triples if pred != RDF.type],
        )
        preprocessing_timings.hierarchy_elapsed_ms += (perf_counter() - t0) * 1000.0
    if graph_build_scan_cache is not None and imported_schema_triples:
        _extend_graph_build_scan_cache(
            graph_build_scan_cache,
            imported_schema_triples,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
        )
    ontology_graph = aggregate_rdflib_graphs((schema_graph, effective_data_graph))

    kg_source = effective_data_graph if len(effective_data_graph) > 0 else ontology_graph
    native_negative_file_ids = source_native_data_file_ids
    if source_native_store is not None and native_negative_file_ids is not None:
        contains_negative_property_assertions = bool(np.isin(
            source_native_store.negative_assertion_file_ids,
            np.asarray(native_negative_file_ids, dtype=np.int32),
        ).any())
    else:
        contains_negative_property_assertions = any(
            obj == OWL.NegativePropertyAssertion
            for _subj, _pred, obj in effective_data_graph.triples((None, RDF.type, None))
        )
    native_fallback_reasons: list[str] = []
    if source_native_abox is None:
        native_fallback_reasons.append("no fastkg native ABox source is attached")
    if requires_mutable_data_graph and not (
        use_native_abox_hierarchy or use_native_abox_domain_range or use_native_abox_target_roles
    ):
        native_fallback_reasons.append("requested preprocessing requires an RDFLib graph mutation")
    if imported_schema_triples and source_native_store is None and source_native_schema_abox is None:
        native_fallback_reasons.append("schema-individual import lacks native provenance")
    if include_type_edges:
        native_fallback_reasons.append("include_type_edges is not implemented by native ABox lowering")
    can_use_source_native_abox = not native_fallback_reasons
    if can_use_source_native_abox:
        t0 = perf_counter()
        if source_native_store is not None and source_native_data_file_ids is not None:
            # The shared store keeps all terms in the parser's original ID
            # space.  Importing selected schema-individual assertions is thus
            # an overlay operation, not a compact-sidecar merge.
            source_overlay = source_native_store.mutable_abox_view(
                file_ids=source_native_data_file_ids,
            )
            if source_native_schema_file_ids is not None:
                seed_terms = {
                    term
                    for subj, _pred, obj in effective_data_graph
                    for term in (subj, obj)
                }
                seed_node_ids = (
                    source_native_store.abox.mapping.node_to_idx[term]
                    for term in seed_terms
                    if term in source_native_store.abox.mapping.node_to_idx
                )
                source_overlay.add_schema_individual_closure(
                    source_native_schema_file_ids,
                    seed_node_ids=seed_node_ids,
                )
            elif imported_schema_triples:
                # Compatibility for callers that attach a store without
                # provenance for its schema view.
                source_overlay.add_rdf_assertions(imported_schema_triples)
            source_native_abox = source_overlay.native_abox()
        elif imported_schema_triples and source_native_schema_abox is not None:
            imported_native_abox = _select_native_schema_individual_closure(
                source_native_schema_abox,
                seed_terms=set(source_native_abox.mapping.node_terms),
                schema_individual_terms=cache.schema_individual_terms,
                triples_by_subject=cache.schema_individual_triples_by_subject,
                imported_triples=imported_schema_triples,
            )
            source_native_abox = _merge_native_aboxes(source_native_abox, imported_native_abox)
        elif imported_schema_triples:
            imported_graph = Graph()
            for triple in imported_schema_triples:
                imported_graph.add(triple)
            imported_native_abox = rdflib_graph_to_native_abox(
                imported_graph,
                vocab_graph=ontology_graph,
                vocab_source=ontology_graph,
                include_literals=include_literals,
                include_type_edges=False,
                include_negative_helpers=False,
                schema_property_terms=cache.schema_property_terms,
                schema_class_terms=cache.schema_class_terms,
                schema_datatype_terms=cache.schema_datatype_terms,
            )
            source_native_abox = _merge_native_aboxes(source_native_abox, imported_native_abox)
        # A native_schema_v1 combined store owns one global vocabulary for the
        # ABox and every schema-only term.  Keep that mapping and the assertion
        # IDs exactly as fastkg emitted them: the older extension path is only
        # for a legacy sidecar whose payload did not carry the Phase C schema
        # vocabulary.
        if source_native_store is not None and source_native_data_file_ids is not None:
            native_abox = source_native_abox
            mapping = native_abox.mapping
            missing_native_vocabulary = (
                set(cache.schema_property_terms) - set(mapping.prop_terms)
                or set(cache.schema_class_terms) - set(mapping.class_terms)
                or set(cache.schema_datatype_terms) - set(mapping.datatype_terms)
            )
            if missing_native_vocabulary:
                native_abox = _extend_native_abox_vocabulary(
                    native_abox,
                    schema_property_terms=cache.schema_property_terms,
                    schema_class_terms=cache.schema_class_terms,
                    schema_datatype_terms=cache.schema_datatype_terms,
                )
        else:
            native_abox = _extend_native_abox_vocabulary(
                source_native_abox,
                schema_property_terms=cache.schema_property_terms,
                schema_class_terms=cache.schema_class_terms,
                schema_datatype_terms=cache.schema_datatype_terms,
            )
        if include_negative_helpers and contains_negative_property_assertions:
            if source_native_store is not None and native_negative_file_ids is not None:
                native_abox = _add_native_negative_property_helpers_from_records(
                    native_abox,
                    source_native_store,
                    file_ids=native_negative_file_ids,
                    include_literals=include_literals,
                )
            else:
                native_abox = _add_native_negative_property_helpers(
                    native_abox,
                    effective_data_graph,
                    include_literals=include_literals,
                )
        preprocessing_timings.native_abox_alignment_elapsed_ms += (perf_counter() - t0) * 1000.0
        if use_native_abox_reflexive:
            t0 = perf_counter()
            native_abox = _materialize_native_abox_reflexive(native_abox, reflexive_props)
            preprocessing_timings.native_abox_reflexive_elapsed_ms += (perf_counter() - t0) * 1000.0
        if use_native_abox_hierarchy:
            t0 = perf_counter()
            native_abox = _materialize_native_abox_hierarchy(
                native_abox,
                subclass_supers=preprocessing_class_supers,
                subproperty_supers=({} if use_native_abox_target_roles else subproperty_supers),
            )
            preprocessing_timings.native_abox_hierarchy_elapsed_ms += (perf_counter() - t0) * 1000.0
        if use_native_abox_domain_range:
            t0 = perf_counter()
            if preprocessing_plan.materialize_horn_safe_domain_range.enabled:
                domains, ranges = horn_domain_consequents, horn_range_consequents
            else:
                domains, ranges = atomic_domain_consequents, atomic_range_consequents
            native_abox = _materialize_native_abox_domain_range(
                native_abox,
                domains=domains,
                ranges=ranges,
            )
            # Domain/range additions are type assertions, so only the class
            # hierarchy needs a second pass; property edges are unchanged.
            if use_native_abox_hierarchy:
                native_abox = _materialize_native_abox_hierarchy(
                    native_abox,
                    subclass_supers=preprocessing_class_supers,
                    subproperty_supers={},
                )
            preprocessing_timings.native_abox_domain_range_elapsed_ms += (perf_counter() - t0) * 1000.0
        if use_native_abox_target_roles:
            t0 = perf_counter()
            if dependency_closure is None:
                dependency_closure = TargetDependencyClosure(
                    target_classes=sorted(
                        {URIRef(target) if isinstance(target, str) else target for target in target_classes or ()},
                        key=str,
                    ),
                    referenced_named_classes=[],
                    inferable_named_classes=[],
                    referenced_properties=collect_referenced_properties_for_classes(ontology_graph, target_classes or ()),
                )
            materialize_native_target_role_closure(
                native_abox,
                ontology_graph,
                seed_properties=dependency_closure.referenced_properties,
            )
            preprocessing_timings.native_abox_target_role_elapsed_ms += (perf_counter() - t0) * 1000.0
        preprocessing_timings.used_native_abox_lowering = True
    else:
        preprocessing_timings.native_abox_fallback_reasons = tuple(native_fallback_reasons)
        kg_source = _rdflib_abox_assertion_graph(kg_source)
        if include_negative_helpers and contains_negative_property_assertions:
            # Keep the logical ABox free of OWL's structural blank-node record,
            # but preserve its EL assertion semantics in the same helper-edge
            # form used by native lowering.
            kg_source = _copy_graph(kg_source)
            for helper_prop, source, target in _collect_negative_property_assertion_edges(
                effective_data_graph,
                include_literals=include_literals,
            ):
                kg_source.add((source, helper_prop, target))
        # A scan cache built from the compatibility graph can still contain
        # schema/list syntax removed by the logical-ABox filter above.  It is
        # therefore invalid for this lowering call.
        rdflib_scan_cache = graph_build_scan_cache if kg_source is effective_data_graph else None
        native_abox = rdflib_graph_to_native_abox(
            kg_source,
            vocab_graph=ontology_graph,
            vocab_source=ontology_graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            include_negative_helpers=include_negative_helpers,
            preprocessing_timings=preprocessing_timings,
            schema_property_terms=cache.schema_property_terms,
            schema_class_terms=cache.schema_class_terms,
            schema_datatype_terms=cache.schema_datatype_terms,
            scan_cache=rdflib_scan_cache,
        )
    if can_use_source_native_abox and preprocessing_plan.materialize_sameas.enabled:
        t0 = perf_counter()
        native_abox = _materialize_native_abox_sameas(native_abox)
        preprocessing_timings.sameas_elapsed_ms += (perf_counter() - t0) * 1000.0
    kgraph_build_elapsed_ms = 0.0
    sameas_canonical_map: Dict[Identifier, Identifier] = {}
    sameas_members_by_canonical: Dict[Identifier, Tuple[Identifier, ...]] = {}
    if (
        native_sameas_canonicalization
        and (
            preprocessing_plan.materialize_sameas.enabled
            or preprocessing_plan.materialize_haskey_equality.enabled
        )
    ):
        t0 = perf_counter()
        sameas_canonical_map, sameas_members_by_canonical = collect_native_identity_canonicalization(
            ontology_graph=ontology_graph,
            native_abox=native_abox,
            explicit_sameas=preprocessing_plan.materialize_sameas.enabled,
            has_key_axioms=selected_has_key_axioms,
            enable_haskey=preprocessing_plan.materialize_haskey_equality.enabled,
        )
        native_abox = canonicalize_native_abox_sameas(
            native_abox,
            sameas_canonical_map,
            sameas_members_by_canonical,
        )
        sameas_elapsed_ms = (perf_counter() - t0) * 1000.0
        preprocessing_timings.sameas_elapsed_ms += sameas_elapsed_ms
        preprocessing_timings.sameas_passes_elapsed_ms.append(sameas_elapsed_ms)
    kgraph_build_t0 = perf_counter()
    kg = native_abox_to_kgraph(
        native_abox,
        reflexive_props=reflexive_props,
        transitive_prop_families=cache.transitive_prop_families,
        sameas_canonical_map=sameas_canonical_map,
        different_from_pairs=(
            list(cache.all_different_pairs)
            + [
                (left, right)
                for left, _pred, right in ontology_graph.triples((None, OWL.differentFrom, None))
                if not isinstance(left, Literal) and not isinstance(right, Literal)
            ]
        ),
        unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
        preprocessing_timings=preprocessing_timings,
    )
    mapping = native_abox.mapping
    kgraph_build_elapsed_ms += (perf_counter() - kgraph_build_t0) * 1000.0
    preprocessing_timings.kgraph_build_elapsed_ms = kgraph_build_elapsed_ms

    return ReasoningDataset(
        schema_graph=schema_graph,
        data_graph=effective_data_graph,
        ontology_graph=ontology_graph,
        kg=kg,
        mapping=mapping,
        native_abox=native_abox,
        preprocessing_plan=preprocessing_plan,
        preprocessing_timings=preprocessing_timings,
        sameas_canonical_map=sameas_canonical_map,
        sameas_members_by_canonical=sameas_members_by_canonical,
        native_schema_store=source_native_store,
        native_schema_file_ids=(
            tuple(source_native_schema_file_ids)
            if source_native_schema_file_ids is not None
            else None
        ),
    )


def summarize_loaded_kgraph(
    kg: KGraph,
    mapping: RDFKGraphMapping,
    *,
    max_items: int = 10,
) -> str:
    """
    Produce a compact human-readable summary for CLI/demo use.
    """
    num_edges = sum(int(neighbors.numel()) for neighbors in kg.neighbors_p)
    active_props = sum(1 for neighbors in kg.neighbors_p if int(neighbors.numel()) > 0)
    typed_nodes = int((kg.node_types.sum(dim=1) > 0).sum().item()) if kg.node_types.numel() else 0

    lines = [
        f"num_nodes={kg.num_nodes}",
        f"num_props={len(mapping.prop_terms)}",
        f"num_classes={len(mapping.class_terms)}",
        f"num_edges={num_edges}",
        f"active_props={active_props}",
        f"typed_nodes={typed_nodes}",
        "",
        "sample nodes:",
    ]
    for term in mapping.node_terms[:max_items]:
        lines.append(f"  - {term.n3()}")

    lines.append("")
    lines.append("sample properties:")
    for term in mapping.prop_terms[:max_items]:
        lines.append(f"  - {term.n3()}")

    lines.append("")
    lines.append("sample classes:")
    for term in mapping.class_terms[:max_items]:
        lines.append(f"  - {term.n3()}")

    return "\n".join(lines)


def _rdf_list_members(graph: Graph, head: Identifier) -> List[Identifier]:
    if not isinstance(head, BNode):
        return []
    # NativeSchemaReader keeps RDF lists as indexed native rows.  Do not
    # instantiate rdflib.collection.Collection on that compatibility reader.
    native_members = getattr(graph, "list_members", None)
    if native_members is not None:
        return list(native_members(head))
    return list(Collection(graph, head))


def _resolve_property_expression(
    ontology_graph: Graph,
    prop_expr: Identifier | None,
) -> Tuple[URIRef, TraversalDirection]:
    if isinstance(prop_expr, URIRef):
        return prop_expr, TraversalDirection.FORWARD

    if isinstance(prop_expr, BNode):
        inverse_target = ontology_graph.value(prop_expr, OWL.inverseOf)
        if isinstance(inverse_target, URIRef):
            return inverse_target, TraversalDirection.BACKWARD

    raise ValueError(f"Unsupported property expression: {prop_expr!r}")


def _literal_to_nonnegative_int(value: Identifier | None) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, Literal):
        try:
            as_int = int(value.toPython())
        except (TypeError, ValueError):
            return None
        if as_int < 0:
            return None
    return as_int


def describe_owl_expression(
    ontology_graph: Graph,
    expr: Identifier,
) -> str:
    if isinstance(expr, URIRef):
        return expr.n3()
    if isinstance(expr, Literal):
        return expr.n3()
    if not isinstance(expr, BNode):
        return repr(expr)

    one_of_head = ontology_graph.value(expr, OWL.oneOf)
    if isinstance(one_of_head, BNode):
        members = [describe_owl_expression(ontology_graph, member) for member in _rdf_list_members(ontology_graph, one_of_head)]
        return "oneOf(" + ", ".join(members) + ")"

    union_head = ontology_graph.value(expr, OWL.unionOf)
    if isinstance(union_head, BNode):
        members = [describe_owl_expression(ontology_graph, member) for member in _rdf_list_members(ontology_graph, union_head)]
        return "union(" + ", ".join(members) + ")"

    intersection_head = ontology_graph.value(expr, OWL.intersectionOf)
    if isinstance(intersection_head, BNode):
        members = [describe_owl_expression(ontology_graph, member) for member in _rdf_list_members(ontology_graph, intersection_head)]
        return "intersection(" + ", ".join(members) + ")"

    complement_target = ontology_graph.value(expr, OWL.complementOf)
    if complement_target is not None:
        return "not(" + describe_owl_expression(ontology_graph, complement_target) + ")"

    datatype_spec = _parse_datatype_restriction(ontology_graph, expr, None)
    if datatype_spec is not None:
        datatype_term = datatype_spec["datatype_term"]
        parts = [datatype_term.n3()]
        if datatype_spec["numeric_min"] is not None:
            op = ">=" if datatype_spec["min_inclusive"] else ">"
            parts.append(f"{op}{datatype_spec['numeric_min']}")
        if datatype_spec["numeric_max"] is not None:
            op = "<=" if datatype_spec["max_inclusive"] else "<"
            parts.append(f"{op}{datatype_spec['numeric_max']}")
        return "datatype(" + ", ".join(parts) + ")"

    restriction_types = set(ontology_graph.objects(expr, RDF.type))
    if OWL.Restriction in restriction_types:
        prop_expr = ontology_graph.value(expr, OWL.onProperty)
        try:
            prop_term, prop_direction = _resolve_property_expression(ontology_graph, prop_expr)
            prop_rendered = prop_term.n3() if prop_direction == TraversalDirection.FORWARD else f"{prop_term.n3()}^-1"
        except ValueError:
            prop_rendered = repr(prop_expr)

        some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
        if some_filler is not None:
            return f"exists({prop_rendered}, {describe_owl_expression(ontology_graph, some_filler)})"

        all_filler = ontology_graph.value(expr, OWL.allValuesFrom)
        if all_filler is not None:
            return f"forall({prop_rendered}, {describe_owl_expression(ontology_graph, all_filler)})"

        has_value = ontology_graph.value(expr, OWL.hasValue)
        if has_value is not None:
            return f"hasValue({prop_rendered}, {describe_owl_expression(ontology_graph, has_value)})"

        has_self = _literal_to_bool(ontology_graph.value(expr, OWL.hasSelf))
        if has_self is True:
            return f"hasSelf({prop_rendered})"

        on_class = ontology_graph.value(expr, OWL.onClass)
        cardinality_fields = (
            ("minCardinality", ontology_graph.value(expr, OWL.minCardinality)),
            ("maxCardinality", ontology_graph.value(expr, OWL.maxCardinality)),
            ("cardinality", ontology_graph.value(expr, OWL.cardinality)),
            ("minQualifiedCardinality", ontology_graph.value(expr, OWL.minQualifiedCardinality)),
            ("maxQualifiedCardinality", ontology_graph.value(expr, OWL.maxQualifiedCardinality)),
            ("qualifiedCardinality", ontology_graph.value(expr, OWL.qualifiedCardinality)),
        )
        for label, value in cardinality_fields:
            cardinality = _literal_to_nonnegative_int(value)
            if cardinality is None:
                continue
            if on_class is None:
                return f"{label}({prop_rendered}, {cardinality})"
            return f"{label}({prop_rendered}, {cardinality}, {describe_owl_expression(ontology_graph, on_class)})"

    return expr.n3()


def _anonymous_class_helper_term(expr: Identifier, rendered_expr: Optional[str] = None) -> URIRef:
    rendered = rendered_expr if rendered_expr is not None else repr(expr)
    digest = hashlib.sha1(rendered.encode("utf-8")).hexdigest()
    return URIRef(f"urn:dag:anon-class:{digest}")


def compile_signed_boolean_expression_rules(
    ontology_graph: Graph,
) -> SignedExpressionRuleSet:
    """Compile the bounded Boolean signed fragment into canonical rules.

    This is deliberately an IR-only migration step.  The existing named-ID
    negative kernel remains the production executor until its target-scoped
    lowering consumes these rules.  Keeping extraction separate lets the
    RDFLib compatibility reader and fastkg-backed reader share exactly the
    same structural semantics.
    """
    rules: set[SignedExpressionRule] = set()
    virtual_atoms: set[URIRef] = set()

    def atom(expr: Identifier) -> URIRef | None:
        if isinstance(expr, URIRef) and not _is_datatype_term(expr):
            return expr
        if not isinstance(expr, BNode):
            return None
        rendered = describe_owl_expression(ontology_graph, expr)
        helper = _anonymous_class_helper_term(expr, rendered_expr=rendered)
        virtual_atoms.add(helper)
        return helper

    def add(body, head, kind: str) -> None:
        ordered = tuple(sorted(set(body), key=lambda item: (str(item.atom), item.positive)))
        rules.add(SignedExpressionRule(ordered, head, kind))

    visited: set[Identifier] = set()
    def compile_expr(expr: Identifier) -> URIRef | None:
        result = atom(expr)
        if result is None or expr in visited or not isinstance(expr, BNode):
            return result
        visited.add(expr)
        complement = ontology_graph.value(expr, OWL.complementOf)
        if complement is not None and (child := compile_expr(complement)) is not None:
            add((SignedExpressionLiteral(result, True),), SignedExpressionLiteral(child, False), "complement")
            add((SignedExpressionLiteral(result, False),), SignedExpressionLiteral(child, True), "complement")
            add((SignedExpressionLiteral(child, True),), SignedExpressionLiteral(result, False), "complement")
            add((SignedExpressionLiteral(child, False),), SignedExpressionLiteral(result, True), "complement")
        for predicate, kind in ((OWL.intersectionOf, "intersection"), (OWL.unionOf, "union")):
            head = ontology_graph.value(expr, predicate)
            if not isinstance(head, BNode):
                continue
            children = tuple(child for member in _rdf_list_members(ontology_graph, head) if (child := compile_expr(member)) is not None)
            if not children:
                continue
            if kind == "intersection":
                add(tuple(SignedExpressionLiteral(child, True) for child in children), SignedExpressionLiteral(result, True), kind)
                for child in children:
                    add((SignedExpressionLiteral(result, True),), SignedExpressionLiteral(child, True), kind)
                    add((SignedExpressionLiteral(child, False),), SignedExpressionLiteral(result, False), kind)
            else:
                for child in children:
                    add((SignedExpressionLiteral(child, True),), SignedExpressionLiteral(result, True), kind)
                    add((SignedExpressionLiteral(result, False),), SignedExpressionLiteral(child, False), kind)
                add(tuple(SignedExpressionLiteral(child, False) for child in children), SignedExpressionLiteral(result, False), kind)
                for child in children:
                    add(
                        (SignedExpressionLiteral(result, True),) + tuple(SignedExpressionLiteral(other, False) for other in children if other != child),
                        SignedExpressionLiteral(child, True),
                        kind,
                    )
        return result

    for left, predicate, right in ontology_graph:
        if predicate not in {RDFS.subClassOf, OWL.equivalentClass}:
            continue
        left_atom, right_atom = compile_expr(left), compile_expr(right)
        if left_atom is None or right_atom is None:
            continue
        add((SignedExpressionLiteral(left_atom, True),), SignedExpressionLiteral(right_atom, True), "subclass")
        add((SignedExpressionLiteral(right_atom, False),), SignedExpressionLiteral(left_atom, False), "contrapositive")
        if predicate == OWL.equivalentClass:
            add((SignedExpressionLiteral(right_atom, True),), SignedExpressionLiteral(left_atom, True), "equivalent")
            add((SignedExpressionLiteral(left_atom, False),), SignedExpressionLiteral(right_atom, False), "equivalent-contrapositive")
    # Disjointness is a signed Boolean rule, not merely a named-class special
    # case: positive membership in either side establishes nonmembership in
    # the other.  Expression-shaped sides are supported whenever their
    # Boolean structure is handled above.
    for left, _predicate, right in ontology_graph.triples((None, OWL.disjointWith, None)):
        left_atom, right_atom = compile_expr(left), compile_expr(right)
        if left_atom is None or right_atom is None:
            continue
        add((SignedExpressionLiteral(left_atom, True),), SignedExpressionLiteral(right_atom, False), "disjoint")
        add((SignedExpressionLiteral(right_atom, True),), SignedExpressionLiteral(left_atom, False), "disjoint")
    return SignedExpressionRuleSet(
        rules=tuple(sorted(rules, key=repr)),
        virtual_atoms=tuple(sorted(virtual_atoms, key=str)),
    )


def collect_signed_expression_dependency_closure(
    rule_set: SignedExpressionRuleSet,
    target_atoms: Sequence[URIRef],
) -> Tuple[SignedExpressionLiteral, ...]:
    """Return only signed literals that can contribute to requested targets."""
    reverse: Dict[SignedExpressionLiteral, List[SignedExpressionRule]] = defaultdict(list)
    for rule in rule_set.rules:
        reverse[rule.head].append(rule)
    pending = [
        SignedExpressionLiteral(atom, polarity)
        for atom in target_atoms
        for polarity in (True, False)
    ]
    closure: set[SignedExpressionLiteral] = set()
    while pending:
        literal = pending.pop()
        if literal in closure:
            continue
        closure.add(literal)
        for rule in reverse.get(literal, ()):
            pending.extend(rule.body)
    return tuple(sorted(closure, key=lambda item: (str(item.atom), item.positive)))


def materialize_signed_boolean_expression_inferences(
    *,
    dataset: ReasoningDataset,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
    ontology_source=None,
    explicit_negative_assertions_override: Optional[set[Tuple[Identifier, URIRef]]] = None,
) -> NegativeMaterializationResult:
    """Materialize the supported signed Boolean fragment in a local two-plane IR.

    The virtual expression atoms are intentionally local to this pass.  This
    retains a stable KGraph vocabulary and makes compilation demand-driven:
    only literals backwards-reachable from the requested targets have a
    column.  Named positive conclusions are written back to ``node_types``;
    negative conclusions become blocker/conflict status without explosion.
    """
    ontology_source = dataset.ontology_graph if ontology_source is None else ontology_source
    if ontology_source is None:
        return NegativeMaterializationResult(dataset, [], [], [])
    rule_set = compile_signed_boolean_expression_rules(ontology_source)
    if not rule_set.rules:
        return NegativeMaterializationResult(dataset, [], [], [])
    targets = (
        tuple(URIRef(term) if isinstance(term, str) else term for term in target_classes)
        if target_classes is not None
        else tuple(
            atom for rule in rule_set.rules for atom in (rule.head.atom, *(part.atom for part in rule.body))
            if atom in dataset.mapping.class_to_idx
        )
    )
    targets = tuple(dict.fromkeys(targets))
    if not targets:
        return NegativeMaterializationResult(dataset, [], [], [])
    active_literals = collect_signed_expression_dependency_closure(rule_set, targets)
    active_atoms = tuple(sorted({literal.atom for literal in active_literals}, key=str))
    atom_column = {atom: index for index, atom in enumerate(active_atoms)}
    active = set(active_literals)
    rules = [
        rule for rule in rule_set.rules
        if rule.head in active and all(part in active for part in rule.body)
    ]
    if not rules:
        return NegativeMaterializationResult(dataset, [], [], [])

    pos = torch.zeros((dataset.kg.num_nodes, len(active_atoms)), dtype=torch.bool)
    neg = torch.zeros_like(pos)
    for atom, column in atom_column.items():
        class_idx = dataset.mapping.class_to_idx.get(atom)
        if class_idx is not None:
            pos[:, column] = dataset.kg.node_types[:, class_idx].detach().cpu() >= threshold
    explicit_negative_assertions = (
        _collect_explicit_negative_class_assertions(ontology_source)
        if explicit_negative_assertions_override is None
        else explicit_negative_assertions_override
    )
    for node_term, class_term in explicit_negative_assertions:
        node_idx = dataset.mapping.node_to_idx.get(node_term)
        column = atom_column.get(class_term)
        if node_idx is not None and column is not None:
            neg[node_idx, column] = True

    changed = True
    while changed:
        changed = False
        for rule in rules:
            mask = torch.ones(dataset.kg.num_nodes, dtype=torch.bool)
            for literal in rule.body:
                plane = pos if literal.positive else neg
                mask &= plane[:, atom_column[literal.atom]]
            target_plane = pos if rule.head.positive else neg
            target_column = atom_column[rule.head.atom]
            if torch.any(mask & ~target_plane[:, target_column]).item():
                target_plane[:, target_column] |= mask
                changed = True

    target_set = set(targets)
    additions: list[tuple[int, int]] = []
    inferred: list[tuple[Identifier, URIRef]] = []
    blocked: list[BlockedClassAssertion] = []
    conflicts: list[BlockedClassAssertion] = []
    blocker = URIRef("urn:dag:blocker:signedExpressionClosure")
    for atom, column in atom_column.items():
        class_idx = dataset.mapping.class_to_idx.get(atom)
        if class_idx is None:
            continue
        original = dataset.kg.node_types[:, class_idx].detach().cpu() >= threshold
        for node_idx in torch.nonzero(pos[:, column], as_tuple=False).flatten().tolist():
            if not bool(original[node_idx]):
                additions.append((node_idx, class_idx))
                inferred.append((dataset.mapping.node_terms[node_idx], atom))
        if atom in target_set:
            positive_nodes = set(torch.nonzero(pos[:, column], as_tuple=False).flatten().tolist())
            for node_idx in torch.nonzero(neg[:, column], as_tuple=False).flatten().tolist():
                item = BlockedClassAssertion(dataset.mapping.node_terms[node_idx], atom, blocker)
                blocked.append(item)
                if node_idx in positive_nodes:
                    conflicts.append(item)
    if additions:
        dataset = _dataset_with_updated_native_type_indices(
            dataset,
            torch.tensor([node for node, _class in additions], dtype=torch.long),
            torch.tensor([class_id for _node, class_id in additions], dtype=torch.long),
        )
    unique = lambda items: list({(item.node_term, item.target_class, item.blocker_class): item for item in items}.values())
    blocked, conflicts = unique(blocked), unique(conflicts)
    inferred = sorted(dict.fromkeys(inferred), key=lambda item: (str(item[1]), str(item[0])))
    blocked.sort(key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class)))
    conflicts.sort(key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class)))
    return NegativeMaterializationResult(dataset, inferred, blocked, conflicts)


def materialize_native_signed_boolean_expression_inferences(
    *,
    dataset: ReasoningDataset,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
    device: str = "cpu",
    explicit_negative_pairs: Optional[set[tuple[int, int]]] = None,
) -> NegativeMaterializationResult:
    """Run fastkg's ID-native signed Boolean program over local device planes.

    Rule discovery and final RDF reporting stay on the host.  The monotone
    ``P(E)``/``N(E)`` matrices and every Boolean fixpoint operation execute on
    the requested device, with one final CPU transfer for KGraph/reporting.
    """
    if dataset.native_schema_store is None or dataset.native_schema_file_ids is None:
        raise ValueError("native signed materialization requires a fastkg schema store")
    from .native_schema import compile_native_signed_boolean_expression_rules

    store = dataset.native_schema_store
    store_mapping = store.abox.mapping
    rule_set = compile_native_signed_boolean_expression_rules(
        store, schema_file_ids=dataset.native_schema_file_ids
    )
    mapping = dataset.mapping
    target_terms = (
        tuple(URIRef(item) if isinstance(item, str) else item for item in target_classes)
        if target_classes is not None else tuple(mapping.class_terms)
    )
    target_current_ids = {mapping.class_to_idx[item] for item in target_terms if item in mapping.class_to_idx}
    if not target_current_ids:
        return NegativeMaterializationResult(dataset, [], [], [])

    # Translate only named endpoints across a possible post-preprocessing
    # compacted current vocabulary.  Virtual atom IDs remain opaque integers.
    def current_atom(native_atom: int):
        if native_atom >= len(store_mapping.class_terms):
            return ("virtual", native_atom)
        term = store_mapping.class_terms[native_atom]
        current = mapping.class_to_idx.get(term)
        return None if current is None else ("named", current)

    converted = []
    for rule in rule_set.rules:
        head_atom = current_atom(rule.head.atom_id)
        body = [(current_atom(part.atom_id), part.positive) for part in rule.body]
        if head_atom is None or any(atom is None for atom, _positive in body):
            continue
        converted.append((tuple(body), (head_atom, rule.head.positive)))
    restrictions = []
    for spec in rule_set.restriction_specs:
        restriction_atom = current_atom(spec.atom_id)
        filler_atom = current_atom(spec.filler_atom_id)
        if restriction_atom is None or filler_atom is None:
            continue
        prop_term = store_mapping.prop_terms[spec.prop_id]
        prop_id = mapping.prop_to_idx.get(prop_term)
        if prop_id is None:
            continue
        restrictions.append(
            (restriction_atom, filler_atom, spec.filler_positive, prop_id, spec.minimum_cardinality)
        )
    target_literals = {("named", class_id, polarity) for class_id in target_current_ids for polarity in (True, False)}
    reverse: dict[tuple, list[tuple]] = defaultdict(list)
    for body, head in converted:
        reverse[(head[0][0], head[0][1], head[1])].append((body, head))
    active: set[tuple] = set()
    pending = list(target_literals)
    while pending:
        literal = pending.pop()
        if literal in active:
            continue
        active.add(literal)
        for body, _head in reverse.get(literal, ()):
            pending.extend((atom[0], atom[1], polarity) for atom, polarity in body)
        # Restriction evaluation is part of the dependency graph, too.  A
        # positive existential needs its filler; a negative min-1/existential
        # can establish negative filler membership along represented edges.
        for restriction_atom, filler_atom, filler_positive, _prop, minimum in restrictions:
            if literal == (restriction_atom[0], restriction_atom[1], True):
                pending.append((filler_atom[0], filler_atom[1], filler_positive))
            if minimum == 1 and literal == (filler_atom[0], filler_atom[1], not filler_positive):
                pending.append((restriction_atom[0], restriction_atom[1], False))
    active_atoms = sorted({(kind, value) for kind, value, _polarity in active})
    columns = {atom: index for index, atom in enumerate(active_atoms)}
    rules = [
        (body, head) for body, head in converted
        if (head[0][0], head[0][1], head[1]) in active
        and all((atom[0], atom[1], polarity) in active for atom, polarity in body)
    ]
    restrictions = [
        item for item in restrictions
        if (item[0][0], item[0][1], True) in active
        or (item[0][0], item[0][1], False) in active
    ]
    execution_device = torch.device(device)
    pos = torch.zeros(
        (dataset.kg.num_nodes, len(active_atoms)), dtype=torch.bool, device=execution_device
    )
    neg = torch.zeros_like(pos)
    for (kind, class_id), column in columns.items():
        if kind == "named":
            pos[:, column] = dataset.kg.node_types[:, class_id].to(execution_device) >= threshold
    negative_rows: list[int] = []
    negative_columns: list[int] = []
    for node_id, class_id in explicit_negative_pairs or ():
        column = columns.get(("named", class_id))
        if 0 <= node_id < dataset.kg.num_nodes and column is not None:
            negative_rows.append(node_id)
            negative_columns.append(column)
    if negative_rows:
        neg[
            torch.tensor(negative_rows, dtype=torch.long, device=execution_device),
            torch.tensor(negative_columns, dtype=torch.long, device=execution_device),
        ] = True
    edge_src = torch.tensor(dataset.native_abox.edge_src, dtype=torch.long, device=execution_device)
    edge_prop = torch.tensor(dataset.native_abox.edge_prop, dtype=torch.long, device=execution_device)
    edge_dst = torch.tensor(dataset.native_abox.edge_dst, dtype=torch.long, device=execution_device)
    pair_codes = dataset.kg.different_from_pair_codes
    if pair_codes is None:
        pairs = dataset.kg.different_from_pairs or frozenset()
        pair_codes = torch.tensor(
            sorted(left * dataset.kg.num_nodes + right for left, right in pairs),
            dtype=torch.long,
            device=execution_device,
        ) if pairs else torch.empty((0,), dtype=torch.long, device=execution_device)
    else:
        pair_codes = pair_codes.to(execution_device)
    canonical_nodes = dataset.kg.sameas_canonical_node_idx
    canonical_nodes = None if canonical_nodes is None else canonical_nodes.to(execution_device)

    def certified_min_sources(
        sources: torch.Tensor,
        destinations: torch.Tensor,
        qualifies: torch.Tensor,
        minimum: int,
    ) -> torch.Tensor:
        """Return sources with ``minimum`` OWL-certified distinct witnesses.

        This is the Boolean specialization of the strict cardinality DAG
        kernel: distinct RDF names are insufficient unless the graph carries
        an explicit differentFrom/AllDifferent certificate (or the caller has
        explicitly enabled the UNA compatibility option).
        """
        if minimum <= 1:
            return torch.unique(sources[qualifies])
        if not dataset.kg.unique_name_assumption_for_cardinality and pair_codes.numel() == 0:
            return torch.empty((0,), dtype=torch.long, device=execution_device)
        candidates = canonical_nodes[destinations] if canonical_nodes is not None else destinations
        selected = torch.full((dataset.kg.num_nodes, minimum), -1, dtype=torch.long, device=execution_device)
        available = qualifies.clone()
        for slot in range(minimum):
            compatible = available.clone()
            if not dataset.kg.unique_name_assumption_for_cardinality:
                for earlier in range(slot):
                    prior = selected[sources, earlier]
                    left, right = torch.minimum(candidates, prior), torch.maximum(candidates, prior)
                    codes = left * dataset.kg.num_nodes + right
                    positions = torch.searchsorted(pair_codes, codes)
                    certified = (prior >= 0) & (positions < pair_codes.numel())
                    safe = positions.clamp(max=pair_codes.numel() - 1)
                    certified &= pair_codes[safe] == codes
                    compatible &= certified
            candidate_rank = torch.where(compatible, candidates, torch.full_like(candidates, dataset.kg.num_nodes))
            choice = torch.full((dataset.kg.num_nodes,), dataset.kg.num_nodes, dtype=torch.long, device=execution_device)
            choice.scatter_reduce_(0, sources, candidate_rank, reduce="amin", include_self=True)
            found = choice < dataset.kg.num_nodes
            selected[found, slot] = choice[found]
            available &= candidates != choice[sources]
        return torch.nonzero(selected[:, minimum - 1] >= 0, as_tuple=False).flatten()
    changed = True
    while changed:
        changed = False
        for body, head in rules:
            mask = torch.ones(dataset.kg.num_nodes, dtype=torch.bool, device=execution_device)
            for atom, polarity in body:
                mask &= (pos if polarity else neg)[:, columns[atom]]
            target = pos if head[1] else neg
            column = columns[head[0]]
            if torch.any(mask & ~target[:, column]).item():
                target[:, column] |= mask
                changed = True
        for restriction_atom, filler_atom, filler_positive, prop_id, minimum in restrictions:
            restriction_col = columns.get(restriction_atom)
            filler_col = columns.get(filler_atom)
            if restriction_col is None or filler_col is None:
                continue
            mask = edge_prop == prop_id
            if not torch.any(mask).item():
                continue
            sources, destinations = edge_src[mask], edge_dst[mask]
            filler_plane = pos if filler_positive else neg
            # A concrete r-successor in the filler establishes exists(r,
            # filler) / >=1 r.filler.
            witness_sources = certified_min_sources(
                sources,
                destinations,
                filler_plane[destinations, filler_col],
                minimum,
            )
            if witness_sources.numel() and torch.any(~pos[witness_sources, restriction_col]).item():
                pos[witness_sources, restriction_col] = True
                changed = True
            # N(exists r.filler) is a universal negative constraint.  It is
            # sound to push it to each *represented* r-successor, and this is
            # precisely the useful forall-not behavior without a FORALL DAG
            # node in the signed compiler.
            if minimum == 1:
                forbidden_destinations = destinations[neg[sources, restriction_col]]
                target_plane = neg if filler_positive else pos
                if forbidden_destinations.numel() and torch.any(~target_plane[forbidden_destinations, filler_col]).item():
                    target_plane[forbidden_destinations, filler_col] = True
                    changed = True
    # Reporting uses RDF terms and KGraph's host-resident type matrix.  Delay
    # the only device-to-host copy until the complete fixed point is known.
    pos_cpu, neg_cpu = pos.detach().cpu(), neg.detach().cpu()
    additions: list[tuple[int, int]] = []
    inferred: list[tuple[Identifier, URIRef]] = []
    blocked: list[BlockedClassAssertion] = []
    conflicts: list[BlockedClassAssertion] = []
    blocker = URIRef("urn:dag:blocker:nativeSignedExpressionClosure")
    for class_id in target_current_ids:
        atom = ("named", class_id)
        if atom not in columns:
            continue
        column = columns[atom]
        original = dataset.kg.node_types[:, class_id].detach().cpu() >= threshold
        positive_nodes = set(torch.nonzero(pos_cpu[:, column], as_tuple=False).flatten().tolist())
        for node in positive_nodes:
            if not bool(original[node]):
                additions.append((node, class_id))
                inferred.append((mapping.node_terms[node], mapping.class_terms[class_id]))
        for node in torch.nonzero(neg_cpu[:, column], as_tuple=False).flatten().tolist():
            item = BlockedClassAssertion(mapping.node_terms[node], mapping.class_terms[class_id], blocker)
            blocked.append(item)
            if node in positive_nodes:
                conflicts.append(item)
    if additions:
        dataset = _dataset_with_updated_native_type_indices(
            dataset,
            torch.tensor([node for node, _class in additions], dtype=torch.long),
            torch.tensor([class_id for _node, class_id in additions], dtype=torch.long),
        )
    unique = lambda items: list({(item.node_term, item.target_class, item.blocker_class): item for item in items}.values())
    blocked, conflicts = unique(blocked), unique(conflicts)
    inferred = sorted(dict.fromkeys(inferred), key=lambda item: (str(item[1]), str(item[0])))
    return NegativeMaterializationResult(dataset, inferred, blocked, conflicts)


def _supported_anonymous_class_helper_term(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[URIRef]:
    if not isinstance(expr, BNode):
        return None
    union_head = ontology_graph.value(expr, OWL.unionOf)
    if isinstance(union_head, BNode):
        return _anonymous_class_helper_term(
            expr,
            rendered_expr=describe_owl_expression(ontology_graph, expr),
        )

    # A RHS existential normally needs no class-vocabulary entry: materializing
    # a fresh r-successor is deliberately outside this bounded positive
    # fragment.  It *does* need one when the same structural expression is an
    # intermediate class in a supported dependency chain, for example:
    #
    #   A  rdfs:subClassOf  _:exists .
    #   _:exists owl:onProperty r ; owl:someValuesFrom B .
    #   _:exists rdfs:subClassOf C .
    #
    # In that case the helper records the sound, witness-free membership fact
    # ``A -> H_exists`` so the existing ``H_exists -> C`` bridge can fire.  It
    # is a virtual class predicate only; it never stands for a concrete ABox
    # individual or an r-edge.
    restriction_types = set(ontology_graph.objects(expr, RDF.type))
    has_supported_exists_shape = (
        OWL.Restriction in restriction_types
        and ontology_graph.value(expr, OWL.onProperty) is not None
        and ontology_graph.value(expr, OWL.someValuesFrom) is not None
    )
    if not has_supported_exists_shape:
        return None
    # RDF syntax is allowed to use distinct blank nodes for structurally equal
    # class expressions.  Use the same structural rendering that keys the
    # helper term, so ``A -> _:e1`` and ``_:e2 -> C`` still compose when e1
    # and e2 both denote exists(r, B).
    rendered_expr = describe_owl_expression(ontology_graph, expr)
    peers = {
        candidate
        for triple in ontology_graph
        for candidate in (triple[0], triple[2])
        if isinstance(candidate, BNode)
        and describe_owl_expression(ontology_graph, candidate) == rendered_expr
    }
    is_rhs = any(
        any(ontology_graph.triples((None, RDFS.subClassOf, peer)))
        or any(ontology_graph.triples((None, OWL.equivalentClass, peer)))
        or any(ontology_graph.triples((peer, OWL.equivalentClass, None)))
        for peer in peers
    )
    is_lhs = any(
        any(ontology_graph.triples((peer, RDFS.subClassOf, None)))
        or any(ontology_graph.triples((peer, OWL.equivalentClass, None)))
        or any(ontology_graph.triples((None, OWL.equivalentClass, peer)))
        for peer in peers
    )
    if is_rhs and is_lhs:
        return _anonymous_class_helper_term(
            expr,
            rendered_expr=describe_owl_expression(ontology_graph, expr),
        )
    return None


def _parse_datatype_restriction(
    ontology_graph: Graph,
    expr: Identifier,
    mapping: Optional[RDFKGraphMapping],
) -> Optional[Dict[str, object]]:
    base_datatype: Optional[URIRef] = None
    numeric_min: Optional[float] = None
    numeric_max: Optional[float] = None
    min_inclusive = True
    max_inclusive = True

    if isinstance(expr, URIRef) and (mapping is None or expr in mapping.datatype_to_idx):
        base_datatype = expr
    else:
        on_datatype = ontology_graph.value(expr, OWL.onDatatype)
        if isinstance(on_datatype, URIRef) and (mapping is None or on_datatype in mapping.datatype_to_idx):
            base_datatype = on_datatype
            restrictions_head = ontology_graph.value(expr, OWL.withRestrictions)
            if isinstance(restrictions_head, BNode):
                for restriction in _rdf_list_members(ontology_graph, restrictions_head):
                    if not isinstance(restriction, BNode):
                        continue
                    lower_inclusive = _literal_to_float(
                        ontology_graph.value(restriction, XSD.minInclusive)
                    )
                    lower_exclusive = _literal_to_float(
                        ontology_graph.value(restriction, XSD.minExclusive)
                    )
                    upper_inclusive = _literal_to_float(
                        ontology_graph.value(restriction, XSD.maxInclusive)
                    )
                    upper_exclusive = _literal_to_float(
                        ontology_graph.value(restriction, XSD.maxExclusive)
                    )
                    if lower_inclusive is not None:
                        numeric_min = lower_inclusive
                        min_inclusive = True
                    if lower_exclusive is not None:
                        numeric_min = lower_exclusive
                        min_inclusive = False
                    if upper_inclusive is not None:
                        numeric_max = upper_inclusive
                        max_inclusive = True
                    if upper_exclusive is not None:
                        numeric_max = upper_exclusive
                        max_inclusive = False

    if base_datatype is None:
        return None

    result = {
        "datatype_term": base_datatype,
        "numeric_min": numeric_min,
        "numeric_max": numeric_max,
        "min_inclusive": min_inclusive,
        "max_inclusive": max_inclusive,
    }
    if mapping is not None:
        result["datatype_idx"] = mapping.datatype_to_idx[base_datatype]
    return result


def _top_sufficient_condition() -> NormalizedSufficientCondition:
    return NormalizedSufficientCondition(kind=SufficientConditionKind.TOP)


def _flatten_intersection_conditions(
    children: Sequence[NormalizedSufficientCondition],
) -> Tuple[NormalizedSufficientCondition, ...]:
    flattened: List[NormalizedSufficientCondition] = []
    for child in children:
        if child.kind == SufficientConditionKind.INTERSECTION:
            flattened.extend(child.children)
        else:
            flattened.append(child)
    return tuple(flattened)


def _flatten_union_conditions(
    children: Sequence[NormalizedSufficientCondition],
) -> Tuple[NormalizedSufficientCondition, ...]:
    flattened: List[NormalizedSufficientCondition] = []
    for child in children:
        if child.kind == SufficientConditionKind.UNION:
            flattened.extend(child.children)
        else:
            flattened.append(child)
    return tuple(flattened)


def _normalize_positive_sufficient_conditions(
    ontology_graph: Graph,
    expr: Identifier,
) -> Optional[List[NormalizedSufficientCondition]]:
    if isinstance(expr, URIRef):
        if _is_datatype_term(expr):
            return [
                NormalizedSufficientCondition(
                    kind=SufficientConditionKind.DATATYPE_CONSTRAINT,
                    datatype_term=expr,
                )
            ]
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.ATOMIC_CLASS,
                class_term=expr,
            )
        ]

    if isinstance(expr, Literal):
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.NOMINAL,
                node_term=expr,
            )
        ]

    if not isinstance(expr, BNode):
        return None

    one_of_head = ontology_graph.value(expr, OWL.oneOf)
    if isinstance(one_of_head, BNode):
        conditions: List[NormalizedSufficientCondition] = []
        for member in Collection(ontology_graph, one_of_head):
            conditions.append(
                NormalizedSufficientCondition(
                    kind=SufficientConditionKind.NOMINAL,
                    node_term=member,
                )
            )
        return conditions or None

    datatype_spec = _parse_datatype_restriction(ontology_graph, expr, None)
    if datatype_spec is not None:
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.DATATYPE_CONSTRAINT,
                datatype_term=datatype_spec["datatype_term"],
                numeric_min=datatype_spec["numeric_min"],
                numeric_max=datatype_spec["numeric_max"],
                min_inclusive=bool(datatype_spec["min_inclusive"]),
                max_inclusive=bool(datatype_spec["max_inclusive"]),
            )
        ]

    union_head = ontology_graph.value(expr, OWL.unionOf)
    if isinstance(union_head, BNode):
        members: List[NormalizedSufficientCondition] = []
        for member in Collection(ontology_graph, union_head):
            normalized_member_conditions = _normalize_positive_sufficient_conditions(ontology_graph, member)
            if normalized_member_conditions is None or len(normalized_member_conditions) != 1:
                return None
            members.append(normalized_member_conditions[0])
        flattened = _flatten_union_conditions(members)
        if not flattened:
            return [_top_sufficient_condition()]
        if len(flattened) == 1:
            return [flattened[0]]
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.UNION,
                children=flattened,
            )
        ]

    intersection_head = ontology_graph.value(expr, OWL.intersectionOf)
    if isinstance(intersection_head, BNode):
        members: List[NormalizedSufficientCondition] = []
        for member in Collection(ontology_graph, intersection_head):
            normalized_member_conditions = _normalize_positive_sufficient_conditions(ontology_graph, member)
            if normalized_member_conditions is None or len(normalized_member_conditions) != 1:
                return None
            members.append(normalized_member_conditions[0])
        flattened = _flatten_intersection_conditions(members)
        if not flattened:
            return [_top_sufficient_condition()]
        if len(flattened) == 1:
            return [flattened[0]]
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.INTERSECTION,
                children=flattened,
            )
        ]

    if ontology_graph.value(expr, OWL.complementOf) is not None:
        return None

    restriction_types = set(ontology_graph.objects(expr, RDF.type))
    if OWL.Restriction not in restriction_types:
        return None

    prop_expr = ontology_graph.value(expr, OWL.onProperty)
    try:
        prop_term, prop_direction = _resolve_property_expression(ontology_graph, prop_expr)
    except ValueError:
        return None

    some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
    if some_filler is not None:
        child_conditions = _normalize_positive_sufficient_conditions(ontology_graph, some_filler)
        if child_conditions is None or len(child_conditions) != 1:
            return None
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.EXISTS,
                prop_term=prop_term,
                prop_direction=prop_direction,
                children=(child_conditions[0],),
            )
        ]

    has_value = ontology_graph.value(expr, OWL.hasValue)
    if has_value is not None:
        child_condition = NormalizedSufficientCondition(
            kind=SufficientConditionKind.NOMINAL,
            node_term=has_value,
        )
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.EXISTS,
                prop_term=prop_term,
                prop_direction=prop_direction,
                children=(child_condition,),
            )
        ]

    has_self = _literal_to_bool(ontology_graph.value(expr, OWL.hasSelf))
    if has_self is True:
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.HAS_SELF,
                prop_term=prop_term,
                prop_direction=prop_direction,
            )
        ]

    min_cardinality = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.minCardinality))
    min_qualified = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.minQualifiedCardinality))
    target = min_qualified if min_qualified is not None else min_cardinality
    if target is not None:
        on_class = ontology_graph.value(expr, OWL.onClass)
        if on_class is None:
            child_condition = _top_sufficient_condition()
        else:
            child_conditions = _normalize_positive_sufficient_conditions(ontology_graph, on_class)
            if child_conditions is None or len(child_conditions) != 1:
                return None
            child_condition = child_conditions[0]
        return [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.MIN_CARDINALITY,
                prop_term=prop_term,
                prop_direction=prop_direction,
                cardinality_target=target,
                children=(child_condition,),
            )
        ]

    return None


def describe_normalized_sufficient_condition(
    condition: NormalizedSufficientCondition,
) -> str:
    if condition.kind == SufficientConditionKind.TOP:
        return "top"
    if condition.kind == SufficientConditionKind.ATOMIC_CLASS and condition.class_term is not None:
        return condition.class_term.n3()
    if condition.kind == SufficientConditionKind.NOMINAL and condition.node_term is not None:
        rendered = condition.node_term.n3() if hasattr(condition.node_term, "n3") else str(condition.node_term)
        return "{" + rendered + "}"
    if condition.kind == SufficientConditionKind.DATATYPE_CONSTRAINT and condition.datatype_term is not None:
        parts = [condition.datatype_term.n3()]
        if condition.numeric_min is not None:
            op = ">=" if condition.min_inclusive else ">"
            parts.append(f"{op}{condition.numeric_min}")
        if condition.numeric_max is not None:
            op = "<=" if condition.max_inclusive else "<"
            parts.append(f"{op}{condition.numeric_max}")
        return "datatype(" + ", ".join(parts) + ")"
    if condition.kind == SufficientConditionKind.HAS_SELF and condition.prop_term is not None:
        prop_rendered = (
            condition.prop_term.n3()
            if condition.prop_direction == TraversalDirection.FORWARD
            else f"{condition.prop_term.n3()}^-1"
        )
        return f"hasSelf({prop_rendered})"
    if condition.kind == SufficientConditionKind.EXISTS and condition.prop_term is not None:
        prop_rendered = (
            condition.prop_term.n3()
            if condition.prop_direction == TraversalDirection.FORWARD
            else f"{condition.prop_term.n3()}^-1"
        )
        child = condition.children[0] if condition.children else _top_sufficient_condition()
        return f"exists({prop_rendered}, {describe_normalized_sufficient_condition(child)})"
    if condition.kind == SufficientConditionKind.UNION:
        return "union(" + ", ".join(describe_normalized_sufficient_condition(child) for child in condition.children) + ")"
    if condition.kind == SufficientConditionKind.INTERSECTION:
        return "intersection(" + ", ".join(describe_normalized_sufficient_condition(child) for child in condition.children) + ")"
    if condition.kind == SufficientConditionKind.MIN_CARDINALITY and condition.prop_term is not None:
        prop_rendered = (
            condition.prop_term.n3()
            if condition.prop_direction == TraversalDirection.FORWARD
            else f"{condition.prop_term.n3()}^-1"
        )
        child = condition.children[0] if condition.children else _top_sufficient_condition()
        return (
            f"minCardinality({prop_rendered}, {condition.cardinality_target}, "
            f"{describe_normalized_sufficient_condition(child)})"
        )
    return condition.kind.value


def describe_normalized_sufficient_rule(rule: NormalizedSufficientRule) -> str:
    tags = f" tags={list(rule.tags)}" if rule.tags else ""
    source = rule.source_kind
    rendered_source = rule.source_rendered
    if rendered_source is None and rule.source_term is not None:
        rendered_source = (
            rule.source_term.n3()
            if hasattr(rule.source_term, "n3")
            else str(rule.source_term)
        )
    if rendered_source is not None:
        source += "=" + rendered_source
    return (
        f"{describe_normalized_sufficient_condition(rule.antecedent)}"
        f" -> {rule.consequent_class.n3()} [{source}]{tags}"
    )


def collect_normalized_sufficient_condition_rules(
    ontology_graph: Graph,
) -> NormalizedSufficientRuleSet:
    rules: List[NormalizedSufficientRule] = []
    skipped_axioms: List[str] = []
    seen_rule_keys: set[Tuple[str, str, str, Tuple[str, ...]]] = set()

    def add_rule(
        *,
        consequent_class: URIRef,
        antecedent: NormalizedSufficientCondition,
        source_kind: str,
        source_term: Optional[Identifier],
        tags: Sequence[str],
    ) -> None:
        antecedent_rendered = describe_normalized_sufficient_condition(antecedent)
        key = (str(consequent_class), antecedent_rendered, source_kind, tuple(sorted(set(tags))))
        if key in seen_rule_keys:
            return
        seen_rule_keys.add(key)
        rules.append(
            NormalizedSufficientRule(
                consequent_class=consequent_class,
                antecedent=antecedent,
                source_kind=source_kind,
                source_term=source_term,
                source_rendered=(
                    describe_owl_expression(ontology_graph, source_term)
                    if source_term is not None
                    else None
                ),
                tags=tuple(sorted(set(tags))),
            )
        )

    def maybe_add_helper_bridge_rules(
        *,
        consequent_classes: Sequence[URIRef],
        antecedent_expr: Identifier,
        source_kind: str,
        source_term: Optional[Identifier],
    ) -> None:
        helper_term = _supported_anonymous_class_helper_term(ontology_graph, antecedent_expr)
        if helper_term is None:
            return
        helper_antecedent = NormalizedSufficientCondition(
            kind=SufficientConditionKind.ATOMIC_CLASS,
            class_term=helper_term,
        )
        for consequent_class in consequent_classes:
            add_rule(
                consequent_class=consequent_class,
                antecedent=helper_antecedent,
                source_kind=source_kind,
                source_term=source_term,
                tags=["anonymous-helper-bridge", SufficientConditionKind.ATOMIC_CLASS.value],
            )

    for consequent_class in sorted(_collect_named_class_terms(ontology_graph), key=str):
        if not isinstance(consequent_class, URIRef) or _is_datatype_term(consequent_class):
            continue

        for antecedent_expr in ontology_graph.subjects(RDFS.subClassOf, consequent_class):
            normalized = _normalize_positive_sufficient_conditions(ontology_graph, antecedent_expr)
            if normalized is None:
                skipped_axioms.append(
                    f"subClassOf({describe_owl_expression(ontology_graph, antecedent_expr)} -> {consequent_class.n3()})"
                )
                continue
            for antecedent in normalized:
                add_rule(
                    consequent_class=consequent_class,
                    antecedent=antecedent,
                    source_kind="subClassOf",
                    source_term=antecedent_expr,
                    tags=[antecedent.kind.value],
                )
            maybe_add_helper_bridge_rules(
                consequent_classes=[consequent_class],
                antecedent_expr=antecedent_expr,
                source_kind="subClassOfHelperBridge",
                source_term=antecedent_expr,
            )

        equivalent_sources = set(ontology_graph.objects(consequent_class, OWL.equivalentClass))
        equivalent_sources.update(ontology_graph.subjects(OWL.equivalentClass, consequent_class))
        for antecedent_expr in sorted(equivalent_sources, key=_term_sort_key):
            if antecedent_expr == consequent_class:
                continue
            normalized = _normalize_positive_sufficient_conditions(ontology_graph, antecedent_expr)
            if normalized is None:
                skipped_axioms.append(
                    f"equivalentClass({describe_owl_expression(ontology_graph, antecedent_expr)} -> {consequent_class.n3()})"
                )
                continue
            for antecedent in normalized:
                add_rule(
                    consequent_class=consequent_class,
                    antecedent=antecedent,
                    source_kind="equivalentClass",
                    source_term=antecedent_expr,
                    tags=[antecedent.kind.value],
                )

    for antecedent_expr, _pred, consequent_expr in ontology_graph.triples((None, RDFS.subClassOf, None)):
        consequents = _extract_horn_safe_named_class_consequents(ontology_graph, consequent_expr)
        if consequents is None:
            continue
        normalized = _normalize_positive_sufficient_conditions(ontology_graph, antecedent_expr)
        if normalized is None:
            continue
        for consequent_class in consequents:
            for antecedent in normalized:
                add_rule(
                    consequent_class=consequent_class,
                    antecedent=antecedent,
                    source_kind="subClassOfHornSafeConsequent",
                    source_term=consequent_expr,
                    tags=[antecedent.kind.value, "horn-safe-consequent"],
                )

    for left, _pred, right in ontology_graph.triples((None, OWL.equivalentClass, None)):
        normalized_left = _normalize_positive_sufficient_conditions(ontology_graph, left)
        right_consequents = _extract_horn_safe_named_class_consequents(ontology_graph, right)
        if normalized_left is not None and right_consequents is not None:
            for consequent_class in right_consequents:
                for antecedent in normalized_left:
                    add_rule(
                        consequent_class=consequent_class,
                        antecedent=antecedent,
                        source_kind="equivalentClassHornSafeConsequent",
                        source_term=right,
                        tags=[antecedent.kind.value, "horn-safe-consequent"],
                    )
            maybe_add_helper_bridge_rules(
                consequent_classes=right_consequents,
                antecedent_expr=left,
                source_kind="equivalentClassHornSafeConsequentHelperBridge",
                source_term=left,
            )

        normalized_right = _normalize_positive_sufficient_conditions(ontology_graph, right)
        left_consequents = _extract_horn_safe_named_class_consequents(ontology_graph, left)
        if normalized_right is not None and left_consequents is not None:
            for consequent_class in left_consequents:
                for antecedent in normalized_right:
                    add_rule(
                        consequent_class=consequent_class,
                        antecedent=antecedent,
                        source_kind="equivalentClassHornSafeConsequent",
                        source_term=left,
                        tags=[antecedent.kind.value, "horn-safe-consequent"],
                    )
            maybe_add_helper_bridge_rules(
                consequent_classes=left_consequents,
                antecedent_expr=right,
                source_kind="equivalentClassHornSafeConsequentHelperBridge",
                source_term=right,
            )

    property_axioms = collect_property_expression_axioms(ontology_graph)
    top_condition = _top_sufficient_condition()
    for prop_term, axioms in property_axioms.items():
        for domain_expr in axioms.domain_expressions:
            consequents = _extract_horn_safe_named_class_consequents(ontology_graph, domain_expr)
            if consequents is None:
                skipped_axioms.append(
                    f"domain({prop_term.n3()}, {describe_owl_expression(ontology_graph, domain_expr)})"
                )
                continue
            antecedent = NormalizedSufficientCondition(
                kind=SufficientConditionKind.EXISTS,
                prop_term=prop_term,
                prop_direction=TraversalDirection.FORWARD,
                children=(top_condition,),
            )
            for consequent_class in consequents:
                add_rule(
                    consequent_class=consequent_class,
                    antecedent=antecedent,
                    source_kind="domain",
                    source_term=prop_term,
                    tags=["domain", "exists"],
                )

        for range_expr in axioms.range_expressions:
            consequents = _extract_horn_safe_named_class_consequents(ontology_graph, range_expr)
            if consequents is None:
                skipped_axioms.append(
                    f"range({prop_term.n3()}, {describe_owl_expression(ontology_graph, range_expr)})"
                )
                continue
            antecedent = NormalizedSufficientCondition(
                kind=SufficientConditionKind.EXISTS,
                prop_term=prop_term,
                prop_direction=TraversalDirection.BACKWARD,
                children=(top_condition,),
            )
            for consequent_class in consequents:
                add_rule(
                    consequent_class=consequent_class,
                    antecedent=antecedent,
                    source_kind="range",
                    source_term=prop_term,
                    tags=["exists", "range"],
                )

    rules.sort(
        key=lambda rule: (
            str(rule.consequent_class),
            describe_normalized_sufficient_condition(rule.antecedent),
            rule.source_kind,
        )
    )
    skipped_axioms = sorted(set(skipped_axioms))
    return NormalizedSufficientRuleSet(rules=rules, skipped_axioms=skipped_axioms)


def describe_normalized_sufficient_rule_set(
    rule_set: NormalizedSufficientRuleSet,
    *,
    max_rules: int = 50,
    max_skipped_axioms: int = 20,
) -> str:
    lines = [f"normalized_rules={len(rule_set.rules)}"]
    for rule in rule_set.rules[:max_rules]:
        lines.append("  - " + describe_normalized_sufficient_rule(rule))
    if len(rule_set.rules) > max_rules:
        lines.append(f"  ... ({len(rule_set.rules) - max_rules} more rules)")

    lines.append(f"skipped_axioms={len(rule_set.skipped_axioms)}")
    for skipped in rule_set.skipped_axioms[:max_skipped_axioms]:
        lines.append("  - " + skipped)
    if len(rule_set.skipped_axioms) > max_skipped_axioms:
        lines.append(f"  ... ({len(rule_set.skipped_axioms) - max_skipped_axioms} more skipped)")
    return "\n".join(lines)


def index_normalized_sufficient_rules_by_consequent(
    rule_set: NormalizedSufficientRuleSet,
) -> Dict[URIRef, List[NormalizedSufficientCondition]]:
    indexed: Dict[URIRef, List[NormalizedSufficientCondition]] = defaultdict(list)
    for rule in rule_set.rules:
        indexed[rule.consequent_class].append(rule.antecedent)
    return indexed


def collect_inferable_sufficient_rule_classes(
    ontology_graph: Graph,
) -> List[URIRef]:
    rule_set = collect_normalized_sufficient_condition_rules(ontology_graph)
    consequents = {rule.consequent_class for rule in rule_set.rules}
    return sorted(consequents, key=str)


def _collect_condition_named_classes(
    condition: NormalizedSufficientCondition,
) -> set[URIRef]:
    classes: set[URIRef] = set()
    if condition.kind == SufficientConditionKind.ATOMIC_CLASS and condition.class_term is not None:
        classes.add(condition.class_term)
    for child in condition.children:
        classes.update(_collect_condition_named_classes(child))
    return classes


def _collect_condition_properties(
    condition: NormalizedSufficientCondition,
) -> set[URIRef]:
    props: set[URIRef] = set()
    if condition.prop_term is not None:
        props.add(condition.prop_term)
    for child in condition.children:
        props.update(_collect_condition_properties(child))
    return props


def compute_sufficient_rule_dependency_closure(
    rule_set: NormalizedSufficientRuleSet,
    target_classes: Sequence[str | URIRef],
) -> TargetDependencyClosure:
    target_terms = [URIRef(term) if isinstance(term, str) else term for term in target_classes]
    rules_by_consequent: Dict[URIRef, List[NormalizedSufficientRule]] = defaultdict(list)
    for rule in rule_set.rules:
        rules_by_consequent[rule.consequent_class].append(rule)

    closure_classes: set[URIRef] = set()
    referenced_named_classes: set[URIRef] = set()
    referenced_properties: set[URIRef] = set()
    stack = list(target_terms)

    while stack:
        class_term = stack.pop()
        if class_term in closure_classes:
            continue
        closure_classes.add(class_term)
        referenced_named_classes.add(class_term)
        for rule in rules_by_consequent.get(class_term, ()):
            antecedent_classes = _collect_condition_named_classes(rule.antecedent)
            antecedent_props = _collect_condition_properties(rule.antecedent)
            referenced_named_classes.update(antecedent_classes)
            referenced_properties.update(antecedent_props)
            for antecedent_class in antecedent_classes:
                if antecedent_class not in closure_classes and antecedent_class in rules_by_consequent:
                    stack.append(antecedent_class)

    return TargetDependencyClosure(
        target_classes=sorted(target_terms, key=str),
        referenced_named_classes=sorted(referenced_named_classes, key=str),
        inferable_named_classes=sorted(closure_classes, key=str),
        referenced_properties=sorted(referenced_properties, key=str),
    )


def sufficient_rule_targets_are_acyclic(
    target_classes: Sequence[URIRef],
    antecedents_by_consequent: Dict[URIRef, List[NormalizedSufficientCondition]],
    dependency_analysis: NamedClassDependencyAnalysis,
) -> bool:
    if len(target_classes) <= 1:
        return True

    canonical_map = dependency_analysis.canonical_map
    canonical_targets = tuple(
        sorted({canonical_map.get(class_term, class_term) for class_term in target_classes}, key=str)
    )
    target_set = set(canonical_targets)
    adjacency: Dict[URIRef, List[URIRef]] = {}
    stack = list(canonical_targets)
    visited: Set[URIRef] = set()

    while stack:
        class_term = stack.pop()
        if class_term in visited:
            continue
        visited.add(class_term)
        deps: Set[URIRef] = set()
        for antecedent in antecedents_by_consequent.get(class_term, ()):
            for dep in _collect_condition_named_classes(antecedent):
                canonical_dep = canonical_map.get(dep, dep)
                if canonical_dep == class_term:
                    continue
                if canonical_dep in antecedents_by_consequent:
                    deps.add(canonical_dep)
        sorted_deps = sorted(deps, key=str)
        adjacency[class_term] = sorted_deps
        for dep in sorted_deps:
            if dep not in visited:
                stack.append(dep)

    state: Dict[URIRef, int] = {}

    def visit(node: URIRef) -> bool:
        node_state = state.get(node, 0)
        if node_state == 1:
            return False
        if node_state == 2:
            return True
        state[node] = 1
        for dep in adjacency.get(node, ()):
            if not visit(dep):
                return False
        state[node] = 2
        return True

    for node in canonical_targets:
        if node in target_set and not visit(node):
            return False
    return True


def build_super_dag_execution_plan(
    target_classes: Sequence[URIRef],
    antecedents_by_consequent: Dict[URIRef, List[NormalizedSufficientCondition]],
    dependency_analysis: NamedClassDependencyAnalysis,
) -> SuperDAGExecutionPlan:
    canonical_map = dependency_analysis.canonical_map
    selected = tuple(
        sorted({canonical_map.get(class_term, class_term) for class_term in target_classes}, key=str)
    )
    if not selected:
        return SuperDAGExecutionPlan(groups=())

    selected_set = set(selected)
    adjacency: Dict[URIRef, List[URIRef]] = {}
    self_loop: Set[URIRef] = set()
    for class_term in selected:
        deps: Set[URIRef] = set()
        for antecedent in antecedents_by_consequent.get(class_term, ()):
            for dep in _collect_condition_named_classes(antecedent):
                canonical_dep = canonical_map.get(dep, dep)
                if canonical_dep == class_term:
                    self_loop.add(class_term)
                    continue
                if canonical_dep in selected_set and canonical_dep in antecedents_by_consequent:
                    deps.add(canonical_dep)
        adjacency[class_term] = sorted(deps, key=str)

    index = 0
    stack: List[URIRef] = []
    on_stack: Set[URIRef] = set()
    indices: Dict[URIRef, int] = {}
    lowlink: Dict[URIRef, int] = {}
    components: List[List[URIRef]] = []

    def strongconnect(node: URIRef) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)

        for dep in adjacency.get(node, ()):
            if dep not in indices:
                strongconnect(dep)
                lowlink[node] = min(lowlink[node], lowlink[dep])
            elif dep in on_stack:
                lowlink[node] = min(lowlink[node], indices[dep])

        if lowlink[node] == indices[node]:
            component: List[URIRef] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                component.append(member)
                if member == node:
                    break
            components.append(sorted(component, key=str))

    for class_term in selected:
        if class_term not in indices:
            strongconnect(class_term)

    component_index: Dict[URIRef, int] = {}
    cyclic_components: Set[int] = set()
    for idx, component in enumerate(components):
        for class_term in component:
            component_index[class_term] = idx
        if len(component) > 1 or any(class_term in self_loop for class_term in component):
            cyclic_components.add(idx)

    forward_edges: Dict[int, Set[int]] = {idx: set() for idx in range(len(components))}
    indegree: Dict[int, int] = {idx: 0 for idx in range(len(components))}
    for class_term, deps in adjacency.items():
        src_component = component_index[class_term]
        for dep in deps:
            dep_component = component_index[dep]
            if dep_component == src_component:
                continue
            if src_component not in forward_edges[dep_component]:
                forward_edges[dep_component].add(src_component)
                indegree[src_component] += 1

    ready = sorted([idx for idx, deg in indegree.items() if deg == 0], key=lambda idx: [str(t) for t in components[idx]])
    groups: List[SuperDAGExecutionGroup] = []
    while ready:
        current_layer = ready
        ready = []
        layer_singletons: List[URIRef] = []
        for component_idx in current_layer:
            component = tuple(components[component_idx])
            is_cyclic = component_idx in cyclic_components
            if is_cyclic:
                groups.append(SuperDAGExecutionGroup(target_order=component, is_cyclic=True))
            else:
                layer_singletons.extend(component)
        if layer_singletons:
            groups.append(
                SuperDAGExecutionGroup(
                    target_order=tuple(sorted(layer_singletons, key=str)),
                    is_cyclic=False,
                )
            )
        for component_idx in current_layer:
            for dependent_component in sorted(forward_edges[component_idx], key=lambda idx: [str(t) for t in components[idx]]):
                indegree[dependent_component] -= 1
                if indegree[dependent_component] == 0:
                    ready.append(dependent_component)
        ready.sort(key=lambda idx: [str(t) for t in components[idx]])

    return SuperDAGExecutionPlan(groups=tuple(groups))


def _extract_negative_named_blockers_from_expr(
    ontology_graph: Graph,
    expr: Identifier,
    *,
    visited: set[Identifier],
    blocker_classes: set[URIRef],
    skipped_axioms: set[str],
) -> None:
    if expr in visited:
        return
    visited.add(expr)

    complement_target = ontology_graph.value(expr, OWL.complementOf)
    if complement_target is not None:
        if isinstance(complement_target, URIRef) and not _is_datatype_term(complement_target):
            blocker_classes.add(complement_target)
        else:
            skipped_axioms.add(
                "complementOf(" + describe_owl_expression(ontology_graph, complement_target) + ")"
            )
        return

    if isinstance(expr, URIRef):
        for disjoint_expr in ontology_graph.objects(expr, OWL.disjointWith):
            if isinstance(disjoint_expr, URIRef) and not _is_datatype_term(disjoint_expr):
                blocker_classes.add(disjoint_expr)
            else:
                skipped_axioms.add(
                    "disjointWith(" + describe_owl_expression(ontology_graph, disjoint_expr) + ")"
                )
        for disjoint_expr in ontology_graph.subjects(OWL.disjointWith, expr):
            if disjoint_expr == expr:
                continue
            if isinstance(disjoint_expr, URIRef) and not _is_datatype_term(disjoint_expr):
                blocker_classes.add(disjoint_expr)
            else:
                skipped_axioms.add(
                    "disjointWith(" + describe_owl_expression(ontology_graph, disjoint_expr) + ")"
                )

    for head in ontology_graph.objects(expr, OWL.intersectionOf):
        if isinstance(head, BNode):
            for member in Collection(ontology_graph, head):
                _extract_negative_named_blockers_from_expr(
                    ontology_graph,
                    member,
                    visited=visited,
                    blocker_classes=blocker_classes,
                    skipped_axioms=skipped_axioms,
                )

    for sub_expr in ontology_graph.objects(expr, RDFS.subClassOf):
        _extract_negative_named_blockers_from_expr(
            ontology_graph,
            sub_expr,
            visited=visited,
            blocker_classes=blocker_classes,
            skipped_axioms=skipped_axioms,
        )
    for eq_expr in ontology_graph.objects(expr, OWL.equivalentClass):
        if eq_expr != expr:
            _extract_negative_named_blockers_from_expr(
                ontology_graph,
                eq_expr,
                visited=visited,
                blocker_classes=blocker_classes,
                skipped_axioms=skipped_axioms,
            )
    for eq_expr in ontology_graph.subjects(OWL.equivalentClass, expr):
        if eq_expr != expr:
            _extract_negative_named_blockers_from_expr(
                ontology_graph,
                eq_expr,
                visited=visited,
                blocker_classes=blocker_classes,
                skipped_axioms=skipped_axioms,
            )


def collect_negative_blocker_specs(
    ontology_graph: Graph,
    target_classes: Optional[Sequence[str | URIRef]] = None,
) -> Dict[URIRef, NegativeBlockerSpec]:
    target_terms = (
        [URIRef(term) if isinstance(term, str) else term for term in target_classes]
        if target_classes is not None
        else sorted(
            [
                class_term
                for class_term in _collect_named_class_terms(ontology_graph)
                if isinstance(class_term, URIRef) and _has_nontrivial_definition(ontology_graph, class_term)
            ],
            key=str,
        )
    )

    specs: Dict[URIRef, NegativeBlockerSpec] = {}
    functional_properties = _collect_functional_property_terms(ontology_graph)
    for target_term in target_terms:
        blocker_classes: set[URIRef] = set()
        blocker_nominal_members: List[Identifier] = []
        functional_data_requirements: List[Tuple[URIRef, Literal]] = []
        exact_property_requirements: List[Tuple[URIRef, Identifier]] = []
        skipped_axioms: set[str] = set()
        visited: set[Identifier] = set()

        for disjoint_expr in ontology_graph.objects(target_term, OWL.disjointWith):
            if isinstance(disjoint_expr, URIRef) and not _is_datatype_term(disjoint_expr):
                blocker_classes.add(disjoint_expr)
            else:
                skipped_axioms.add(
                    "disjointWith(" + describe_owl_expression(ontology_graph, disjoint_expr) + ")"
                )
        for disjoint_expr in ontology_graph.subjects(OWL.disjointWith, target_term):
            if disjoint_expr == target_term:
                continue
            if isinstance(disjoint_expr, URIRef) and not _is_datatype_term(disjoint_expr):
                blocker_classes.add(disjoint_expr)
            else:
                skipped_axioms.add(
                    "disjointWith(" + describe_owl_expression(ontology_graph, disjoint_expr) + ")"
                )

        for root_expr in _collect_target_root_expressions(ontology_graph, target_term):
            _extract_negative_named_blockers_from_expr(
                ontology_graph,
                root_expr,
                visited=visited,
                blocker_classes=blocker_classes,
                skipped_axioms=skipped_axioms,
            )
            blocker_nominal_members.extend(
                _extract_conjunctive_singleton_nominal_members(ontology_graph, root_expr)
            )
            functional_data_requirements.extend(
                _extract_conjunctive_functional_data_requirements(
                    ontology_graph,
                    root_expr,
                    functional_properties=functional_properties,
                )
            )
            exact_property_requirements.extend(
                _extract_conjunctive_exact_property_requirements(
                    ontology_graph,
                    root_expr,
                )
            )
        blocker_classes.discard(target_term)

        specs[target_term] = NegativeBlockerSpec(
            target_class=target_term,
            blocker_classes=sorted(blocker_classes, key=str),
            blocker_nominal_members=sorted(
                dict.fromkeys(blocker_nominal_members),
                key=_term_sort_key,
            ),
            functional_data_requirements=sorted(
                dict.fromkeys(functional_data_requirements),
                key=lambda item: (str(item[0]), item[1].n3()),
            ),
            exact_property_requirements=sorted(
                dict.fromkeys(exact_property_requirements),
                key=lambda item: (str(item[0]), _term_sort_key(item[1])),
            ),
            skipped_negative_axioms=sorted(skipped_axioms),
        )

    return specs


def _negative_fragment_has_disjunctive_structure(
    ontology_graph: Graph,
    expr: Identifier,
    *,
    visited: set[Identifier],
) -> bool:
    if expr in visited:
        return False
    visited.add(expr)

    if ontology_graph.value(expr, OWL.unionOf) is not None:
        return True

    for head in ontology_graph.objects(expr, OWL.intersectionOf):
        if isinstance(head, BNode):
            for member in Collection(ontology_graph, head):
                if _negative_fragment_has_disjunctive_structure(
                    ontology_graph,
                    member,
                    visited=visited,
                ):
                    return True

    for sub_expr in ontology_graph.objects(expr, RDFS.subClassOf):
        if _negative_fragment_has_disjunctive_structure(
            ontology_graph,
            sub_expr,
            visited=visited,
        ):
            return True
    for eq_expr in ontology_graph.objects(expr, OWL.equivalentClass):
        if eq_expr != expr and _negative_fragment_has_disjunctive_structure(
            ontology_graph,
            eq_expr,
            visited=visited,
        ):
            return True
    for eq_expr in ontology_graph.subjects(OWL.equivalentClass, expr):
        if eq_expr != expr and _negative_fragment_has_disjunctive_structure(
            ontology_graph,
            eq_expr,
            visited=visited,
        ):
            return True
    complement_target = ontology_graph.value(expr, OWL.complementOf)
    if complement_target is not None:
        if _negative_union_bridge_is_supported(ontology_graph, complement_target):
            return False
        if _negative_fragment_has_disjunctive_structure(
            ontology_graph,
            complement_target,
            visited=visited,
        ):
            return True
    return False


def collect_negative_fragment_support_status(
    ontology_graph: Graph,
    target_classes: Optional[Sequence[str | URIRef]] = None,
) -> Dict[URIRef, NegativeFragmentSupportStatus]:
    specs = collect_negative_blocker_specs(ontology_graph, target_classes)
    statuses: Dict[URIRef, NegativeFragmentSupportStatus] = {}
    for target_term, spec in specs.items():
        reasons: List[str] = []
        if spec.skipped_negative_axioms:
            reasons.append("unsupported negative blocker axioms")
        for root_expr in _collect_target_root_expressions(ontology_graph, target_term):
            if _negative_fragment_has_disjunctive_structure(
                ontology_graph,
                root_expr,
                visited=set(),
            ):
                reasons.append("disjunctive negative-side structure")
                break
        statuses[target_term] = NegativeFragmentSupportStatus(
            target_class=target_term,
            is_complete=not reasons,
            reasons=tuple(reasons),
        )
    return statuses


def collect_negative_fragment_completeness(
    ontology_graph: Graph,
    target_classes: Optional[Sequence[str | URIRef]] = None,
) -> Dict[URIRef, bool]:
    statuses = collect_negative_fragment_support_status(ontology_graph, target_classes)
    return {
        target_term: status.is_complete
        for target_term, status in statuses.items()
    }


def compile_normalized_sufficient_condition_to_dag(
    mapping: RDFKGraphMapping,
    condition: NormalizedSufficientCondition,
    *,
    compile_context: Optional[OntologyCompileContext] = None,
    intersection_agg: IntersectionAgg = IntersectionAgg.MIN,
    cardinality_agg: CardinalityAgg = CardinalityAgg.STRICT,
    allow_extended_cardinality: bool = True,
) -> ConstraintDAG:
    nodes: List[ConstraintNode] = []
    memo: Dict[NormalizedSufficientCondition, int] = {}
    restriction_memo: Dict[Tuple[str, URIRef, str, int], int] = {}
    inverse_props = compile_context.inverse_props if compile_context is not None else {}
    chains_by_conclusion = compile_context.chains_by_conclusion if compile_context is not None else {}
    transitive_props = compile_context.transitive_props if compile_context is not None else set()
    transitive_subproperty_closure = (
        compile_context.transitive_subproperty_closure if compile_context is not None else {}
    )

    def new_node(**kwargs) -> int:
        idx = len(nodes)
        node = ConstraintNode(idx=idx, **kwargs)
        nodes.append(node)
        return idx

    def transitive_subproperties(prop: URIRef) -> Tuple[URIRef, ...]:
        return transitive_subproperty_closure.get(prop, ())

    def compile_condition(term: NormalizedSufficientCondition) -> int:
        cached = memo.get(term)
        if cached is not None:
            return cached

        if term.kind == SufficientConditionKind.TOP:
            idx = new_node(ctype=ConstraintType.CONST)
        elif term.kind == SufficientConditionKind.ATOMIC_CLASS:
            if term.class_term is None or term.class_term not in mapping.class_to_idx:
                raise KeyError(f"Class {term.class_term} not present in class mapping.")
            idx = new_node(
                ctype=ConstraintType.ATOMIC_CLASS,
                class_idx=mapping.class_to_idx[term.class_term],
            )
        elif term.kind == SufficientConditionKind.NOMINAL:
            canonical_node_term = (
                mapping.sameas_canonical_map.get(term.node_term, term.node_term)
                if term.node_term is not None
                else None
            )
            if canonical_node_term is None or canonical_node_term not in mapping.node_to_idx:
                raise KeyError(f"Node {term.node_term} not present in node mapping.")
            idx = new_node(
                ctype=ConstraintType.NOMINAL,
                node_idx=mapping.node_to_idx[canonical_node_term],
            )
        elif term.kind == SufficientConditionKind.DATATYPE_CONSTRAINT:
            datatype_idx = None
            if term.datatype_term is not None:
                if term.datatype_term not in mapping.datatype_to_idx:
                    raise KeyError(f"Datatype {term.datatype_term} not present in datatype mapping.")
                datatype_idx = mapping.datatype_to_idx[term.datatype_term]
            idx = new_node(
                ctype=ConstraintType.DATATYPE_CONSTRAINT,
                datatype_idx=datatype_idx,
                numeric_min=term.numeric_min,
                numeric_max=term.numeric_max,
                min_inclusive=term.min_inclusive,
                max_inclusive=term.max_inclusive,
            )
        elif term.kind == SufficientConditionKind.HAS_SELF:
            if term.prop_term is None or term.prop_term not in mapping.prop_to_idx:
                raise KeyError(f"Property {term.prop_term} not present in property mapping.")
            idx = new_node(
                ctype=ConstraintType.HAS_SELF_RESTRICTION,
                prop_idx=mapping.prop_to_idx[term.prop_term],
                prop_direction=term.prop_direction,
            )
        elif term.kind == SufficientConditionKind.EXISTS:
            if term.prop_term is None or term.prop_term not in mapping.prop_to_idx:
                raise KeyError(f"Property {term.prop_term} not present in property mapping.")
            if len(term.children) != 1:
                raise ValueError("EXISTS sufficient conditions must have exactly one child.")
            child_idx = compile_condition(term.children[0])
            idx = compile_exists_family_restriction(
                prop=term.prop_term,
                prop_direction=term.prop_direction,
                child_idx=child_idx,
            )
        elif term.kind == SufficientConditionKind.UNION:
            child_indices = [compile_condition(child) for child in term.children]
            idx = new_node(
                ctype=ConstraintType.UNION,
                child_indices=child_indices,
            )
        elif term.kind == SufficientConditionKind.INTERSECTION:
            child_indices = [compile_condition(child) for child in term.children]
            idx = new_node(
                ctype=ConstraintType.INTERSECTION,
                child_indices=child_indices,
                intersection_agg=intersection_agg,
            )
        elif term.kind == SufficientConditionKind.MIN_CARDINALITY:
            if term.prop_term is None or term.prop_term not in mapping.prop_to_idx:
                raise KeyError(f"Property {term.prop_term} not present in property mapping.")
            if term.cardinality_target is None:
                raise ValueError("MIN_CARDINALITY sufficient conditions must provide a target.")
            if len(term.children) != 1:
                raise ValueError("MIN_CARDINALITY sufficient conditions must have exactly one child.")
            child_idx = compile_condition(term.children[0])
            if term.cardinality_target <= 1:
                idx = compile_exists_family_restriction(
                    prop=term.prop_term,
                    prop_direction=term.prop_direction,
                    child_idx=child_idx,
                )
                memo[term] = idx
                return idx
            if not allow_extended_cardinality:
                raise ValueError(
                    f"minCardinality({term.prop_term.n3()}, {term.cardinality_target}) is outside the current native fragment."
                )
            idx = new_node(
                ctype=ConstraintType.MIN_CARDINALITY_RESTRICTION,
                prop_idx=mapping.prop_to_idx[term.prop_term],
                prop_direction=term.prop_direction,
                cardinality_target=term.cardinality_target,
                cardinality_agg=cardinality_agg,
                child_indices=[child_idx],
            )
        else:
            raise ValueError(f"Unsupported sufficient condition kind: {term.kind}")

        memo[term] = idx
        return idx

    root_idx = compile_condition(condition)
    layers = _compute_layers(nodes)
    return ConstraintDAG(nodes=nodes, root_idx=root_idx, layers=layers)


def compile_sufficient_condition_dag(
    ontology_graph: Graph,
    mapping: RDFKGraphMapping,
    target_class: str | URIRef,
    *,
    rule_set: Optional[NormalizedSufficientRuleSet] = None,
    antecedents_by_consequent: Optional[Dict[URIRef, List[NormalizedSufficientCondition]]] = None,
    compile_context: Optional[OntologyCompileContext] = None,
    include_atomic_seed: bool = True,
    intersection_agg: IntersectionAgg = IntersectionAgg.MIN,
    cardinality_agg: CardinalityAgg = CardinalityAgg.STRICT,
    allow_extended_cardinality: bool = True,
) -> ConstraintDAG:
    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    rules = rule_set or collect_normalized_sufficient_condition_rules(ontology_graph)
    indexed_antecedents = (
        antecedents_by_consequent
        if antecedents_by_consequent is not None
        else index_normalized_sufficient_rules_by_consequent(rules)
    )
    antecedents = list(indexed_antecedents.get(target_term, ()))

    if include_atomic_seed:
        antecedents = [
            NormalizedSufficientCondition(
                kind=SufficientConditionKind.ATOMIC_CLASS,
                class_term=target_term,
            )
        ] + antecedents

    if not antecedents:
        raise ValueError(f"No sufficient-condition antecedents found for {target_term.n3()}.")

    if compile_context is None:
        compile_context = build_ontology_compile_context(ontology_graph)
    if len(antecedents) == 1:
        return compile_normalized_sufficient_condition_to_dag(
            mapping,
            antecedents[0],
            compile_context=compile_context,
            intersection_agg=intersection_agg,
            cardinality_agg=cardinality_agg,
            allow_extended_cardinality=allow_extended_cardinality,
        )

    nodes: List[ConstraintNode] = []
    memo: Dict[NormalizedSufficientCondition, int] = {}
    restriction_memo: Dict[Tuple[str, URIRef, str, int], int] = {}
    inverse_props = compile_context.inverse_props
    chains_by_conclusion = compile_context.chains_by_conclusion
    transitive_props = compile_context.transitive_props
    transitive_subproperty_closure = compile_context.transitive_subproperty_closure

    def new_node(**kwargs) -> int:
        idx = len(nodes)
        node = ConstraintNode(idx=idx, **kwargs)
        nodes.append(node)
        return idx

    def direct_exists_restriction_node(
        *,
        prop: URIRef,
        prop_direction: TraversalDirection,
        child_idx: int,
    ) -> int:
        ctype = (
            ConstraintType.EXISTS_TRANSITIVE_RESTRICTION
            if prop in transitive_props
            else ConstraintType.EXISTS_RESTRICTION
        )
        return new_node(
            ctype=ctype,
            prop_idx=mapping.prop_to_idx[prop],
            prop_direction=prop_direction,
            child_indices=[child_idx],
        )

    def transitive_subproperties(prop: URIRef) -> Tuple[URIRef, ...]:
        return transitive_subproperty_closure.get(prop, ())

    def compile_exists_family_restriction(
        *,
        prop: URIRef,
        prop_direction: TraversalDirection,
        child_idx: int,
        stack: Optional[set[Tuple[URIRef, str]]] = None,
    ) -> int:
        key = ("exists", prop, prop_direction.value, child_idx)
        cycle_key = (prop, prop_direction.value)
        if key in restriction_memo:
            return restriction_memo[key]

        active_stack = set() if stack is None else set(stack)
        if cycle_key in active_stack:
            idx = direct_exists_restriction_node(
                prop=prop,
                prop_direction=prop_direction,
                child_idx=child_idx,
            )
            restriction_memo[key] = idx
            return idx

        active_stack.add(cycle_key)
        branch_indices: List[int] = [
            direct_exists_restriction_node(
                prop=prop,
                prop_direction=prop_direction,
                child_idx=child_idx,
            )
        ]

        for subprop in transitive_subproperties(prop):
            if subprop not in mapping.prop_to_idx:
                continue
            branch_indices.append(
                compile_exists_family_restriction(
                    prop=subprop,
                    prop_direction=prop_direction,
                    child_idx=child_idx,
                    stack=active_stack,
                )
            )

        for inverse_prop in sorted(inverse_props.get(prop, ()), key=str):
            if inverse_prop not in mapping.prop_to_idx:
                continue
            inverse_direction = (
                TraversalDirection.BACKWARD
                if prop_direction == TraversalDirection.FORWARD
                else TraversalDirection.FORWARD
            )
            branch_indices.append(
                compile_exists_family_restriction(
                    prop=inverse_prop,
                    prop_direction=inverse_direction,
                    child_idx=child_idx,
                    stack=active_stack,
                )
            )

        for chain in chains_by_conclusion.get(prop, ()):
            if not all(chain_prop in mapping.prop_to_idx for chain_prop in chain):
                continue
            ordered_chain = chain if prop_direction == TraversalDirection.FORWARD else tuple(reversed(chain))
            nested_child_idx = child_idx
            for chain_prop in reversed(ordered_chain):
                nested_child_idx = compile_exists_family_restriction(
                    prop=chain_prop,
                    prop_direction=prop_direction,
                    child_idx=nested_child_idx,
                    stack=active_stack,
                )
            branch_indices.append(nested_child_idx)

        deduped_branches = list(dict.fromkeys(branch_indices))
        if len(deduped_branches) == 1:
            idx = deduped_branches[0]
        else:
            idx = new_node(
                ctype=ConstraintType.UNION,
                child_indices=deduped_branches,
            )
        restriction_memo[key] = idx
        return idx

    def compile_condition(term: NormalizedSufficientCondition) -> int:
        cached = memo.get(term)
        if cached is not None:
            return cached

        if term.kind == SufficientConditionKind.TOP:
            idx = new_node(ctype=ConstraintType.CONST)
        elif term.kind == SufficientConditionKind.ATOMIC_CLASS:
            if term.class_term is None or term.class_term not in mapping.class_to_idx:
                raise KeyError(f"Class {term.class_term} not present in class mapping.")
            idx = new_node(
                ctype=ConstraintType.ATOMIC_CLASS,
                class_idx=mapping.class_to_idx[term.class_term],
            )
        elif term.kind == SufficientConditionKind.NOMINAL:
            canonical_node_term = (
                mapping.sameas_canonical_map.get(term.node_term, term.node_term)
                if term.node_term is not None
                else None
            )
            if canonical_node_term is None or canonical_node_term not in mapping.node_to_idx:
                raise KeyError(f"Node {term.node_term} not present in node mapping.")
            idx = new_node(
                ctype=ConstraintType.NOMINAL,
                node_idx=mapping.node_to_idx[canonical_node_term],
            )
        elif term.kind == SufficientConditionKind.DATATYPE_CONSTRAINT:
            datatype_idx = None
            if term.datatype_term is not None:
                if term.datatype_term not in mapping.datatype_to_idx:
                    raise KeyError(f"Datatype {term.datatype_term} not present in datatype mapping.")
                datatype_idx = mapping.datatype_to_idx[term.datatype_term]
            idx = new_node(
                ctype=ConstraintType.DATATYPE_CONSTRAINT,
                datatype_idx=datatype_idx,
                numeric_min=term.numeric_min,
                numeric_max=term.numeric_max,
                min_inclusive=term.min_inclusive,
                max_inclusive=term.max_inclusive,
            )
        elif term.kind == SufficientConditionKind.HAS_SELF:
            if term.prop_term is None or term.prop_term not in mapping.prop_to_idx:
                raise KeyError(f"Property {term.prop_term} not present in property mapping.")
            idx = new_node(
                ctype=ConstraintType.HAS_SELF_RESTRICTION,
                prop_idx=mapping.prop_to_idx[term.prop_term],
                prop_direction=term.prop_direction,
            )
        elif term.kind == SufficientConditionKind.EXISTS:
            if term.prop_term is None or term.prop_term not in mapping.prop_to_idx:
                raise KeyError(f"Property {term.prop_term} not present in property mapping.")
            if len(term.children) != 1:
                raise ValueError("EXISTS sufficient conditions must have exactly one child.")
            child_idx = compile_condition(term.children[0])
            idx = compile_exists_family_restriction(
                prop=term.prop_term,
                prop_direction=term.prop_direction,
                child_idx=child_idx,
            )
        elif term.kind == SufficientConditionKind.UNION:
            child_indices = [compile_condition(child) for child in term.children]
            idx = new_node(
                ctype=ConstraintType.UNION,
                child_indices=child_indices,
            )
        elif term.kind == SufficientConditionKind.INTERSECTION:
            child_indices = [compile_condition(child) for child in term.children]
            idx = new_node(
                ctype=ConstraintType.INTERSECTION,
                child_indices=child_indices,
                intersection_agg=intersection_agg,
            )
        elif term.kind == SufficientConditionKind.MIN_CARDINALITY:
            if term.prop_term is None or term.prop_term not in mapping.prop_to_idx:
                raise KeyError(f"Property {term.prop_term} not present in property mapping.")
            if term.cardinality_target is None:
                raise ValueError("MIN_CARDINALITY sufficient conditions must provide a target.")
            if len(term.children) != 1:
                raise ValueError("MIN_CARDINALITY sufficient conditions must have exactly one child.")
            child_idx = compile_condition(term.children[0])
            if term.cardinality_target <= 1:
                idx = compile_exists_family_restriction(
                    prop=term.prop_term,
                    prop_direction=term.prop_direction,
                    child_idx=child_idx,
                )
                memo[term] = idx
                return idx
            if not allow_extended_cardinality:
                raise ValueError(
                    f"minCardinality({term.prop_term.n3()}, {term.cardinality_target}) is outside the current native fragment."
                )
            idx = new_node(
                ctype=ConstraintType.MIN_CARDINALITY_RESTRICTION,
                prop_idx=mapping.prop_to_idx[term.prop_term],
                prop_direction=term.prop_direction,
                cardinality_target=term.cardinality_target,
                cardinality_agg=cardinality_agg,
                child_indices=[child_idx],
            )
        else:
            raise ValueError(f"Unsupported sufficient condition kind: {term.kind}")

        memo[term] = idx
        return idx

    antecedent_roots = list(dict.fromkeys(compile_condition(antecedent) for antecedent in antecedents))
    if len(antecedent_roots) == 1:
        root_idx = antecedent_roots[0]
    else:
        root_idx = new_node(ctype=ConstraintType.UNION, child_indices=antecedent_roots)
    layers = _compute_layers(nodes)
    return ConstraintDAG(nodes=nodes, root_idx=root_idx, layers=layers)


def _expression_entails_target_class(
    ontology_graph: Graph,
    expr: Identifier,
    target_term: URIRef,
    subclass_supers: Dict[URIRef, set[URIRef]],
    memo: Optional[Dict[Tuple[str, str], bool]] = None,
    active_pairs: Optional[set[Tuple[str, str]]] = None,
    compile_context: Optional[OntologyCompileContext] = None,
) -> bool:
    """
    Conservative entailment check for the supported positive fragment.

    This is used only for query-time domain/range augmentation, so it is
    intentionally incomplete but should stay sound for the cases it returns
    True on.
    """

    if memo is None:
        memo = {}
    if active_pairs is None:
        active_pairs = set()

    lhs_key = describe_owl_expression(ontology_graph, expr)
    rhs_key = describe_owl_expression(ontology_graph, target_term)
    key = (lhs_key, rhs_key)
    if key in memo:
        return memo[key]
    if key in active_pairs:
        return False

    active_pairs.add(key)
    result = False

    if expr == target_term or lhs_key == rhs_key:
        result = True
    else:
        target_roots = _collect_target_root_expressions(
            ontology_graph,
            target_term,
            dependency_analysis=(
                compile_context.dependency_analysis if compile_context is not None else None
            ),
            compile_context=compile_context,
        )
        if target_roots and all(
            _expression_entails_expression(
                ontology_graph,
                expr,
                root,
                subclass_supers,
                memo,
                active_pairs,
                compile_context,
            )
            for root in target_roots
        ):
            result = True
        elif isinstance(expr, URIRef):
            result = target_term in subclass_supers.get(expr, set())
        elif isinstance(expr, BNode):
            expr_union = ontology_graph.value(expr, OWL.unionOf)
            expr_intersection = ontology_graph.value(expr, OWL.intersectionOf)
            if isinstance(expr_union, BNode):
                result = all(
                    _expression_entails_target_class(
                        ontology_graph,
                        member,
                        target_term,
                        subclass_supers,
                        memo,
                        active_pairs,
                        compile_context,
                    )
                    for member in Collection(ontology_graph, expr_union)
                )
            elif isinstance(expr_intersection, BNode):
                result = any(
                    _expression_entails_target_class(
                        ontology_graph,
                        member,
                        target_term,
                        subclass_supers,
                        memo,
                        active_pairs,
                        compile_context,
                    )
                    for member in Collection(ontology_graph, expr_intersection)
                )

    active_pairs.remove(key)
    memo[key] = result
    return result


def _expression_entails_expression(
    ontology_graph: Graph,
    lhs: Identifier,
    rhs: Identifier,
    subclass_supers: Dict[URIRef, set[URIRef]],
    memo: Optional[Dict[Tuple[str, str], bool]] = None,
    active_pairs: Optional[set[Tuple[str, str]]] = None,
    compile_context: Optional[OntologyCompileContext] = None,
) -> bool:
    if memo is None:
        memo = {}
    if active_pairs is None:
        active_pairs = set()

    lhs_key = describe_owl_expression(ontology_graph, lhs)
    rhs_key = describe_owl_expression(ontology_graph, rhs)
    key = (lhs_key, rhs_key)
    if key in memo:
        return memo[key]
    if key in active_pairs:
        return False

    active_pairs.add(key)
    result = False

    if lhs == rhs or lhs_key == rhs_key:
        result = True
    elif isinstance(rhs, URIRef):
        result = _expression_entails_target_class(
            ontology_graph,
            lhs,
            rhs,
            subclass_supers,
            memo,
            active_pairs,
            compile_context,
        )
    else:
        rhs_union = ontology_graph.value(rhs, OWL.unionOf)
        rhs_intersection = ontology_graph.value(rhs, OWL.intersectionOf)

        if isinstance(rhs_union, BNode):
            rhs_members = list(Collection(ontology_graph, rhs_union))
            if isinstance(lhs, BNode):
                lhs_union = ontology_graph.value(lhs, OWL.unionOf)
                if isinstance(lhs_union, BNode):
                    lhs_members = list(Collection(ontology_graph, lhs_union))
                    result = all(
                        _expression_entails_expression(
                            ontology_graph,
                            member,
                            rhs,
                            subclass_supers,
                            memo,
                            active_pairs,
                        )
                        for member in lhs_members
                    )
                else:
                    result = any(
                        _expression_entails_expression(
                            ontology_graph,
                            lhs,
                            member,
                            subclass_supers,
                            memo,
                            active_pairs,
                        )
                        for member in rhs_members
                    )
            else:
                result = any(
                    _expression_entails_expression(
                        ontology_graph,
                        lhs,
                        member,
                        subclass_supers,
                        memo,
                        active_pairs,
                        compile_context,
                    )
                    for member in rhs_members
                )
        elif isinstance(rhs_intersection, BNode):
            rhs_members = list(Collection(ontology_graph, rhs_intersection))
            result = all(
                    _expression_entails_expression(
                        ontology_graph,
                        lhs,
                        member,
                        subclass_supers,
                        memo,
                        active_pairs,
                        compile_context,
                    )
                for member in rhs_members
            )
        elif isinstance(lhs, BNode):
            lhs_union = ontology_graph.value(lhs, OWL.unionOf)
            lhs_intersection = ontology_graph.value(lhs, OWL.intersectionOf)

            if isinstance(lhs_union, BNode):
                lhs_members = list(Collection(ontology_graph, lhs_union))
                result = all(
                    _expression_entails_expression(
                        ontology_graph,
                        member,
                        rhs,
                        subclass_supers,
                        memo,
                        active_pairs,
                        compile_context,
                    )
                    for member in lhs_members
                )
            elif isinstance(lhs_intersection, BNode):
                lhs_members = list(Collection(ontology_graph, lhs_intersection))
                result = any(
                    _expression_entails_expression(
                        ontology_graph,
                        member,
                        rhs,
                        subclass_supers,
                        memo,
                        active_pairs,
                        compile_context,
                    )
                    for member in lhs_members
                )

    active_pairs.remove(key)
    memo[key] = result
    return result
    return None


def query_target_is_obviously_supported(
    ontology_graph: Graph,
    mapping: RDFKGraphMapping,
    target_class: str | URIRef,
    *,
    augment_property_domain_range: bool = False,
    compile_context: Optional[OntologyCompileContext] = None,
) -> bool:
    """
    Conservative fast-path check for query target support.

    `True` means the target appears to use only compiler-supported structures
    over terms present in the current mapping. `False` means "unsupported or
    uncertain", and callers should fall back to the full compiler.
    """

    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    if compile_context is None:
        compile_context = build_ontology_compile_context(ontology_graph)

    canonical_map = compile_context.dependency_analysis.canonical_map
    class_equivalence_members = compile_context.dependency_analysis.equivalence_members
    sameas_equivalence_map = compile_context.sameas_equivalence_map
    property_axioms = compile_context.property_axioms
    subclass_supers = compile_context.subclass_supers
    target_canonical = canonical_map.get(target_term, target_term)
    support_cache_key = (target_canonical, augment_property_domain_range)
    cached_target_support = compile_context.target_support_cache.get(support_cache_key)
    if cached_target_support is not None:
        return cached_target_support

    memo = compile_context.expression_support_cache
    active_exprs: set[Identifier] = set()

    def term_has_nominal_witness(term: Identifier) -> bool:
        expanded_members = sameas_equivalence_map.get(term, [term])
        return any(expanded_member in mapping.node_to_idx for expanded_member in expanded_members)

    def expr_supported(expr: Identifier) -> bool:
        cached = memo.get(expr)
        if cached is not None:
            return cached
        if expr in active_exprs:
            if isinstance(expr, URIRef):
                canonical_expr = canonical_map.get(expr, expr)
                return canonical_expr in mapping.class_to_idx or expr in mapping.node_to_idx
            return False

        active_exprs.add(expr)
        result = False
        try:
            if _parse_datatype_restriction(ontology_graph, expr, mapping) is not None:
                result = True
            elif isinstance(expr, Literal):
                result = expr in mapping.node_to_idx
            elif isinstance(expr, URIRef):
                canonical_expr = canonical_map.get(expr, expr)
                result = canonical_expr in mapping.class_to_idx or expr in mapping.node_to_idx
            elif isinstance(expr, BNode):
                one_of_heads = list(ontology_graph.objects(expr, OWL.oneOf))
                if one_of_heads:
                    member_count = 0
                    result = True
                    for head in one_of_heads:
                        members = _rdf_list_members(ontology_graph, head)
                        if not members:
                            result = False
                            break
                        for member in members:
                            member_count += 1
                            if not term_has_nominal_witness(member):
                                result = False
                                break
                        if not result:
                            break
                    result = result and member_count > 0
                else:
                    union_heads = list(ontology_graph.objects(expr, OWL.unionOf))
                    if union_heads:
                        members = [member for head in union_heads for member in _rdf_list_members(ontology_graph, head)]
                        result = bool(members) and all(expr_supported(member) for member in members)
                    else:
                        intersection_heads = list(ontology_graph.objects(expr, OWL.intersectionOf))
                        if intersection_heads:
                            members = [
                                member
                                for head in intersection_heads
                                for member in _rdf_list_members(ontology_graph, head)
                            ]
                            result = bool(members) and all(expr_supported(member) for member in members)
                        else:
                            complement_targets = list(ontology_graph.objects(expr, OWL.complementOf))
                            if complement_targets:
                                result = len(complement_targets) == 1 and expr_supported(complement_targets[0])
                            else:
                                restriction_types = set(ontology_graph.objects(expr, RDF.type))
                                if OWL.Restriction in restriction_types:
                                    prop_expr = ontology_graph.value(expr, OWL.onProperty)
                                    try:
                                        prop, _prop_direction = _resolve_property_expression(ontology_graph, prop_expr)
                                    except ValueError:
                                        result = False
                                    else:
                                        if prop not in mapping.prop_to_idx:
                                            result = False
                                        else:
                                            some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
                                            all_filler = ontology_graph.value(expr, OWL.allValuesFrom)
                                            has_value = ontology_graph.value(expr, OWL.hasValue)
                                            has_self = _literal_to_bool(ontology_graph.value(expr, OWL.hasSelf))
                                            min_card = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.minCardinality))
                                            max_card = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.maxCardinality))
                                            exact_card = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.cardinality))
                                            min_qualified = _literal_to_nonnegative_int(
                                                ontology_graph.value(expr, OWL.minQualifiedCardinality)
                                            )
                                            max_qualified = _literal_to_nonnegative_int(
                                                ontology_graph.value(expr, OWL.maxQualifiedCardinality)
                                            )
                                            exact_qualified = _literal_to_nonnegative_int(
                                                ontology_graph.value(expr, OWL.qualifiedCardinality)
                                            )
                                            on_class = ontology_graph.value(expr, OWL.onClass)

                                            if some_filler is not None:
                                                result = expr_supported(some_filler)
                                            elif all_filler is not None:
                                                result = expr_supported(all_filler)
                                            elif has_value is not None:
                                                result = expr_supported(has_value)
                                            elif has_self is True:
                                                result = True
                                            elif min_card is not None or max_card is not None or exact_card is not None:
                                                result = len(
                                                    [
                                                        term
                                                        for term in (min_card, max_card, exact_card)
                                                        if term is not None
                                                    ]
                                                ) == 1
                                            elif (
                                                min_qualified is not None
                                                or max_qualified is not None
                                                or exact_qualified is not None
                                            ):
                                                result = (
                                                    len(
                                                        [
                                                            term
                                                            for term in (
                                                                min_qualified,
                                                                max_qualified,
                                                                exact_qualified,
                                                            )
                                                            if term is not None
                                                        ]
                                                    )
                                                    == 1
                                                    and on_class is not None
                                                    and expr_supported(on_class)
                                                )

            memo[expr] = result
            return result
        finally:
            active_exprs.discard(expr)

    target_component = class_equivalence_members.get(target_canonical, [target_term])
    saw_root = False
    target_roots = _collect_target_root_expressions(
        ontology_graph,
        target_term,
        dependency_analysis=compile_context.dependency_analysis,
        compile_context=compile_context,
    )
    if target_roots:
        for expr in target_roots:
            saw_root = True
            if not expr_supported(expr):
                compile_context.target_support_cache[support_cache_key] = False
                return False
    if not saw_root and not expr_supported(target_term):
        compile_context.target_support_cache[support_cache_key] = False
        return False

    if not augment_property_domain_range:
        compile_context.target_support_cache[support_cache_key] = True
        return True

    entailment_memo = compile_context.entailment_cache
    for prop, axioms in property_axioms.items():
        if prop not in mapping.prop_to_idx:
            compile_context.target_support_cache[support_cache_key] = False
            return False
        if any(
            _expression_entails_target_class(
                ontology_graph,
                expr,
                target_term,
                subclass_supers,
                entailment_memo,
                compile_context=compile_context,
            )
            for expr in axioms.domain_expressions
        ):
            for range_expr in axioms.range_expressions:
                if not expr_supported(range_expr):
                    compile_context.target_support_cache[support_cache_key] = False
                    return False
        if any(
            _expression_entails_target_class(
                ontology_graph,
                expr,
                target_term,
                subclass_supers,
                entailment_memo,
                compile_context=compile_context,
            )
            for expr in axioms.range_expressions
        ):
            for domain_expr in axioms.domain_expressions:
                if not expr_supported(domain_expr):
                    compile_context.target_support_cache[support_cache_key] = False
                    return False

    compile_context.target_support_cache[support_cache_key] = True
    return True


def _compute_layers(nodes: List[ConstraintNode]) -> List[List[int]]:
    depth_cache: Dict[int, int] = {}

    def depth(node_idx: int) -> int:
        if node_idx in depth_cache:
            return depth_cache[node_idx]

        child_indices = nodes[node_idx].child_indices or []
        if not child_indices:
            result = 0
        else:
            result = 1 + max(depth(child_idx) for child_idx in child_indices)
        depth_cache[node_idx] = result
        return result

    max_depth = 0
    for idx in range(len(nodes)):
        max_depth = max(max_depth, depth(idx))

    layers: List[List[int]] = [[] for _ in range(max_depth + 1)]
    for idx in range(len(nodes)):
        layers[depth(idx)].append(idx)
    return layers


def _constraint_node_merge_key(
    node: ConstraintNode,
    merged_child_indices: Tuple[int, ...],
) -> Tuple[object, ...]:
    normalized_children = merged_child_indices
    if node.ctype in {ConstraintType.INTERSECTION, ConstraintType.UNION}:
        normalized_children = tuple(sorted(normalized_children))
    return (
        node.ctype,
        node.class_idx,
        node.node_idx,
        node.datatype_idx,
        node.numeric_min,
        node.numeric_max,
        node.min_inclusive,
        node.max_inclusive,
        node.prop_idx,
        node.prop_direction.value,
        node.cardinality_target,
        node.cardinality_delta,
        node.cardinality_agg.value if node.cardinality_agg is not None else None,
        normalized_children,
        node.intersection_agg.value if node.intersection_agg is not None else None,
        node.scale_factor,
    )


def merge_constraint_dags(
    dags_by_target: Dict[URIRef, ConstraintDAG],
) -> MergedConstraintDAG:
    if not dags_by_target:
        raise ValueError("merge_constraint_dags requires at least one DAG.")

    merged_nodes: List[ConstraintNode] = []
    key_to_merged_idx: Dict[Tuple[object, ...], int] = {}

    def merge_node(dag: ConstraintDAG, node_idx: int) -> int:
        node = dag.nodes[node_idx]
        merged_child_indices = tuple(
            merge_node(dag, child_idx)
            for child_idx in (node.child_indices or [])
        )
        key = _constraint_node_merge_key(node, merged_child_indices)
        existing_idx = key_to_merged_idx.get(key)
        if existing_idx is not None:
            return existing_idx

        new_idx = len(merged_nodes)
        merged_nodes.append(
            ConstraintNode(
                idx=new_idx,
                ctype=node.ctype,
                class_idx=node.class_idx,
                node_idx=node.node_idx,
                datatype_idx=node.datatype_idx,
                numeric_min=node.numeric_min,
                numeric_max=node.numeric_max,
                min_inclusive=node.min_inclusive,
                max_inclusive=node.max_inclusive,
                prop_idx=node.prop_idx,
                prop_direction=node.prop_direction,
                cardinality_target=node.cardinality_target,
                cardinality_delta=node.cardinality_delta,
                cardinality_agg=node.cardinality_agg,
                child_indices=list(merged_child_indices) if merged_child_indices else None,
                intersection_agg=node.intersection_agg,
                scale_factor=node.scale_factor,
            )
        )
        key_to_merged_idx[key] = new_idx
        return new_idx

    target_order = tuple(sorted(dags_by_target.keys(), key=str))
    root_indices = tuple(merge_node(dags_by_target[target], dags_by_target[target].root_idx) for target in target_order)
    merged_dag = ConstraintDAG(
        nodes=merged_nodes,
        root_idx=root_indices[0],
        layers=_compute_layers(merged_nodes),
    )
    return MergedConstraintDAG(
        dag=merged_dag,
        target_order=target_order,
        root_indices=root_indices,
    )


def describe_constraint_dag(dag: ConstraintDAG, mapping: Optional[RDFKGraphMapping] = None) -> str:
    lines = [f"root_idx={dag.root_idx}", f"layers={dag.layers}", "nodes:"]
    for node in dag.nodes:
        parts = [f"idx={node.idx}", f"ctype={node.ctype.name}"]
        if node.class_idx is not None:
            if mapping is not None and 0 <= node.class_idx < len(mapping.class_terms):
                parts.append(f"class={mapping.class_terms[node.class_idx].n3()}")
            else:
                parts.append(f"class_idx={node.class_idx}")
        if node.node_idx is not None:
            if mapping is not None and 0 <= node.node_idx < len(mapping.node_terms):
                term = mapping.node_terms[node.node_idx]
                parts.append(f"node={term.n3() if hasattr(term, 'n3') else term}")
            else:
                parts.append(f"node_idx={node.node_idx}")
        if node.datatype_idx is not None:
            if mapping is not None and 0 <= node.datatype_idx < len(mapping.datatype_terms):
                parts.append(f"datatype={mapping.datatype_terms[node.datatype_idx].n3()}")
            else:
                parts.append(f"datatype_idx={node.datatype_idx}")
        if node.numeric_min is not None:
            op = ">=" if node.min_inclusive else ">"
            parts.append(f"{op}{node.numeric_min}")
        if node.numeric_max is not None:
            op = "<=" if node.max_inclusive else "<"
            parts.append(f"{op}{node.numeric_max}")
        if node.prop_idx is not None:
            if mapping is not None and 0 <= node.prop_idx < len(mapping.prop_terms):
                parts.append(f"prop={mapping.prop_terms[node.prop_idx].n3()}")
            else:
                parts.append(f"prop_idx={node.prop_idx}")
            if node.prop_direction != TraversalDirection.FORWARD:
                parts.append(f"dir={node.prop_direction.value}")
        if node.cardinality_target is not None:
            parts.append(f"target={node.cardinality_target}")
        if node.cardinality_delta is not None:
            parts.append(f"delta={node.cardinality_delta}")
        if node.cardinality_agg != CardinalityAgg.STRICT:
            parts.append(f"card_agg={node.cardinality_agg.value}")
        if node.child_indices:
            parts.append(f"children={node.child_indices}")
        if node.intersection_agg is not None:
            parts.append(f"agg={node.intersection_agg.value}")
        if node.scale_factor is not None:
            parts.append(f"scale={node.scale_factor}")
        lines.append("  - " + ", ".join(parts))
    return "\n".join(lines)


def build_dag_dependency_report(
    ontology_graph: Graph,
    mapping: RDFKGraphMapping,
    target_class: str | URIRef,
    *,
    intersection_agg: IntersectionAgg = IntersectionAgg.MIN,
    cardinality_agg: CardinalityAgg = CardinalityAgg.STRICT,
    augment_property_domain_range: bool = False,
    compile_context: Optional[OntologyCompileContext] = None,
) -> DAGDependencyReport:
    """
    Compile a target class and derive per-DAG-node dependency closures.

    This makes the query dependency structure explicit at the DAG-node level so
    helper materialization passes can share one target-aware dependency source.
    """

    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    dag = compile_class_to_dag(
        ontology_graph,
        mapping,
        target_term,
        intersection_agg=intersection_agg,
        cardinality_agg=cardinality_agg,
        augment_property_domain_range=augment_property_domain_range,
        compile_context=compile_context,
    )

    node_dependencies: Dict[int, DAGNodeDependency] = {}
    inferable_cache: Dict[URIRef, bool] = {}

    for layer in dag.layers:
        for node_idx in layer:
            node = dag.nodes[node_idx]
            direct_class_terms: List[Identifier] = []
            direct_property_terms: List[URIRef] = []

            if node.class_idx is not None and 0 <= node.class_idx < len(mapping.class_terms):
                direct_class_terms.append(mapping.class_terms[node.class_idx])
            if node.prop_idx is not None and 0 <= node.prop_idx < len(mapping.prop_terms):
                direct_property_terms.append(mapping.prop_terms[node.prop_idx])

            subtree_class_terms: set[Identifier] = set(direct_class_terms)
            subtree_property_terms: set[URIRef] = set(direct_property_terms)

            for child_idx in node.child_indices or []:
                child_dep = node_dependencies[child_idx]
                subtree_class_terms.update(child_dep.subtree_class_terms)
                subtree_property_terms.update(child_dep.subtree_property_terms)

            subtree_inferable_named_classes: set[URIRef] = set()
            for class_term in subtree_class_terms:
                if not isinstance(class_term, URIRef):
                    continue
                if class_term not in inferable_cache:
                    inferable_cache[class_term] = _has_nontrivial_definition(ontology_graph, class_term)
                if inferable_cache[class_term]:
                    subtree_inferable_named_classes.add(class_term)

            node_dependencies[node_idx] = DAGNodeDependency(
                idx=node_idx,
                ctype=node.ctype,
                direct_class_terms=sorted(direct_class_terms, key=_term_sort_key),
                direct_property_terms=sorted(direct_property_terms, key=str),
                subtree_class_terms=sorted(subtree_class_terms, key=_term_sort_key),
                subtree_property_terms=sorted(subtree_property_terms, key=str),
                subtree_inferable_named_classes=sorted(subtree_inferable_named_classes, key=str),
            )

    root_dep = node_dependencies[dag.root_idx]
    referenced_named_classes = sorted(
        {
            class_term
            for class_term in root_dep.subtree_class_terms
            if isinstance(class_term, URIRef)
        }
        | {target_term},
        key=str,
    )

    inferable_named_classes = sorted(
        {
            class_term
            for class_term in root_dep.subtree_inferable_named_classes
            if isinstance(class_term, URIRef)
        },
        key=str,
    )
    if _has_nontrivial_definition(ontology_graph, target_term) and target_term not in inferable_named_classes:
        inferable_named_classes.append(target_term)
        inferable_named_classes.sort(key=str)

    return DAGDependencyReport(
        target_class=target_term,
        dag=dag,
        node_dependencies=node_dependencies,
        referenced_named_classes=referenced_named_classes,
        inferable_named_classes=inferable_named_classes,
        referenced_properties=root_dep.subtree_property_terms,
    )


def describe_dag_dependency_report(report: DAGDependencyReport) -> str:
    lines = [
        f"target_class={report.target_class.n3()}",
        f"referenced_named_classes={[term.n3() for term in report.referenced_named_classes]}",
        f"inferable_named_classes={[term.n3() for term in report.inferable_named_classes]}",
        f"referenced_properties={[term.n3() for term in report.referenced_properties]}",
        "node_dependencies:",
    ]
    for node_idx in sorted(report.node_dependencies):
        node_dep = report.node_dependencies[node_idx]
        parts = [
            f"idx={node_dep.idx}",
            f"ctype={node_dep.ctype.name}",
        ]
        if node_dep.direct_class_terms:
            parts.append(
                "direct_classes=" + "[" + ", ".join(_render.n3() if hasattr(_render, "n3") else str(_render) for _render in node_dep.direct_class_terms) + "]"
            )
        if node_dep.direct_property_terms:
            parts.append(
                "direct_props="
                + "["
                + ", ".join(
                    (
                        term.n3()
                        if report.dag.nodes[node_dep.idx].prop_direction == TraversalDirection.FORWARD
                        else f"{term.n3()}^-1"
                    )
                    for term in node_dep.direct_property_terms
                )
                + "]"
            )
        if node_dep.subtree_inferable_named_classes:
            parts.append(
                "subtree_inferable="
                + "["
                + ", ".join(term.n3() for term in node_dep.subtree_inferable_named_classes)
                + "]"
            )
        lines.append("  - " + ", ".join(parts))
    return "\n".join(lines)


def compile_class_to_dag(
    ontology_graph: Graph,
    mapping: RDFKGraphMapping,
    target_class: str | URIRef,
    *,
    intersection_agg: IntersectionAgg = IntersectionAgg.MIN,
    cardinality_agg: CardinalityAgg = CardinalityAgg.STRICT,
    fuzzy_disjointness: bool = False,
    flatten_intersections: bool = False,
    augment_property_domain_range: bool = False,
    dependency_analysis: Optional[NamedClassDependencyAnalysis] = None,
    compile_context: Optional[OntologyCompileContext] = None,
    allow_extended_cardinality: bool = True,
) -> ConstraintDAG:
    """
    Compile a small OWL fragment into a ConstraintDAG.

    Supported fragments:
    - named atomic classes
    - `owl:oneOf` nominals
    - `owl:hasValue` / datatype hasValue
    - `owl:unionOf`
    - direct datatype fillers such as `xsd:integer`
    - `owl:onDatatype` + `owl:withRestrictions` with basic numeric facets
    - `rdfs:subClassOf`
    - `owl:equivalentClass`
    - `owl:intersectionOf`
    - `owl:complementOf`
    - `owl:disjointWith` for direct class disjointness
    - `owl:Restriction` with `owl:onProperty` + `owl:someValuesFrom`
    - `owl:Restriction` with `owl:onProperty` + `owl:allValuesFrom`
    - `owl:minCardinality`, `owl:maxCardinality`, `owl:cardinality`
    - `owl:minQualifiedCardinality`, `owl:maxQualifiedCardinality`, `owl:qualifiedCardinality`
    """

    target_term = URIRef(target_class) if isinstance(target_class, str) else target_class
    if compile_context is not None:
        if dependency_analysis is None:
            dependency_analysis = compile_context.dependency_analysis
    if dependency_analysis is None:
        class_equivalence_members = collect_named_class_equivalence_members(ontology_graph)
        canonical_class_map = {
            member: min(members, key=str)
            for members in class_equivalence_members.values()
            for member in members
        }
    else:
        class_equivalence_members = dependency_analysis.equivalence_members
        canonical_class_map = dependency_analysis.canonical_map
    nodes: List[ConstraintNode] = []
    memo: Dict[Identifier, int] = {}
    if compile_context is None:
        direct_subs = _collect_direct_subproperties(ontology_graph)
        transitive_subproperty_closure: Dict[URIRef, Tuple[URIRef, ...]] = {}
        inverse_props = _collect_inverse_properties(ontology_graph)
        chains_by_conclusion = _collect_property_chains(ontology_graph)
        transitive_props = _collect_transitive_properties(ontology_graph)
        functional_props = _collect_functional_property_terms_from_graph(ontology_graph)
        sameas_equivalence_map = collect_sameas_equivalence_map(ontology_graph)
        for prop in direct_subs:
            seen: set[URIRef] = set()
            stack = list(direct_subs.get(prop, ()))
            while stack:
                child = stack.pop()
                if child in seen:
                    continue
                seen.add(child)
                stack.extend(direct_subs.get(child, ()))
            transitive_subproperty_closure[prop] = tuple(sorted(seen, key=str))
    else:
        direct_subs = compile_context.direct_subs
        transitive_subproperty_closure = compile_context.transitive_subproperty_closure
        inverse_props = compile_context.inverse_props
        chains_by_conclusion = compile_context.chains_by_conclusion
        transitive_props = compile_context.transitive_props
        functional_props = compile_context.functional_props
        sameas_equivalence_map = compile_context.sameas_equivalence_map
    restriction_memo: Dict[Tuple[str, URIRef, str, int], int] = {}
    active_exprs: set[Identifier] = set()

    def new_node(**kwargs) -> int:
        idx = len(nodes)
        node = ConstraintNode(idx=idx, **kwargs)
        nodes.append(node)
        return idx

    def new_intersection(
        child_indices: Sequence[int],
        *,
        agg: Optional[IntersectionAgg] = None,
    ) -> int:
        deduped_children = list(dict.fromkeys(child_indices))
        effective_agg = intersection_agg if agg is None else agg
        if flatten_intersections:
            flattened_children: List[int] = []
            for child_idx in deduped_children:
                child_node = nodes[child_idx]
                if (
                    child_node.ctype == ConstraintType.INTERSECTION
                    and (child_node.intersection_agg or IntersectionAgg.MIN) == effective_agg
                    and child_node.child_indices
                ):
                    flattened_children.extend(child_node.child_indices)
                else:
                    flattened_children.append(child_idx)
            deduped_children = list(dict.fromkeys(flattened_children))

        if not deduped_children:
            return top_node()
        if len(deduped_children) == 1:
            return deduped_children[0]
        return new_node(
            ctype=ConstraintType.INTERSECTION,
            child_indices=deduped_children,
            intersection_agg=effective_agg,
        )

    top_idx: Optional[int] = None

    def top_node() -> int:
        nonlocal top_idx
        if top_idx is None:
            top_idx = new_node(ctype=ConstraintType.CONST)
        return top_idx

    def direct_restriction_node(
        *,
        prop: URIRef,
        prop_direction: TraversalDirection,
        child_idx: int,
        universal: bool,
    ) -> int:
        if universal:
            ctype = ConstraintType.FORALL_RESTRICTION
        elif prop in transitive_props:
            ctype = ConstraintType.EXISTS_TRANSITIVE_RESTRICTION
        else:
            ctype = ConstraintType.EXISTS_RESTRICTION
        return new_node(
            ctype=ctype,
            prop_idx=mapping.prop_to_idx[prop],
            prop_direction=prop_direction,
            child_indices=[child_idx],
        )

    def transitive_subproperties(prop: URIRef) -> Tuple[URIRef, ...]:
        return transitive_subproperty_closure.get(prop, ())

    def compile_property_restriction(
        *,
        prop: URIRef,
        prop_direction: TraversalDirection,
        child_idx: int,
        universal: bool,
        stack: Optional[set[Tuple[str, URIRef, str]]] = None,
    ) -> int:
        key = (
            "forall" if universal else "exists",
            prop,
            prop_direction.value,
            child_idx,
        )
        cycle_key = (
            "forall" if universal else "exists",
            prop,
            prop_direction.value,
        )
        if key in restriction_memo:
            return restriction_memo[key]

        active_stack = set() if stack is None else set(stack)
        if cycle_key in active_stack:
            idx = direct_restriction_node(
                prop=prop,
                prop_direction=prop_direction,
                child_idx=child_idx,
                universal=universal,
            )
            restriction_memo[key] = idx
            return idx

        active_stack.add(cycle_key)
        branch_indices: List[int] = [
            direct_restriction_node(
                prop=prop,
                prop_direction=prop_direction,
                child_idx=child_idx,
                universal=universal,
            )
        ]

        for subprop in transitive_subproperties(prop):
            if subprop not in mapping.prop_to_idx:
                continue
            branch_indices.append(
                compile_property_restriction(
                    prop=subprop,
                    prop_direction=prop_direction,
                    child_idx=child_idx,
                    universal=universal,
                    stack=active_stack,
                )
            )

        for inverse_prop in sorted(inverse_props.get(prop, ()), key=str):
            if inverse_prop not in mapping.prop_to_idx:
                continue
            inverse_direction = (
                TraversalDirection.BACKWARD
                if prop_direction == TraversalDirection.FORWARD
                else TraversalDirection.FORWARD
            )
            branch_indices.append(
                compile_property_restriction(
                    prop=inverse_prop,
                    prop_direction=inverse_direction,
                    child_idx=child_idx,
                    universal=universal,
                    stack=active_stack,
                )
            )

        for chain in chains_by_conclusion.get(prop, ()):
            if not all(chain_prop in mapping.prop_to_idx for chain_prop in chain):
                continue
            ordered_chain = chain if prop_direction == TraversalDirection.FORWARD else tuple(reversed(chain))
            nested_child_idx = child_idx
            for chain_prop in reversed(ordered_chain):
                nested_child_idx = compile_property_restriction(
                    prop=chain_prop,
                    prop_direction=prop_direction,
                    child_idx=nested_child_idx,
                    universal=universal,
                    stack=active_stack,
                )
            branch_indices.append(nested_child_idx)

        deduped_branches = list(dict.fromkeys(branch_indices))
        if len(deduped_branches) == 1:
            idx = deduped_branches[0]
        else:
            if universal:
                idx = new_intersection(deduped_branches)
            else:
                idx = new_node(
                    ctype=ConstraintType.UNION,
                    child_indices=deduped_branches,
                )
        restriction_memo[key] = idx
        return idx

    def compile_exact_requirement(
        *,
        prop: URIRef,
        prop_direction: TraversalDirection,
        child_idx: int,
    ) -> int:
        branch_indices: List[int] = [
            compile_property_restriction(
                prop=prop,
                prop_direction=prop_direction,
                child_idx=child_idx,
                universal=False,
            )
        ]

        if prop_direction == TraversalDirection.FORWARD and prop in functional_props:
            branch_indices.append(
                compile_property_restriction(
                    prop=prop,
                    prop_direction=prop_direction,
                    child_idx=child_idx,
                    universal=True,
                )
            )

        negative_helper_prop = _negative_property_helper_term(prop)
        if (
            prop_direction == TraversalDirection.FORWARD
            and negative_helper_prop in mapping.prop_to_idx
        ):
            neg_exists_idx = compile_property_restriction(
                prop=negative_helper_prop,
                prop_direction=TraversalDirection.FORWARD,
                child_idx=child_idx,
                universal=False,
            )
            branch_indices.append(
                new_node(
                    ctype=ConstraintType.NEGATION,
                    child_indices=[neg_exists_idx],
                )
            )

        if len(branch_indices) == 1:
            return branch_indices[0]
        return new_intersection(branch_indices)

    def compile_disjointness_requirement(other_expr: Identifier) -> int:
        other_idx = compile_expr(other_expr)
        if not fuzzy_disjointness:
            return new_node(
                ctype=ConstraintType.NEGATION,
                child_indices=[other_idx],
            )

        target_atomic_idx = compile_expr(target_term)
        not_other_idx = new_node(
            ctype=ConstraintType.NEGATION,
            child_indices=[other_idx],
        )
        not_target_idx = new_node(
            ctype=ConstraintType.NEGATION,
            child_indices=[target_atomic_idx],
        )
        left_union_idx = new_node(
            ctype=ConstraintType.UNION,
            child_indices=[target_atomic_idx, not_other_idx],
        )
        right_union_idx = new_node(
            ctype=ConstraintType.UNION,
            child_indices=[other_idx, not_target_idx],
        )
        return new_intersection(
            [left_union_idx, right_union_idx],
            agg=IntersectionAgg.MEAN,
        )

    def compile_expr(expr: Identifier) -> int:
        if expr in active_exprs:
            if isinstance(expr, URIRef):
                canonical_expr = canonical_class_map.get(expr, expr)
                if canonical_expr in mapping.class_to_idx:
                    return new_node(
                        ctype=ConstraintType.ATOMIC_CLASS,
                        class_idx=mapping.class_to_idx[canonical_expr],
                    )
            raise ValueError(
                f"Cyclic anonymous class expression encountered while compiling {expr!r}."
            )
        if expr in memo:
            return memo[expr]
        active_exprs.add(expr)
        try:
            datatype_spec = _parse_datatype_restriction(ontology_graph, expr, mapping)
            if datatype_spec is not None:
                idx = new_node(
                    ctype=ConstraintType.DATATYPE_CONSTRAINT,
                    datatype_idx=datatype_spec["datatype_idx"],
                    numeric_min=datatype_spec["numeric_min"],
                    numeric_max=datatype_spec["numeric_max"],
                    min_inclusive=bool(datatype_spec["min_inclusive"]),
                    max_inclusive=bool(datatype_spec["max_inclusive"]),
                )
                memo[expr] = idx
                return idx

            one_of_heads = list(ontology_graph.objects(expr, OWL.oneOf))
            if one_of_heads:
                members: List[int] = []
                seen_nominal_terms: set[Identifier] = set()
                for head in one_of_heads:
                    for member in _rdf_list_members(ontology_graph, head):
                        canonical_member = mapping.sameas_canonical_map.get(member, member)
                        expanded_members = sameas_equivalence_map.get(member, [member])
                        if canonical_member not in expanded_members:
                            expanded_members = [canonical_member, *expanded_members]
                        for expanded_member in expanded_members:
                            canonical_expanded_member = mapping.sameas_canonical_map.get(
                                expanded_member,
                                expanded_member,
                            )
                            lookup_member = canonical_expanded_member
                            if expanded_member in seen_nominal_terms:
                                continue
                            if lookup_member not in mapping.node_to_idx:
                                if expanded_member == member:
                                    raise KeyError(
                                        f"Nominal member {expanded_member!r} not present in KGraph node mapping."
                                    )
                                continue
                            seen_nominal_terms.add(expanded_member)
                            members.append(
                                new_node(
                                    ctype=ConstraintType.NOMINAL,
                                    node_idx=mapping.node_to_idx[lookup_member],
                                )
                            )
                if len(members) < 1:
                    raise ValueError(f"oneOf for {expr.n3()} had no members.")
                idx = members[0] if len(members) == 1 else new_node(
                    ctype=ConstraintType.UNION,
                    child_indices=members,
                )
                memo[expr] = idx
                return idx

            union_heads = list(ontology_graph.objects(expr, OWL.unionOf))
            if union_heads:
                members: List[int] = []
                for head in union_heads:
                    for member in _rdf_list_members(ontology_graph, head):
                        members.append(compile_expr(member))
                if len(members) < 2:
                    if len(members) == 1:
                        memo[expr] = members[0]
                        return members[0]
                    raise ValueError(f"unionOf for {expr.n3()} had no members.")
                idx = new_node(
                    ctype=ConstraintType.UNION,
                    child_indices=members,
                )
                memo[expr] = idx
                return idx

            intersection_heads = list(ontology_graph.objects(expr, OWL.intersectionOf))
            if intersection_heads:
                members: List[int] = []
                for head in intersection_heads:
                    for member in _rdf_list_members(ontology_graph, head):
                        members.append(compile_expr(member))
                if len(members) < 2:
                    if len(members) == 1:
                        memo[expr] = members[0]
                        return members[0]
                    raise ValueError(f"intersectionOf for {expr.n3()} had no members.")
                idx = new_intersection(members)
                memo[expr] = idx
                return idx

            complement_targets = list(ontology_graph.objects(expr, OWL.complementOf))
            if complement_targets:
                if len(complement_targets) != 1:
                    raise ValueError(f"Unsupported complementOf shape for {expr.n3()}.")
                child_idx = compile_expr(complement_targets[0])
                idx = new_node(
                    ctype=ConstraintType.NEGATION,
                    child_indices=[child_idx],
                )
                memo[expr] = idx
                return idx

            restriction_types = set(ontology_graph.objects(expr, RDF.type))
            if OWL.Restriction in restriction_types:
                prop_expr = ontology_graph.value(expr, OWL.onProperty)
                some_filler = ontology_graph.value(expr, OWL.someValuesFrom)
                all_filler = ontology_graph.value(expr, OWL.allValuesFrom)
                has_value = ontology_graph.value(expr, OWL.hasValue)
                has_self = _literal_to_bool(ontology_graph.value(expr, OWL.hasSelf))
                min_card = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.minCardinality))
                max_card = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.maxCardinality))
                exact_card = _literal_to_nonnegative_int(ontology_graph.value(expr, OWL.cardinality))
                min_qualified = _literal_to_nonnegative_int(
                    ontology_graph.value(expr, OWL.minQualifiedCardinality)
                )
                max_qualified = _literal_to_nonnegative_int(
                    ontology_graph.value(expr, OWL.maxQualifiedCardinality)
                )
                exact_qualified = _literal_to_nonnegative_int(
                    ontology_graph.value(expr, OWL.qualifiedCardinality)
                )
                on_class = ontology_graph.value(expr, OWL.onClass)
                try:
                    prop, prop_direction = _resolve_property_expression(ontology_graph, prop_expr)
                except ValueError as exc:
                    raise ValueError(f"Unsupported restriction shape for {expr.n3()}.") from exc
                if (
                    some_filler is None
                    and all_filler is None
                    and has_value is None
                    and has_self is not True
                    and min_card is None
                    and max_card is None
                    and exact_card is None
                    and min_qualified is None
                    and max_qualified is None
                    and exact_qualified is None
                ):
                    raise ValueError(f"Unsupported restriction shape for {expr.n3()}.")
                if prop not in mapping.prop_to_idx:
                    raise KeyError(f"Property {prop} not present in KGraph property mapping.")

                if some_filler is not None:
                    child_idx = compile_expr(some_filler)
                    exact_filler = _extract_singleton_oneof_member(ontology_graph, some_filler)
                    if exact_filler is not None:
                        idx = compile_exact_requirement(
                            prop=prop,
                            prop_direction=prop_direction,
                            child_idx=child_idx,
                        )
                    else:
                        idx = compile_property_restriction(
                            prop=prop,
                            prop_direction=prop_direction,
                            child_idx=child_idx,
                            universal=False,
                        )
                elif has_value is not None:
                    child_idx = compile_expr(has_value)
                    idx = compile_exact_requirement(
                        prop=prop,
                        prop_direction=prop_direction,
                        child_idx=child_idx,
                    )
                elif has_self is True:
                    idx = new_node(
                        ctype=ConstraintType.HAS_SELF_RESTRICTION,
                        prop_idx=mapping.prop_to_idx[prop],
                        prop_direction=prop_direction,
                    )
                elif all_filler is not None:
                    child_idx = compile_expr(all_filler)
                    idx = compile_property_restriction(
                        prop=prop,
                        prop_direction=prop_direction,
                        child_idx=child_idx,
                        universal=True,
                    )
                elif min_card is not None or max_card is not None or exact_card is not None:
                    cardinality_terms = [term for term in (min_card, max_card, exact_card) if term is not None]
                    if len(cardinality_terms) != 1:
                        raise ValueError(f"Unsupported cardinality shape for {expr.n3()}.")

                    if min_card is not None:
                        if min_card <= 1:
                            idx = compile_property_restriction(
                                prop=prop,
                                prop_direction=prop_direction,
                                child_idx=top_node(),
                                universal=False,
                            )
                            memo[expr] = idx
                            return idx
                        if not allow_extended_cardinality:
                            raise ValueError(
                                f"minCardinality({prop.n3()}, {min_card}) is outside the current native fragment."
                            )
                        ctype = ConstraintType.MIN_CARDINALITY_RESTRICTION
                        target = min_card
                    elif max_card is not None:
                        if not allow_extended_cardinality:
                            raise ValueError(
                                f"maxCardinality({prop.n3()}, {max_card}) is outside the current native fragment."
                            )
                        ctype = ConstraintType.MAX_CARDINALITY_RESTRICTION
                        target = max_card
                    else:
                        if not allow_extended_cardinality:
                            raise ValueError(
                                f"cardinality({prop.n3()}, {exact_card}) is outside the current native fragment."
                            )
                        ctype = ConstraintType.EXACT_CARDINALITY_RESTRICTION
                        target = exact_card

                    idx = new_node(
                        ctype=ctype,
                        prop_idx=mapping.prop_to_idx[prop],
                        prop_direction=prop_direction,
                        cardinality_target=target,
                        cardinality_agg=(
                            cardinality_agg
                            if ctype == ConstraintType.MIN_CARDINALITY_RESTRICTION
                            else CardinalityAgg.STRICT
                        ),
                        child_indices=None,
                    )
                else:
                    cardinality_terms = [
                        term for term in (min_qualified, max_qualified, exact_qualified) if term is not None
                    ]
                    if len(cardinality_terms) != 1 or on_class is None:
                        raise ValueError(f"Unsupported qualified cardinality shape for {expr.n3()}.")

                    child_idx = compile_expr(on_class)
                    if min_qualified is not None:
                        if min_qualified <= 1:
                            idx = compile_property_restriction(
                                prop=prop,
                                prop_direction=prop_direction,
                                child_idx=child_idx,
                                universal=False,
                            )
                            memo[expr] = idx
                            return idx
                        if not allow_extended_cardinality:
                            raise ValueError(
                                f"minQualifiedCardinality({prop.n3()}, {min_qualified}) is outside the current native fragment."
                            )
                        ctype = ConstraintType.MIN_CARDINALITY_RESTRICTION
                        target = min_qualified
                    elif max_qualified is not None:
                        if not allow_extended_cardinality:
                            raise ValueError(
                                f"maxQualifiedCardinality({prop.n3()}, {max_qualified}) is outside the current native fragment."
                            )
                        ctype = ConstraintType.MAX_CARDINALITY_RESTRICTION
                        target = max_qualified
                    else:
                        if not allow_extended_cardinality:
                            raise ValueError(
                                f"qualifiedCardinality({prop.n3()}, {exact_qualified}) is outside the current native fragment."
                            )
                        ctype = ConstraintType.EXACT_CARDINALITY_RESTRICTION
                        target = exact_qualified

                    idx = new_node(
                        ctype=ctype,
                        prop_idx=mapping.prop_to_idx[prop],
                        prop_direction=prop_direction,
                        cardinality_target=target,
                        cardinality_agg=(
                            cardinality_agg
                            if ctype == ConstraintType.MIN_CARDINALITY_RESTRICTION
                            else CardinalityAgg.STRICT
                        ),
                        child_indices=[child_idx],
                    )
                memo[expr] = idx
                return idx

            if isinstance(expr, Literal):
                if expr not in mapping.node_to_idx:
                    raise KeyError(f"Literal expression {expr!r} not present in KGraph node mapping.")
                idx = new_node(
                    ctype=ConstraintType.NOMINAL,
                    node_idx=mapping.node_to_idx[expr],
                )
                memo[expr] = idx
                return idx

            if isinstance(expr, (URIRef, BNode)):
                canonical_expr = canonical_class_map.get(expr, expr) if isinstance(expr, URIRef) else expr
                if canonical_expr in mapping.class_to_idx:
                    idx = new_node(
                        ctype=ConstraintType.ATOMIC_CLASS,
                        class_idx=mapping.class_to_idx[canonical_expr],
                    )
                elif expr in mapping.node_to_idx:
                    idx = new_node(
                        ctype=ConstraintType.NOMINAL,
                        node_idx=mapping.node_to_idx[expr],
                    )
                else:
                    raise KeyError(f"Expression {expr} not present in KGraph class or node mapping.")
                memo[expr] = idx
                return idx

            raise ValueError(f"Unsupported class expression: {expr!r}")
        finally:
            active_exprs.discard(expr)

    target_canonical = canonical_class_map.get(target_term, target_term)
    target_component = class_equivalence_members.get(target_canonical, [target_term])
    root_children: List[int] = []

    for member in target_component:
        for expr in ontology_graph.objects(member, RDFS.subClassOf):
            root_children.append(compile_expr(expr))

        for expr in ontology_graph.objects(member, OWL.equivalentClass):
            if canonical_class_map.get(expr, expr) != target_canonical:
                root_children.append(compile_expr(expr))

        for expr in ontology_graph.objects(member, OWL.disjointWith):
            if canonical_class_map.get(expr, expr) == target_canonical:
                continue
            root_children.append(compile_disjointness_requirement(expr))

        for expr in ontology_graph.subjects(OWL.disjointWith, member):
            if canonical_class_map.get(expr, expr) == target_canonical:
                continue
            root_children.append(compile_disjointness_requirement(expr))

        for expr in ontology_graph.objects(member, OWL.intersectionOf):
            for member_expr in _rdf_list_members(ontology_graph, expr):
                root_children.append(compile_expr(member_expr))

    if root_children:
        root_children = list(dict.fromkeys(root_children))

    if not root_children:
        base_idx = compile_expr(target_term)
    elif len(root_children) == 1:
        base_idx = root_children[0]
    else:
        base_idx = new_intersection(root_children)

    if not augment_property_domain_range:
        root_idx = base_idx
        return ConstraintDAG(nodes=nodes, root_idx=root_idx, layers=_compute_layers(nodes))

    witness_children: List[int] = []
    constraint_children: List[int] = []
    if compile_context is None:
        property_axioms = collect_property_expression_axioms(ontology_graph)
        subclass_supers = _compute_transitive_super_map(ontology_graph, RDFS.subClassOf)
        entailment_memo: Dict[Tuple[str, str], bool] = {}
    else:
        property_axioms = compile_context.property_axioms
        subclass_supers = compile_context.subclass_supers
        entailment_memo = compile_context.entailment_cache

    for prop, axioms in property_axioms.items():
        if any(
            _expression_entails_target_class(
                ontology_graph,
                expr,
                target_term,
                subclass_supers,
                entailment_memo,
                compile_context=compile_context,
            )
            for expr in axioms.domain_expressions
        ):
            witness_children.append(
                compile_property_restriction(
                    prop=prop,
                    prop_direction=TraversalDirection.FORWARD,
                    child_idx=top_node(),
                    universal=False,
                )
            )
            for range_expr in axioms.range_expressions:
                constraint_children.append(
                    compile_property_restriction(
                        prop=prop,
                        prop_direction=TraversalDirection.FORWARD,
                        child_idx=compile_expr(range_expr),
                        universal=True,
                )
            )

        if any(
            _expression_entails_target_class(
                ontology_graph,
                expr,
                target_term,
                subclass_supers,
                entailment_memo,
                compile_context=compile_context,
            )
            for expr in axioms.range_expressions
        ):
            witness_children.append(
                compile_property_restriction(
                    prop=prop,
                    prop_direction=TraversalDirection.BACKWARD,
                    child_idx=top_node(),
                    universal=False,
                )
            )
            for domain_expr in axioms.domain_expressions:
                constraint_children.append(
                    compile_property_restriction(
                        prop=prop,
                        prop_direction=TraversalDirection.BACKWARD,
                        child_idx=compile_expr(domain_expr),
                        universal=True,
                    )
                )

    evidence_children = [base_idx] + witness_children
    evidence_idx = (
        evidence_children[0]
        if len(evidence_children) == 1
        else new_node(
            ctype=ConstraintType.UNION,
            child_indices=list(dict.fromkeys(evidence_children)),
        )
    )

    final_children = [evidence_idx] + list(dict.fromkeys(constraint_children))
    root_idx = (
        final_children[0]
        if len(final_children) == 1
        else new_node(
            ctype=ConstraintType.INTERSECTION,
            child_indices=final_children,
            intersection_agg=intersection_agg,
        )
    )

    return ConstraintDAG(nodes=nodes, root_idx=root_idx, layers=_compute_layers(nodes))


def compile_native_class_to_dag(
    native_store,
    target_class: str | URIRef,
    *,
    schema_file_ids: Optional[Sequence[int]] = None,
    **kwargs,
) -> ConstraintDAG:
    """Compile a supported class expression from fastkg schema rows.

    This is the Phase C.4 entry point.  It deliberately reuses the established
    compiler over a narrow read-only schema protocol, rather than creating an
    RDFLib graph or duplicating OWL semantics.  The native reader retains the
    parser-global IDs and materializes RDF terms only when this compatibility
    compiler needs a term lookup.
    """
    from .native_schema import native_schema_reader

    reader = native_schema_reader(native_store, schema_file_ids=schema_file_ids)
    context = build_ontology_compile_context(reader)
    return compile_class_to_dag(
        reader,
        native_store.abox.mapping,
        target_class,
        compile_context=context,
        **kwargs,
    )


def compile_native_sufficient_class_to_dag(
    native_store,
    mapping: RDFKGraphMapping,
    target_class: str | URIRef,
    *,
    schema_file_ids: Optional[Sequence[int]] = None,
    rule_specs=None,
    schema_maps=None,
    **kwargs,
) -> ConstraintDAG:
    """Direct lowering of native sufficient-rule specs into a DAG.

    Callers must supply the concrete dataset mapping because it may contain
    appended anonymous-union helper classes not present in the parser store's
    base mapping.  ``rule_specs`` and ``schema_maps`` permit a stratified
    materializer to compile the schema once and reuse it for every target.
    """
    from .native_schema import (
        compile_native_sufficient_rule_specs,
        compile_native_sufficient_rule_specs_to_dag,
        get_native_schema_maps,
    )

    target_term = URIRef(str(target_class))
    if target_term not in mapping.class_to_idx:
        raise KeyError(f"Target class {target_term.n3()} is not present in the concrete mapping.")
    if rule_specs is None:
        rule_specs = compile_native_sufficient_rule_specs(
            native_store,
            schema_file_ids=schema_file_ids,
        )
    if schema_maps is None:
        schema_maps = get_native_schema_maps(
            native_store,
            schema_file_ids=schema_file_ids,
        )
    return compile_native_sufficient_rule_specs_to_dag(
        mapping,
        rule_specs,
        schema_maps,
        mapping.class_to_idx[target_term],
        source_node_terms=native_store.abox.mapping.node_terms,
        **kwargs,
    )


def _native_sufficient_target_is_supported(
    rule_specs,
    mapping: RDFKGraphMapping,
    target_class: URIRef,
) -> bool:
    """Whether direct lowering has complete coverage for one rule target.

    The native rule compiler deliberately records unsupported source shapes
    instead of silently treating them as an empty antecedent.  They only
    require the reader fallback when they can contribute to *this* consequent;
    unrelated incomplete axioms must not disable direct lowering globally.
    """
    target_id = mapping.class_to_idx.get(target_class)
    if target_id is None:
        return False
    concrete_helper_ids = {
        virtual_id: mapping.class_to_idx.get(term)
        for term, virtual_id in rule_specs.synthetic_helper_class_ids.items()
    }
    for marker in rule_specs.unsupported_axioms:
        consequent_id = marker.consequent_class_id
        if consequent_id is None:
            continue
        concrete_id = concrete_helper_ids.get(consequent_id, consequent_id)
        if concrete_id == target_id:
            return False
    return True


def _native_sufficient_class_term(rule_specs, mapping: RDFKGraphMapping, class_id: int) -> URIRef | None:
    """Resolve an ID only at the graph-free API boundary or fallback seam."""
    if 0 <= class_id < len(mapping.class_terms):
        term = mapping.class_terms[class_id]
        return term if isinstance(term, URIRef) else None
    for helper_term, helper_id in rule_specs.synthetic_helper_class_ids.items():
        if helper_id == class_id:
            return helper_term
    return None


def compile_dataset_class_to_dag(
    dataset: ReasoningDataset,
    target_class: str | URIRef,
    **kwargs,
) -> ConstraintDAG:
    """Compile from the native schema reader when this dataset has one.

    This is the production-facing dispatch point for Phase D.1.  Callers that
    construct a dataset from in-memory RDFLib graphs retain the established
    compiler; file-backed ``auto``/``fastkg`` datasets use the same combined
    parser store that produced their KGraph.
    """
    native_direct_sufficient_rules = bool(kwargs.pop("native_direct_sufficient_rules", False))
    if dataset.native_schema_store is not None and dataset.native_schema_file_ids is not None:
        if native_direct_sufficient_rules:
            return compile_native_sufficient_class_to_dag(
                dataset.native_schema_store,
                dataset.mapping,
                target_class,
                schema_file_ids=dataset.native_schema_file_ids,
                **kwargs,
            )
        return compile_native_class_to_dag(
            dataset.native_schema_store,
            target_class,
            schema_file_ids=dataset.native_schema_file_ids,
            **kwargs,
        )
    return compile_class_to_dag(dataset.ontology_graph, dataset.mapping, target_class, **kwargs)


def evaluate_native_runtime_targets(
    dataset: ReasoningDataset,
    target_classes: Sequence[str | URIRef],
    *,
    device: str = "cpu",
    threshold: float = 0.999,
) -> tuple[Dict[URIRef, set[Identifier]], Dict[URIRef, Dict[Identifier, float]], float, float]:
    """Evaluate explicit targets without RDFLib graph construction.

    This bounded D.3 runner intentionally omits graph-based target discovery,
    preprocessing, and oracle reporting.  It does materialize the requested
    native named-class dependency closure into ``KGraph.node_types``: a target
    such as ``A and exists r.B`` must see inferred ``B`` memberships before its
    own DAG is evaluated.
    """
    if dataset.native_schema_store is None or dataset.native_schema_file_ids is None:
        raise ValueError("native runtime evaluation requires a dataset loaded with rdf_compatibility='forbid'.")
    normalized_targets = [URIRef(str(target)) for target in target_classes]
    missing = [target for target in normalized_targets if target not in dataset.mapping.class_to_idx]
    if missing:
        raise KeyError("Target classes are absent from the native schema vocabulary: " + ", ".join(map(str, missing)))

    from .dag_reasoner import DAGReasoner

    compile_t0 = perf_counter()
    from .native_schema import native_schema_reader

    reader = native_schema_reader(
        dataset.native_schema_store,
        schema_file_ids=dataset.native_schema_file_ids,
    )
    reports = [
        build_dag_dependency_report(reader, dataset.mapping, target)
        for target in normalized_targets
    ]
    materialization_classes = sorted(
        {
            class_term
            for report in reports
            for class_term in report.inferable_named_classes
            if class_term in dataset.mapping.class_to_idx
        } | set(normalized_targets),
        key=str,
    )
    dags = {
        class_term: compile_dataset_class_to_dag(dataset, class_term)
        for class_term in materialization_classes
    }
    dag_compile_elapsed_ms = (perf_counter() - compile_t0) * 1000.0
    reasoner = DAGReasoner(dataset.kg, device=device)
    eval_t0 = perf_counter()
    # This mirrors ``materialize_supported_class_inferences`` at the tensor
    # boundary.  Every round reads the current on-device types, derives all
    # dependency classes together, and applies only genuinely new positives.
    # The bounded guard is the same practical protection used by the
    # compatibility materializer for cyclic named definitions.
    for _iteration in range(10):
        reasoner.clear_concepts()
        for class_term in materialization_classes:
            reasoner.add_concept(str(class_term), dags[class_term])
        scores = reasoner.evaluate_all()
        class_indices = torch.as_tensor(
            [dataset.mapping.class_to_idx[class_term] for class_term in materialization_classes],
            device=scores.device,
            dtype=torch.long,
        )
        additions = (scores >= threshold) & (reasoner.eval_graph.node_types[:, class_indices] < threshold)
        positive = torch.nonzero(additions, as_tuple=False)
        if positive.numel() == 0:
            break
        reasoner.apply_type_updates(
            positive[:, 0],
            class_indices[positive[:, 1]],
        )
    # Re-evaluate after the last update so callers receive scores from the
    # stabilized graph rather than the round that produced its final types.
    reasoner.clear_concepts()
    for class_term in materialization_classes:
        reasoner.add_concept(str(class_term), dags[class_term])
    score_matrix = reasoner.evaluate_all().detach().cpu()
    dag_eval_elapsed_ms = (perf_counter() - eval_t0) * 1000.0

    members: Dict[URIRef, set[Identifier]] = {}
    scores: Dict[URIRef, Dict[Identifier, float]] = {}
    column_by_class = {class_term: index for index, class_term in enumerate(materialization_classes)}
    for target in normalized_targets:
        column_scores = score_matrix[:, column_by_class[target]]
        scores[target] = {
            term: float(value)
            for term, value in zip(dataset.mapping.node_terms, column_scores.tolist())
        }
        members[target] = {
            term for term, value in scores[target].items() if value >= threshold
        }
    return members, scores, dag_compile_elapsed_ms, dag_eval_elapsed_ms


def materialize_native_runtime_sufficient_targets(
    dataset: ReasoningDataset,
    target_classes: Sequence[str | URIRef],
    *,
    device: str = "cpu",
    threshold: float = 0.999,
    max_iterations: int = 10,
) -> tuple[Dict[URIRef, set[Identifier]], Dict[URIRef, Dict[Identifier, float]], float, float, int]:
    """Run the positive, sufficient-condition half of stratified reasoning.

    The EL profiles do not enable negative verification by default.  Their
    stratified result is therefore a monotone Horn-style type fixpoint, which
    can be compiled from ``NativeSchemaReader`` and applied directly to the
    existing KGraph without constructing a compatibility RDF graph.
    """
    if dataset.native_schema_store is None or dataset.native_schema_file_ids is None:
        raise ValueError("native stratified evaluation requires a graph-free fastkg dataset")
    normalized_targets = [URIRef(str(target)) for target in target_classes]
    missing = [target for target in normalized_targets if target not in dataset.mapping.class_to_idx]
    if missing:
        raise KeyError("Target classes are absent from the native schema vocabulary: " + ", ".join(map(str, missing)))

    from .dag_reasoner import DAGReasoner
    from .native_schema import (
        compile_native_sufficient_rule_specs,
        compute_native_sufficient_rule_dependency_closure,
        get_native_schema_maps,
        index_native_sufficient_rule_specs,
        native_schema_reader,
    )

    compile_t0 = perf_counter()
    native_rule_specs = compile_native_sufficient_rule_specs(
        dataset.native_schema_store,
        schema_file_ids=dataset.native_schema_file_ids,
    )
    native_schema_maps = get_native_schema_maps(
        dataset.native_schema_store,
        schema_file_ids=dataset.native_schema_file_ids,
    )
    native_rule_index = index_native_sufficient_rule_specs(native_rule_specs)
    native_closure = compute_native_sufficient_rule_dependency_closure(
        native_rule_specs,
        [dataset.mapping.class_to_idx[target] for target in normalized_targets],
        rule_index=native_rule_index,
    )
    native_closure_terms = [
        _native_sufficient_class_term(native_rule_specs, dataset.mapping, class_id)
        for class_id in native_closure.inferable_class_ids
    ]
    use_native_closure = (
        all(term is not None and term in dataset.mapping.class_to_idx for term in native_closure_terms)
        and all(
            _native_sufficient_target_is_supported(native_rule_specs, dataset.mapping, term)
            for term in native_closure_terms
        )
    )
    reader = None
    rule_set = None
    antecedents = None
    compile_context = None
    if use_native_closure:
        materialization_classes = sorted(
            set(native_closure_terms) | set(normalized_targets),
            key=str,
        )
    else:
        # Unsupported markers must preserve the reference compiler's complete
        # closure semantics.  Only that target-local case constructs the
        # reader/index compatibility path.
        reader = native_schema_reader(dataset.native_schema_store, schema_file_ids=dataset.native_schema_file_ids)
        rule_set = collect_normalized_sufficient_condition_rules(reader)
        antecedents = index_normalized_sufficient_rules_by_consequent(rule_set)
        closure = compute_sufficient_rule_dependency_closure(rule_set, normalized_targets)
        materialization_classes = sorted(
            {
                class_term
                for class_term in closure.inferable_named_classes
                if class_term in dataset.mapping.class_to_idx
            } | set(normalized_targets),
            key=str,
        )
        compile_context = build_ontology_compile_context(reader)
    dags: Dict[URIRef, ConstraintDAG] = {}
    for class_term in materialization_classes:
        if _native_sufficient_target_is_supported(native_rule_specs, dataset.mapping, class_term):
            try:
                dags[class_term] = compile_native_sufficient_class_to_dag(
                    dataset.native_schema_store,
                    dataset.mapping,
                    class_term,
                    schema_file_ids=dataset.native_schema_file_ids,
                    rule_specs=native_rule_specs,
                    schema_maps=native_schema_maps,
                )
                continue
            except ValueError:
                # A missing concrete anonymous-helper vocabulary entry is a
                # compatibility concern, not permission to weaken the rule.
                # Retain the established reader compiler until the dataset
                # builder has materialized that helper term.
                pass
        if reader is None or rule_set is None or antecedents is None or compile_context is None:
            raise AssertionError("native sufficient closure selected an unavailable reader fallback")
        dags[class_term] = compile_sufficient_condition_dag(
            reader,
            dataset.mapping,
            class_term,
            rule_set=rule_set,
            antecedents_by_consequent=antecedents,
            compile_context=compile_context,
        )
    dag_compile_elapsed_ms = (perf_counter() - compile_t0) * 1000.0

    reasoner = DAGReasoner(dataset.kg, device=device)
    eval_t0 = perf_counter()
    class_indices = torch.as_tensor(
        [dataset.mapping.class_to_idx[class_term] for class_term in materialization_classes],
        device=reasoner.eval_graph.node_types.device,
        dtype=torch.long,
    )
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        reasoner.clear_concepts()
        for class_term in materialization_classes:
            reasoner.add_concept(str(class_term), dags[class_term])
        score_matrix = reasoner.evaluate_all()
        additions = (score_matrix >= threshold) & (reasoner.eval_graph.node_types[:, class_indices] < threshold)
        positive = torch.nonzero(additions, as_tuple=False)
        if positive.numel() == 0:
            break
        reasoner.apply_type_updates(positive[:, 0], class_indices[positive[:, 1]])
    reasoner.clear_concepts()
    for class_term in materialization_classes:
        reasoner.add_concept(str(class_term), dags[class_term])
    score_matrix = reasoner.evaluate_all().detach().cpu()
    dag_eval_elapsed_ms = (perf_counter() - eval_t0) * 1000.0

    # Keep the dataset's native ABox and KGraph coherent for callers which
    # inspect the materialized result after ``TensorKG.materialize()``.
    if dataset.native_abox is not None:
        type_rows = torch.nonzero(dataset.kg.node_types >= threshold, as_tuple=False).cpu().numpy()
        dataset.native_abox = NativeABox(
            mapping=dataset.native_abox.mapping,
            type_src=type_rows[:, 0].astype(np.int64, copy=False),
            type_cls=type_rows[:, 1].astype(np.int64, copy=False),
            edge_src=dataset.native_abox.edge_src,
            edge_prop=dataset.native_abox.edge_prop,
            edge_dst=dataset.native_abox.edge_dst,
            literal_datatype_idx=dataset.native_abox.literal_datatype_idx,
            literal_numeric_value=dataset.native_abox.literal_numeric_value,
        )

    members: Dict[URIRef, set[Identifier]] = {}
    scores: Dict[URIRef, Dict[Identifier, float]] = {}
    column_by_class = {class_term: index for index, class_term in enumerate(materialization_classes)}
    for target in normalized_targets:
        column_scores = score_matrix[:, column_by_class[target]]
        scores[target] = {
            term: float(value)
            for term, value in zip(dataset.mapping.node_terms, column_scores.tolist())
        }
        members[target] = {term for term, value in scores[target].items() if value >= threshold}
    return members, scores, dag_compile_elapsed_ms, dag_eval_elapsed_ms, iterations


def evaluate_native_runtime_filtered_admissibility(
    dataset: ReasoningDataset,
    target_classes: Sequence[str | URIRef],
    *,
    device: str = "cpu",
    threshold: float = 0.999,
    max_iterations: int = 10,
    enable_negative_verification: bool = False,
) -> tuple[Dict[URIRef, set[Identifier]], Dict[URIRef, Dict[Identifier, float]], float, float, int]:
    """Native positive stage of filtered admissibility.

    This is the monotone necessary-condition stabilization from the regular
    filtered pipeline.  Each round feeds the current admissible target members
    back as type rows, then retains only candidates which remain admissible.
    Negative/blocker rechecking is intentionally a separate later stage.
    """
    normalized_targets = [URIRef(str(target)) for target in target_classes]
    # Necessary-condition stabilization may depend on a named or anonymous
    # sufficient-rule consequence (for example, a singleton nominal reached
    # through an existential).  Seed it from the native positive fixpoint,
    # not a one-shot target evaluation, so graph-free filtered admissibility
    # has the same dependency-materialization contract as stratified EL.
    members, _scores, compile_ms, eval_ms, _positive_iterations = materialize_native_runtime_sufficient_targets(
        dataset,
        normalized_targets,
        device=device,
        threshold=threshold,
    )
    current = {target: set(values) for target, values in members.items()}
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        additions: list[tuple[int, int]] = []
        for target in normalized_targets:
            class_idx = dataset.mapping.class_to_idx[target]
            additions.extend(
                (dataset.mapping.node_to_idx[term], class_idx)
                for term in current.get(target, set())
                if term in dataset.mapping.node_to_idx
            )
        if additions:
            rows = np.asarray(additions, dtype=np.int64)
            dataset.kg.node_types[rows[:, 0], rows[:, 1]] = 1.0
        next_members, _next_scores, round_compile_ms, round_eval_ms = evaluate_native_runtime_targets(
            dataset,
            normalized_targets,
            device=device,
            threshold=threshold,
        )
        compile_ms += round_compile_ms
        eval_ms += round_eval_ms
        stabilized = {
            target: current.get(target, set()) & next_members.get(target, set())
            for target in normalized_targets
        }
        if stabilized == current:
            current = stabilized
            break
        current = stabilized

    if enable_negative_verification:
        completeness, blocked = evaluate_native_runtime_negative_blockers(
            dataset,
            normalized_targets,
            threshold=threshold,
        )
        current = {
            target: (
                current.get(target, set()) - blocked.get(target, set())
                if completeness.get(target, False)
                else set()
            )
            for target in normalized_targets
        }

    # Filtered admissibility reports binary membership after the stabilization
    # stage.  Keep scores aligned with that contract rather than returning the
    # last fuzzy/necessary-condition scores.
    scores = {
        target: {
            term: 1.0 if term in current.get(target, set()) else 0.0
            for term in dataset.mapping.node_terms
        }
        for target in normalized_targets
    }
    if dataset.native_abox is not None:
        type_rows = torch.nonzero(dataset.kg.node_types >= threshold, as_tuple=False).cpu().numpy()
        dataset.native_abox = NativeABox(
            mapping=dataset.native_abox.mapping,
            type_src=type_rows[:, 0].astype(np.int64, copy=False),
            type_cls=type_rows[:, 1].astype(np.int64, copy=False),
            edge_src=dataset.native_abox.edge_src,
            edge_prop=dataset.native_abox.edge_prop,
            edge_dst=dataset.native_abox.edge_dst,
            literal_datatype_idx=dataset.native_abox.literal_datatype_idx,
            literal_numeric_value=dataset.native_abox.literal_numeric_value,
        )
    return current, scores, compile_ms, eval_ms, iterations


def evaluate_native_runtime_negative_blockers(
    dataset: ReasoningDataset,
    target_classes: Sequence[str |URIRef],
    *,
    threshold: float = 0.999,
) -> tuple[Dict[URIRef, bool], Dict[URIRef, set[Identifier]]]:
    """Evaluate the supported negative blocker fragment without an RDFLib Graph."""
    if dataset.native_schema_store is None or dataset.native_schema_file_ids is None or dataset.native_abox is None:
        raise ValueError("native negative blockers require a graph-free fastkg dataset")
    from .native_schema import get_native_schema_maps

    targets = [URIRef(str(target)) for target in target_classes]
    store = dataset.native_schema_store
    schema_maps = get_native_schema_maps(store, schema_file_ids=dataset.native_schema_file_ids)
    mapping = dataset.mapping
    node_types = dataset.kg.node_types.detach().cpu()
    literal_values: Dict[tuple[int, int], set[int]] = defaultdict(set)
    different_from_id = mapping.prop_to_idx.get(OWL.differentFrom)
    different_from_pairs: set[tuple[int, int]] = set()
    for src, prop, dst in zip(dataset.native_abox.edge_src, dataset.native_abox.edge_prop, dataset.native_abox.edge_dst):
        src, prop, dst = int(src), int(prop), int(dst)
        if isinstance(mapping.node_terms[dst], Literal):
            literal_values[(src, prop)].add(dst)
        if prop == different_from_id:
            different_from_pairs.add((src, dst))
            different_from_pairs.add((dst, src))
    schema_ids = np.asarray(dataset.native_schema_file_ids, dtype=np.int32)
    negative_records = {
        (int(src), int(prop), int(dst))
        for src, prop, dst, file_id in zip(
            dataset.native_schema_store.negative_assertion_sources,
            dataset.native_schema_store.negative_assertion_properties,
            dataset.native_schema_store.negative_assertion_targets,
            dataset.native_schema_store.negative_assertion_file_ids,
        )
        if not np.isin(file_id, schema_ids)
    }
    blocked: Dict[URIRef, set[Identifier]] = {target: set() for target in targets}
    complete: Dict[URIRef, bool] = {}
    for target in targets:
        target_idx = mapping.class_to_idx.get(target)
        if target_idx is None:
            continue
        store_target_idx = store.abox.mapping.class_to_idx.get(target)
        spec = schema_maps.negative_blocker_specs.get(store_target_idx)
        if spec is None:
            complete[target] = True
            continue
        complete[target] = not spec.unsupported and not spec.disjunctive
        for store_blocker_idx in spec.blocker_class_ids:
            blocker_idx = mapping.class_to_idx.get(store.abox.mapping.class_terms[store_blocker_idx])
            if blocker_idx is None:
                continue
            blocked[target].update(
                mapping.node_terms[node]
                for node in torch.nonzero(node_types[:, blocker_idx] >= threshold, as_tuple=False).flatten().tolist()
            )
        for store_nominal_idx in spec.nominal_member_ids:
            nominal_idx = mapping.node_to_idx.get(store.abox.mapping.node_terms[store_nominal_idx])
            if nominal_idx is None:
                continue
            blocked[target].update(
                mapping.node_terms[node]
                for node in range(len(mapping.node_terms))
                if (node, nominal_idx) in different_from_pairs
            )
        for store_prop_idx, store_required_idx in spec.functional_data_requirements:
            prop_idx = mapping.prop_to_idx.get(store.abox.mapping.prop_terms[store_prop_idx])
            required_idx = mapping.node_to_idx.get(store.abox.mapping.node_terms[store_required_idx])
            if prop_idx is None or required_idx is None:
                continue
            for node in range(len(mapping.node_terms)):
                values = literal_values.get((node, prop_idx), set())
                if values and any(value != required_idx for value in values):
                    blocked[target].add(mapping.node_terms[node])
        for store_prop_idx, store_required_idx in spec.exact_property_requirements:
            prop_idx = mapping.prop_to_idx.get(store.abox.mapping.prop_terms[store_prop_idx])
            required_idx = mapping.node_to_idx.get(store.abox.mapping.node_terms[store_required_idx])
            if prop_idx is None or required_idx is None:
                continue
            blocked[target].update(
                mapping.node_terms[node]
                for node in range(len(mapping.node_terms))
                if (node, prop_idx, required_idx) in negative_records
            )
    return complete, blocked


def materialize_native_runtime_negative_class_blockers(
    dataset: ReasoningDataset,
    *,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
) -> NegativeBlockerResult:
    """Adapt native blocker membership sets to the shared status contract."""
    if target_classes is None:
        target_classes = [
            term for term in dataset.mapping.class_terms if isinstance(term, URIRef)
        ]
    targets = [URIRef(str(target)) for target in target_classes]
    _complete, blocked_members = evaluate_native_runtime_negative_blockers(
        dataset, targets, threshold=threshold
    )
    blocker = URIRef("urn:dag:blocker:nativeNegativeVerification")
    blocked: list[BlockedClassAssertion] = []
    conflicts: list[BlockedClassAssertion] = []
    for target in targets:
        class_idx = dataset.mapping.class_to_idx.get(target)
        if class_idx is None:
            continue
        positive_nodes = {
            dataset.mapping.node_terms[index]
            for index in torch.nonzero(
                dataset.kg.node_types[:, class_idx].detach().cpu() >= threshold,
                as_tuple=False,
            ).flatten().tolist()
        }
        for node in blocked_members.get(target, set()):
            item = BlockedClassAssertion(node, target, blocker)
            blocked.append(item)
            if node in positive_nodes:
                conflicts.append(item)
    return NegativeBlockerResult(
        dataset=dataset,
        blocker_specs={},
        blocked_assertions=sorted(blocked, key=lambda item: (str(item.target_class), str(item.node_term))),
        conflicting_positive_assertions=sorted(conflicts, key=lambda item: (str(item.target_class), str(item.node_term))),
    )


def materialize_native_runtime_target_roles(
    dataset: ReasoningDataset,
    target_classes: Sequence[str | URIRef],
) -> ReasoningDataset:
    """Apply target-scoped native RBox closure without a compatibility graph.

    Targets are selected by the public API only at ``run`` time, after file
    loading.  Derive their role seeds from native DAG dependency reports here,
    saturate the mutable numeric ABox, and rebuild the KGraph from those
    arrays.  The saturation kernel itself is already CSR/ID based; the native
    schema reader supplies its RBox view instead of RDFLib ``Graph`` walks.
    """
    if dataset.native_schema_store is None or dataset.native_schema_file_ids is None or dataset.native_abox is None:
        raise ValueError("native target-role closure requires a graph-free fastkg dataset")
    from .native_schema import native_schema_reader

    normalized_targets = [URIRef(str(target)) for target in target_classes]
    reader = native_schema_reader(
        dataset.native_schema_store,
        schema_file_ids=dataset.native_schema_file_ids,
    )
    seed_properties = sorted(
        {
            prop
            for target in normalized_targets
            for prop in build_dag_dependency_report(reader, dataset.mapping, target).referenced_properties
        },
        key=str,
    )
    if not seed_properties:
        return dataset
    timings = dataset.preprocessing_timings or PreprocessingTimings()
    t0 = perf_counter()
    materialize_native_target_role_closure(
        dataset.native_abox,
        reader,
        seed_properties=seed_properties,
    )
    timings.native_abox_target_role_elapsed_ms += (perf_counter() - t0) * 1000.0
    t0 = perf_counter()
    dataset.kg = _rebuild_native_abox_kgraph_preserving_runtime_metadata(
        dataset.native_abox,
        previous_kg=dataset.kg,
        preprocessing_timings=timings,
    )
    timings.kgraph_build_elapsed_ms += (perf_counter() - t0) * 1000.0
    dataset.preprocessing_timings = timings
    return dataset


def discover_native_runtime_targets(dataset: ReasoningDataset) -> List[URIRef]:
    """Discover declared named classes from native schema type rows only."""
    if dataset.native_schema_store is None or dataset.native_schema_file_ids is None:
        raise ValueError("native target discovery requires a dataset loaded with rdf_compatibility='forbid'.")
    mapping = dataset.mapping
    declaration_ids = {
        class_idx
        for term in (OWL.Class, RDFS.Class)
        if (class_idx := mapping.class_to_idx.get(term)) is not None
    }
    if not declaration_ids:
        return []
    discovered: set[URIRef] = set()
    rows = dataset.native_schema_store.native_schema_view().type_rows(dataset.native_schema_file_ids)
    for node_idx, type_idx in rows:
        if int(type_idx) not in declaration_ids:
            continue
        term = mapping.node_terms[int(node_idx)]
        if isinstance(term, URIRef) and term in mapping.class_to_idx and not _is_datatype_term(term):
            discovered.add(term)
    return sorted(discovered, key=str)


def _has_nontrivial_definition(ontology_graph: Graph, class_term: URIRef) -> bool:
    for expr in ontology_graph.objects(class_term, RDFS.subClassOf):
        if isinstance(expr, BNode):
            return True
    for expr in ontology_graph.objects(class_term, OWL.equivalentClass):
        if isinstance(expr, BNode):
            return True
    if any(True for _ in ontology_graph.objects(class_term, OWL.intersectionOf)):
        return True
    if any(True for _ in ontology_graph.objects(class_term, OWL.complementOf)):
        return True
    if any(True for _ in ontology_graph.objects(class_term, OWL.disjointWith)):
        return True
    if any(True for _ in ontology_graph.subjects(OWL.disjointWith, class_term)):
        return True
    return False


def collect_inferable_named_classes(ontology_graph: Graph) -> List[URIRef]:
    targets: set[URIRef] = set()
    for class_term in _collect_named_class_terms(ontology_graph):
        if isinstance(class_term, URIRef) and _has_nontrivial_definition(ontology_graph, class_term):
            targets.add(class_term)
    return sorted(targets, key=str)


def materialize_supported_class_inferences(
    *,
    schema_graph: Graph,
    data_graph: Graph,
    include_literals: bool = True,
    include_type_edges: bool = False,
    materialize_hierarchy: bool = True,
    materialize_horn_safe_domain_range: Optional[bool] = None,
    materialize_sameas: Optional[bool] = None,
    materialize_haskey_equality: Optional[bool] = None,
    materialize_reflexive_properties: Optional[bool] = None,
    materialize_target_roles: bool = False,
    native_sameas_canonicalization: bool = False,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
    max_iterations: int = 10,
    device: str = "cpu",
) -> ClassMaterializationResult:
    """
    Materialize named-class assertions for the supported OWL fragment by:
    - building a reasoning dataset
    - compiling supported named class definitions into DAGs
    - evaluating them over the current ABox
    - adding new rdf:type assertions
    - iterating to a fixpoint

    This uses the current compiler's definitional interpretation for supported
    named classes. It is a practical Horn-style materialization step, not a full
    OWL reasoner.
    """

    t0 = perf_counter()
    current_data_graph = Graph()
    for triple in data_graph:
        current_data_graph.add(triple)
    # The compatibility graph is cloned for iterative materialization.  Keep
    # its immutable fastkg sidecars for the initial native ABox build; later
    # RDF-derived assertion updates are handled by the existing fallback.
    for attr_name in (
        "_fastkg_native_abox",
        "_fastkg_native_schema_abox",
        "_fastkg_native_store",
        "_fastkg_schema_file_ids",
        "_fastkg_data_file_ids",
    ):
        native_sidecar = getattr(data_graph, attr_name, None)
        if native_sidecar is not None:
            setattr(current_data_graph, attr_name, native_sidecar)
    timings.initial_data_copy_elapsed_ms = (perf_counter() - t0) * 1000.0

    inferred_assertions: List[Tuple[Identifier, URIRef]] = []
    iterations = 0
    closure: Optional[TargetDependencyClosure] = None
    if target_classes:
        analysis_dataset = build_reasoning_dataset_from_graphs(
            schema_graph=schema_graph,
            data_graph=current_data_graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            materialize_hierarchy=materialize_hierarchy,
            materialize_horn_safe_domain_range=materialize_horn_safe_domain_range,
            materialize_sameas=materialize_sameas,
            materialize_haskey_equality=materialize_haskey_equality,
            materialize_reflexive_properties=materialize_reflexive_properties,
            materialize_target_roles=False,
            native_sameas_canonicalization=native_sameas_canonicalization,
        )
        closure = compute_target_dependency_closure(
            analysis_dataset.ontology_graph,
            analysis_dataset.mapping,
            target_classes,
        )

    while iterations < max_iterations:
        iterations += 1
        dataset = build_reasoning_dataset_from_graphs(
            schema_graph=schema_graph,
            data_graph=current_data_graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            materialize_hierarchy=materialize_hierarchy,
            materialize_horn_safe_domain_range=materialize_horn_safe_domain_range,
            materialize_sameas=materialize_sameas,
            materialize_haskey_equality=materialize_haskey_equality,
            materialize_reflexive_properties=materialize_reflexive_properties,
            materialize_target_roles=materialize_target_roles,
            native_sameas_canonicalization=native_sameas_canonicalization,
            target_classes=target_classes,
            dependency_closure=closure,
        )

        target_classes_to_materialize = (
            closure.inferable_named_classes if closure is not None else collect_inferable_named_classes(dataset.ontology_graph)
        )
        if not target_classes_to_materialize:
            return ClassMaterializationResult(
                dataset=dataset,
                inferred_assertions=inferred_assertions,
                iterations=iterations,
            )

        from .dag_reasoner import DAGReasoner

        reasoner = DAGReasoner(dataset.kg, device=device)
        for class_term in target_classes_to_materialize:
            dag = compile_dataset_class_to_dag(dataset, class_term)
            reasoner.add_concept(str(class_term), dag)

        scores = reasoner.evaluate_all().detach().cpu()

        additions_this_round: List[Tuple[Identifier, URIRef]] = []
        for class_col, class_term in enumerate(target_classes_to_materialize):
            for node_idx, node_term in enumerate(dataset.mapping.node_terms):
                if float(scores[node_idx, class_col].item()) < threshold:
                    continue
                triple = (node_term, RDF.type, class_term)
                if triple in current_data_graph:
                    continue
                current_data_graph.add(triple)
                additions_this_round.append((node_term, class_term))

        if not additions_this_round:
            return ClassMaterializationResult(
                dataset=dataset,
                inferred_assertions=inferred_assertions,
                iterations=iterations,
            )

        inferred_assertions.extend(additions_this_round)

    dataset = build_reasoning_dataset_from_graphs(
        schema_graph=schema_graph,
        data_graph=current_data_graph,
        include_literals=include_literals,
        include_type_edges=include_type_edges,
        materialize_hierarchy=materialize_hierarchy,
        materialize_horn_safe_domain_range=materialize_horn_safe_domain_range,
        materialize_sameas=materialize_sameas,
        materialize_haskey_equality=materialize_haskey_equality,
        materialize_reflexive_properties=materialize_reflexive_properties,
        materialize_target_roles=materialize_target_roles,
        native_sameas_canonicalization=native_sameas_canonicalization,
        target_classes=target_classes,
        dependency_closure=closure,
    )
    return ClassMaterializationResult(
        dataset=dataset,
        inferred_assertions=inferred_assertions,
        iterations=iterations,
    )


def materialize_positive_sufficient_class_inferences(
    *,
    schema_graph: Graph,
    data_graph: Graph,
    initial_dataset: Optional[ReasoningDataset] = None,
    include_literals: bool = True,
    include_type_edges: bool = False,
    materialize_hierarchy: bool = True,
    materialize_horn_safe_domain_range: Optional[bool] = None,
    materialize_sameas: Optional[bool] = None,
    materialize_haskey_equality: Optional[bool] = None,
    materialize_reflexive_properties: Optional[bool] = None,
    materialize_target_roles: bool = False,
    native_sameas_canonicalization: bool = False,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
    max_iterations: int = 10,
    device: str = "cpu",
    enable_super_dag: bool = False,
    allow_extended_cardinality: bool = True,
    unique_name_assumption_for_cardinality: bool = False,
) -> ClassMaterializationResult:
    """
    Materialize positive OWA-style class assertions from normalized sufficient
    conditions over the supported Horn-friendly fragment.

    This pass treats extracted antecedents as sufficient evidence for the target
    class and iterates to a fixpoint. It is intentionally separate from the
    existing definitional / necessary-condition materializer.
    """

    total_t0 = perf_counter()
    timings = PositiveMaterializationTimings()
    profiler = ProfileRecorder()
    positive_root = profiler.start_root(
        "positive_reasoning",
        "positive_reasoning",
        category="host_runtime",
        device=device,
    )

    inferred_assertions: List[Tuple[Identifier, URIRef]] = []
    iterations = 0
    closure: Optional[TargetDependencyClosure] = None
    target_terms = [URIRef(term) if isinstance(term, str) else term for term in target_classes] if target_classes else None
    # Establish native coverage before paying for reader-derived rule
    # extraction.  The reader compiler remains the exact fallback for a
    # schema containing any native-marked unsupported shape.
    native_preflight_store = getattr(data_graph, "_fastkg_native_store", None)
    native_preflight_file_ids = getattr(data_graph, "_fastkg_schema_file_ids", None)
    native_preflight_specs = None
    native_preflight_maps = None
    native_preflight_rule_index = None
    native_schema_complete = False
    if native_preflight_store is not None and not include_type_edges:
        from .native_schema import (
            compile_native_sufficient_rule_specs,
            compute_native_sufficient_rule_dependency_closure,
            get_native_role_schema_maps,
            index_native_sufficient_rule_specs,
        )
        preflight_node = positive_root.add_child(ProfileNode(
            name="native_schema_preflight",
            label="native schema preflight",
            meta={"category": "tbox_cacheable"},
        ))
        preflight_t0 = perf_counter()
        native_preflight_specs = compile_native_sufficient_rule_specs(
            native_preflight_store, schema_file_ids=native_preflight_file_ids,
        )
        specs_elapsed = (perf_counter() - preflight_t0) * 1000.0
        preflight_node.add_child(ProfileNode("native_rule_specs", "native rule-spec compilation", specs_elapsed, meta={"category": "tbox_cacheable"}))
        preflight_t0 = perf_counter()
        native_preflight_maps = get_native_role_schema_maps(
            native_preflight_store, schema_file_ids=native_preflight_file_ids,
        )
        maps_elapsed = (perf_counter() - preflight_t0) * 1000.0
        preflight_node.add_child(ProfileNode("native_schema_maps", "native schema maps", maps_elapsed, meta={"category": "tbox_cacheable"}))
        preflight_t0 = perf_counter()
        native_preflight_rule_index = index_native_sufficient_rule_specs(native_preflight_specs)
        index_elapsed = (perf_counter() - preflight_t0) * 1000.0
        preflight_node.add_child(ProfileNode("native_rule_index", "native rule index", index_elapsed, meta={"category": "tbox_cacheable"}))
        if target_terms and all(term in native_preflight_store.abox.mapping.class_to_idx for term in target_terms):
            preflight_t0 = perf_counter()
            native_preflight_closure = compute_native_sufficient_rule_dependency_closure(
                native_preflight_specs,
                [native_preflight_store.abox.mapping.class_to_idx[term] for term in target_terms],
                rule_index=native_preflight_rule_index,
            )
            closure_elapsed = (perf_counter() - preflight_t0) * 1000.0
            preflight_node.add_child(ProfileNode("native_target_closure", "native target closure", closure_elapsed, meta={"category": "tbox_cacheable"}))
            required_ids = set(native_preflight_closure.inferable_class_ids)
            native_schema_complete = not any(
                marker.consequent_class_id is None or marker.consequent_class_id in required_ids
                for marker in native_preflight_specs.unsupported_axioms
            )
        else:
            native_schema_complete = not native_preflight_specs.unsupported_axioms
        preflight_node.elapsed_ms_inclusive = sum(child.elapsed_ms_inclusive for child in preflight_node.children)
    with profiler.scoped("schema_setup", "schema_setup", category="tbox_cacheable") as schema_setup_node:
        t0 = perf_counter()
        if native_schema_complete:
            base_rule_set = NormalizedSufficientRuleSet(rules=[], skipped_axioms=[])
        else:
            base_rule_set = collect_normalized_sufficient_condition_rules(schema_graph)
        timings.rule_extraction_elapsed_ms = (perf_counter() - t0) * 1000.0
        schema_setup_node.add_child(
            ProfileNode(
                name="rule_extraction",
                label=("native rule specs" if native_schema_complete else "rule extraction"),
                elapsed_ms_inclusive=timings.rule_extraction_elapsed_ms,
                meta={"category": "tbox_cacheable"},
            )
        )
        t0 = perf_counter()
        antecedents_by_consequent = index_normalized_sufficient_rules_by_consequent(base_rule_set)
        timings.rule_index_elapsed_ms = (perf_counter() - t0) * 1000.0
        if timings.rule_index_elapsed_ms:
            schema_setup_node.add_child(
                ProfileNode(
                    name="rule_index",
                    label="rule index",
                    elapsed_ms_inclusive=timings.rule_index_elapsed_ms,
                    meta={"category": "tbox_cacheable"},
                )
            )
        t0 = perf_counter()
        initial_ontology_graph = aggregate_rdflib_graphs((schema_graph, data_graph))
        timings.initial_ontology_merge_elapsed_ms = (perf_counter() - t0) * 1000.0
        if timings.initial_ontology_merge_elapsed_ms:
            schema_setup_node.add_child(
                ProfileNode(
                    name="initial_ontology_merge",
                    label="initial ontology merge",
                    elapsed_ms_inclusive=timings.initial_ontology_merge_elapsed_ms,
                    meta={"category": "abox_once"},
                )
            )
        # Planning is a small read-only classification pass.  Do it before
        # choosing the cache implementation so native-complete schemas can
        # build only the schema facts required by their selected passes.
        t0 = perf_counter()
        preprocessing_plan = plan_reasoning_preprocessing(
            initial_ontology_graph,
            target_classes=target_terms,
            materialize_hierarchy=materialize_hierarchy,
            materialize_horn_safe_domain_range=materialize_horn_safe_domain_range,
            materialize_sameas=materialize_sameas,
            materialize_haskey_equality=materialize_haskey_equality,
            materialize_reflexive_properties=materialize_reflexive_properties,
            materialize_target_roles=materialize_target_roles,
        )
        timings.preprocessing_plan_elapsed_ms = (perf_counter() - t0) * 1000.0
        if timings.preprocessing_plan_elapsed_ms:
            schema_setup_node.add_child(
                ProfileNode(
                    name="preprocessing_plan",
                    label="preprocessing plan",
                    elapsed_ms_inclusive=timings.preprocessing_plan_elapsed_ms,
                    meta={"category": "abox_once"},
                )
            )
        t0 = perf_counter()
        if native_schema_complete:
            from .native_schema import get_native_schema_maps

            native_runtime_schema_maps = get_native_schema_maps(
                native_preflight_store,
                schema_file_ids=native_preflight_file_ids,
                include_negative=False,
            )
            build_cache = build_native_reasoning_build_cache(
                native_preflight_store,
                schema_file_ids=native_preflight_file_ids,
                schema_maps=native_runtime_schema_maps,
            )
            sufficient_compile_context = build_native_ontology_compile_context(
                native_preflight_store,
                schema_maps=native_runtime_schema_maps,
            )
            cache_label = "native schema cache / compile context"
        else:
            build_cache = build_reasoning_build_cache(schema_graph)
            sufficient_compile_context = build_ontology_compile_context(schema_graph)
            cache_label = "schema cache / compile context"
        timings.schema_cache_elapsed_ms = (perf_counter() - t0) * 1000.0
        schema_setup_node.add_child(
            ProfileNode(
                name="schema_cache",
                label=cache_label,
                elapsed_ms_inclusive=timings.schema_cache_elapsed_ms,
                meta={"category": "tbox_cacheable"},
            )
        )
    # A partially supported GPU-DL schema can still lower many target DAGs
    # natively.  Keep the reader cache/context out of the hot setup path and
    # create it only if a particular target or compatibility dataset refresh
    # actually needs the reference compiler.
    reader_build_cache: Optional[ReasoningBuildCache] = None
    reader_compile_context: Optional[OntologyCompileContext] = None
    if not native_schema_complete:
        # The setup path already constructed the reference artifacts for this
        # schema; preserve that work for reader DAG fallbacks.
        reader_build_cache = build_cache
        reader_compile_context = sufficient_compile_context

    def _reader_fallback_artifacts() -> tuple[ReasoningBuildCache, OntologyCompileContext]:
        nonlocal reader_build_cache, reader_compile_context
        if reader_build_cache is None:
            reader_build_cache = build_reasoning_build_cache(schema_graph)
        if reader_compile_context is None:
            reader_compile_context = build_ontology_compile_context(schema_graph)
        return reader_build_cache, reader_compile_context
    active_has_key_axioms = (
        build_cache.has_key_axioms
        if preprocessing_plan.materialize_haskey_equality.enabled
        else {}
    )
    loop_materialize_hierarchy = preprocessing_plan.materialize_hierarchy.enabled
    loop_materialize_sameas = preprocessing_plan.materialize_sameas.enabled
    loop_materialize_haskey_equality = preprocessing_plan.materialize_haskey_equality.enabled
    loop_materialize_horn_safe_domain_range = preprocessing_plan.materialize_horn_safe_domain_range.enabled
    loop_materialize_atomic_domain_range = preprocessing_plan.materialize_atomic_domain_range.enabled
    loop_preprocessing_plan = preprocessing_plan
    # An inferred membership in a singleton nominal or HasKey class can add a
    # new equality component after initial preprocessing.  This remains true
    # when the initial ABox was canonically saturated, so do not suppress the
    # trigger merely because that preferred native mode is enabled.
    sameas_trigger_classes = (
        set(build_cache.singleton_nominals.keys())
        | set(active_has_key_axioms.keys())
    )
    sameas_state: Optional[SameAsIncrementalState] = None
    # A fastkg candidate computes this target closure from native rule IDs
    # below, after its structural store has been selected.  Avoid paying for a
    # reader graph walk only to replace the result moments later.
    shared_native_closure_candidate = (
        getattr(data_graph, "_fastkg_native_store", None) is not None
        and not include_type_edges
    )
    if target_terms and not shared_native_closure_candidate:
        t0 = perf_counter()
        closure = compute_sufficient_rule_dependency_closure(base_rule_set, target_terms)
        timings.dependency_closure_elapsed_ms = (perf_counter() - t0) * 1000.0
        positive_root.children[0].add_child(
            ProfileNode(
                name="dependency_closure",
                label="dependency closure",
                elapsed_ms_inclusive=timings.dependency_closure_elapsed_ms,
                meta={"category": "tbox_cacheable"},
            )
        )
    target_classes_to_materialize = (
        [
            class_term
            for class_term in closure.inferable_named_classes
            if antecedents_by_consequent.get(class_term)
        ]
        if closure is not None
        else sorted(antecedents_by_consequent.keys(), key=str)
    )
    compiled_dags: Dict[URIRef, ConstraintDAG] = {}
    merged_super_dag: Optional[MergedConstraintDAG] = None
    super_dag_plan: Optional[SuperDAGExecutionPlan] = None
    native_fast_reasoner = None
    native_fast_sim_class: Optional[torch.Tensor] = None
    use_incremental_rebuild = False
    use_native_positive_updates = False
    previous_incremental_dataset: Optional[ReasoningDataset] = None
    seeded_dataset: Optional[ReasoningDataset] = initial_dataset
    pending_type_assertions: Optional[List[Tuple[Identifier, URIRef]]] = None
    final_dataset: Optional[ReasoningDataset] = None
    terminated_early = False
    use_native_gpu_el_loop = (
        not preprocessing_plan.materialize_hierarchy.enabled
        and not preprocessing_plan.materialize_horn_safe_domain_range.enabled
        and not preprocessing_plan.materialize_atomic_domain_range.enabled
        and (native_sameas_canonicalization or not preprocessing_plan.materialize_sameas.enabled)
        and not preprocessing_plan.materialize_reflexive_properties.enabled
        and not preprocessing_plan.materialize_target_roles.enabled
        and not include_type_edges
    )
    # Fastkg's initial dataset construction can still decide whether a
    # particular schema feature is native-eligible.  Do not nevertheless
    # clone the compatibility ABox pre-emptively: native success means all
    # later type/equality updates use NativeABox/KGraph directly.  The legacy
    # branch below allocates this working graph lazily if it is actually used.
    fastkg_native_loop_candidate = (
        getattr(data_graph, "_fastkg_native_store", None) is not None
        and not include_type_edges
    )
    native_sufficient_rule_specs = None
    native_sufficient_schema_maps = None
    native_sufficient_store = None
    native_sufficient_schema_file_ids = None
    native_sufficient_rule_index = None
    native_shared_closure_active = False
    # Keep the native schema activation separate from schema compilation and
    # from the first native ABox assembly.  Both happen before iteration 1,
    # and without explicit nodes they otherwise appear as positive-reasoning
    # ``self`` time in the timing tree.
    native_schema_activation_node: Optional[ProfileNode] = None
    native_schema_activation_t0: Optional[float] = None
    if fastkg_native_loop_candidate:
        native_schema_activation_t0 = perf_counter()
        native_schema_activation_node = positive_root.add_child(
            ProfileNode(
                name="native_schema_activation",
                label="native schema activation",
                elapsed_ms_inclusive=0.0,
                meta={"category": "tbox_cacheable"},
            )
        )
        # The shared GPU-DL path still keeps reader-derived indexes for
        # super-DAG and unsupported-shape compatibility during migration.
        # Its target closure and per-target DAGs, however, now come from
        # parser-global structural IDs.  Build these immutable artifacts once,
        # outside the ABox fixpoint.
        from .native_schema import (
            compile_native_sufficient_rule_specs,
            compute_native_sufficient_rule_dependency_closure,
            get_native_role_schema_maps,
            index_native_sufficient_rule_specs,
        )

        native_sufficient_store = native_preflight_store
        native_sufficient_schema_file_ids = native_preflight_file_ids
        native_sufficient_rule_specs = native_preflight_specs or compile_native_sufficient_rule_specs(
            native_sufficient_store,
            schema_file_ids=native_sufficient_schema_file_ids,
        )
        native_sufficient_schema_maps = native_preflight_maps or get_native_role_schema_maps(
            native_sufficient_store,
            schema_file_ids=native_sufficient_schema_file_ids,
        )
        native_sufficient_rule_index = native_preflight_rule_index or index_native_sufficient_rule_specs(
            native_sufficient_rule_specs,
        )

        # Use the same ID-native target closure as the graph-free EL route.
        # The shared path keeps the already-built reader indexes available for
        # super-DAG and unsupported-shape fallback during this migration, but
        # target selection and the closure passed to native preprocessing no
        # longer need to walk reader rule objects for supported schemas.
        native_mapping = native_sufficient_store.abox.mapping
        native_target_ids = (
            [native_mapping.class_to_idx[target] for target in target_terms]
            if target_terms is not None and all(target in native_mapping.class_to_idx for target in target_terms)
            else list(native_sufficient_rule_index.antecedents_by_consequent)
        )
        native_closure_t0 = perf_counter()
        native_dependency_closure = compute_native_sufficient_rule_dependency_closure(
            native_sufficient_rule_specs,
            native_target_ids,
            rule_index=native_sufficient_rule_index,
        )
        timings.dependency_closure_elapsed_ms = (perf_counter() - native_closure_t0) * 1000.0
        native_schema_activation_node.add_child(
            ProfileNode(
                name="dependency_closure_native",
                label="native dependency closure",
                elapsed_ms_inclusive=timings.dependency_closure_elapsed_ms,
                meta={"category": "tbox_cacheable"},
            )
        )
        native_helper_terms = {
            helper_id: helper_term
            for helper_term, helper_id in native_sufficient_rule_specs.synthetic_helper_class_ids.items()
        }

        def _native_closure_term(class_id: int) -> URIRef | None:
            if 0 <= class_id < len(native_mapping.class_terms):
                term = native_mapping.class_terms[class_id]
                return term if isinstance(term, URIRef) else None
            return native_helper_terms.get(class_id)

        native_closure_terms = [
            _native_closure_term(class_id)
            for class_id in native_dependency_closure.inferable_class_ids
        ]
        unsupported_consequents = {
            marker.consequent_class_id
            for marker in native_sufficient_rule_specs.unsupported_axioms
            if marker.consequent_class_id is not None
        }
        native_shared_closure_active = (
            # A partial native rule set may omit a reader-supported rule whose
            # consequent is not itself marked unsupported.  Until closure
            # coverage is tracked per reader target, it must not replace the
            # reader target set for a schema with any unsupported shape.
            native_schema_complete
            and
            all(term is not None for term in native_closure_terms)
            and not (set(native_dependency_closure.inferable_class_ids) & unsupported_consequents)
        )
        if native_shared_closure_active:
            target_closure_terms = [term for term in native_closure_terms if term is not None]
            closure = TargetDependencyClosure(
                target_classes=sorted(target_terms or target_closure_terms, key=str),
                referenced_named_classes=sorted(
                    (
                        term
                        for term in (
                            _native_closure_term(class_id)
                            for class_id in native_dependency_closure.referenced_class_ids
                        )
                        if term is not None
                    ),
                    key=str,
                ),
                inferable_named_classes=sorted(target_closure_terms, key=str),
                referenced_properties=sorted(
                    (
                        native_mapping.prop_terms[prop_id]
                        for prop_id in native_dependency_closure.referenced_property_ids
                    ),
                    key=str,
                ),
            )
            target_classes_to_materialize = [
                class_term
                for class_term in closure.inferable_named_classes
                if native_sufficient_rule_index.antecedents_by_consequent.get(
                    native_mapping.class_to_idx.get(class_term, native_sufficient_rule_specs.synthetic_helper_class_ids.get(class_term, -1))
                )
            ]
        elif target_terms is not None:
            # An unsupported expression must not force *every* requested
            # target through the reader compiler.  In particular, a schema
            # may contain an unsupported upper bound for one target while a
            # different target has a fully native-safe lower-bound rule.
            #
            # Keep the reader dependency closure as the conservative baseline,
            # then add each independently supported requested target.  The
            # native dependency closure is intentionally *forward* (it lists
            # every consequent reachable from shared antecedents), so it is
            # not a suitable per-target support proof: e.g. the UGStudent
            # closure also mentions unrelated cardinality targets.  The
            # reader closure still supplies ordinary prerequisites; this adds
            # only the native target rule that the reader normalizer cannot
            # express (such as qualified exact-cardinality's safe >= 1 part).
            # This deliberately does not replace reader targets, so mixed
            # schemas retain reader-only consequences as well.
            native_direct_terms: set[URIRef] = set()
            for target_term in target_terms:
                if _native_sufficient_target_is_supported(
                    native_sufficient_rule_specs,
                    native_mapping,
                    target_term,
                ):
                    native_direct_terms.add(target_term)
            if native_direct_terms:
                target_classes_to_materialize = sorted(
                    set(target_classes_to_materialize) | native_direct_terms,
                    key=str,
                )
    if use_native_gpu_el_loop or fastkg_native_loop_candidate:
        current_data_graph = data_graph
    else:
        t0 = perf_counter()
        current_data_graph = Graph()
        for triple in data_graph:
            current_data_graph.add(triple)
        # The mutable compatibility graph is an iterative working copy, but
        # negative materialization still needs the immutable parser-global
        # fastkg store for schema structure and explicit ABox negatives.
        for attr_name in (
            "_fastkg_native_abox",
            "_fastkg_native_schema_abox",
            "_fastkg_native_store",
            "_fastkg_schema_file_ids",
            "_fastkg_data_file_ids",
        ):
            native_sidecar = getattr(data_graph, attr_name, None)
            if native_sidecar is not None:
                setattr(current_data_graph, attr_name, native_sidecar)
        timings.initial_data_copy_elapsed_ms = (perf_counter() - t0) * 1000.0
        positive_root.add_child(
            ProfileNode(
                name="initial_data_copy",
                label="initial data copy",
                elapsed_ms_inclusive=timings.initial_data_copy_elapsed_ms,
                meta={"category": "abox_once"},
            )
        )
    native_fast_dataset: Optional[ReasoningDataset] = None
    native_fast_inferred_assertion_chunks: List[Tuple[torch.Tensor, torch.Tensor]] = []
    # Native initial construction is only safe when every normalized rule
    # class is already represented in fastkg's global class vocabulary.
    def _condition_class_terms(condition: NormalizedSufficientCondition) -> set[URIRef]:
        terms = ({condition.class_term} if condition.class_term is not None else set())
        for child in condition.children:
            terms.update(_condition_class_terms(child))
        return terms

    native_initial_class_terms = (
        set(getattr(data_graph, "_fastkg_native_store").abox.mapping.class_terms)
        if fastkg_native_loop_candidate
        else set()
    )
    native_initial_class_terms.update(build_cache.schema_class_terms)
    native_initial_required_classes = {
        rule.consequent_class
        for rule in base_rule_set.rules
    }
    for rule in base_rule_set.rules:
        native_initial_required_classes.update(_condition_class_terms(rule.antecedent))
    fastkg_native_initial_eligible = (
        fastkg_native_loop_candidate
        and native_initial_required_classes <= native_initial_class_terms
    )
    if native_schema_activation_node is not None and native_schema_activation_t0 is not None:
        native_schema_activation_node.elapsed_ms_inclusive = (
            perf_counter() - native_schema_activation_t0
        ) * 1000.0
    if fastkg_native_initial_eligible and seeded_dataset is None:
        # Build the initial ABox directly from the already-parsed global store.
        # This is intentionally outside the iteration timing: it replaces the
        # former compatibility dataset refresh rather than adding another one.
        native_initial_dataset_t0 = perf_counter()
        native_store = getattr(data_graph, "_fastkg_native_store")
        native_schema_file_ids = getattr(data_graph, "_fastkg_schema_file_ids")
        native_data_file_ids = getattr(data_graph, "_fastkg_data_file_ids")
        seeded_dataset = _load_fastkg_native_runtime_dataset(
            store=native_store,
            schema_file_ids=native_schema_file_ids,
            data_file_ids=native_data_file_ids,
            materialize_hierarchy=loop_materialize_hierarchy,
            materialize_reflexive_properties=preprocessing_plan.materialize_reflexive_properties.enabled,
            materialize_sameas=loop_materialize_sameas,
            materialize_haskey_equality=loop_materialize_haskey_equality,
            materialize_atomic_domain_range=loop_materialize_atomic_domain_range,
            materialize_horn_safe_domain_range=loop_materialize_horn_safe_domain_range,
            # Schema files can contain ordinary named-individual assertions
            # (including owl:sameAs components) that are semantically part of
            # the combined ABox.  Import their native, seed-scoped closure so
            # the fastkg route matches RDFLib's combined-graph equality view
            # without admitting TBox expression syntax.
            import_schema_individuals=True,
            # Production GPU-DL eagerly propagates HasKey components but
            # delays singleton nominal activation to the positive loop.  Its
            # compatibility contract exposes propagated facts, not generated
            # equality edges, during this initial pass.
            materialize_identity_axioms=True,
            materialize_singleton_nominals=False,
            emit_equality_edges=False,
            canonicalize_identity_components=True,
            extra_schema_class_terms=tuple(build_cache.schema_class_terms),
            # Reuse the parser-global artifacts compiled during preflight.
            # Recompiling these here used to duplicate the native schema walk
            # immediately before the first KGraph was constructed.
            native_sufficient_helper_terms=native_sufficient_rule_specs.synthetic_helper_terms,
            # Lightweight RBox maps suffice for DAG lowering, but native
            # preprocessing passes need the full map.  Let the runtime build
            # that richer cache only when one was actually requested.
            native_schema_maps=(
                None
                if (
                    loop_materialize_hierarchy
                    or preprocessing_plan.materialize_reflexive_properties.enabled
                    or loop_materialize_sameas
                    or loop_materialize_haskey_equality
                    or loop_materialize_atomic_domain_range
                    or loop_materialize_horn_safe_domain_range
                )
                else native_sufficient_schema_maps
            ),
            include_literals=include_literals,
        )
        if preprocessing_plan.materialize_target_roles.enabled and target_terms:
            seeded_dataset = materialize_native_runtime_target_roles(seeded_dataset, target_terms)
        timings.initial_data_copy_elapsed_ms = (perf_counter() - native_initial_dataset_t0) * 1000.0
        positive_root.add_child(
            ProfileNode(
                name="native_initial_dataset",
                label="native initial dataset",
                elapsed_ms_inclusive=timings.initial_data_copy_elapsed_ms,
                meta={"category": "abox_once"},
            )
        )
    can_use_super_dag = False
    if enable_super_dag and use_native_gpu_el_loop and len(target_classes_to_materialize) > 1:
        plan_key = tuple(
            sorted(
                {
                    sufficient_compile_context.dependency_analysis.canonical_map.get(class_term, class_term)
                    for class_term in target_classes_to_materialize
                },
                key=str,
            )
        )
        super_dag_plan = sufficient_compile_context.super_dag_plan_cache.get(plan_key)
        if super_dag_plan is None:
            super_dag_plan = build_super_dag_execution_plan(
                target_classes_to_materialize,
                antecedents_by_consequent,
                sufficient_compile_context.dependency_analysis,
            )
            sufficient_compile_context.super_dag_plan_cache[plan_key] = super_dag_plan
        can_use_super_dag = any(len(group.target_order) > 1 or group.is_cyclic for group in super_dag_plan.groups)
    super_dag_class_indices_by_group: Dict[
        Tuple[int, Tuple[Identifier, ...], Tuple[URIRef, ...]],
        torch.Tensor,
    ] = {}
    super_dag_dependency_class_indices_by_group: Dict[
        Tuple[int, Tuple[int, int, int]],
        frozenset[int],
    ] = {}
    previous_iteration_added_class_indices: Optional[frozenset[int]] = None

    def _attach_dataset_refresh_breakdown(
        dataset_node: ProfileNode,
        preprocessing: PreprocessingTimings,
    ) -> None:
        scan_cache_elapsed_ms = preprocessing.scan_cache_build_elapsed_ms
        assembly_elapsed_ms = (
            preprocessing.data_copy_elapsed_ms
            + preprocessing.ontology_merge_elapsed_ms
            + preprocessing.hierarchy_elapsed_ms
            + preprocessing.atomic_domain_range_elapsed_ms
            + preprocessing.horn_safe_domain_range_elapsed_ms
            + preprocessing.sameas_elapsed_ms
            + preprocessing.reflexive_elapsed_ms
            + preprocessing.target_role_elapsed_ms
            + preprocessing.schema_individual_import_elapsed_ms
            + preprocessing.native_abox_alignment_elapsed_ms
            + preprocessing.native_abox_hierarchy_elapsed_ms
            + preprocessing.native_abox_domain_range_elapsed_ms
            + preprocessing.native_abox_reflexive_elapsed_ms
            + preprocessing.native_abox_target_role_elapsed_ms
            + preprocessing.kgraph_build_elapsed_ms
        )
        refresh_component_total_ms = assembly_elapsed_ms + scan_cache_elapsed_ms
        refresh_tolerance_ms = max(50.0, dataset_node.elapsed_ms_inclusive * 0.01)
        if refresh_component_total_ms > dataset_node.elapsed_ms_inclusive + refresh_tolerance_ms:
            return
        if scan_cache_elapsed_ms:
            scan_cache_node = dataset_node.add_child(
                ProfileNode(
                    name="scan_cache_index_prep",
                    label="scan cache/index prep",
                    elapsed_ms_inclusive=scan_cache_elapsed_ms,
                    meta={"category": "host_runtime"},
                )
            )
            if preprocessing.mapping_vocab_collect_elapsed_ms:
                scan_cache_node.add_child(
                    ProfileNode(
                        name="mapping_vocab_collect",
                        label="vocab collect",
                        elapsed_ms_inclusive=preprocessing.mapping_vocab_collect_elapsed_ms,
                        meta={"category": "host_runtime"},
                    )
                )
            if preprocessing.mapping_graph_scan_elapsed_ms:
                scan_cache_node.add_child(
                    ProfileNode(
                        name="mapping_graph_scan",
                        label="graph scan",
                        elapsed_ms_inclusive=preprocessing.mapping_graph_scan_elapsed_ms,
                        meta={"category": "host_runtime"},
                    )
                )
        dataset_assembly = dataset_node.add_child(
            ProfileNode(
                name="dataset_native_assembly",
                label="dataset build/native assembly",
                elapsed_ms_inclusive=assembly_elapsed_ms,
                meta={"category": "host_runtime"},
            )
        )
        for child_name, child_label, child_elapsed, category in (
            ("data_copy", "data copy", preprocessing.data_copy_elapsed_ms, "host_runtime"),
            ("ontology_merge", "ontology merge", preprocessing.ontology_merge_elapsed_ms, "host_runtime"),
            ("hierarchy", "hierarchy", preprocessing.hierarchy_elapsed_ms, "host_runtime"),
            ("atomic_domain_range", "atomic domain/range", preprocessing.atomic_domain_range_elapsed_ms, "host_runtime"),
            ("horn_safe_domain_range", "horn-safe domain/range", preprocessing.horn_safe_domain_range_elapsed_ms, "host_runtime"),
            ("sameas", "sameAs", preprocessing.sameas_elapsed_ms, "host_runtime"),
            ("reflexive", "reflexive", preprocessing.reflexive_elapsed_ms, "host_runtime"),
            ("target_roles", "target roles", preprocessing.target_role_elapsed_ms, "host_runtime"),
            ("schema_individual_import", "schema individual import", preprocessing.schema_individual_import_elapsed_ms, "host_runtime"),
            ("native_abox_alignment", "fastkg vocabulary alignment", preprocessing.native_abox_alignment_elapsed_ms, "host_runtime"),
            ("native_abox_hierarchy", "fastkg native hierarchy", preprocessing.native_abox_hierarchy_elapsed_ms, "host_runtime"),
            ("native_abox_domain_range", "fastkg native domain/range", preprocessing.native_abox_domain_range_elapsed_ms, "host_runtime"),
            ("native_abox_reflexive", "fastkg native reflexive properties", preprocessing.native_abox_reflexive_elapsed_ms, "host_runtime"),
            ("native_abox_target_roles", "fastkg native target roles", preprocessing.native_abox_target_role_elapsed_ms, "host_runtime"),
        ):
            if child_elapsed:
                dataset_assembly.add_child(
                    ProfileNode(
                        name=child_name,
                        label=child_label,
                        elapsed_ms_inclusive=child_elapsed,
                        meta={"category": category},
                    )
                )

        if preprocessing.kgraph_build_elapsed_ms:
            kgraph_node = dataset_assembly.add_child(
                ProfileNode(
                    name="kgraph_build",
                    label="kgraph build",
                    elapsed_ms_inclusive=preprocessing.kgraph_build_elapsed_ms,
                    meta={"category": "host_runtime"},
                )
            )
            mapping_finalize_total = (
                preprocessing.mapping_sort_elapsed_ms
                + preprocessing.mapping_index_elapsed_ms
            )
            if mapping_finalize_total:
                mapping_finalize = kgraph_node.add_child(
                    ProfileNode(
                        name="mapping_finalize",
                        label="mapping finalize",
                        elapsed_ms_inclusive=mapping_finalize_total,
                        meta={"category": "host_runtime"},
                    )
                )
                if preprocessing.mapping_sort_elapsed_ms:
                    mapping_finalize.add_child(
                        ProfileNode(
                            "mapping_sort",
                            "mapping sort",
                            preprocessing.mapping_sort_elapsed_ms,
                            meta={"category": "host_runtime"},
                        )
                    )
                if preprocessing.mapping_index_elapsed_ms:
                    mapping_finalize.add_child(
                        ProfileNode(
                            "mapping_index",
                            "mapping index",
                            preprocessing.mapping_index_elapsed_ms,
                            meta={"category": "host_runtime"},
                        )
                    )
            kgraph_internal_total = (
                preprocessing.kgraph_edge_bucket_elapsed_ms
                + preprocessing.kgraph_negative_helper_elapsed_ms
                + preprocessing.kgraph_literal_feature_elapsed_ms
                + preprocessing.kgraph_adjacency_elapsed_ms
            )
            if kgraph_internal_total:
                kgraph_internals = kgraph_node.add_child(
                    ProfileNode(
                        name="kgraph_internals",
                        label="kgraph internals",
                        elapsed_ms_inclusive=kgraph_internal_total,
                        meta={"category": "host_runtime"},
                    )
                )
                for child_name, child_label, child_elapsed in (
                    ("edge_buckets", "edge buckets", preprocessing.kgraph_edge_bucket_elapsed_ms),
                    ("negative_helpers", "negative helpers", preprocessing.kgraph_negative_helper_elapsed_ms),
                    ("literal_features", "literal features", preprocessing.kgraph_literal_feature_elapsed_ms),
                    ("adjacency", "adjacency", preprocessing.kgraph_adjacency_elapsed_ms),
                ):
                    if child_elapsed:
                        kgraph_internals.add_child(
                            ProfileNode(
                                name=child_name,
                                label=child_label,
                                elapsed_ms_inclusive=child_elapsed,
                                meta={"category": "host_runtime"},
                            )
                        )

    def _build_subclass_similarity_matrix_for_dataset(
        dataset: ReasoningDataset,
    ) -> Optional[torch.Tensor]:
        num_classes = len(dataset.mapping.class_terms)
        if num_classes == 0:
            return None

        sim_class = torch.eye(num_classes, dtype=torch.float32)
        for stored_class, stored_idx in dataset.mapping.class_to_idx.items():
            for super_class in sufficient_compile_context.subclass_supers.get(stored_class, ()):
                super_idx = dataset.mapping.class_to_idx.get(super_class)
                if super_idx is not None:
                    sim_class[stored_idx, super_idx] = 1.0
        return sim_class

    while iterations < max_iterations:
        iterations += 1
        timings.iterations = iterations
        iteration_timing = MaterializationIterationTiming(iteration=iterations)
        with profiler.scoped(
            f"iteration_{iterations}",
            f"iteration_{iterations}",
            category="host_runtime",
            iteration=iterations,
        ) as iteration_node:
            if (use_native_gpu_el_loop or use_native_positive_updates) and native_fast_dataset is not None:
                dataset = native_fast_dataset
                native_fast_dataset = None
                dataset_already_on_reasoner = True
            elif seeded_dataset is not None:
                dataset = seeded_dataset
                seeded_dataset = None
                dataset_already_on_reasoner = False
                if dataset.preprocessing_timings is not None:
                    _accumulate_preprocessing_timings(
                        timings,
                        dataset.preprocessing_timings,
                        iteration_timing=iteration_timing,
                    )
            elif use_incremental_rebuild:
                dataset_already_on_reasoner = False
                with profiler.scoped("dataset_refresh", "dataset_refresh", category="host_runtime") as dataset_node:
                    fallback_build_cache, _ = _reader_fallback_artifacts()
                    dataset = _build_reasoning_dataset_from_preprocessed_graph(
                        schema_graph=schema_graph,
                        effective_data_graph=current_data_graph,
                        include_literals=include_literals,
                        include_type_edges=include_type_edges,
                        include_negative_helpers=False,
                        preprocessing_plan=loop_preprocessing_plan,
                        build_cache=fallback_build_cache,
                        rerun_sameas=False,
                        previous_dataset=previous_incremental_dataset,
                        new_type_assertions=pending_type_assertions,
                        build_ontology_graph=False,
                        sameas_state=sameas_state,
                        unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
                    )
                    if dataset.preprocessing_timings is not None:
                        _accumulate_preprocessing_timings(
                            timings,
                            dataset.preprocessing_timings,
                            iteration_timing=iteration_timing,
                        )
                        _attach_dataset_refresh_breakdown(dataset_node, dataset.preprocessing_timings)
            else:
                dataset_already_on_reasoner = False
                with profiler.scoped("dataset_refresh", "dataset_refresh", category="host_runtime") as dataset_node:
                    fallback_build_cache, _ = _reader_fallback_artifacts()
                    dataset = build_reasoning_dataset_from_graphs(
                        schema_graph=schema_graph,
                        data_graph=current_data_graph,
                        include_literals=include_literals,
                        include_type_edges=include_type_edges,
                        include_negative_helpers=False,
                        materialize_hierarchy=loop_materialize_hierarchy,
                        materialize_horn_safe_domain_range=loop_materialize_horn_safe_domain_range,
                        materialize_atomic_domain_range=loop_materialize_atomic_domain_range,
                        materialize_sameas=loop_materialize_sameas,
                        materialize_haskey_equality=loop_materialize_haskey_equality,
                        materialize_reflexive_properties=preprocessing_plan.materialize_reflexive_properties.enabled,
                        materialize_target_roles=materialize_target_roles,
                        native_sameas_canonicalization=native_sameas_canonicalization,
                        target_classes=target_terms,
                        dependency_closure=closure,
                        build_cache=fallback_build_cache,
                        unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
                    )
                    if (
                        sameas_state is None
                        and preprocessing_plan.materialize_sameas.enabled
                        and not native_sameas_canonicalization
                        and sameas_trigger_classes
                    ):
                        t0 = perf_counter()
                        sameas_state = _build_sameas_incremental_state(
                            dataset.data_graph,
                            singleton_nominals=fallback_build_cache.singleton_nominals,
                            has_key_axioms=active_has_key_axioms,
                        )
                        timings.sameas_state_init_elapsed_ms += (perf_counter() - t0) * 1000.0
                    if dataset.preprocessing_timings is not None:
                        _accumulate_preprocessing_timings(
                            timings,
                            dataset.preprocessing_timings,
                            iteration_timing=iteration_timing,
                        )
                        _attach_dataset_refresh_breakdown(dataset_node, dataset.preprocessing_timings)

            if not target_classes_to_materialize:
                timings.iteration_timings.append(iteration_timing)
                final_dataset = dataset
                terminated_early = True
                break

            from .dag_reasoner import DAGReasoner

            with profiler.scoped("reasoner_setup", "reasoner setup", category="host_runtime", device=device) as reasoner_node:
                # Make cold CUDA-context creation explicit.  Without this,
                # the first-run driver initialization is misleadingly charged
                # to KGraph preparation / DAGReasoner construction.
                cuda_init_elapsed_ms = 0.0
                if device.startswith("cuda") and torch.cuda.is_available() and not torch.cuda.is_initialized():
                    cuda_init_t0 = perf_counter()
                    torch.cuda.init()
                    cuda_init_elapsed_ms = (perf_counter() - cuda_init_t0) * 1000.0
                    timings.cuda_device_init_elapsed_ms += cuda_init_elapsed_ms
                    iteration_timing.cuda_device_init_elapsed_ms += cuda_init_elapsed_ms
                    reasoner_node.add_child(
                        ProfileNode(
                            name="cuda_device_init",
                            label="CUDA device initialization (cold)",
                            elapsed_ms_inclusive=cuda_init_elapsed_ms,
                            meta={"category": "device_runtime", "device": device},
                        )
                    )
                reasoner_t0 = perf_counter()
                kgraph_device_prepare_elapsed_ms = 0.0
                # Native positive updates that change only type columns retain
                # the exact same CSR lists. Reuse the prepared device graph in
                # that case even when the profile also performed an initial
                # hierarchy/sameAs preprocessing pass. A later equality pass
                # can replace structural arrays; it correctly creates a new
                # reasoner below.
                reuse_prepared_structure = (
                    native_fast_reasoner is not None
                    and (use_native_gpu_el_loop or use_native_positive_updates)
                    and native_fast_reasoner.graph.num_nodes == dataset.kg.num_nodes
                    and native_fast_reasoner.graph.offsets_p is dataset.kg.offsets_p
                    and native_fast_reasoner.graph.neighbors_p is dataset.kg.neighbors_p
                )
                if reuse_prepared_structure:
                    reasoner = native_fast_reasoner
                    reasoner.update_node_types(dataset.kg.node_types)
                    reasoner.rebind_graph_without_node_type_refresh(dataset.kg)
                    reasoner.clear_concepts()
                elif use_native_gpu_el_loop:
                    if native_fast_sim_class is None:
                        native_fast_sim_class = _build_subclass_similarity_matrix_for_dataset(dataset)
                    reasoner = DAGReasoner(dataset.kg, device=device, sim_class=native_fast_sim_class)
                    native_fast_reasoner = reasoner
                    kgraph_device_prepare_elapsed_ms = reasoner.kgraph_device_prepare_elapsed_ms
                else:
                    sim_class = None
                    if not loop_materialize_hierarchy:
                        sim_class = _build_subclass_similarity_matrix_for_dataset(dataset)
                    reasoner = DAGReasoner(dataset.kg, device=device, sim_class=sim_class)
                    if fastkg_native_loop_candidate:
                        native_fast_reasoner = reasoner
                    kgraph_device_prepare_elapsed_ms = reasoner.kgraph_device_prepare_elapsed_ms
                if kgraph_device_prepare_elapsed_ms:
                    timings.kgraph_device_prepare_elapsed_ms += kgraph_device_prepare_elapsed_ms
                    iteration_timing.kgraph_device_prepare_elapsed_ms += kgraph_device_prepare_elapsed_ms
                    reasoner_node.add_child(
                        ProfileNode(
                            name="kgraph_device_prepare",
                            label=(
                                "KGraph device preparation (cold)"
                                if iterations == 1
                                else "KGraph device preparation"
                            ),
                            elapsed_ms_inclusive=kgraph_device_prepare_elapsed_ms,
                            meta={"category": "device_runtime", "device": device},
                        )
                    )
                reasoner_elapsed_ms = (perf_counter() - reasoner_t0) * 1000.0
                timings.reasoner_setup_elapsed_ms += reasoner_elapsed_ms
                iteration_timing.reasoner_setup_elapsed_ms += reasoner_elapsed_ms
            with profiler.scoped("dag_compile", "dag compile", category="host_runtime", device=device):
                compile_t0 = perf_counter()
                for class_term in target_classes_to_materialize:
                    dag = compiled_dags.get(class_term)
                    if dag is None:
                        use_native_direct_dag = (
                            native_sufficient_rule_specs is not None
                            and dataset.native_schema_store is native_sufficient_store
                            and _native_sufficient_target_is_supported(
                                native_sufficient_rule_specs,
                                dataset.mapping,
                                class_term,
                            )
                        )
                        if use_native_direct_dag:
                            try:
                                dag = compile_native_sufficient_class_to_dag(
                                    native_sufficient_store,
                                    dataset.mapping,
                                    class_term,
                                    schema_file_ids=native_sufficient_schema_file_ids,
                                    rule_specs=native_sufficient_rule_specs,
                                    schema_maps=native_sufficient_schema_maps,
                                    allow_extended_cardinality=allow_extended_cardinality,
                                )
                            except ValueError:
                                # Keep the reader compiler as a narrow
                                # migration fallback for a target whose
                                # concrete mapping lacks a synthetic helper.
                                use_native_direct_dag = False
                        if not use_native_direct_dag:
                            _fallback_cache, fallback_compile_context = _reader_fallback_artifacts()
                            dag = compile_sufficient_condition_dag(
                                schema_graph,
                                dataset.mapping,
                                class_term,
                                rule_set=base_rule_set,
                                antecedents_by_consequent=antecedents_by_consequent,
                                compile_context=fallback_compile_context,
                                allow_extended_cardinality=allow_extended_cardinality,
                            )
                        compiled_dags[class_term] = dag
                    if not can_use_super_dag:
                        reasoner.add_concept(str(class_term), dag)
                if can_use_super_dag and super_dag_plan is not None:
                    for group in super_dag_plan.groups:
                        if len(group.target_order) <= 1:
                            continue
                        cache_key = (
                            tuple(group.target_order),
                            _mapping_cache_identity(dataset.mapping),
                        )
                        merged_super_dag = sufficient_compile_context.super_dag_cache.get(cache_key)
                        if merged_super_dag is None:
                            merged_super_dag = merge_constraint_dags(
                                {class_term: compiled_dags[class_term] for class_term in group.target_order}
                            )
                            sufficient_compile_context.super_dag_cache[cache_key] = merged_super_dag
                elif can_use_super_dag:
                    cache_key = (
                        tuple(target_classes_to_materialize),
                        _mapping_cache_identity(dataset.mapping),
                    )
                    merged_super_dag = sufficient_compile_context.super_dag_cache.get(cache_key)
                    if merged_super_dag is None:
                        merged_super_dag = merge_constraint_dags(
                            {class_term: compiled_dags[class_term] for class_term in target_classes_to_materialize}
                        )
                        sufficient_compile_context.super_dag_cache[cache_key] = merged_super_dag
                compile_elapsed_ms = (perf_counter() - compile_t0) * 1000.0
                timings.dag_compile_elapsed_ms += compile_elapsed_ms
                iteration_timing.dag_compile_elapsed_ms += compile_elapsed_ms

            if can_use_super_dag and super_dag_plan is not None:
                node_terms = dataset.mapping.node_terms
                current_node_types = reasoner.eval_graph.node_types
                any_additions_this_iteration = False
                added_class_indices_this_iteration: set[int] = set()
                for group_idx, group in enumerate(super_dag_plan.groups, start=1):
                    group_targets = list(group.target_order)
                    if not group_targets:
                        continue
                    group_kind = "cyclic scc" if group.is_cyclic else "acyclic batch"
                    group_label = f"super-DAG group {group_idx} ({group_kind}, {len(group_targets)} targets)"
                    with profiler.scoped(
                        f"super_dag_group_{group_idx}",
                        group_label,
                        category="host_runtime",
                        notes="super_dag_group",
                    ) as group_node:
                        group_eval_elapsed_ms = 0.0
                        group_candidate_elapsed_ms = 0.0
                        group_update_elapsed_ms = 0.0
                        group_eval_count = 0
                        group_candidate_count = 0
                        group_update_count = 0
                        cuda_eval_events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
                        group_cache_key = (
                            group_idx,
                            _mapping_cache_identity(dataset.mapping),
                        )
                        class_indices_for_cols = super_dag_class_indices_by_group.get(group_cache_key)
                        if class_indices_for_cols is None:
                            class_indices_for_cols = torch.tensor(
                                [dataset.mapping.class_to_idx[class_term] for class_term in group_targets],
                                dtype=torch.long,
                            )
                            super_dag_class_indices_by_group[group_cache_key] = class_indices_for_cols
                        dependency_group_cache_key = (
                            group_idx,
                            _mapping_cache_identity(dataset.mapping),
                        )
                        dependency_class_indices = super_dag_dependency_class_indices_by_group.get(
                            dependency_group_cache_key
                        )
                        if dependency_class_indices is None:
                            dependency_class_indices = frozenset(
                                class_idx
                                for class_term in group_targets
                                for class_idx in _collect_dag_atomic_class_indices(compiled_dags[class_term])
                            )
                            super_dag_dependency_class_indices_by_group[
                                dependency_group_cache_key
                            ] = dependency_class_indices
                        if (
                            previous_iteration_added_class_indices is not None
                            and dependency_class_indices
                            and dependency_class_indices.isdisjoint(previous_iteration_added_class_indices)
                        ):
                            group_node.add_child(
                                ProfileNode(
                                    name="group_skip",
                                    label="skipped: no dependent class updates from previous iteration",
                                    elapsed_ms_inclusive=0.0,
                                    meta={"category": "host_runtime"},
                                )
                            )
                            continue
                        while True:
                            if device.startswith("cuda"):
                                start_event = torch.cuda.Event(enable_timing=True)
                                end_event = torch.cuda.Event(enable_timing=True)
                                start_event.record()
                                if len(group_targets) == 1:
                                    group_class = group_targets[0]
                                    group_scores = eval_dag_scores(
                                        reasoner.eval_graph,
                                        compiled_dags[group_class],
                                        device=device,
                                        sim_class=reasoner.sim_class,
                                    ).detach().unsqueeze(1)
                                else:
                                    cache_key = (
                                        tuple(group.target_order),
                                        _mapping_cache_identity(dataset.mapping),
                                    )
                                    group_merged_dag = sufficient_compile_context.super_dag_cache[cache_key]
                                    group_scores = reasoner.evaluate_merged_roots(
                                        group_merged_dag.dag,
                                        group_merged_dag.root_indices,
                                    ).detach()
                                end_event.record()
                                cuda_eval_events.append((start_event, end_event))
                            else:
                                eval_t0 = perf_counter()
                                if len(group_targets) == 1:
                                    group_class = group_targets[0]
                                    group_scores = eval_dag_scores(
                                        reasoner.eval_graph,
                                        compiled_dags[group_class],
                                        device=device,
                                        sim_class=reasoner.sim_class,
                                    ).detach().unsqueeze(1)
                                else:
                                    cache_key = (
                                        tuple(group.target_order),
                                        _mapping_cache_identity(dataset.mapping),
                                    )
                                    group_merged_dag = sufficient_compile_context.super_dag_cache[cache_key]
                                    group_scores = reasoner.evaluate_merged_roots(
                                        group_merged_dag.dag,
                                        group_merged_dag.root_indices,
                                    ).detach()
                                group_eval_elapsed_ms += (perf_counter() - eval_t0) * 1000.0
                            group_eval_count += 1

                            candidate_t0 = perf_counter()
                            group_class_indices_for_device = class_indices_for_cols.to(group_scores.device)
                            candidate_matrix = group_scores >= threshold
                            existing_type_matrix = (
                                current_node_types[:, group_class_indices_for_device] >= threshold
                            )
                            positive_pairs = torch.nonzero(candidate_matrix & (~existing_type_matrix), as_tuple=False)
                            group_candidate_elapsed_ms += (perf_counter() - candidate_t0) * 1000.0
                            group_candidate_count += 1
                            if positive_pairs.numel() == 0:
                                break

                            update_t0 = perf_counter()
                            added_node_indices = positive_pairs[:, 0]
                            added_class_col_indices = positive_pairs[:, 1]
                            added_class_indices = group_class_indices_for_device[added_class_col_indices]
                            native_fast_inferred_assertion_chunks.append(
                                (
                                    added_node_indices.detach().clone(),
                                    added_class_indices.detach().clone(),
                                )
                            )
                            any_additions_this_iteration = True
                            added_class_indices_this_iteration.update(
                                int(class_idx) for class_idx in added_class_indices.detach().cpu().tolist()
                            )
                            reasoner.apply_type_updates(
                                added_node_indices,
                                added_class_indices,
                            )
                            current_node_types = reasoner.eval_graph.node_types
                            group_update_elapsed_ms += (perf_counter() - update_t0) * 1000.0
                            group_update_count += 1

                            if not group.is_cyclic:
                                break

                        if cuda_eval_events:
                            torch.cuda.synchronize()
                            group_eval_elapsed_ms += sum(
                                start_event.elapsed_time(end_event)
                                for start_event, end_event in cuda_eval_events
                            )
                        timings.dag_eval_elapsed_ms += group_eval_elapsed_ms
                        iteration_timing.dag_eval_elapsed_ms += group_eval_elapsed_ms
                        timings.assertion_update_elapsed_ms += group_update_elapsed_ms
                        iteration_timing.assertion_update_elapsed_ms += group_update_elapsed_ms
                        if group_eval_count:
                            group_node.add_child(
                                ProfileNode(
                                    name="dag_eval_total",
                                    label=f"dag eval total ({group_eval_count} passes)",
                                    elapsed_ms_inclusive=group_eval_elapsed_ms,
                                    meta={"category": "device_runtime", "device": device},
                                )
                            )
                        if group_candidate_count:
                            group_node.add_child(
                                ProfileNode(
                                    name="candidate_scan_total",
                                    label=f"candidate scan total ({group_candidate_count} passes)",
                                    elapsed_ms_inclusive=group_candidate_elapsed_ms,
                                    meta={"category": "host_runtime"},
                                )
                            )
                        if group_update_count:
                            group_node.add_child(
                                ProfileNode(
                                    name="assertion_update_total",
                                    label=f"assertion update total ({group_update_count} passes)",
                                    elapsed_ms_inclusive=group_update_elapsed_ms,
                                    meta={"category": "host_runtime"},
                                )
                            )

                if not any_additions_this_iteration:
                    timings.iteration_timings.append(iteration_timing)
                    final_dataset = dataset
                    terminated_early = True
                    break

                with profiler.scoped(
                    "native_dataset_update",
                    "native dataset update",
                    category="host_runtime",
                ):
                    current_data_graph = dataset.data_graph
                pending_type_assertions = None
                native_fast_dataset = dataset
                previous_iteration_added_class_indices = frozenset(added_class_indices_this_iteration)
                timings.iteration_timings.append(iteration_timing)
                continue
            with profiler.scoped(
                "dag_eval",
                "dag eval",
                category="device_runtime",
                device=device,
                sync_cuda=device.startswith("cuda"),
            ):
                eval_t0 = perf_counter()
                if can_use_super_dag and merged_super_dag is not None:
                    scores = reasoner.evaluate_merged_roots(
                        merged_super_dag.dag,
                        merged_super_dag.root_indices,
                    ).detach()
                else:
                    scores = reasoner.evaluate_all().detach()
                eval_elapsed_ms = (perf_counter() - eval_t0) * 1000.0
                timings.dag_eval_elapsed_ms += eval_elapsed_ms
                iteration_timing.dag_eval_elapsed_ms += eval_elapsed_ms

            with profiler.scoped("assertion_update", "assertion update", category="host_runtime"):
                update_t0 = perf_counter()
                node_terms = dataset.mapping.node_terms
                class_indices_for_cols = torch.tensor(
                    [dataset.mapping.class_to_idx[class_term] for class_term in target_classes_to_materialize],
                    device=scores.device,
                    dtype=torch.long,
                )
                current_node_types = reasoner.eval_graph.node_types
                candidate_matrix = scores >= threshold
                existing_type_matrix = current_node_types[:, class_indices_for_cols] >= threshold
                candidate_matrix = candidate_matrix & (~existing_type_matrix)
                positive_pairs = torch.nonzero(candidate_matrix, as_tuple=False)

                if positive_pairs.numel() == 0:
                    update_elapsed_ms = (perf_counter() - update_t0) * 1000.0
                    timings.assertion_update_elapsed_ms += update_elapsed_ms
                    iteration_timing.assertion_update_elapsed_ms += update_elapsed_ms
                    timings.iteration_timings.append(iteration_timing)
                    final_dataset = dataset
                    terminated_early = True
                    break

                added_node_indices = positive_pairs[:, 0]
                added_class_col_indices = positive_pairs[:, 1]
                added_class_indices = class_indices_for_cols[added_class_col_indices]
                added_node_indices_cpu = added_node_indices.detach().cpu().tolist()
                added_class_col_indices_cpu = added_class_col_indices.detach().cpu().tolist()
                additions_this_round = [
                    (node_terms[node_idx], target_classes_to_materialize[class_col_idx])
                    for node_idx, class_col_idx in zip(added_node_indices_cpu, added_class_col_indices_cpu)
                ]
                inferred_assertions.extend(additions_this_round)
                if not (
                    dataset.native_schema_store is not None
                    and dataset.native_abox is not None
                ):
                    current_data_graph = _ensure_mutable_graph(dataset.data_graph)
                triggering_sameas_classes = sorted(
                    {
                        class_term
                        for _node_term, class_term in additions_this_round
                        if class_term in sameas_trigger_classes
                    },
                    key=str,
                )
                rerun_sameas = bool(triggering_sameas_classes)
                # Fastkg-backed positive additions are ordinary type-ID
                # updates.  Keep them native even when the surrounding
                # profile still uses the compatibility evaluator; sameAs is
                # the remaining case that requires a graph mutation.
                use_native_positive_updates = (
                    dataset.native_schema_store is not None
                    and dataset.native_abox is not None
                )
                if use_native_gpu_el_loop or use_native_positive_updates:
                    native_fast_dataset = _dataset_with_updated_native_type_indices(
                        dataset,
                        added_node_indices,
                        added_class_indices,
                    )
                    pending_type_assertions = additions_this_round
                else:
                    # This is the compatibility-only escape hatch.  A
                    # fastkg-native successful iteration never reaches it.
                    current_data_graph = (
                        _copy_graph(current_data_graph)
                        if current_data_graph is data_graph
                        else _ensure_mutable_graph(current_data_graph)
                    )
                    for node_term, class_term in additions_this_round:
                        current_data_graph.add((node_term, RDF.type, class_term))
                    use_incremental_rebuild = True
                # A fastkg-backed equality trigger is either handled by the
                # numeric kernel below or is an explicit integration error.
                # Do not silently turn a lost native schema-store sidecar
                # into an RDFLib compatibility refresh.
                fastkg_backed_dataset = (
                    getattr(dataset.data_graph, "_fastkg_native_store", None) is not None
                )
                if (
                    rerun_sameas
                    and fastkg_backed_dataset
                    and (dataset.native_abox is None or dataset.native_schema_store is None)
                ):
                    raise RuntimeError(
                        "fastkg equality saturation requires both the native "
                        "ABox and schema store; refusing compatibility refresh"
                    )
                if rerun_sameas and dataset.native_abox is not None and dataset.native_schema_store is not None:
                    updated = _dataset_with_updated_native_type_indices(dataset, added_node_indices, added_class_indices)
                    # Equality edges are an implementation detail of the
                    # numeric kernel.  A schema can contain only a singleton
                    # or HasKey axiom (with no asserted owl:sameAs edge), so
                    # ensure that property is present without consulting an
                    # RDFLib compatibility graph.
                    updated_abox = _extend_native_abox_vocabulary(
                        updated.native_abox,
                        schema_property_terms=(),
                        schema_class_terms=(),
                        schema_datatype_terms=(),
                        extra_property_terms=(OWL.sameAs,),
                    )
                    if updated_abox is not updated.native_abox:
                        updated = ReasoningDataset(
                            schema_graph=updated.schema_graph,
                            data_graph=updated.data_graph,
                            ontology_graph=updated.ontology_graph,
                            kg=_rebuild_native_abox_kgraph_preserving_runtime_metadata(
                                updated_abox,
                                previous_kg=updated.kg,
                            ),
                            mapping=updated_abox.mapping,
                            native_abox=updated_abox,
                            native_schema_store=updated.native_schema_store,
                            native_schema_file_ids=updated.native_schema_file_ids,
                        )
                    mapping = updated.mapping
                    sameas_id = mapping.prop_to_idx.get(OWL.sameAs)
                    if sameas_id is not None:
                        singleton_ids = {
                            mapping.class_to_idx[cls]: mapping.node_to_idx[member]
                            for cls, members in build_cache.singleton_nominals.items()
                            for member in (
                                (members[0],)
                                if isinstance(members, (list, tuple)) and len(members) == 1
                                else (members,)
                            )
                            if cls in mapping.class_to_idx and member in mapping.node_to_idx
                        }
                        haskey_ids = {
                            mapping.class_to_idx[cls]: tuple(mapping.prop_to_idx[prop] for prop in props if prop in mapping.prop_to_idx)
                            for cls, props in active_has_key_axioms.items() if cls in mapping.class_to_idx
                        }
                        native_sameas_t0 = perf_counter()
                        saturated = _materialize_native_abox_sameas_ids(
                            updated.native_abox, sameas_property_id=sameas_id,
                            singleton_nominals=singleton_ids, has_key_axioms=haskey_ids,
                        )
                        native_sameas_elapsed_ms = (perf_counter() - native_sameas_t0) * 1000.0
                        timings.sameas_elapsed_ms += native_sameas_elapsed_ms
                        iteration_timing.sameas_elapsed_ms += native_sameas_elapsed_ms
                        iteration_timing.sameas_passes_elapsed_ms.append(native_sameas_elapsed_ms)
                        native_fast_dataset = ReasoningDataset(
                            schema_graph=updated.schema_graph, data_graph=updated.data_graph,
                            ontology_graph=updated.ontology_graph,
                            kg=_rebuild_native_abox_kgraph_preserving_runtime_metadata(
                                saturated,
                                previous_kg=updated.kg,
                            ), mapping=updated.mapping,
                            native_abox=saturated, native_schema_store=updated.native_schema_store,
                            native_schema_file_ids=updated.native_schema_file_ids,
                        )
                        use_native_positive_updates = True
                        rerun_sameas = False
                        use_incremental_rebuild = False
                        pending_type_assertions = None
                if not use_native_gpu_el_loop and rerun_sameas:
                    dataset = _build_reasoning_dataset_from_preprocessed_graph(
                        schema_graph=schema_graph,
                        effective_data_graph=current_data_graph,
                        include_literals=include_literals,
                        include_type_edges=include_type_edges,
                        include_negative_helpers=False,
                        preprocessing_plan=loop_preprocessing_plan,
                        build_cache=build_cache,
                        rerun_sameas=True,
                        new_type_assertions=additions_this_round,
                        sameas_trigger_classes=triggering_sameas_classes,
                        sameas_state=sameas_state,
                        unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
                    )
                    if dataset.preprocessing_timings is not None:
                        _accumulate_preprocessing_timings(
                            timings,
                            dataset.preprocessing_timings,
                            iteration_timing=iteration_timing,
                        )
                    current_data_graph = _ensure_mutable_graph(dataset.data_graph)
                    previous_incremental_dataset = dataset
                    seeded_dataset = dataset
                    pending_type_assertions = None
                elif not use_native_gpu_el_loop:
                    previous_incremental_dataset = dataset
                    pending_type_assertions = additions_this_round
                update_elapsed_ms = (perf_counter() - update_t0) * 1000.0
                timings.assertion_update_elapsed_ms += update_elapsed_ms
                iteration_timing.assertion_update_elapsed_ms += update_elapsed_ms
                timings.iteration_timings.append(iteration_timing)
        if terminated_early:
            break

    if final_dataset is not None:
        dataset = final_dataset
    elif (use_native_gpu_el_loop or use_native_positive_updates) and native_fast_dataset is not None:
        dataset = native_fast_dataset
    elif use_incremental_rebuild:
        dataset = _build_reasoning_dataset_from_preprocessed_graph(
            schema_graph=schema_graph,
            effective_data_graph=current_data_graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            include_negative_helpers=False,
            preprocessing_plan=loop_preprocessing_plan,
            build_cache=build_cache,
            rerun_sameas=False,
            previous_dataset=previous_incremental_dataset,
            new_type_assertions=pending_type_assertions,
            build_ontology_graph=True,
            sameas_state=sameas_state,
            unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
        )
    else:
        dataset = build_reasoning_dataset_from_graphs(
            schema_graph=schema_graph,
            data_graph=current_data_graph,
            include_literals=include_literals,
            include_type_edges=include_type_edges,
            include_negative_helpers=False,
            materialize_hierarchy=loop_materialize_hierarchy,
            materialize_horn_safe_domain_range=loop_materialize_horn_safe_domain_range,
            materialize_atomic_domain_range=loop_materialize_atomic_domain_range,
            materialize_sameas=loop_materialize_sameas,
            materialize_haskey_equality=loop_materialize_haskey_equality,
            materialize_reflexive_properties=preprocessing_plan.materialize_reflexive_properties.enabled,
            materialize_target_roles=materialize_target_roles,
            native_sameas_canonicalization=native_sameas_canonicalization,
            target_classes=target_terms,
            dependency_closure=closure,
            build_cache=build_cache,
            unique_name_assumption_for_cardinality=unique_name_assumption_for_cardinality,
        )
    if dataset.preprocessing_timings is not None:
        _accumulate_preprocessing_timings(timings, dataset.preprocessing_timings)
        timings.final_dataset_timings = dataset.preprocessing_timings
    if (
        use_native_gpu_el_loop
        and dataset.native_abox is not None
        and native_fast_inferred_assertion_chunks
    ):
        final_added_node_indices = torch.cat(
            [node_idx_chunk for node_idx_chunk, _class_idx_chunk in native_fast_inferred_assertion_chunks],
            dim=0,
        )
        final_added_class_indices = torch.cat(
            [class_idx_chunk for _node_idx_chunk, class_idx_chunk in native_fast_inferred_assertion_chunks],
            dim=0,
        )
        dataset = ReasoningDataset(
            schema_graph=dataset.schema_graph,
            data_graph=dataset.data_graph,
            ontology_graph=dataset.ontology_graph,
            kg=dataset.kg,
            mapping=dataset.mapping,
            native_abox=_native_abox_with_added_type_indices(
                dataset.native_abox,
                final_added_node_indices.detach().cpu().numpy().astype(np.int64, copy=False),
                final_added_class_indices.detach().cpu().numpy().astype(np.int64, copy=False),
            ),
            preprocessing_plan=dataset.preprocessing_plan,
            preprocessing_timings=dataset.preprocessing_timings,
            sameas_canonical_map=dataset.sameas_canonical_map,
            sameas_members_by_canonical=dataset.sameas_members_by_canonical,
            # Keep the immutable parser-global store alive after the native
            # positive loop publishes its final tensor update.  Subsequent
            # native preprocessing stages must not fall back merely because
            # this compatibility-era result wrapper discarded the ID store.
            native_schema_store=dataset.native_schema_store,
            native_schema_file_ids=dataset.native_schema_file_ids,
        )
    if native_fast_inferred_assertion_chunks:
        inferred_assertions.extend(
            _materialize_index_assertion_chunks(
                dataset.mapping,
                native_fast_inferred_assertion_chunks,
            )
        )
    timings.total_elapsed_ms = (perf_counter() - total_t0) * 1000.0
    timings.profile_tree = profiler.build_tree()
    return ClassMaterializationResult(
        dataset=dataset,
        inferred_assertions=inferred_assertions,
        iterations=iterations,
        timings=timings,
        compiled_target_dags=dict(compiled_dags),
        profile_tree=timings.profile_tree,
        super_dag_plan=super_dag_plan if can_use_super_dag else None,
    )


def materialize_negative_class_blockers(
    *,
    dataset: ReasoningDataset,
    target_classes: Optional[Sequence[str | URIRef]] = None,
) -> NegativeBlockerResult:
    """
    Compute blocked (node, class) assignments from the already-materialized
    positive closure for the currently supported negative fragment.

    Current blocker sources:
    - direct or inherited `owl:disjointWith`
    - direct or inherited named `owl:complementOf`

    This pass does not retract or materialize negative facts. It reports
    forbidden assignments and conflicts against the positive closure.
    """

    blocker_specs = collect_negative_blocker_specs(dataset.ontology_graph, target_classes)
    node_types = dataset.kg.node_types.detach().cpu()
    literal_values_by_subject_prop: Dict[Tuple[Identifier, URIRef], set[Literal]] = defaultdict(set)
    negative_property_assertions = _collect_negative_property_assertions(dataset.ontology_graph)

    for subj, pred, obj in dataset.ontology_graph:
        if isinstance(pred, URIRef) and isinstance(obj, Literal):
            literal_values_by_subject_prop[(subj, pred)].add(obj)

    blocked_assertions: List[BlockedClassAssertion] = []
    conflicting_positive_assertions: List[BlockedClassAssertion] = []

    for target_class, spec in blocker_specs.items():
        if target_class not in dataset.mapping.class_to_idx:
            continue
        target_class_idx = dataset.mapping.class_to_idx[target_class]
        for blocker_class in spec.blocker_classes:
            if blocker_class not in dataset.mapping.class_to_idx:
                continue
            blocker_idx = dataset.mapping.class_to_idx[blocker_class]
            for node_idx, node_term in enumerate(dataset.mapping.node_terms):
                if float(node_types[node_idx, blocker_idx].item()) < 0.999:
                    continue
                blocked = BlockedClassAssertion(
                    node_term=node_term,
                    target_class=target_class,
                    blocker_class=blocker_class,
                )
                blocked_assertions.append(blocked)
                if float(node_types[node_idx, target_class_idx].item()) >= 0.999:
                    conflicting_positive_assertions.append(blocked)

        for nominal_member in spec.blocker_nominal_members:
            for node_idx, node_term in enumerate(dataset.mapping.node_terms):
                if not (
                    (node_term, OWL.differentFrom, nominal_member) in dataset.ontology_graph
                    or (nominal_member, OWL.differentFrom, node_term) in dataset.ontology_graph
                ):
                    continue
                blocked = BlockedClassAssertion(
                    node_term=node_term,
                    target_class=target_class,
                    blocker_class=URIRef("urn:dag:blocker:differentFrom"),
                )
                blocked_assertions.append(blocked)
                if float(node_types[node_idx, target_class_idx].item()) >= 0.999:
                    conflicting_positive_assertions.append(blocked)

        for prop_term, required_literal in spec.functional_data_requirements:
            for node_idx, node_term in enumerate(dataset.mapping.node_terms):
                literal_values = literal_values_by_subject_prop.get((node_term, prop_term), set())
                if not literal_values:
                    continue
                if any(literal_value != required_literal for literal_value in literal_values):
                    blocked = BlockedClassAssertion(
                        node_term=node_term,
                        target_class=target_class,
                        blocker_class=URIRef("urn:dag:blocker:functionalDataProperty"),
                    )
                    blocked_assertions.append(blocked)
                    if float(node_types[node_idx, target_class_idx].item()) >= 0.999:
                        conflicting_positive_assertions.append(blocked)

        for prop_term, required_value in spec.exact_property_requirements:
            for node_idx, node_term in enumerate(dataset.mapping.node_terms):
                if (node_term, prop_term, required_value) not in negative_property_assertions:
                    continue
                blocker_suffix = (
                    "negativeDataPropertyAssertion"
                    if isinstance(required_value, Literal)
                    else "negativeObjectPropertyAssertion"
                )
                blocked = BlockedClassAssertion(
                    node_term=node_term,
                    target_class=target_class,
                    blocker_class=URIRef(f"urn:dag:blocker:{blocker_suffix}"),
                )
                blocked_assertions.append(blocked)
                if float(node_types[node_idx, target_class_idx].item()) >= 0.999:
                    conflicting_positive_assertions.append(blocked)

    blocked_assertions = list(
        {
            (item.node_term, item.target_class, item.blocker_class): item
            for item in blocked_assertions
        }.values()
    )
    conflicting_positive_assertions = list(
        {
            (item.node_term, item.target_class, item.blocker_class): item
            for item in conflicting_positive_assertions
        }.values()
    )

    blocked_assertions.sort(
        key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class))
    )
    conflicting_positive_assertions.sort(
        key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class))
    )
    return NegativeBlockerResult(
        dataset=dataset,
        blocker_specs=blocker_specs,
        blocked_assertions=blocked_assertions,
        conflicting_positive_assertions=conflicting_positive_assertions,
    )


def materialize_negative_class_inferences(
    *,
    dataset: ReasoningDataset,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
    ontology_source=None,
    explicit_negative_assertions_override: Optional[set[Tuple[Identifier, URIRef]]] = None,
) -> NegativeMaterializationResult:
    """
    Materialize a safe native negative class fragment over the current positive closure.

    Supported sources:
    - explicit negative rdf:type assertions encoded as owl:NegativePropertyAssertion
    - named class disjointness: A disjointWith B, so A(x) => not B(x)
    - exact named complements: A == not B, so A(x) => not B(x) and not A(x) => B(x)
    - narrow contraposition over compiled atomic sufficient rules when both
      sides are backed by exact named complements
    - one-way De Morgan bridge for exact named complements of named unions:
      not(A1 or ... or An) => not(Ai)

    This intentionally does not apply arbitrary contraposition over unsupported
    sufficient-rule shapes.
    """

    target_filter = (
        {URIRef(term) if isinstance(term, str) else term for term in target_classes}
        if target_classes is not None
        else None
    )

    ontology_source = dataset.ontology_graph if ontology_source is None else ontology_source
    explicit_negative_assertions = (
        _collect_explicit_negative_class_assertions(ontology_source)
        if explicit_negative_assertions_override is None
        else explicit_negative_assertions_override
    )
    disjoint_pairs = _collect_named_disjoint_class_pairs(ontology_source)
    complement_pairs = _collect_named_complement_class_pairs(ontology_source)
    atomic_positive_rules = _collect_atomic_named_class_sufficient_rules(ontology_source)
    contrapositive_rules = _collect_safe_contrapositive_named_class_rules(ontology_source)
    negative_union_bridge_rules = _collect_safe_negative_union_bridge_rules(ontology_source)
    negative_union_reverse_bridge_specs = _collect_safe_negative_union_reverse_bridge_specs(
        ontology_source
    )
    signed_union_resolution_rules = _collect_signed_union_resolution_rules(ontology_source)
    signed_positive_to_negative_rules, signed_negative_to_positive_rules = (
        _collect_signed_anonymous_complement_rules(ontology_source)
    )
    named_intersection_consequents = _collect_named_intersection_consequents(ontology_source)

    relevant_class_terms: set[URIRef] = {
        class_term
        for _node_term, class_term in explicit_negative_assertions
        if isinstance(class_term, URIRef)
    }
    for left, right in disjoint_pairs:
        relevant_class_terms.add(left)
        relevant_class_terms.add(right)
    for left, right in complement_pairs:
        relevant_class_terms.add(left)
        relevant_class_terms.add(right)
    for antecedent_class, consequent_class in atomic_positive_rules:
        relevant_class_terms.add(antecedent_class)
        relevant_class_terms.add(consequent_class)
    for antecedent_class, consequent_class in contrapositive_rules:
        relevant_class_terms.add(antecedent_class)
        relevant_class_terms.add(consequent_class)
    for negative_witness_class, member_class in negative_union_bridge_rules:
        relevant_class_terms.add(negative_witness_class)
        relevant_class_terms.add(member_class)
    for negative_member_classes, negative_witness_class in negative_union_reverse_bridge_specs:
        relevant_class_terms.add(negative_witness_class)
        relevant_class_terms.update(negative_member_classes)
    for source_class, excluded_classes, consequent_class in signed_union_resolution_rules:
        relevant_class_terms.add(source_class)
        relevant_class_terms.add(consequent_class)
        relevant_class_terms.update(excluded_classes)
    for source_class, target_class in signed_positive_to_negative_rules:
        relevant_class_terms.update((source_class, target_class))
    for source_class, target_class in signed_negative_to_positive_rules:
        relevant_class_terms.update((source_class, target_class))
    for consequent_class, member_classes in named_intersection_consequents.items():
        relevant_class_terms.add(consequent_class)
        relevant_class_terms.update(member_classes)
    if target_filter is not None:
        relevant_class_terms.update(target_filter)

    if not relevant_class_terms:
        return NegativeMaterializationResult(
            dataset=dataset,
            inferred_positive_assertions=[],
            blocked_assertions=[],
            conflicting_positive_assertions=[],
        )

    relevant_class_order = sorted(
        (
            class_term
            for class_term in relevant_class_terms
            if class_term in dataset.mapping.class_to_idx
        ),
        key=str,
    )
    if not relevant_class_order:
        return NegativeMaterializationResult(
            dataset=dataset,
            inferred_positive_assertions=[],
            blocked_assertions=[],
            conflicting_positive_assertions=[],
        )

    class_indices = [dataset.mapping.class_to_idx[class_term] for class_term in relevant_class_order]
    rel_pos = {class_term: idx for idx, class_term in enumerate(relevant_class_order)}
    pos_matrix = (dataset.kg.node_types[:, class_indices] >= threshold).detach().cpu().clone()
    neg_matrix = torch.zeros_like(pos_matrix, dtype=torch.bool)

    for node_term, class_term in explicit_negative_assertions:
        node_idx = dataset.mapping.node_to_idx.get(node_term)
        rel_idx = rel_pos.get(class_term)
        if node_idx is None or rel_idx is None:
            continue
        neg_matrix[node_idx, rel_idx] = True

    pair_specs: List[Tuple[int, int, bool]] = []
    for left, right in disjoint_pairs:
        left_idx = rel_pos.get(left)
        right_idx = rel_pos.get(right)
        if left_idx is None or right_idx is None:
            continue
        pair_specs.append((left_idx, right_idx, False))
    for left, right in complement_pairs:
        left_idx = rel_pos.get(left)
        right_idx = rel_pos.get(right)
        if left_idx is None or right_idx is None:
            continue
        pair_specs.append((left_idx, right_idx, True))
    positive_rule_specs: List[Tuple[int, int]] = []
    for antecedent_class, consequent_class in atomic_positive_rules:
        antecedent_idx = rel_pos.get(antecedent_class)
        consequent_idx = rel_pos.get(consequent_class)
        if antecedent_idx is None or consequent_idx is None:
            continue
        positive_rule_specs.append((antecedent_idx, consequent_idx))
    for antecedent_class, consequent_class in contrapositive_rules:
        antecedent_idx = rel_pos.get(antecedent_class)
        consequent_idx = rel_pos.get(consequent_class)
        if antecedent_idx is None or consequent_idx is None:
            continue
        positive_rule_specs.append((antecedent_idx, consequent_idx))
    positive_intersection_specs: List[Tuple[Tuple[int, ...], int]] = []
    for consequent_class, member_classes in named_intersection_consequents.items():
        consequent_idx = rel_pos.get(consequent_class)
        if consequent_idx is None:
            continue
        member_indices = tuple(
            rel_pos[member_class]
            for member_class in member_classes
            if member_class in rel_pos
        )
        if len(member_indices) != len(member_classes) or not member_indices:
            continue
        positive_intersection_specs.append((member_indices, consequent_idx))
    negative_bridge_specs: List[Tuple[int, int]] = []
    for negative_witness_class, member_class in negative_union_bridge_rules:
        negative_witness_idx = rel_pos.get(negative_witness_class)
        member_idx = rel_pos.get(member_class)
        if negative_witness_idx is None or member_idx is None:
            continue
        negative_bridge_specs.append((negative_witness_idx, member_idx))
    negative_reverse_bridge_specs: List[Tuple[Tuple[int, ...], int]] = []
    for negative_member_classes, negative_witness_class in negative_union_reverse_bridge_specs:
        negative_witness_idx = rel_pos.get(negative_witness_class)
        if negative_witness_idx is None:
            continue
        negative_member_indices = tuple(
            rel_pos[negative_member_class]
            for negative_member_class in negative_member_classes
            if negative_member_class in rel_pos
        )
        if (
            len(negative_member_indices) != len(negative_member_classes)
            or not negative_member_indices
        ):
            continue
        negative_reverse_bridge_specs.append((negative_member_indices, negative_witness_idx))
    signed_union_resolution_specs: List[Tuple[int, Tuple[int, ...], int]] = []
    for source_class, excluded_classes, consequent_class in signed_union_resolution_rules:
        source_idx = rel_pos.get(source_class)
        consequent_idx = rel_pos.get(consequent_class)
        excluded_indices = tuple(
            rel_pos[excluded_class]
            for excluded_class in excluded_classes
            if excluded_class in rel_pos
        )
        if (
            source_idx is not None
            and consequent_idx is not None
            and len(excluded_indices) == len(excluded_classes)
            and excluded_indices
        ):
            signed_union_resolution_specs.append((source_idx, excluded_indices, consequent_idx))
    signed_positive_to_negative_specs: List[Tuple[int, int]] = []
    for source_class, target_class in signed_positive_to_negative_rules:
        source_idx, target_idx = rel_pos.get(source_class), rel_pos.get(target_class)
        if source_idx is not None and target_idx is not None:
            signed_positive_to_negative_specs.append((source_idx, target_idx))
    signed_negative_to_positive_specs: List[Tuple[int, int]] = []
    for source_class, target_class in signed_negative_to_positive_rules:
        source_idx, target_idx = rel_pos.get(source_class), rel_pos.get(target_class)
        if source_idx is not None and target_idx is not None:
            signed_negative_to_positive_specs.append((source_idx, target_idx))

    changed = True
    while changed:
        changed = False
        for antecedent_idx, consequent_idx in positive_rule_specs:
            if torch.any(pos_matrix[:, antecedent_idx] & ~pos_matrix[:, consequent_idx]).item():
                pos_matrix[:, consequent_idx] |= pos_matrix[:, antecedent_idx]
                changed = True
        for member_indices, consequent_idx in positive_intersection_specs:
            member_mask = pos_matrix[:, member_indices[0]].clone()
            for member_idx in member_indices[1:]:
                member_mask &= pos_matrix[:, member_idx]
            if torch.any(member_mask & ~pos_matrix[:, consequent_idx]).item():
                pos_matrix[:, consequent_idx] |= member_mask
                changed = True
        for negative_witness_idx, member_idx in negative_bridge_specs:
            if torch.any(pos_matrix[:, negative_witness_idx] & ~neg_matrix[:, member_idx]).item():
                neg_matrix[:, member_idx] |= pos_matrix[:, negative_witness_idx]
                changed = True
        for negative_member_indices, negative_witness_idx in negative_reverse_bridge_specs:
            negative_member_mask = pos_matrix[:, negative_member_indices[0]].clone()
            for negative_member_idx in negative_member_indices[1:]:
                negative_member_mask &= pos_matrix[:, negative_member_idx]
            if torch.any(negative_member_mask & ~pos_matrix[:, negative_witness_idx]).item():
                pos_matrix[:, negative_witness_idx] |= negative_member_mask
                changed = True
        for source_idx, excluded_indices, consequent_idx in signed_union_resolution_specs:
            rule_mask = pos_matrix[:, source_idx].clone()
            for excluded_idx in excluded_indices:
                rule_mask &= neg_matrix[:, excluded_idx]
            if torch.any(rule_mask & ~pos_matrix[:, consequent_idx]).item():
                pos_matrix[:, consequent_idx] |= rule_mask
                changed = True
        for source_idx, target_idx in signed_positive_to_negative_specs:
            if torch.any(pos_matrix[:, source_idx] & ~neg_matrix[:, target_idx]).item():
                neg_matrix[:, target_idx] |= pos_matrix[:, source_idx]
                changed = True
        for source_idx, target_idx in signed_negative_to_positive_specs:
            if torch.any(neg_matrix[:, source_idx] & ~pos_matrix[:, target_idx]).item():
                pos_matrix[:, target_idx] |= neg_matrix[:, source_idx]
                changed = True
        for left_idx, right_idx, is_complement in pair_specs:
            if torch.any(pos_matrix[:, left_idx] & ~neg_matrix[:, right_idx]).item():
                neg_matrix[:, right_idx] |= pos_matrix[:, left_idx]
                changed = True
            if torch.any(pos_matrix[:, right_idx] & ~neg_matrix[:, left_idx]).item():
                neg_matrix[:, left_idx] |= pos_matrix[:, right_idx]
                changed = True
            if is_complement:
                if torch.any(neg_matrix[:, left_idx] & ~pos_matrix[:, right_idx]).item():
                    pos_matrix[:, right_idx] |= neg_matrix[:, left_idx]
                    changed = True
                if torch.any(neg_matrix[:, right_idx] & ~pos_matrix[:, left_idx]).item():
                    pos_matrix[:, left_idx] |= neg_matrix[:, right_idx]
                    changed = True

    inferred_positive_assertions: List[Tuple[Identifier, URIRef]] = []
    blocked_assertions: List[BlockedClassAssertion] = []
    conflicting_positive_assertions: List[BlockedClassAssertion] = []
    added_node_indices: List[int] = []
    added_class_indices: List[int] = []
    blocker_term = URIRef("urn:dag:blocker:negativeTypeClosure")

    for rel_idx, class_term in enumerate(relevant_class_order):
        class_idx = class_indices[rel_idx]
        if target_filter is not None and class_term not in target_filter:
            include_block_status = False
        else:
            include_block_status = True
        positive_nodes = torch.nonzero(pos_matrix[:, rel_idx], as_tuple=False).flatten().tolist()
        negative_nodes = torch.nonzero(neg_matrix[:, rel_idx], as_tuple=False).flatten().tolist()
        positive_node_set = set(positive_nodes)
        original_positive_nodes = torch.nonzero(
            dataset.kg.node_types[:, class_idx].detach().cpu() >= threshold,
            as_tuple=False,
        ).flatten().tolist()
        original_positive_node_set = set(original_positive_nodes)

        for node_idx in positive_nodes:
            if node_idx in original_positive_node_set:
                continue
            node_term = dataset.mapping.node_terms[node_idx]
            inferred_positive_assertions.append((node_term, class_term))
            added_node_indices.append(node_idx)
            added_class_indices.append(class_idx)

        if include_block_status:
            for node_idx in negative_nodes:
                node_term = dataset.mapping.node_terms[node_idx]
                blocked = BlockedClassAssertion(
                    node_term=node_term,
                    target_class=class_term,
                    blocker_class=blocker_term,
                )
                blocked_assertions.append(blocked)
                if node_idx in positive_node_set:
                    conflicting_positive_assertions.append(blocked)

    if added_node_indices:
        dataset = _dataset_with_updated_native_type_indices(
            dataset,
            torch.tensor(added_node_indices, dtype=torch.long),
            torch.tensor(added_class_indices, dtype=torch.long),
        )

    blocked_assertions = list(
        {
            (item.node_term, item.target_class, item.blocker_class): item
            for item in blocked_assertions
        }.values()
    )
    conflicting_positive_assertions = list(
        {
            (item.node_term, item.target_class, item.blocker_class): item
            for item in conflicting_positive_assertions
        }.values()
    )
    inferred_positive_assertions = sorted(
        dict.fromkeys(inferred_positive_assertions),
        key=lambda pair: (str(pair[1]), str(pair[0])),
    )
    blocked_assertions.sort(
        key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class))
    )
    conflicting_positive_assertions.sort(
        key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class))
    )

    # The established named-ID kernel remains responsible for its optimized
    # fragment.  Run the structural compiler over its updated positive facts
    # so anonymous/nested Boolean intermediates can continue the same
    # monotone closure without reintroducing a compatibility graph mutation.
    signed_result = materialize_signed_boolean_expression_inferences(
        dataset=dataset,
        target_classes=target_classes,
        threshold=threshold,
        ontology_source=ontology_source,
        explicit_negative_assertions_override=explicit_negative_assertions,
    )
    inferred_positive_assertions = sorted(
        dict.fromkeys(inferred_positive_assertions + signed_result.inferred_positive_assertions),
        key=lambda pair: (str(pair[1]), str(pair[0])),
    )
    blocked_assertions = list(
        {
            (item.node_term, item.target_class, item.blocker_class): item
            for item in (*blocked_assertions, *signed_result.blocked_assertions)
        }.values()
    )
    conflicting_positive_assertions = list(
        {
            (item.node_term, item.target_class, item.blocker_class): item
            for item in (*conflicting_positive_assertions, *signed_result.conflicting_positive_assertions)
        }.values()
    )
    blocked_assertions.sort(key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class)))
    conflicting_positive_assertions.sort(key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class)))
    return NegativeMaterializationResult(
        dataset=signed_result.dataset,
        inferred_positive_assertions=inferred_positive_assertions,
        blocked_assertions=blocked_assertions,
        conflicting_positive_assertions=conflicting_positive_assertions,
    )


def _materialize_native_negative_id_kernel(
    dataset: ReasoningDataset,
    *,
    explicit_negative_pairs: set[tuple[int, int]],
    disjoint_pairs: Sequence[tuple[int, int]],
    complement_pairs: Sequence[tuple[int, int]],
    positive_rules: Sequence[tuple[int, int]],
    positive_intersections: Sequence[tuple[tuple[int, ...], int]],
    negative_bridges: Sequence[tuple[int, int]],
    negative_reverse_bridges: Sequence[tuple[tuple[int, ...], int]],
    signed_union_resolution_rules: Sequence[tuple[int, tuple[int, ...], int]],
    signed_positive_to_negative_rules: Sequence[tuple[int, int]],
    signed_negative_to_positive_rules: Sequence[tuple[int, int]],
    target_class_ids: Optional[set[int]],
    threshold: float,
) -> NegativeMaterializationResult:
    """Tensor fixpoint for the supported negative fragment over global IDs.

    Only final reporting decodes IDs to RDF terms.  Rule extraction is kept
    outside this kernel so it can evolve independently toward a fully native
    TBox compiler.
    """
    relevant = set(target_class_ids or ())
    for node, cls in explicit_negative_pairs:
        if 0 <= node < dataset.kg.num_nodes:
            relevant.add(cls)
    for specs in (
        disjoint_pairs,
        complement_pairs,
        positive_rules,
        negative_bridges,
        signed_positive_to_negative_rules,
        signed_negative_to_positive_rules,
    ):
        for left, right in specs:
            relevant.update((left, right))
    for members, consequent in (*positive_intersections, *negative_reverse_bridges):
        relevant.add(consequent)
        relevant.update(members)
    for source, excluded, consequent in signed_union_resolution_rules:
        relevant.update((source, consequent))
        relevant.update(excluded)
    class_indices = sorted(index for index in relevant if 0 <= index < len(dataset.mapping.class_terms))
    if not class_indices:
        return NegativeMaterializationResult(dataset, [], [], [])
    rel = {class_id: index for index, class_id in enumerate(class_indices)}
    pos = (dataset.kg.node_types[:, class_indices] >= threshold).detach().cpu().clone()
    neg = torch.zeros_like(pos, dtype=torch.bool)
    for node, cls in explicit_negative_pairs:
        if node < pos.shape[0] and cls in rel:
            neg[node, rel[cls]] = True

    def pair_rows(specs):
        return [(rel[left], rel[right]) for left, right in specs if left in rel and right in rel]

    pairs = [(left, right, False) for left, right in pair_rows(disjoint_pairs)]
    pairs.extend((left, right, True) for left, right in pair_rows(complement_pairs))
    rules = pair_rows(positive_rules)
    bridges = pair_rows(negative_bridges)
    intersections = [
        (tuple(rel[item] for item in members), rel[consequent])
        for members, consequent in positive_intersections
        if consequent in rel and all(item in rel for item in members)
    ]
    reverse_bridges = [
        (tuple(rel[item] for item in members), rel[consequent])
        for members, consequent in negative_reverse_bridges
        if consequent in rel and all(item in rel for item in members)
    ]
    union_resolution = [
        (rel[source], tuple(rel[item] for item in excluded), rel[consequent])
        for source, excluded, consequent in signed_union_resolution_rules
        if source in rel and consequent in rel and excluded and all(item in rel for item in excluded)
    ]
    positive_to_negative = pair_rows(signed_positive_to_negative_rules)
    negative_to_positive = pair_rows(signed_negative_to_positive_rules)
    changed = True
    while changed:
        changed = False
        for source, target in rules:
            mask = pos[:, source]
            if torch.any(mask & ~pos[:, target]).item(): pos[:, target] |= mask; changed = True
        for members, target in intersections:
            mask = pos[:, members[0]].clone()
            for member in members[1:]: mask &= pos[:, member]
            if torch.any(mask & ~pos[:, target]).item(): pos[:, target] |= mask; changed = True
        for source, target in bridges:
            mask = pos[:, source]
            if torch.any(mask & ~neg[:, target]).item(): neg[:, target] |= mask; changed = True
        for members, target in reverse_bridges:
            mask = pos[:, members[0]].clone()
            for member in members[1:]: mask &= pos[:, member]
            if torch.any(mask & ~pos[:, target]).item(): pos[:, target] |= mask; changed = True
        for source, excluded, target in union_resolution:
            mask = pos[:, source].clone()
            for excluded_class in excluded:
                mask &= neg[:, excluded_class]
            if torch.any(mask & ~pos[:, target]).item(): pos[:, target] |= mask; changed = True
        for source, target in positive_to_negative:
            if torch.any(pos[:, source] & ~neg[:, target]).item(): neg[:, target] |= pos[:, source]; changed = True
        for source, target in negative_to_positive:
            if torch.any(neg[:, source] & ~pos[:, target]).item(): pos[:, target] |= neg[:, source]; changed = True
        for left, right, complement in pairs:
            if torch.any(pos[:, left] & ~neg[:, right]).item(): neg[:, right] |= pos[:, left]; changed = True
            if torch.any(pos[:, right] & ~neg[:, left]).item(): neg[:, left] |= pos[:, right]; changed = True
            if complement:
                if torch.any(neg[:, left] & ~pos[:, right]).item(): pos[:, right] |= neg[:, left]; changed = True
                if torch.any(neg[:, right] & ~pos[:, left]).item(): pos[:, left] |= neg[:, right]; changed = True

    mapping = dataset.mapping
    blocker = URIRef("urn:dag:blocker:negativeTypeClosure")
    additions: list[tuple[int, int]] = []
    inferred: list[tuple[Identifier, URIRef]] = []
    blocked: list[BlockedClassAssertion] = []
    conflicts: list[BlockedClassAssertion] = []
    for col, class_id in enumerate(class_indices):
        class_term = mapping.class_terms[class_id]
        include_status = target_class_ids is None or class_id in target_class_ids
        original = dataset.kg.node_types[:, class_id].detach().cpu() >= threshold
        positive_nodes = torch.nonzero(pos[:, col], as_tuple=False).flatten().tolist()
        positive_set = set(positive_nodes)
        for node in positive_nodes:
            if not bool(original[node]):
                additions.append((node, class_id))
                inferred.append((mapping.node_terms[node], class_term))
        if include_status:
            for node in torch.nonzero(neg[:, col], as_tuple=False).flatten().tolist():
                item = BlockedClassAssertion(mapping.node_terms[node], class_term, blocker)
                blocked.append(item)
                if node in positive_set: conflicts.append(item)
    if additions:
        dataset = _dataset_with_updated_native_type_indices(
            dataset,
            torch.tensor([node for node, _cls in additions], dtype=torch.long),
            torch.tensor([cls for _node, cls in additions], dtype=torch.long),
        )
    unique = lambda items: list({(item.node_term, item.target_class, item.blocker_class): item for item in items}.values())
    blocked, conflicts = unique(blocked), unique(conflicts)
    inferred = sorted(dict.fromkeys(inferred), key=lambda item: (str(item[1]), str(item[0])))
    blocked.sort(key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class)))
    conflicts.sort(key=lambda item: (str(item.target_class), str(item.node_term), str(item.blocker_class)))
    return NegativeMaterializationResult(dataset, inferred, blocked, conflicts)


def materialize_native_runtime_negative_class_inferences(
    dataset: ReasoningDataset,
    *,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
    device: str = "cpu",
) -> NegativeMaterializationResult:
    """Run one signed native negative closure over native schema/data views."""
    if dataset.native_schema_store is None or dataset.native_schema_file_ids is None:
        raise ValueError("native negative materialization requires a graph-free fastkg dataset")
    store = dataset.native_schema_store
    store_mapping = store.abox.mapping
    schema_ids = np.asarray(dataset.native_schema_file_ids, dtype=np.int32)
    mapping = dataset.mapping
    # Negative assertion records are ABox facts, not schema rules.  Seed them
    # directly into N(namedClass) and let the one signed program propagate all
    # named and anonymous Boolean consequences from there.
    negative_type_mask = ~np.isin(store.negative_type_file_ids, schema_ids)
    explicit_ids = {
        (node_id, class_idx)
        for source_id, store_class_id in zip(
            store.negative_type_sources[negative_type_mask],
            store.negative_type_class_ids[negative_type_mask],
        )
        if (node_id := mapping.node_to_idx.get(store_mapping.node_terms[int(source_id)])) is not None
        and (class_idx := mapping.class_to_idx.get(store_mapping.class_terms[int(store_class_id)])) is not None
    }
    return materialize_native_signed_boolean_expression_inferences(
        dataset=dataset,
        target_classes=target_classes,
        threshold=threshold,
        device=device,
        explicit_negative_pairs=explicit_ids,
    )


def collect_assignment_statuses(
    *,
    original_data_graph: Graph,
    positive_result: ClassMaterializationResult,
    negative_result: NegativeBlockerResult,
    target_classes: Optional[Sequence[str | URIRef]] = None,
) -> List[ClassAssignmentStatus]:
    """
    Build explicit assignment-status bookkeeping for the stratified pipeline.

    Status bits:
    - asserted: present in the input ABox
    - positively_derived: added by the positive OWA fixpoint pass
    - blocked: forbidden by the negative blocker pass
    - conflicted: blocked and also present in the positive closure
    """

    target_filter = (
        {URIRef(term) if isinstance(term, str) else term for term in target_classes}
        if target_classes is not None
        else None
    )
    status_by_key: Dict[Tuple[Identifier, URIRef], ClassAssignmentStatus] = {}

    def ensure_status(node_term: Identifier, target_class: URIRef) -> ClassAssignmentStatus:
        if target_filter is not None and target_class not in target_filter:
            raise KeyError("status outside requested target filter")
        key = (node_term, target_class)
        status = status_by_key.get(key)
        if status is None:
            status = ClassAssignmentStatus(node_term=node_term, target_class=target_class)
            status_by_key[key] = status
        return status

    for subj, pred, obj in original_data_graph.triples((None, RDF.type, None)):
        if pred != RDF.type or not isinstance(obj, URIRef):
            continue
        if target_filter is not None and obj not in target_filter:
            continue
        ensure_status(subj, obj).asserted = True

    mapping = positive_result.dataset.mapping
    node_terms = mapping.node_terms
    node_types = positive_result.dataset.kg.node_types.detach().cpu()
    node_order = {node_term: idx for idx, node_term in enumerate(node_terms)}
    class_order = {class_term: idx for idx, class_term in enumerate(mapping.class_terms)}
    if target_filter is None:
        target_terms = [
            class_term
            for class_term in mapping.class_terms
            if isinstance(class_term, URIRef)
        ]
    else:
        target_terms = sorted(target_filter, key=str)

    target_class_indices: List[int] = []
    target_terms_for_indices: List[URIRef] = []
    for class_term in target_terms:
        class_idx = mapping.class_to_idx.get(class_term)
        if class_idx is None:
            continue
        target_terms_for_indices.append(class_term)
        target_class_indices.append(class_idx)

    if target_class_indices:
        selected_types = node_types[:, target_class_indices]
        positive_pairs = torch.nonzero(selected_types >= 0.999, as_tuple=False)
        for row_idx, col_idx in positive_pairs.tolist():
            node_term = node_terms[row_idx]
            class_term = target_terms_for_indices[col_idx]
            status = ensure_status(node_term, class_term)
            if not status.asserted:
                status.positively_derived = True

    for blocked in negative_result.blocked_assertions:
        if target_filter is not None and blocked.target_class not in target_filter:
            continue
        status = ensure_status(blocked.node_term, blocked.target_class)
        status.blocked = True
        if blocked.blocker_class not in status.blocker_classes:
            status.blocker_classes.append(blocked.blocker_class)

    for blocked in negative_result.conflicting_positive_assertions:
        if target_filter is not None and blocked.target_class not in target_filter:
            continue
        ensure_status(blocked.node_term, blocked.target_class).conflicted = True

    for status in status_by_key.values():
        status.blocker_classes.sort(key=str)

    return sorted(
        status_by_key.values(),
        key=lambda status: (
            class_order.get(status.target_class, len(class_order)),
            node_order.get(status.node_term, len(node_order)),
        ),
    )


def apply_conflict_policy(
    assignment_statuses: Sequence[ClassAssignmentStatus],
    *,
    policy: ConflictPolicy = ConflictPolicy.SUPPRESS_DERIVED_KEEP_ASSERTED,
) -> ConflictPolicyResult:
    """
    Apply a conflict-handling policy over stratified assignment statuses.

    Policies:
    - report_only: keep all asserted and positively-derived assignments; report blockers/conflicts separately
    - suppress_derived_keep_asserted: suppress blocked derived assignments, but never retract asserted ones
    - strict_fail_on_conflict: mark the run as failed if any blocked assignment is also present in the positive closure
    """

    asserted_conflicts = [
        status
        for status in assignment_statuses
        if status.asserted and status.blocked
    ]
    suppressed_derived_assignments = [
        status
        for status in assignment_statuses
        if status.positively_derived and status.blocked
    ]
    hard_conflicts = [
        status
        for status in assignment_statuses
        if status.conflicted
    ]

    if policy == ConflictPolicy.REPORT_ONLY:
        emitted_assignments = [
            status
            for status in assignment_statuses
            if status.asserted or status.positively_derived
        ]
        failed = False
        failure_reason = None
    elif policy == ConflictPolicy.STRICT_FAIL_ON_CONFLICT:
        emitted_assignments = [
            status
            for status in assignment_statuses
            if status.asserted or status.positively_derived
        ]
        failed = bool(hard_conflicts)
        failure_reason = (
            f"{len(hard_conflicts)} conflicting assignment(s) present in the positive closure."
            if failed
            else None
        )
    else:
        emitted_assignments = [
            status
            for status in assignment_statuses
            if status.asserted or (status.positively_derived and not status.blocked)
        ]
        failed = False
        failure_reason = None

    emitted_assignments = sorted(
        emitted_assignments,
        key=lambda status: (str(status.target_class), str(status.node_term)),
    )
    emitted_derived_assertions = sorted(
        [
            (status.node_term, status.target_class)
            for status in emitted_assignments
            if status.positively_derived
        ],
        key=lambda pair: (str(pair[1]), str(pair[0])),
    )

    return ConflictPolicyResult(
        policy=policy,
        emitted_assignments=emitted_assignments,
        emitted_derived_assertions=emitted_derived_assertions,
        suppressed_derived_assignments=sorted(
            suppressed_derived_assignments,
            key=lambda status: (str(status.target_class), str(status.node_term)),
        ),
        asserted_conflicts=sorted(
            asserted_conflicts,
            key=lambda status: (str(status.target_class), str(status.node_term)),
        ),
        hard_conflicts=sorted(
            hard_conflicts,
            key=lambda status: (str(status.target_class), str(status.node_term)),
        ),
        failed=failed,
        failure_reason=failure_reason,
    )


def materialize_stratified_class_inferences(
    *,
    schema_graph: Graph,
    data_graph: Graph,
    initial_dataset: Optional[ReasoningDataset] = None,
    include_literals: bool = True,
    include_type_edges: bool = False,
    materialize_hierarchy: bool = True,
    materialize_horn_safe_domain_range: Optional[bool] = None,
    materialize_sameas: Optional[bool] = None,
    materialize_haskey_equality: Optional[bool] = None,
    materialize_reflexive_properties: Optional[bool] = None,
    materialize_target_roles: bool = False,
    native_sameas_canonicalization: bool = False,
    target_classes: Optional[Sequence[str | URIRef]] = None,
    threshold: float = 0.999,
    max_iterations: int = 10,
    device: str = "cpu",
    enable_super_dag: bool = False,
    allow_extended_cardinality: bool = True,
    conflict_policy: ConflictPolicy = ConflictPolicy.SUPPRESS_DERIVED_KEEP_ASSERTED,
    enable_negative_verification: bool = True,
    enable_negative_materialization: bool = False,
) -> StratifiedMaterializationResult:
    total_t0 = perf_counter()
    profiler = ProfileRecorder()
    profiler.start_root(
        "stratified_total",
        "stratified_total",
        category="host_runtime",
        device=device,
    )
    positive_result = materialize_positive_sufficient_class_inferences(
        schema_graph=schema_graph,
        data_graph=data_graph,
        initial_dataset=initial_dataset,
        include_literals=include_literals,
        include_type_edges=include_type_edges,
        materialize_hierarchy=materialize_hierarchy,
        materialize_horn_safe_domain_range=materialize_horn_safe_domain_range,
        materialize_sameas=materialize_sameas,
        materialize_haskey_equality=materialize_haskey_equality,
        materialize_reflexive_properties=materialize_reflexive_properties,
        materialize_target_roles=materialize_target_roles,
        native_sameas_canonicalization=native_sameas_canonicalization,
        target_classes=target_classes,
        threshold=threshold,
        max_iterations=max_iterations,
        device=device,
        enable_super_dag=enable_super_dag,
        allow_extended_cardinality=allow_extended_cardinality,
    )
    positive_profile = positive_result.profile_tree
    if positive_profile is not None:
        profiler.snapshot().add_child(positive_profile)
    if enable_negative_materialization:
        with profiler.scoped(
            "negative_materialization",
            "negative materialization",
            category="host_runtime",
        ) as negative_materialization_parent:
            negative_materialization_t0 = perf_counter()
            if (
                positive_result.dataset.native_schema_store is not None
                and positive_result.dataset.native_schema_file_ids is not None
            ):
                negative_materialization_result = materialize_native_runtime_negative_class_inferences(
                    positive_result.dataset,
                    target_classes=target_classes,
                    threshold=threshold,
                    device=device,
                )
            else:
                negative_materialization_result = materialize_negative_class_inferences(
                    dataset=positive_result.dataset,
                    target_classes=target_classes,
                    threshold=threshold,
                )
            negative_materialization_elapsed_ms = (
                perf_counter() - negative_materialization_t0
            ) * 1000.0
            negative_materialization_parent.add_child(
                ProfileNode(
                    name="negative_materialization_closure",
                    label="negative materialization closure",
                    elapsed_ms_inclusive=negative_materialization_elapsed_ms,
                    meta={"category": "host_runtime"},
                )
            )
        positive_result = ClassMaterializationResult(
            dataset=negative_materialization_result.dataset,
            inferred_assertions=sorted(
                dict.fromkeys(
                    list(positive_result.inferred_assertions)
                    + list(negative_materialization_result.inferred_positive_assertions)
                ),
                key=lambda pair: (str(pair[1]), str(pair[0])),
            ),
            iterations=positive_result.iterations,
            timings=positive_result.timings,
            compiled_target_dags=positive_result.compiled_target_dags,
            profile_tree=positive_result.profile_tree,
            super_dag_plan=positive_result.super_dag_plan,
        )
    else:
        negative_materialization_result = NegativeMaterializationResult(
            dataset=positive_result.dataset,
            inferred_positive_assertions=[],
            blocked_assertions=[],
            conflicting_positive_assertions=[],
        )
    with profiler.scoped("negative_reasoning", "negative_reasoning", category="host_runtime") as negative_parent:
        negative_t0 = perf_counter()
        if enable_negative_verification:
            if (
                positive_result.dataset.native_schema_store is not None
                and positive_result.dataset.native_schema_file_ids is not None
            ):
                negative_result = materialize_native_runtime_negative_class_blockers(
                    positive_result.dataset,
                    target_classes=target_classes,
                    threshold=threshold,
                )
            else:
                negative_result = materialize_negative_class_blockers(
                    dataset=positive_result.dataset,
                    target_classes=target_classes,
                )
        else:
            negative_result = NegativeBlockerResult(
                dataset=positive_result.dataset,
                blocker_specs={},
                blocked_assertions=[],
                conflicting_positive_assertions=[],
            )
        if (
            negative_materialization_result.blocked_assertions
            or negative_materialization_result.conflicting_positive_assertions
        ):
            negative_result = NegativeBlockerResult(
                dataset=negative_result.dataset,
                blocker_specs=negative_result.blocker_specs,
                blocked_assertions=sorted(
                    {
                        (item.node_term, item.target_class, item.blocker_class): item
                        for item in (
                            list(negative_result.blocked_assertions)
                            + list(negative_materialization_result.blocked_assertions)
                        )
                    }.values(),
                    key=lambda item: (
                        str(item.target_class),
                        str(item.node_term),
                        str(item.blocker_class),
                    ),
                ),
                conflicting_positive_assertions=sorted(
                    {
                        (item.node_term, item.target_class, item.blocker_class): item
                        for item in (
                            list(negative_result.conflicting_positive_assertions)
                            + list(negative_materialization_result.conflicting_positive_assertions)
                        )
                    }.values(),
                    key=lambda item: (
                        str(item.target_class),
                        str(item.node_term),
                        str(item.blocker_class),
                    ),
                ),
            )
        negative_elapsed_ms = (perf_counter() - negative_t0) * 1000.0
        negative_parent.add_child(
            ProfileNode(
                name="negative_blocker",
                label="negative/blocker",
                elapsed_ms_inclusive=negative_elapsed_ms,
                meta={"category": "host_runtime"},
            )
        )
    with profiler.scoped("assignment_reporting", "assignment_reporting", category="host_runtime") as reporting_parent:
        assignment_t0 = perf_counter()
        assignment_statuses = collect_assignment_statuses(
            original_data_graph=data_graph,
            positive_result=positive_result,
            negative_result=negative_result,
            target_classes=target_classes,
        )
        assignment_elapsed_ms = (perf_counter() - assignment_t0) * 1000.0
        reporting_parent.add_child(
            ProfileNode(
                name="assignment_status",
                label="assignment status",
                elapsed_ms_inclusive=assignment_elapsed_ms,
                meta={"category": "host_runtime"},
            )
        )
        policy_t0 = perf_counter()
        policy_result = apply_conflict_policy(
            assignment_statuses,
            policy=conflict_policy,
        )
        policy_elapsed_ms = (perf_counter() - policy_t0) * 1000.0
        reporting_parent.add_child(
            ProfileNode(
                name="conflict_policy",
                label="conflict policy",
                elapsed_ms_inclusive=policy_elapsed_ms,
                meta={"category": "host_runtime"},
            )
        )
    timings = StratifiedMaterializationTimings(
        positive_timings=positive_result.timings or PositiveMaterializationTimings(iterations=positive_result.iterations),
        negative_blocker_elapsed_ms=negative_elapsed_ms,
        assignment_status_elapsed_ms=assignment_elapsed_ms,
        conflict_policy_elapsed_ms=policy_elapsed_ms,
        total_elapsed_ms=(perf_counter() - total_t0) * 1000.0,
    )
    timings.profile_tree = profiler.build_tree()
    return StratifiedMaterializationResult(
        positive_result=positive_result,
        negative_result=negative_result,
        assignment_statuses=assignment_statuses,
        policy_result=policy_result,
        timings=timings,
        profile_tree=timings.profile_tree,
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Load RDF/OWL files into a KGraph.")
    parser.add_argument("paths", nargs="*", help="RDF/OWL files to merge and load")
    parser.add_argument(
        "--schema",
        nargs="+",
        default=None,
        help="Schema / ontology files for a clean TBox load.",
    )
    parser.add_argument(
        "--data",
        nargs="+",
        default=None,
        help="Instance data files for a clean ABox load.",
    )
    parser.add_argument(
        "--exclude-literals",
        action="store_true",
        help="Drop triples whose object is a literal instead of lifting literals to nodes.",
    )
    parser.add_argument(
        "--include-type-edges",
        action="store_true",
        help="Also materialize rdf:type as a normal property edge in addition to node_types.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=10,
        help="How many sample nodes/properties/classes to print.",
    )
    parser.add_argument(
        "--compile-class",
        type=str,
        default=None,
        help="Optional class IRI to compile into a ConstraintDAG after loading.",
    )
    parser.add_argument(
        "--compile-sufficient-class",
        type=str,
        default=None,
        help="Optional class IRI to compile using the normalized sufficient-condition rule view.",
    )
    parser.add_argument(
        "--describe-property",
        type=str,
        default=None,
        help="Optional property IRI to print parsed rdfs:domain / rdfs:range expressions for.",
    )
    parser.add_argument(
        "--describe-sufficient-rules",
        action="store_true",
        help="Print the normalized sufficient-condition rule schema extracted from the ontology.",
    )
    parser.add_argument(
        "--no-materialize-hierarchy",
        action="store_true",
        help="Disable subclass/subproperty materialization into the instance graph.",
    )

    args = parser.parse_args()

    if (args.schema is not None or args.data is not None) and args.paths:
        parser.error("Use either positional paths or --schema/--data, not both.")

    if args.schema is not None or args.data is not None:
        dataset = load_reasoning_dataset(
            schema_paths=args.schema,
            data_paths=args.data,
            include_literals=not args.exclude_literals,
            include_type_edges=args.include_type_edges,
            materialize_hierarchy=not args.no_materialize_hierarchy,
        )
        kg = dataset.kg
        mapping = dataset.mapping
        ontology_graph = dataset.ontology_graph
    else:
        if not args.paths:
            parser.error("Provide RDF paths, or use --schema/--data.")
        kg, mapping, ontology_graph = load_kgraph_from_rdf(
            args.paths,
            include_literals=not args.exclude_literals,
            include_type_edges=args.include_type_edges,
        )

    print(summarize_loaded_kgraph(kg, mapping, max_items=args.max_items))
    if args.compile_class is not None:
        dag = compile_class_to_dag(ontology_graph, mapping, args.compile_class)
        print("")
        print(describe_constraint_dag(dag, mapping))
    if args.compile_sufficient_class is not None:
        dag = compile_sufficient_condition_dag(ontology_graph, mapping, args.compile_sufficient_class)
        print("")
        print(describe_constraint_dag(dag, mapping))
    if args.describe_property is not None:
        property_axioms = collect_property_expression_axioms(ontology_graph)
        property_term = URIRef(args.describe_property)
        axioms = property_axioms.get(property_term)
        print("")
        if axioms is None:
            print(f"property={property_term.n3()}")
            print("domains=[]")
            print("ranges=[]")
        else:
            print(describe_property_expression_axioms(ontology_graph, axioms))
    if args.describe_sufficient_rules:
        print("")
        print(describe_normalized_sufficient_rule_set(collect_normalized_sufficient_condition_rules(ontology_graph)))


if __name__ == "__main__":
    main()
