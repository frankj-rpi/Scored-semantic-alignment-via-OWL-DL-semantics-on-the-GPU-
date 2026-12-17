from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Set

from rdflib import Graph
from rdflib.namespace import RDF
from rdflib.term import Identifier, URIRef

from .oracle_compare import (
    DEFAULT_OWLAPI_HOME,
    _expand_sameas_results_for_reporting,
    _render_term,
    apply_engine_profile,
    build_oracle_query_graph,
    normalize_engine_profile_name,
    resolve_oracle_query_mode,
    resolve_super_dag_mode,
    resolve_target_classes,
    run_engine_queries,
    run_owlapi_reasoner_assertion_consistency_checks,
    run_owlapi_reasoner_queries,
    validate_owlapi_reasoner_backend,
)
from .ontology_parse import (
    _copy_graph,
    _materialize_sameas_closure_in_place,
    aggregate_rdflib_graphs,
    attach_fastkg_native_store_if_available,
    load_data_graph,
    load_rdflib_graph,
)
from .rdf_adapter import NativeABoxAdapter
from .ontology_parse import collect_negative_fragment_support_status
from .native_preprocessing_parity import (
    assert_combined_file_explicit_sameas_parity,
    assert_combined_file_domain_range_parity,
    assert_combined_file_hierarchy_parity,
    assert_combined_file_kgraph_lowering_parity,
    assert_combined_file_schema_individual_import_parity,
    assert_combined_file_initial_parity,
    assert_combined_file_sameas_component_parity,
    assert_native_signed_expression_rule_parity,
)


DEFAULT_MODES: tuple[str, ...] = (
    "stratified",
    "admissibility",
    "filtered_admissibility",
)


@dataclass(frozen=True)
class ToyCase:
    name: str
    schema: str
    data: str
    target_class_specs: Sequence[str] = ("all-named-classes",)
    skip_reason: Optional[str] = None
    mode_skip_reasons: Dict[str, str] | None = None
    expected_fail_reasons: Dict[str, str] | None = None
    expected_skipped_targets: Dict[str, Sequence[str]] | None = None
    # Targeted positive consequences that must be present in the engine result
    # for the listed mode.  Oracle agreement alone permits sound
    # under-approximation; these assertions protect deliberately supported
    # compiler paths from silently becoming incomplete.
    required_members_by_mode: Dict[str, Dict[str, Sequence[str]]] | None = None
    # Rare loader-specific regression requirements.  Keep these exceptional:
    # a native-only assertion belongs here only when the toy documents a
    # deliberately more expressive fastkg lowering path than the RDFLib
    # compatibility compiler.
    required_members_by_loader_mode: Dict[str, Dict[str, Dict[str, Sequence[str]]]] | None = None


class CoverageGrade(str, Enum):
    COMPLETE = "COMPLETE"
    SOUND = "SOUND"


TOY_CASES: tuple[ToyCase, ...] = (
    ToyCase(
        name="data_some_oneof_people",
        schema="data/toys/data_some_oneof_people.owl.ttl",
        data="data/toys/data_some_oneof_people_data.ttl",
    ),
    ToyCase(
        name="functional_data_people",
        schema="data/toys/functional_data_people.owl.ttl",
        data="data/toys/functional_data_people_data.ttl",
    ),
    ToyCase(
        name="toy_people",
        schema="data/toys/toy_people.owl.ttl",
        data="data/toys/toy_people_data.ttl",
    ),
    ToyCase(
        name="toy_symbolic_existential",
        schema="data/toys/toy_symbolic_existential_schema.ttl",
        data="data/toys/toy_symbolic_existential_data.ttl",
        target_class_specs=("http://example.org/symbolic-existential#C",),
    ),
    ToyCase(
        name="toy_signed_contrapositive",
        schema="data/toys/toy_signed_contrapositive_schema.ttl",
        data="data/toys/toy_signed_contrapositive_data.ttl",
        target_class_specs=("http://example.org/signed-contrapositive#NotSource",),
    ),
    ToyCase(
        name="toy_signed_union_resolution",
        schema="data/toys/toy_signed_union_resolution_schema.ttl",
        data="data/toys/toy_signed_union_resolution_data.ttl",
        target_class_specs=("http://example.org/signed-union-resolution#Right",),
    ),
    ToyCase(
        name="toy_signed_anonymous_complement",
        schema="data/toys/toy_signed_anonymous_complement_schema.ttl",
        data="data/toys/toy_signed_anonymous_complement_data.ttl",
        target_class_specs=("http://example.org/signed-anonymous-complement#Certified",),
    ),
    ToyCase(
        name="toy_signed_intersection",
        schema="data/toys/toy_signed_intersection_schema.ttl",
        data="data/toys/toy_signed_intersection_data.ttl",
        target_class_specs=(
            "http://example.org/signed-intersection#Joint",
            "http://example.org/signed-intersection#NotJoint",
        ),
    ),
    ToyCase(
        name="toy_signed_union_nary",
        schema="data/toys/toy_signed_union_nary_schema.ttl",
        data="data/toys/toy_signed_union_nary_data.ttl",
        target_class_specs=("http://example.org/signed-union-nary#C",),
    ),
    ToyCase(
        name="toy_signed_nested_complement",
        schema="data/toys/toy_signed_nested_complement_schema.ttl",
        data="data/toys/toy_signed_nested_complement_data.ttl",
        target_class_specs=("http://example.org/signed-nested-complement#Certified",),
    ),
    ToyCase(
        name="toy_signed_exists_duality",
        schema="data/toys/toy_signed_exists_duality_schema.ttl",
        data="data/toys/toy_signed_exists_duality_data.ttl",
        target_class_specs=("http://example.org/signed-exists-duality#NotA",),
    ),
    ToyCase(
        name="toy_signed_forall_counterexample_chain",
        schema="data/toys/toy_signed_forall_counterexample_chain_schema.ttl",
        data="data/toys/toy_signed_forall_counterexample_chain_data.ttl",
        target_class_specs=("http://example.org/signed-forall-counterexample-chain#E",),
        required_members_by_mode={
            "stratified": {
                "http://example.org/signed-forall-counterexample-chain#E": (
                    "http://example.org/signed-forall-counterexample-chain#a",
                ),
            },
        },
    ),
    ToyCase(
        name="toy_signed_double_complement",
        schema="data/toys/toy_signed_double_complement_schema.ttl",
        data="data/toys/toy_signed_double_complement_data.ttl",
        target_class_specs=("http://example.org/signed-double-complement#Certified",),
        required_members_by_mode={
            "stratified": {
                "http://example.org/signed-double-complement#Certified": (
                    "http://example.org/signed-double-complement#alice",
                ),
            },
        },
    ),
    ToyCase(
        name="toy_signed_demorgan_union",
        schema="data/toys/toy_signed_demorgan_union_schema.ttl",
        data="data/toys/toy_signed_demorgan_union_data.ttl",
        target_class_specs=(
            "http://example.org/signed-demorgan-union#NotA",
            "http://example.org/signed-demorgan-union#NotB",
        ),
        required_members_by_mode={
            "stratified": {
                "http://example.org/signed-demorgan-union#NotA": (
                    "http://example.org/signed-demorgan-union#alice",
                ),
                "http://example.org/signed-demorgan-union#NotB": (
                    "http://example.org/signed-demorgan-union#alice",
                ),
            },
        },
    ),
    ToyCase(
        name="toy_signed_complement_intersection_guard",
        schema="data/toys/toy_signed_complement_intersection_guard_schema.ttl",
        data="data/toys/toy_signed_complement_intersection_guard_data.ttl",
        target_class_specs=(
            "http://example.org/signed-complement-intersection-guard#NotA",
            "http://example.org/signed-complement-intersection-guard#NotB",
        ),
    ),
    ToyCase(
        name="toy_sameas_nominal",
        schema="data/toys/toy_sameas_nominal_schema.ttl",
        data="data/toys/toy_sameas_nominal_data.ttl",
    ),
    ToyCase(
        name="toy_atomic_domain_range",
        schema="data/toys/toy_atomic_domain_range_schema.ttl",
        data="data/toys/toy_atomic_domain_range_data.ttl",
    ),
    ToyCase(
        name="toy_singleton_nominal",
        schema="data/toys/toy_singleton_nominal_schema.ttl",
        data="data/toys/toy_singleton_nominal_data.ttl",
    ),
    ToyCase(
        name="toy_haskey",
        schema="data/toys/toy_haskey_schema.ttl",
        data="data/toys/toy_haskey_data.ttl",
    ),
    ToyCase(
        name="toy_subclass_saturation",
        schema="data/toys/toy_subclass_saturation_schema.ttl",
        data="data/toys/toy_subclass_saturation_data.ttl",
    ),
    ToyCase(
        name="toy_target_role_closure",
        schema="data/toys/toy_target_role_closure_schema.ttl",
        data="data/toys/toy_target_role_closure_data.ttl",
    ),
    ToyCase(
        name="toy_datatype_facet",
        schema="data/toys/toy_datatype_facet_schema.ttl",
        data="data/toys/toy_datatype_facet_data.ttl",
    ),
    ToyCase(
        name="toy_cardinality_sameas_boundary",
        schema="data/toys/toy_cardinality_sameas_boundary_schema.ttl",
        data="data/toys/toy_cardinality_sameas_boundary_data.ttl",
        target_class_specs=(
            "http://example.org/cardinality-sameas#DistinctPetOwner",
        ),
    ),
    ToyCase(
        name="toy_mixed_native_target_dispatch",
        schema="data/toys/toy_mixed_native_target_dispatch_schema.ttl",
        data="data/toys/toy_mixed_native_target_dispatch_data.ttl",
        target_class_specs=(
            "http://example.org/mixed-native-target-dispatch#QualifiedOwner",
            "http://example.org/mixed-native-target-dispatch#UnsupportedUpperBound",
        ),
        required_members_by_loader_mode={
            "fastkg": {
                "stratified": {
                    "http://example.org/mixed-native-target-dispatch#QualifiedOwner": (
                        "http://example.org/mixed-native-target-dispatch#alice",
                    ),
                },
            },
        },
    ),
    ToyCase(
        name="toy_functional_object_equality",
        schema="data/toys/toy_functional_object_equality_schema.ttl",
        data="data/toys/toy_functional_object_equality_data.ttl",
        target_class_specs=("http://example.org/functional-object-equality#Tagged",),
    ),
    ToyCase(
        name="toy_inverse_functional_object_equality",
        schema="data/toys/toy_inverse_functional_object_equality_schema.ttl",
        data="data/toys/toy_inverse_functional_object_equality_data.ttl",
        target_class_specs=("http://example.org/inverse-functional-object-equality#Tagged",),
    ),
    ToyCase(
        name="toy_irreflexive_distinctness",
        schema="data/toys/toy_irreflexive_distinctness_schema.ttl",
        data="data/toys/toy_irreflexive_distinctness_data.ttl",
        target_class_specs=("http://example.org/irreflexive-distinctness#Target",),
    ),
    ToyCase(
        name="toy_hobby_chain",
        schema="data/toys/toy_hobby_chain_schema.ttl",
        data="data/toys/toy_hobby_chain_data.ttl",
    ),
    ToyCase(
        name="toy_superdag_acyclic",
        schema="data/toys/toy_superdag_acyclic_schema.ttl",
        data="data/toys/toy_superdag_acyclic_data.ttl",
    ),
    ToyCase(
        name="toy_superdag_scc",
        schema="data/toys/toy_superdag_scc_schema.ttl",
        data="data/toys/toy_superdag_scc_data.ttl",
    ),
    ToyCase(
        name="toy_negative_assertion",
        schema="data/toys/toy_negative_assertion_schema.ttl",
        data="data/toys/toy_negative_assertion_data.ttl",
    ),
    ToyCase(
        name="toy_negative_conclusion",
        schema="data/toys/toy_negative_conclusion_schema.ttl",
        data="data/toys/toy_negative_conclusion_data.ttl",
        expected_fail_reasons={
            "admissibility": "Negative conclusion admissibility still skips some cyclic targets outside the current positive/monotone query fragment.",
            "filtered_admissibility": "Negative conclusion admissibility still skips some cyclic targets outside the current positive/monotone query fragment.",
        },
        expected_skipped_targets={
            "admissibility": (
                "<http://example.org/negative-conclusion#Trusted>",
            ),
            "filtered_admissibility": (
                "<http://example.org/negative-conclusion#Trusted>",
            ),
        },
    ),
    ToyCase(
        name="toy_negative_contrapositive",
        schema="data/toys/toy_negative_contrapositive_schema.ttl",
        data="data/toys/toy_negative_contrapositive_data.ttl",
    ),
    ToyCase(
        name="toy_negative_contrapositive_one_sided",
        schema="data/toys/toy_negative_contrapositive_one_sided_schema.ttl",
        data="data/toys/toy_negative_contrapositive_one_sided_data.ttl",
    ),
    ToyCase(
        name="toy_negative_contrapositive_disjoint_only",
        schema="data/toys/toy_negative_contrapositive_disjoint_only_schema.ttl",
        data="data/toys/toy_negative_contrapositive_disjoint_only_data.ttl",
    ),
    ToyCase(
        name="toy_negative_demorgan_probe",
        schema="data/toys/toy_negative_demorgan_probe_schema.ttl",
        data="data/toys/toy_negative_demorgan_probe_data.ttl",
    ),
    ToyCase(
        name="toy_negative_demorgan_forward_gap",
        schema="data/toys/toy_negative_demorgan_forward_gap_schema.ttl",
        data="data/toys/toy_negative_demorgan_forward_gap_data.ttl",
    ),
    ToyCase(
        name="toy_disjunction_chain",
        schema="data/toys/toy_disjunction_chain_schema.ttl",
        data="data/toys/toy_disjunction_chain_data.ttl",
        expected_fail_reasons={
            "admissibility": "Disjunctive negative-side certification is not yet supported natively.",
            "filtered_admissibility": "Disjunctive negative-side certification is not yet supported natively.",
        },
    ),
    ToyCase(
        name="toy_disjunction_branching",
        schema="data/toys/toy_disjunction_branching_schema.ttl",
        data="data/toys/toy_disjunction_branching_data.ttl",
        expected_fail_reasons={
            "admissibility": "Tableau-style branching over disjunction is not yet supported natively.",
            "filtered_admissibility": "Tableau-style branching over disjunction is not yet supported natively.",
        },
        expected_skipped_targets={
            "admissibility": (
                "<http://example.org/disjunction-branching#Seed>",
            ),
            "filtered_admissibility": (
                "<http://example.org/disjunction-branching#Seed>",
            ),
        },
    ),
    ToyCase(
        name="toy_superdag_multiscc",
        schema="data/toys/toy_superdag_multiscc_schema.ttl",
        data="data/toys/toy_superdag_multiscc_data.ttl",
        skip_reason="Skipped because Openllet is known to struggle badly on this hard SCC toy.",
    ),
)


def _sorted_terms(terms: Sequence[Identifier]) -> List[Identifier]:
    return sorted(terms, key=lambda term: _render_term(term))


def _compare_members(
    engine_members_by_target: Dict[URIRef, Set[Identifier]],
    oracle_members_by_target: Dict[URIRef, Set[Identifier]],
    target_terms: Sequence[URIRef],
) -> List[str]:
    mismatches: List[str] = []
    for target_term in target_terms:
        engine_members = engine_members_by_target.get(target_term, set())
        oracle_members = oracle_members_by_target.get(target_term, set())
        if engine_members == oracle_members:
            continue
        only_engine = _sorted_terms(tuple(engine_members - oracle_members))
        only_oracle = _sorted_terms(tuple(oracle_members - engine_members))
        details: List[str] = [f"target={_render_term(target_term)}"]
        if only_engine:
            details.append(
                "only_engine=" + ", ".join(_render_term(term) for term in only_engine)
            )
        if only_oracle:
            details.append(
                "only_openllet=" + ", ".join(_render_term(term) for term in only_oracle)
            )
        mismatches.append(" | ".join(details))
    return mismatches


def _classify_member_comparison(
    engine_members_by_target: Dict[URIRef, Set[Identifier]],
    oracle_members_by_target: Dict[URIRef, Set[Identifier]],
    target_terms: Sequence[URIRef],
) -> tuple[CoverageGrade, List[str]]:
    mismatches: List[str] = []
    sound_only = False
    for target_term in target_terms:
        engine_members = engine_members_by_target.get(target_term, set())
        oracle_members = oracle_members_by_target.get(target_term, set())
        if engine_members == oracle_members:
            continue
        only_engine = _sorted_terms(tuple(engine_members - oracle_members))
        only_oracle = _sorted_terms(tuple(oracle_members - engine_members))
        details: List[str] = [f"target={_render_term(target_term)}"]
        if only_engine:
            details.append(
                "only_engine=" + ", ".join(_render_term(term) for term in only_engine)
            )
        if only_oracle:
            details.append(
                "only_openllet=" + ", ".join(_render_term(term) for term in only_oracle)
            )
        mismatches.append(" | ".join(details))
        if only_engine:
            return CoverageGrade.COMPLETE, mismatches
        if only_oracle:
            sound_only = True
    if sound_only:
        return CoverageGrade.SOUND, mismatches
    return CoverageGrade.COMPLETE, mismatches


def _classify_admissibility_query_comparison(
    engine_members_by_target: Dict[URIRef, Set[Identifier]],
    oracle_members_by_target: Dict[URIRef, Set[Identifier]],
    target_terms: Sequence[URIRef],
) -> tuple[CoverageGrade, List[str]]:
    mismatches: List[str] = []
    incomplete = False
    for target_term in target_terms:
        engine_members = engine_members_by_target.get(target_term, set())
        oracle_members = oracle_members_by_target.get(target_term, set())
        if engine_members == oracle_members:
            continue
        only_engine = _sorted_terms(tuple(engine_members - oracle_members))
        only_oracle = _sorted_terms(tuple(oracle_members - engine_members))
        if not only_oracle:
            continue
        details: List[str] = [f"target={_render_term(target_term)}"]
        if only_engine:
            details.append(
                "only_engine=" + ", ".join(_render_term(term) for term in only_engine)
            )
        details.append(
            "only_openllet=" + ", ".join(_render_term(term) for term in only_oracle)
        )
        mismatches.append(" | ".join(details))
        incomplete = True
    if incomplete:
        return CoverageGrade.SOUND, mismatches
    return CoverageGrade.COMPLETE, mismatches


def _collect_assertion_pairs(
    engine_members_by_target: Dict[URIRef, Set[Identifier]],
    target_terms: Sequence[URIRef],
) -> List[tuple[Identifier, URIRef]]:
    pairs: List[tuple[Identifier, URIRef]] = []
    for target_term in target_terms:
        for member in _sorted_terms(tuple(engine_members_by_target.get(target_term, set()))):
            pairs.append((member, target_term))
    return pairs


def _run_case(
    *,
    toy_case: ToyCase,
    mode: str,
    device: str,
    owlapi_home: Optional[str],
    data_loader: str,
) -> tuple[str, CoverageGrade, List[str]]:
    schema_graph = load_rdflib_graph(toy_case.schema, cache_mode="off")
    data_graph = load_data_graph(toy_case.data, data_loader=data_loader)
    attach_fastkg_native_store_if_available(
        data_graph,
        schema_paths=[toy_case.schema],
        data_paths=[toy_case.data],
        data_loader=data_loader,
    )

    profile = "gpu-dl"
    resolved_profile = normalize_engine_profile_name(profile)
    profile_options = apply_engine_profile(
        profile=profile,
        materialize_hierarchy=None,
        materialize_horn_safe_domain_range=None,
        materialize_reflexive_properties=None,
        materialize_sameas=None,
        materialize_haskey_equality=None,
        materialize_target_roles=None,
        augment_property_domain_range=None,
        enable_negative_verification=None,
    )
    include_literals = resolved_profile == "gpu-dl"

    resolution = resolve_target_classes(
        schema_graph=schema_graph,
        data_graph=data_graph,
        target_class_specs=toy_case.target_class_specs,
        engine_mode=mode,
        include_literals=include_literals,
        include_type_edges=False,
        materialize_hierarchy=profile_options.materialize_hierarchy,
        augment_property_domain_range=profile_options.augment_property_domain_range,
    )
    expected_skipped_targets = set()
    if toy_case.expected_skipped_targets is not None:
        expected_skipped_targets = set(toy_case.expected_skipped_targets.get(mode, ()))
    if resolution.skipped_targets:
        skipped_target_names = {target for target, _reason in resolution.skipped_targets}
        if skipped_target_names.issubset(expected_skipped_targets):
            skipped_text = "; ".join(
                f"{target}: {reason}" for target, reason in resolution.skipped_targets
            )
            if not resolution.resolved_targets:
                return "PASS", CoverageGrade.SOUND, [
                    f"expected skipped targets: {skipped_text}"
                ]
            skipped_details = [f"expected skipped targets: {skipped_text}"]
        else:
            skipped_text = "; ".join(
                f"{target}: {reason}" for target, reason in resolution.skipped_targets
            )
            return "FAIL", CoverageGrade.COMPLETE, [f"unexpected skipped targets: {skipped_text}"]
    else:
        skipped_details = []
    if resolution.skipped_targets and not resolution.resolved_targets:
        return "FAIL", CoverageGrade.COMPLETE, ["no target classes resolved"]
    if not resolution.resolved_targets:
        return "FAIL", CoverageGrade.COMPLETE, ["no target classes resolved"]

    super_dag = resolve_super_dag_mode("auto", profile)
    engine_result = run_engine_queries(
        schema_graph=schema_graph,
        data_graph=data_graph,
        target_classes=resolution.resolved_targets,
        device=device,
        threshold=0.999,
        include_literals=include_literals,
        include_type_edges=False,
        materialize_hierarchy=profile_options.materialize_hierarchy,
        materialize_horn_safe_domain_range=profile_options.materialize_horn_safe_domain_range,
        materialize_sameas=profile_options.materialize_sameas,
        materialize_haskey_equality=profile_options.materialize_haskey_equality,
        materialize_reflexive_properties=profile_options.materialize_reflexive_properties,
        materialize_target_roles=profile_options.materialize_target_roles,
        materialize_supported_types=False,
        augment_property_domain_range=profile_options.augment_property_domain_range,
        native_sameas_canonicalization=profile_options.native_sameas_canonicalization,
        engine_mode=mode,
        conflict_policy="suppress_derived_keep_asserted",
        enable_negative_verification=profile_options.enable_negative_verification,
        enable_negative_materialization=profile_options.enable_negative_materialization,
        enable_super_dag=(super_dag == "on"),
    )

    effective_query_mode = resolve_oracle_query_mode("auto", mode)
    ontology_graph = aggregate_rdflib_graphs((schema_graph, data_graph))
    negative_support_status = collect_negative_fragment_support_status(
        schema_graph,
        resolution.resolved_targets,
    )
    negative_support_details = [
        (
            f"negative_support target={_render_term(target_term)} "
            f"complete={status.is_complete} "
            f"reasons={', '.join(status.reasons) if status.reasons else 'none'}"
        )
        for target_term, status in sorted(negative_support_status.items(), key=lambda item: str(item[0]))
    ]
    query_graph, query_class_by_target = build_oracle_query_graph(
        ontology_graph,
        resolution.resolved_targets,
        mode=effective_query_mode,
    )

    candidate_terms = set(engine_result.dataset.mapping.node_terms) if engine_result.dataset else set()
    if engine_result.dataset is not None and engine_result.dataset.sameas_members_by_canonical:
        for aliases in engine_result.dataset.sameas_members_by_canonical.values():
            candidate_terms.update(aliases)

    engine_members = engine_result.members_by_target
    engine_scores = engine_result.scores_by_target or {}
    engine_members, _engine_scores = _expand_sameas_results_for_reporting(
        engine_result.dataset,
        engine_members,
        engine_scores,
    )
    required_members = (
        {} if toy_case.required_members_by_mode is None
        else toy_case.required_members_by_mode.get(mode, {})
    )
    if toy_case.required_members_by_loader_mode is not None:
        loader_requirements = toy_case.required_members_by_loader_mode.get(data_loader, {})
        required_members = {
            **required_members,
            **loader_requirements.get(mode, {}),
        }
    missing_required: List[str] = []
    for class_text, individual_texts in required_members.items():
        target = URIRef(class_text)
        expected = {URIRef(individual_text) for individual_text in individual_texts}
        missing = expected - engine_members.get(target, set())
        if missing:
            missing_required.append(
                f"target={_render_term(target)} | missing_required="
                + ", ".join(_render_term(term) for term in _sorted_terms(tuple(missing)))
            )
    if missing_required:
        return "FAIL", CoverageGrade.COMPLETE, [*missing_required, *skipped_details]
    if mode == "stratified":
        oracle_result = run_owlapi_reasoner_queries(
            query_graph=query_graph,
            query_class_by_target=query_class_by_target,
            candidate_terms=candidate_terms,
            backend_name="openllet",
            reasoner_name="openllet",
            owlapi_home=owlapi_home,
        )
        if oracle_result.status != "ok":
            return "FAIL", CoverageGrade.COMPLETE, [
                f"openllet status={oracle_result.status}: {oracle_result.error or 'unknown error'}",
                *skipped_details,
                *negative_support_details,
            ]
        grade, mismatches = _classify_member_comparison(
            engine_members,
            oracle_result.members_by_target,
            resolution.resolved_targets,
        )
        if grade == CoverageGrade.COMPLETE:
            if mismatches:
                return "FAIL", grade, [*mismatches, *skipped_details, *negative_support_details]
            if skipped_details:
                return "PASS", CoverageGrade.SOUND, [*skipped_details, *negative_support_details]
            return "PASS", grade, negative_support_details
        return "PASS", grade, [*mismatches, *skipped_details, *negative_support_details]

    assertion_pairs = _collect_assertion_pairs(engine_members, resolution.resolved_targets)
    ontology_graph = aggregate_rdflib_graphs((schema_graph, data_graph))
    oracle_result = run_owlapi_reasoner_queries(
        query_graph=query_graph,
        query_class_by_target=query_class_by_target,
        candidate_terms=candidate_terms,
        backend_name="openllet",
        reasoner_name="openllet",
        owlapi_home=owlapi_home,
    )
    if oracle_result.status != "ok":
        return "FAIL", CoverageGrade.COMPLETE, [
            f"openllet status={oracle_result.status}: {oracle_result.error or 'unknown error'}",
            *skipped_details,
            *negative_support_details,
        ]
    query_grade, query_mismatches = _classify_admissibility_query_comparison(
        engine_members,
        oracle_result.members_by_target,
        resolution.resolved_targets,
    )
    consistency_result = run_owlapi_reasoner_assertion_consistency_checks(
        ontology_graph,
        assertion_pairs,
        backend_name="openllet",
        reasoner_name="openllet",
        owlapi_home=owlapi_home,
        batch_mode=(mode == "filtered_admissibility"),
    )
    if consistency_result.status != "ok":
        return "FAIL", CoverageGrade.COMPLETE, [
            f"openllet consistency status={consistency_result.status}: {consistency_result.error or 'unknown error'}",
            *skipped_details,
            *negative_support_details,
        ]
    if mode == "filtered_admissibility":
        if consistency_result.batch_consistent is False:
            return "FAIL", CoverageGrade.COMPLETE, [
                "engine emitted a filtered-admissibility batch that does not preserve consistency",
                *skipped_details,
                *negative_support_details,
            ]
        if skipped_details and query_grade == CoverageGrade.COMPLETE and not query_mismatches:
            return "PASS", CoverageGrade.SOUND, [*skipped_details, *negative_support_details]
        return "PASS", query_grade, [*query_mismatches, *skipped_details, *negative_support_details]

    inconsistent_pairs: List[str] = []
    pair_index_map = {
        str(idx): pair for idx, pair in enumerate(assertion_pairs)
    }
    for idx, is_consistent in (consistency_result.per_assertion_consistent or {}).items():
        if is_consistent:
            continue
        pair = pair_index_map.get(idx)
        if pair is None:
            continue
        inconsistent_pairs.append(
            f"target={_render_term(pair[1])} | inconsistent_engine_claim={_render_term(pair[0])}"
        )
    if inconsistent_pairs:
        return "FAIL", CoverageGrade.COMPLETE, [*inconsistent_pairs, *skipped_details, *negative_support_details]
    if skipped_details and query_grade == CoverageGrade.COMPLETE and not query_mismatches:
        return "PASS", CoverageGrade.SOUND, [*skipped_details, *negative_support_details]
    return "PASS", query_grade, [*query_mismatches, *skipped_details, *negative_support_details]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run gpu-dl toy regressions against Openllet for stratified, "
            "admissibility, and filtered_admissibility."
        )
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Engine device to use for gpu-dl toy checks. Default: cpu.",
    )
    parser.add_argument(
        "--data-loader",
        choices=["auto", "fastkg", "rdflib"],
        default="rdflib",
        help=(
            "ABox parser route for engine execution. `auto` prefers fastkg when installed; "
            "the Openllet oracle always receives its RDFLib compatibility graph."
        ),
    )
    parser.add_argument(
        "--owlapi-home",
        default=str(DEFAULT_OWLAPI_HOME),
        help="Path to OWLAPI/Openllet helper home. Default: comparison/owlapi-5.5.1",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(DEFAULT_MODES),
        default=list(DEFAULT_MODES),
        help="Subset of engine modes to test. Default: all three oracle-supported modes.",
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[],
        help="Optional subset of toy case names to run.",
    )
    parser.add_argument(
        "--check-native-initial-parity",
        action="store_true",
        help="Validate fastkg's combined native ABox role-view against rdflib before running each selected toy.",
    )
    parser.add_argument(
        "--check-native-sameas-parity",
        action="store_true",
        help="Also validate the explicit owl:sameAs preprocessing checkpoint for each selected toy.",
    )
    parser.add_argument(
        "--check-native-sameas-components",
        action="store_true",
        help="Validate equality components without materializing their full closure.",
    )
    parser.add_argument(
        "--check-native-hierarchy-parity",
        action="store_true",
        help="Validate class and property hierarchy preprocessing before final lowering.",
    )
    parser.add_argument(
        "--check-native-domain-range-parity",
        action="store_true",
        help="Validate atomic and Horn-safe domain/range preprocessing before final lowering.",
    )
    parser.add_argument(
        "--check-native-kgraph-lowering-parity",
        action="store_true",
        help="Validate aligned native hierarchy lowering into KGraph CSR and literal tensors.",
    )
    parser.add_argument(
        "--check-native-schema-individual-parity",
        action="store_true",
        help="Validate provenance-split schema-individual import against rdflib.",
    )
    parser.add_argument(
        "--check-native-signed-rule-parity",
        action="store_true",
        help="Compare RDFLib and ID-native signed Boolean rule programs before evaluation.",
    )
    args = parser.parse_args()

    sameas_path = "data/toys/toy_sameas_nominal_data.ttl"
    rd_graph = load_rdflib_graph(sameas_path)
    expected = _copy_graph(rd_graph)
    _materialize_sameas_closure_in_place(expected, ontology_graph=expected, singleton_nominals={}, has_key_axioms={})
    native = load_data_graph(sameas_path, data_loader="fastkg")._fastkg_native_abox
    adapter = NativeABoxAdapter(native)
    adapter.materialize_sameas()
    actual = {(s, RDF.type, cls) for s, cls in adapter.type_pairs()} | set(zip(adapter.edge_triples().subjects, adapter.edge_triples().predicates, adapter.edge_triples().objects))
    if set(expected) != actual:
        raise AssertionError("Native sameAs adapter diverged from rdflib preprocessing")

    ok, error_text, _classpath = validate_owlapi_reasoner_backend(
        reasoner_name="openllet",
        owlapi_home=args.owlapi_home,
    )
    if not ok:
        print(f"Openllet preflight failed: {error_text}", file=sys.stderr)
        raise SystemExit(2)

    selected_case_names = set(args.cases)
    active_cases = [
        toy_case
        for toy_case in TOY_CASES
        if not selected_case_names or toy_case.name in selected_case_names
    ]
    if not active_cases:
        print("No toy cases selected.", file=sys.stderr)
        raise SystemExit(2)

    if args.check_native_initial_parity:
        for toy_case in active_cases:
            assert_combined_file_initial_parity([toy_case.schema], [toy_case.data])
            print(f"PASS native initial ABox parity: {toy_case.name}")
    if args.check_native_sameas_parity:
        for toy_case in active_cases:
            assert_combined_file_explicit_sameas_parity([toy_case.schema], [toy_case.data])
            print(f"PASS native explicit sameAs parity: {toy_case.name}")
    if args.check_native_sameas_components:
        for toy_case in active_cases:
            report = assert_combined_file_sameas_component_parity([toy_case.schema], [toy_case.data])
            print(f"PASS native sameAs components: {toy_case.name} ({report.nontrivial_components} components, largest={report.largest_component})")
    if args.check_native_hierarchy_parity:
        for toy_case in active_cases:
            assert_combined_file_hierarchy_parity([toy_case.schema], [toy_case.data])
            print(f"PASS native hierarchy parity: {toy_case.name}")
    if args.check_native_domain_range_parity:
        for toy_case in active_cases:
            for consequence_mode in ("atomic", "horn"):
                assert_combined_file_domain_range_parity(
                    [toy_case.schema], [toy_case.data], consequence_mode=consequence_mode,
                )
                print(f"PASS native {consequence_mode} domain/range parity: {toy_case.name}")
    if args.check_native_kgraph_lowering_parity:
        for toy_case in active_cases:
            assert_combined_file_kgraph_lowering_parity([toy_case.schema], [toy_case.data])
            print(f"PASS native KGraph lowering parity: {toy_case.name}")
    if args.check_native_schema_individual_parity:
        for toy_case in active_cases:
            imported = assert_combined_file_schema_individual_import_parity([toy_case.schema], [toy_case.data])
            print(f"PASS native schema-individual import parity: {toy_case.name} ({imported} imported assertions)")
    if args.check_native_signed_rule_parity:
        for toy_case in active_cases:
            assert_native_signed_expression_rule_parity([toy_case.schema], [toy_case.data])
            print(f"PASS native signed-rule parity: {toy_case.name}")

    t0 = perf_counter()
    total = 0
    passed = 0
    skipped = 0
    failed = 0
    xfailed = 0
    nxpassed = 0

    for toy_case in active_cases:
        if toy_case.skip_reason is not None:
            print(f"SKIP {toy_case.name}: {toy_case.skip_reason}")
            skipped += len(args.modes)
            continue
        for mode in args.modes:
            mode_skip_reason = (
                None
                if toy_case.mode_skip_reasons is None
                else toy_case.mode_skip_reasons.get(mode)
            )
            if mode_skip_reason is not None:
                print(f"SKIP {toy_case.name} [{mode}]: {mode_skip_reason}")
                skipped += 1
                continue
            expected_fail_reason = (
                None
                if toy_case.expected_fail_reasons is None
                else toy_case.expected_fail_reasons.get(mode)
            )
            total += 1
            try:
                status, grade, details = _run_case(
                    toy_case=toy_case,
                    mode=mode,
                    device=args.device,
                    owlapi_home=args.owlapi_home,
                    data_loader=args.data_loader,
                )
            except Exception as exc:
                status, grade, details = "FAIL", CoverageGrade.COMPLETE, [f"exception: {exc}"]
            if status == "PASS" and expected_fail_reason is None:
                passed += 1
                print(f"PASS {toy_case.name} [{mode}]: {grade.value}")
            elif status == "PASS" and expected_fail_reason is not None:
                if grade == CoverageGrade.SOUND:
                    passed += 1
                    print(f"PASS {toy_case.name} [{mode}]: {grade.value}")
                    print(f"  expected incompleteness: {expected_fail_reason}")
                else:
                    nxpassed += 1
                    print(f"NXPASS {toy_case.name} [{mode}]: {grade.value}")
                    print(f"  expected-fail reason: {expected_fail_reason}")
                for detail in details:
                    print(f"  {detail}")
            else:
                if expected_fail_reason is not None:
                    xfailed += 1
                    print(f"XFAIL {toy_case.name} [{mode}]")
                    print(f"  expected-fail reason: {expected_fail_reason}")
                else:
                    failed += 1
                    print(f"FAIL {toy_case.name} [{mode}]")
                for detail in details:
                    print(f"  {detail}")

    elapsed = perf_counter() - t0
    print(
        f"Summary: passed={passed}, failed={failed}, skipped={skipped}, "
        f"xfailed={xfailed}, nxpassed={nxpassed}, "
        f"elapsed={elapsed:.2f}s"
    )
    raise SystemExit(1 if failed or nxpassed else 0)


if __name__ == "__main__":
    main()
