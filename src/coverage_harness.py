from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from rdflib import Graph, URIRef
from rdflib.namespace import OWL, RDF
from rdflib.term import Identifier, Literal

from .consistency_harness import (
    BucketStats,
    FragmentGeneratorConfig,
    GeneratedFragmentCase,
    _case_requires_literals,
    _check_owlready2_consistency,
    _construct_bucket_key,
    _copy_graph,
    _dag_construct_tags,
    _ensure_dir,
    _format_bucket_key,
    _merge_graphs,
    _sanitize_bucket_key,
    _save_case_graphs,
    expand_construct_specs,
    generate_random_fragment_case,
    run_generated_case_engine_queries,
)
from .ontology_parse import ConflictPolicy, compile_class_to_dag, compile_sufficient_condition_dag
from .oracle_compare import (
    AssertionEntailmentCheckResult,
    AssertionConsistencyCheckResult,
    DEFAULT_OWLAPI_HOME,
    _query_mode_compilation_kwargs,
    _render_term,
    aggregate_rdflib_graphs,
    apply_engine_profile,
    build_oracle_query_graph,
    normalize_engine_profile_name,
    resolve_oracle_query_mode,
    resolve_super_dag_mode,
    run_engine_queries,
    run_owlapi_reasoner_assertion_entailment_checks,
    run_owlapi_reasoner_assertion_consistency_checks,
    run_owlapi_reasoner_queries,
    validate_owlapi_reasoner_backend,
)


DEFAULT_ENGINE_PROFILE = "gpu-dl"


@dataclass
class CoverageExample:
    seed: int
    target_class: URIRef
    node_term: Identifier
    constructs: Tuple[str, ...]
    kind: str  # fp | fn
    engine_mode: str
    profile: str


@dataclass
class CoverageBucketStats:
    engine_pairs: int = 0
    oracle_pairs: int = 0
    query_true_positives: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    fp_examples: List[CoverageExample] = field(default_factory=list)
    fn_examples: List[CoverageExample] = field(default_factory=list)


@dataclass
class CoverageSummary:
    requested_cases: int
    generated_cases: int
    attempts: int
    base_consistent_cases: int
    base_consistency_error_cases: int
    oracle_completed_cases: int
    oracle_timeout_cases: int
    oracle_error_cases: int
    engine_mode: str
    engine_profile: str
    oracle_backend: str
    timeout_seconds: float
    total_engine_pairs: int
    total_oracle_pairs: int
    total_query_true_positives: int
    total_true_positives: int
    total_false_positives: int
    total_false_negatives: int
    generation_elapsed_ms: float
    engine_elapsed_ms: float
    oracle_elapsed_ms: float
    base_consistency_check_elapsed_ms: float
    bucket_stats: Dict[Tuple[str, ...], CoverageBucketStats]
    run_settings: Dict[str, object]
    loader_parity_checked_cases: int = 0
    loader_parity_mismatch_cases: int = 0
    loader_parity_member_differences: int = 0
    fastkg_native_lowering_cases: int = 0
    fastkg_fallback_reasons: Dict[str, int] = field(default_factory=dict)
    save_root: Optional[str] = None


def _collect_candidate_terms(data_graph: Graph) -> Set[Identifier]:
    candidates: Set[Identifier] = set()
    for subj, _pred, obj in data_graph.triples((None, RDF.type, OWL.NamedIndividual)):
        if not isinstance(subj, Literal):
            candidates.add(subj)
    return candidates


def _collect_asserted_target_pairs(
    data_graph: Graph,
    target_terms: Sequence[URIRef],
) -> Set[tuple[Identifier, URIRef]]:
    target_set = set(target_terms)
    asserted: Set[tuple[Identifier, URIRef]] = set()
    for subj, _pred, obj in data_graph.triples((None, RDF.type, None)):
        if isinstance(obj, URIRef) and obj in target_set:
            asserted.add((subj, obj))
    return asserted


def _member_pairs_without_asserted(
    members_by_target: Dict[URIRef, Set[Identifier]],
    asserted_pairs: Set[tuple[Identifier, URIRef]],
    *,
    allowed_members: Optional[Set[Identifier]] = None,
) -> Set[tuple[Identifier, URIRef]]:
    pairs: Set[tuple[Identifier, URIRef]] = set()
    for target_term, members in members_by_target.items():
        for member in members:
            if allowed_members is not None and member not in allowed_members:
                continue
            pair = (member, target_term)
            if pair not in asserted_pairs:
                pairs.add(pair)
    return pairs


def _case_target_bucket_key(
    *,
    case: GeneratedFragmentCase,
    target_class: URIRef,
    dataset_graph: Graph,
    mapping,
    engine_mode: str,
    augment_property_domain_range: bool,
) -> Tuple[str, ...]:
    if engine_mode == "stratified":
        dag = compile_sufficient_condition_dag(dataset_graph, mapping, target_class)
    else:
        dag = compile_class_to_dag(
            dataset_graph,
            mapping,
            target_class,
            augment_property_domain_range=augment_property_domain_range,
            **_query_mode_compilation_kwargs(engine_mode),
        )
    return _construct_bucket_key(
        set(case.target_constructs.get(target_class, ())) | _dag_construct_tags(dag)
    )


def _safe_div(numer: int, denom: int) -> float:
    if denom <= 0:
        return 0.0
    return numer / denom


def _write_case_examples(
    *,
    case_dir: str,
    fp_examples: Sequence[CoverageExample],
    fn_examples: Sequence[CoverageExample],
) -> None:
    payload = {
        "false_positives": [
            {
                "seed": example.seed,
                "target_class": str(example.target_class),
                "node_term": _render_term(example.node_term),
                "constructs": list(example.constructs),
                "engine_mode": example.engine_mode,
                "profile": example.profile,
            }
            for example in fp_examples
        ],
        "false_negatives": [
            {
                "seed": example.seed,
                "target_class": str(example.target_class),
                "node_term": _render_term(example.node_term),
                "constructs": list(example.constructs),
                "engine_mode": example.engine_mode,
                "profile": example.profile,
            }
            for example in fn_examples
        ],
    }
    with open(os.path.join(case_dir, "coverage-examples.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def run_coverage_harness(
    *,
    num_cases: int,
    max_attempts: int,
    start_seed: int,
    config: FragmentGeneratorConfig,
    engine_mode: str,
    engine_profile: str = DEFAULT_ENGINE_PROFILE,
    data_loader: str = "rdflib",
    threshold: float = 0.999,
    device: str = "cpu",
    materialize_hierarchy: Optional[bool] = None,
    augment_property_domain_range: Optional[bool] = None,
    owlready2_reasoner: str = "hermit",
    oracle_reasoner: str = "openllet",
    timeout_seconds: float = 30.0,
    max_examples_per_bucket: int = 3,
    owlapi_home: Optional[str] = None,
    save_cases: bool = True,
    save_dir: str = os.path.join("data", "runs", "coverage-harness"),
) -> CoverageSummary:
    engine_mode = engine_mode.strip().lower()
    data_loader = data_loader.strip().lower()
    if data_loader not in {"rdflib", "fastkg", "both"}:
        raise ValueError("data_loader must be one of: rdflib, fastkg, both.")
    normalized_profile = normalize_engine_profile_name(engine_profile)
    oracle_reasoner = oracle_reasoner.strip().lower()
    if oracle_reasoner not in {"openllet", "hermit"}:
        raise ValueError("oracle_reasoner must be openllet or hermit.")
    ok, error_text, _resolved_classpath = validate_owlapi_reasoner_backend(
        reasoner_name=oracle_reasoner,
        owlapi_home=owlapi_home,
    )
    if not ok:
        raise RuntimeError(
            f"{oracle_reasoner} preflight failed before coverage harness execution: "
            + error_text
        )
    profile_options = apply_engine_profile(
        profile=normalized_profile,
        materialize_hierarchy=None,
        materialize_horn_safe_domain_range=None,
        materialize_reflexive_properties=None,
        materialize_sameas=None,
        materialize_haskey_equality=None,
        materialize_target_roles=None,
        augment_property_domain_range=None,
        enable_negative_verification=None,
    )
    enable_super_dag = resolve_super_dag_mode("auto", normalized_profile) == "on"
    requested_query_mode = resolve_oracle_query_mode("auto", engine_mode)

    generated_cases = 0
    attempts = 0
    seed = start_seed
    base_consistent_cases = 0
    oracle_completed_cases = 0
    oracle_timeout_cases = 0
    oracle_error_cases = 0
    base_consistency_error_cases = 0
    total_engine_pairs = 0
    total_oracle_pairs = 0
    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    generation_elapsed_ms = 0.0
    engine_elapsed_ms = 0.0
    oracle_elapsed_ms = 0.0
    base_consistency_check_elapsed_ms = 0.0
    merged_bucket_stats: Dict[Tuple[str, ...], CoverageBucketStats] = {}
    total_query_true_positives = 0
    loader_parity_checked_cases = 0
    loader_parity_mismatch_cases = 0
    loader_parity_member_differences = 0
    fastkg_native_lowering_cases = 0
    fastkg_fallback_reasons: Dict[str, int] = {}

    run_save_root: Optional[str] = None
    if save_cases:
        run_save_root = os.path.join(save_dir, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        _ensure_dir(run_save_root)

    while generated_cases < num_cases and attempts < max_attempts:
        generation_t0 = perf_counter()
        case = generate_random_fragment_case(config, seed=seed)
        generation_elapsed_ms += (perf_counter() - generation_t0) * 1000.0
        attempts += 1
        seed += 1

        merged_graph = _merge_graphs(case.schema_graph, case.data_graph)
        consistent, elapsed_ms, error = _check_owlready2_consistency(
            merged_graph,
            reasoner_name=owlready2_reasoner,
        )
        base_consistency_check_elapsed_ms += elapsed_ms
        if not consistent:
            if error:
                base_consistency_error_cases += 1
                continue
            continue

        # Owlready2/HermiT is a fast generation filter, but it can omit OWL 2
        # negative-property assertion semantics.  Certify the base ontology
        # with the selected coverage oracle before asking it entailment questions.
        # before asking it any entailment questions.  Without this gate, an
        # inconsistent generated ontology can make a reasoner reject the entire
        # case during `precomputeInferences`, turning a generation flaw into
        # an opaque oracle error.
        base_oracle_consistency = run_owlapi_reasoner_assertion_consistency_checks(
            merged_graph,
            (),
            backend_name=oracle_reasoner,
            reasoner_name=oracle_reasoner,
            owlapi_home=owlapi_home,
            timeout_seconds=timeout_seconds,
            batch_mode=True,
        )
        oracle_elapsed_ms += base_oracle_consistency.elapsed_ms
        if base_oracle_consistency.status != "ok":
            # Some reasoner versions surface a base inconsistency as an
            # exception instead of returning `isConsistent() == false`.
            # It is still an ordinary rejected generated case, not an oracle
            # infrastructure failure.
            if "InconsistentOntologyException" in (base_oracle_consistency.error or ""):
                continue
            if base_oracle_consistency.status == "timeout":
                oracle_timeout_cases += 1
            else:
                oracle_error_cases += 1
            continue
        if not base_oracle_consistency.batch_consistent:
            continue

        generated_cases += 1
        base_consistent_cases += 1

        case_dir = (
            _save_case_graphs(
                case,
                config=config,
                save_root=run_save_root,
                threshold=threshold,
                materialize_hierarchy=(
                    materialize_hierarchy if materialize_hierarchy is not None else profile_options.materialize_hierarchy
                ),
                augment_property_domain_range=(
                    augment_property_domain_range
                    if augment_property_domain_range is not None
                    else bool(profile_options.augment_property_domain_range)
                ),
                engine_mode=engine_mode,
                conflict_policy=(
                    ConflictPolicy.SUPPRESS_DERIVED_KEEP_ASSERTED.value
                    if engine_mode == "stratified"
                    else None
                ),
                base_consistent=True,
            )
            if run_save_root is not None
            else None
        )

        include_literals = _case_requires_literals(case)
        engine_t0 = perf_counter()
        engine_result, loader_diagnostics = run_generated_case_engine_queries(
            case=case,
            data_loader=data_loader,
            device=device,
            threshold=threshold,
            include_literals=include_literals,
            include_type_edges=False,
            materialize_hierarchy=(
                profile_options.materialize_hierarchy
                if materialize_hierarchy is None
                else materialize_hierarchy
            ),
            materialize_horn_safe_domain_range=profile_options.materialize_horn_safe_domain_range,
            materialize_sameas=profile_options.materialize_sameas,
            materialize_haskey_equality=profile_options.materialize_haskey_equality,
            materialize_reflexive_properties=profile_options.materialize_reflexive_properties,
            materialize_target_roles=profile_options.materialize_target_roles,
            augment_property_domain_range=(
                profile_options.augment_property_domain_range
                if augment_property_domain_range is None
                else augment_property_domain_range
            ),
            enable_negative_verification=profile_options.enable_negative_verification,
            enable_negative_materialization=profile_options.enable_negative_materialization,
            native_sameas_canonicalization=profile_options.native_sameas_canonicalization,
            engine_mode=engine_mode,
            conflict_policy=ConflictPolicy.SUPPRESS_DERIVED_KEEP_ASSERTED.value,
            enable_super_dag=enable_super_dag,
        )
        engine_elapsed_ms += (perf_counter() - engine_t0) * 1000.0
        if loader_diagnostics.parity_checked:
            loader_parity_checked_cases += 1
            loader_parity_member_differences += loader_diagnostics.parity_member_differences
            if loader_diagnostics.parity_member_differences:
                loader_parity_mismatch_cases += 1
        if data_loader in {"fastkg", "both"}:
            fastkg_native_lowering_cases += int(loader_diagnostics.native_abox_lowering_used)
            for reason in loader_diagnostics.native_abox_fallback_reasons:
                fastkg_fallback_reasons[reason] = fastkg_fallback_reasons.get(reason, 0) + 1
        if case_dir is not None:
            with open(os.path.join(case_dir, "loader-diagnostics.json"), "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "requested_loader": loader_diagnostics.requested_loader,
                        "selected_loader": loader_diagnostics.selected_loader,
                        "parity_checked": loader_diagnostics.parity_checked,
                        "parity_member_differences": loader_diagnostics.parity_member_differences,
                        "native_abox_lowering_used": loader_diagnostics.native_abox_lowering_used,
                        "native_abox_fallback_reasons": list(loader_diagnostics.native_abox_fallback_reasons),
                    },
                    handle,
                    indent=2,
                    sort_keys=True,
                )

        ontology_graph = aggregate_rdflib_graphs((case.schema_graph, case.data_graph))
        candidate_terms = _collect_candidate_terms(case.data_graph)
        oracle_t0 = perf_counter()
        oracle_backend_name = oracle_reasoner
        oracle_result_members_by_target: Dict[URIRef, Set[Identifier]]
        oracle_status = "ok"
        oracle_error: Optional[str] = None
        if engine_mode == "stratified":
            assertion_pairs = sorted(
                (
                    (candidate_term, target_term)
                    for target_term in case.target_classes
                    for candidate_term in candidate_terms
                    if isinstance(candidate_term, URIRef)
                ),
                key=lambda item: (str(item[1]), str(item[0])),
            )
            entailment_result = run_owlapi_reasoner_assertion_entailment_checks(
                ontology_graph,
                assertion_pairs,
                backend_name=oracle_reasoner,
                reasoner_name=oracle_reasoner,
                owlapi_home=owlapi_home,
                timeout_seconds=timeout_seconds,
            )
            oracle_backend_name = entailment_result.backend
            oracle_elapsed_ms += entailment_result.elapsed_ms
            if entailment_result.status != "ok" or entailment_result.per_assertion_entailed is None:
                oracle_status = entailment_result.status
                oracle_error = entailment_result.error
            else:
                oracle_result_members_by_target = {
                    target_term: set() for target_term in case.target_classes
                }
                for idx, pair in enumerate(assertion_pairs):
                    if entailment_result.per_assertion_entailed.get(str(idx), False):
                        oracle_result_members_by_target[pair[1]].add(pair[0])
        else:
            query_graph, query_class_by_target = build_oracle_query_graph(
                ontology_graph,
                case.target_classes,
                mode=requested_query_mode,
            )
            merged_oracle_members = {
                target: set() for target in query_class_by_target
            }
            for target_term, query_class in query_class_by_target.items():
                single_result = run_owlapi_reasoner_queries(
                    query_graph=query_graph,
                    query_class_by_target={target_term: query_class},
                    candidate_terms=candidate_terms,
                    backend_name=oracle_reasoner,
                    reasoner_name=oracle_reasoner,
                    owlapi_home=owlapi_home,
                    timeout_seconds=timeout_seconds,
                )
                oracle_backend_name = single_result.backend
                if single_result.status != "ok":
                    oracle_status = single_result.status
                    oracle_error = single_result.error
                    break
                merged_oracle_members[target_term].update(
                    single_result.members_by_target.get(target_term, set())
                )
            oracle_elapsed_ms += (perf_counter() - oracle_t0) * 1000.0
            oracle_result_members_by_target = merged_oracle_members
        if oracle_status != "ok":
            if oracle_status == "timeout":
                oracle_timeout_cases += 1
            else:
                oracle_error_cases += 1
            if case_dir is not None:
                with open(os.path.join(case_dir, "oracle-error.json"), "w", encoding="utf-8") as handle:
                    json.dump(
                        {
                            "backend": oracle_backend_name,
                            "status": oracle_status,
                            "error": oracle_error,
                        },
                        handle,
                        indent=2,
                        sort_keys=True,
                    )
            continue
        oracle_completed_cases += 1

        asserted_pairs = _collect_asserted_target_pairs(case.data_graph, case.target_classes)
        engine_pairs = _member_pairs_without_asserted(
            engine_result.members_by_target,
            asserted_pairs,
            allowed_members=candidate_terms,
        )
        oracle_pairs = _member_pairs_without_asserted(
            oracle_result_members_by_target,
            asserted_pairs,
            allowed_members=candidate_terms,
        )
        query_true_positives = engine_pairs & oracle_pairs
        false_negatives = oracle_pairs - engine_pairs

        if engine_mode == "stratified":
            true_positives = query_true_positives
            false_positives = engine_pairs - oracle_pairs
        elif engine_mode == "admissibility":
            consistency_result = run_owlapi_reasoner_assertion_consistency_checks(
                ontology_graph,
                sorted(engine_pairs, key=lambda item: (str(item[1]), str(item[0]))),
                backend_name=oracle_reasoner,
                reasoner_name=oracle_reasoner,
                owlapi_home=owlapi_home,
                timeout_seconds=timeout_seconds,
                batch_mode=False,
            )
            oracle_elapsed_ms += consistency_result.elapsed_ms
            if consistency_result.status != "ok" or consistency_result.per_assertion_consistent is None:
                if consistency_result.status == "timeout":
                    oracle_timeout_cases += 1
                else:
                    oracle_error_cases += 1
                if case_dir is not None:
                    with open(os.path.join(case_dir, "oracle-consistency-error.json"), "w", encoding="utf-8") as handle:
                        json.dump(
                            {
                                "backend": consistency_result.backend,
                                "status": consistency_result.status,
                                "error": consistency_result.error,
                            },
                            handle,
                            indent=2,
                            sort_keys=True,
                        )
                continue
            sorted_engine_pairs = sorted(engine_pairs, key=lambda item: (str(item[1]), str(item[0])))
            consistent_pairs: Set[tuple[Identifier, URIRef]] = set()
            inconsistent_pairs: Set[tuple[Identifier, URIRef]] = set()
            for idx, pair in enumerate(sorted_engine_pairs):
                if consistency_result.per_assertion_consistent.get(str(idx), False):
                    consistent_pairs.add(pair)
                else:
                    inconsistent_pairs.add(pair)
            true_positives = consistent_pairs
            false_positives = inconsistent_pairs
        elif engine_mode == "filtered_admissibility":
            consistency_result = run_owlapi_reasoner_assertion_consistency_checks(
                ontology_graph,
                sorted(engine_pairs, key=lambda item: (str(item[1]), str(item[0]))),
                backend_name=oracle_reasoner,
                reasoner_name=oracle_reasoner,
                owlapi_home=owlapi_home,
                timeout_seconds=timeout_seconds,
                batch_mode=True,
            )
            oracle_elapsed_ms += consistency_result.elapsed_ms
            if consistency_result.status != "ok" or consistency_result.batch_consistent is None:
                if consistency_result.status == "timeout":
                    oracle_timeout_cases += 1
                else:
                    oracle_error_cases += 1
                if case_dir is not None:
                    with open(os.path.join(case_dir, "oracle-consistency-error.json"), "w", encoding="utf-8") as handle:
                        json.dump(
                            {
                                "backend": consistency_result.backend,
                                "status": consistency_result.status,
                                "error": consistency_result.error,
                            },
                            handle,
                            indent=2,
                            sort_keys=True,
                        )
                continue
            if consistency_result.batch_consistent:
                true_positives = set(engine_pairs)
                false_positives = set()
            else:
                true_positives = set()
                false_positives = set(engine_pairs)
        else:
            true_positives = query_true_positives
            false_positives = engine_pairs - oracle_pairs

        total_engine_pairs += len(engine_pairs)
        total_oracle_pairs += len(oracle_pairs)
        total_query_true_positives += len(query_true_positives)
        total_true_positives += len(true_positives)
        total_false_positives += len(false_positives)
        total_false_negatives += len(false_negatives)

        fp_examples_for_case: List[CoverageExample] = []
        fn_examples_for_case: List[CoverageExample] = []

        dataset_graph = (
            engine_result.dataset.ontology_graph
            if engine_result.dataset is not None and engine_result.dataset.ontology_graph is not None
            else ontology_graph
        )
        dataset_mapping = engine_result.dataset.mapping if engine_result.dataset is not None else None

        for target_class in case.target_classes:
            if dataset_mapping is None:
                continue
            bucket_key = _case_target_bucket_key(
                case=case,
                target_class=target_class,
                dataset_graph=dataset_graph,
                mapping=dataset_mapping,
                engine_mode=engine_mode,
                augment_property_domain_range=(
                    profile_options.augment_property_domain_range
                    if augment_property_domain_range is None
                    else augment_property_domain_range
                ) or False,
            )
            bucket = merged_bucket_stats.setdefault(bucket_key, CoverageBucketStats())

            engine_target_pairs = {
                pair for pair in engine_pairs
                if pair[1] == target_class
            }
            oracle_target_pairs = {
                pair for pair in oracle_pairs
                if pair[1] == target_class
            }
            query_tp_target_pairs = engine_target_pairs & oracle_target_pairs
            fn_target_pairs = oracle_target_pairs - engine_target_pairs
            if engine_mode == "stratified":
                tp_target_pairs = query_tp_target_pairs
                fp_target_pairs = engine_target_pairs - oracle_target_pairs
            elif engine_mode in {"admissibility", "filtered_admissibility"}:
                tp_target_pairs = {
                    pair for pair in true_positives
                    if pair[1] == target_class
                }
                fp_target_pairs = {
                    pair for pair in false_positives
                    if pair[1] == target_class
                }
            else:
                tp_target_pairs = query_tp_target_pairs
                fp_target_pairs = engine_target_pairs - oracle_target_pairs

            bucket.engine_pairs += len(engine_target_pairs)
            bucket.oracle_pairs += len(oracle_target_pairs)
            bucket.query_true_positives += len(query_tp_target_pairs)
            bucket.true_positives += len(tp_target_pairs)
            bucket.false_positives += len(fp_target_pairs)
            bucket.false_negatives += len(fn_target_pairs)

            for node_term, _target in sorted(fp_target_pairs, key=lambda item: (str(item[1]), str(item[0]))):
                example = CoverageExample(
                    seed=case.seed,
                    target_class=target_class,
                    node_term=node_term,
                    constructs=bucket_key,
                    kind="fp",
                    engine_mode=engine_mode,
                    profile=normalized_profile,
                )
                fp_examples_for_case.append(example)
                if len(bucket.fp_examples) < max_examples_per_bucket:
                    bucket.fp_examples.append(example)
            for node_term, _target in sorted(fn_target_pairs, key=lambda item: (str(item[1]), str(item[0]))):
                example = CoverageExample(
                    seed=case.seed,
                    target_class=target_class,
                    node_term=node_term,
                    constructs=bucket_key,
                    kind="fn",
                    engine_mode=engine_mode,
                    profile=normalized_profile,
                )
                fn_examples_for_case.append(example)
                if len(bucket.fn_examples) < max_examples_per_bucket:
                    bucket.fn_examples.append(example)

        if case_dir is not None and (fp_examples_for_case or fn_examples_for_case):
            _write_case_examples(
                case_dir=case_dir,
                fp_examples=fp_examples_for_case,
                fn_examples=fn_examples_for_case,
            )

    return CoverageSummary(
        requested_cases=num_cases,
        generated_cases=generated_cases,
        attempts=attempts,
        base_consistent_cases=base_consistent_cases,
        base_consistency_error_cases=base_consistency_error_cases,
        oracle_completed_cases=oracle_completed_cases,
        oracle_timeout_cases=oracle_timeout_cases,
        oracle_error_cases=oracle_error_cases,
        engine_mode=engine_mode,
        engine_profile=normalized_profile,
        oracle_backend=oracle_reasoner,
        timeout_seconds=timeout_seconds,
        total_engine_pairs=total_engine_pairs,
        total_oracle_pairs=total_oracle_pairs,
        total_query_true_positives=total_query_true_positives,
        total_true_positives=total_true_positives,
        total_false_positives=total_false_positives,
        total_false_negatives=total_false_negatives,
        generation_elapsed_ms=generation_elapsed_ms,
        engine_elapsed_ms=engine_elapsed_ms,
        oracle_elapsed_ms=oracle_elapsed_ms,
        base_consistency_check_elapsed_ms=base_consistency_check_elapsed_ms,
        bucket_stats=merged_bucket_stats,
        run_settings={
            "num_cases": num_cases,
            "max_attempts": max_attempts,
            "start_seed": start_seed,
            "threshold": threshold,
            "device": device,
            "engine_mode": engine_mode,
            "engine_profile": normalized_profile,
            "data_loader": data_loader,
            "oracle_reasoner": oracle_reasoner,
            "materialize_hierarchy": materialize_hierarchy,
            "augment_property_domain_range": augment_property_domain_range,
            "owlready2_reasoner": owlready2_reasoner,
            "timeout_seconds": timeout_seconds,
            "max_examples_per_bucket": max_examples_per_bucket,
            "save_cases": save_cases,
            "save_dir": save_dir,
            "generator_config": dict(config.__dict__),
        },
        loader_parity_checked_cases=loader_parity_checked_cases,
        loader_parity_mismatch_cases=loader_parity_mismatch_cases,
        loader_parity_member_differences=loader_parity_member_differences,
        fastkg_native_lowering_cases=fastkg_native_lowering_cases,
        fastkg_fallback_reasons=fastkg_fallback_reasons,
        save_root=run_save_root,
    )


def format_coverage_summary(summary: CoverageSummary) -> str:
    lines: List[str] = []
    lines.append("=== Coverage Harness ===")
    lines.append(f"Engine mode: {summary.engine_mode}")
    lines.append(f"Engine profile: {summary.engine_profile}")
    lines.append(f"Data loader: {summary.run_settings.get('data_loader', 'rdflib')}")
    lines.append(f"Oracle backend: {summary.oracle_backend}")
    lines.append(f"Oracle timeout: {summary.timeout_seconds:.1f} s")
    lines.append(f"Requested cases: {summary.requested_cases}")
    lines.append(f"Generated base-consistent cases: {summary.generated_cases}")
    lines.append(f"Generation attempts: {summary.attempts}")
    lines.append(f"Base consistency checker errors: {summary.base_consistency_error_cases}")
    lines.append(f"Oracle-completed cases: {summary.oracle_completed_cases}")
    lines.append(f"Oracle timeouts: {summary.oracle_timeout_cases}")
    lines.append(f"Oracle errors: {summary.oracle_error_cases}")
    if summary.loader_parity_checked_cases:
        lines.append(
            "Loader parity: "
            f"checked={summary.loader_parity_checked_cases}, "
            f"mismatch_cases={summary.loader_parity_mismatch_cases}, "
            f"member_differences={summary.loader_parity_member_differences}"
        )
    if summary.run_settings.get("data_loader") in {"fastkg", "both"}:
        lines.append(
            "fastkg native ABox lowering: "
            f"{summary.fastkg_native_lowering_cases}/{summary.generated_cases} cases"
        )
        reasons = ", ".join(
            f"{reason} ({count})" for reason, count in sorted(summary.fastkg_fallback_reasons.items())
        )
        lines.append(f"fastkg fallback reasons: {reasons or 'none'}")
    lines.append(f"Engine novel pairs: {summary.total_engine_pairs}")
    lines.append(f"Oracle novel pairs: {summary.total_oracle_pairs}")
    if summary.engine_mode == "stratified":
        lines.append(f"True positives: {summary.total_true_positives}")
        lines.append(f"False positives: {summary.total_false_positives}")
        lines.append(f"False negatives: {summary.total_false_negatives}")
        lines.append(
            f"Precision: {_safe_div(summary.total_true_positives, summary.total_true_positives + summary.total_false_positives):.4f}"
        )
        lines.append(
            f"Recall: {_safe_div(summary.total_true_positives, summary.total_true_positives + summary.total_false_negatives):.4f}"
        )
        lines.append(
            f"False-positive rate over engine claims: {_safe_div(summary.total_false_positives, summary.total_engine_pairs):.4f}"
        )
    else:
        lines.append(f"Consistency-verified claims: {summary.total_true_positives}")
        lines.append(f"Inconsistent claims: {summary.total_false_positives}")
        lines.append(f"Aux query true positives: {summary.total_query_true_positives}")
        lines.append(f"Aux query false negatives: {summary.total_false_negatives}")
        lines.append(
            f"Consistency precision: {_safe_div(summary.total_true_positives, summary.total_true_positives + summary.total_false_positives):.4f}"
        )
        lines.append(
            f"Aux query recall: {_safe_div(summary.total_query_true_positives, summary.total_query_true_positives + summary.total_false_negatives):.4f}"
        )
        lines.append(
            f"Inconsistent-claim rate over engine claims: {_safe_div(summary.total_false_positives, summary.total_engine_pairs):.4f}"
        )
    if summary.save_root:
        lines.append(f"Saved cases: {summary.save_root}")
    lines.append("")
    lines.append("Stage timings:")
    lines.append(f"  - Random case generation: {summary.generation_elapsed_ms:.3f} ms")
    lines.append(f"  - Base consistency filtering: {summary.base_consistency_check_elapsed_ms:.3f} ms")
    lines.append(f"  - Engine runs: {summary.engine_elapsed_ms:.3f} ms")
    lines.append(f"  - {summary.oracle_backend} runs: {summary.oracle_elapsed_ms:.3f} ms")
    lines.append("")
    lines.append("Coverage buckets by construct set:")
    exercised_buckets = {
        bucket_key: bucket
        for bucket_key, bucket in summary.bucket_stats.items()
        if bucket.engine_pairs > 0 or bucket.oracle_pairs > 0
    }
    if not exercised_buckets:
        lines.append("  (no exercised buckets)")
        return "\n".join(lines)

    ordered_buckets = sorted(
        exercised_buckets.items(),
        key=lambda item: (-item[1].false_positives, -item[1].false_negatives, -item[1].oracle_pairs, item[0]),
    )
    for bucket_key, bucket in ordered_buckets:
        if summary.engine_mode == "stratified":
            precision = _safe_div(bucket.true_positives, bucket.true_positives + bucket.false_positives)
            recall = _safe_div(bucket.true_positives, bucket.true_positives + bucket.false_negatives)
            lines.append(
                f"  - [{_format_bucket_key(bucket_key)}] "
                f"engine={bucket.engine_pairs}, oracle={bucket.oracle_pairs}, "
                f"tp={bucket.true_positives}, fp={bucket.false_positives}, fn={bucket.false_negatives}, "
                f"precision={precision:.3f}, recall={recall:.3f}"
            )
        else:
            consistency_precision = _safe_div(bucket.true_positives, bucket.true_positives + bucket.false_positives)
            query_recall = _safe_div(bucket.query_true_positives, bucket.query_true_positives + bucket.false_negatives)
            lines.append(
                f"  - [{_format_bucket_key(bucket_key)}] "
                f"engine={bucket.engine_pairs}, oracle={bucket.oracle_pairs}, "
                f"verified={bucket.true_positives}, inconsistent={bucket.false_positives}, "
                f"query_tp={bucket.query_true_positives}, query_fn={bucket.false_negatives}, "
                f"consistency_precision={consistency_precision:.3f}, aux_query_recall={query_recall:.3f}"
            )
        for example in bucket.fp_examples:
            lines.append(
                f"      fp example: seed={example.seed}, node={_render_term(example.node_term)}, "
                f"target={_render_term(example.target_class)}"
            )
        for example in bucket.fn_examples:
            lines.append(
                f"      fn example: seed={example.seed}, node={_render_term(example.node_term)}, "
                f"target={_render_term(example.target_class)}"
            )
    return "\n".join(lines)


def _write_run_summary(summary: CoverageSummary) -> None:
    if not summary.save_root:
        return
    payload = {
        "requested_cases": summary.requested_cases,
        "generated_cases": summary.generated_cases,
        "attempts": summary.attempts,
        "base_consistent_cases": summary.base_consistent_cases,
        "base_consistency_error_cases": summary.base_consistency_error_cases,
        "oracle_completed_cases": summary.oracle_completed_cases,
        "oracle_timeout_cases": summary.oracle_timeout_cases,
        "oracle_error_cases": summary.oracle_error_cases,
        "engine_mode": summary.engine_mode,
        "engine_profile": summary.engine_profile,
        "oracle_backend": summary.oracle_backend,
        "timeout_seconds": summary.timeout_seconds,
        "totals": {
            "engine_pairs": summary.total_engine_pairs,
            "oracle_pairs": summary.total_oracle_pairs,
            "query_true_positives": summary.total_query_true_positives,
            "true_positives": summary.total_true_positives,
            "false_positives": summary.total_false_positives,
            "false_negatives": summary.total_false_negatives,
            "consistency_precision": _safe_div(summary.total_true_positives, summary.total_true_positives + summary.total_false_positives),
            "aux_query_recall": _safe_div(summary.total_query_true_positives, summary.total_query_true_positives + summary.total_false_negatives),
            "false_positive_rate_over_engine_claims": _safe_div(summary.total_false_positives, summary.total_engine_pairs),
        },
        "timings_ms": {
            "generation": summary.generation_elapsed_ms,
            "base_consistency_check": summary.base_consistency_check_elapsed_ms,
            "engine": summary.engine_elapsed_ms,
            "oracle": summary.oracle_elapsed_ms,
        },
        "run_settings": summary.run_settings,
        "loader_diagnostics": {
            "parity_checked_cases": summary.loader_parity_checked_cases,
            "parity_mismatch_cases": summary.loader_parity_mismatch_cases,
            "parity_member_differences": summary.loader_parity_member_differences,
            "fastkg_native_lowering_cases": summary.fastkg_native_lowering_cases,
            "fastkg_fallback_reasons": summary.fastkg_fallback_reasons,
        },
        "buckets": {
            _format_bucket_key(bucket_key): {
                "engine_pairs": bucket.engine_pairs,
                "oracle_pairs": bucket.oracle_pairs,
                "query_true_positives": bucket.query_true_positives,
                "true_positives": bucket.true_positives,
                "false_positives": bucket.false_positives,
                "false_negatives": bucket.false_negatives,
                "consistency_precision": _safe_div(bucket.true_positives, bucket.true_positives + bucket.false_positives),
                "aux_query_recall": _safe_div(bucket.query_true_positives, bucket.query_true_positives + bucket.false_negatives),
                "false_positive_examples": [
                    {
                        "seed": example.seed,
                        "target_class": str(example.target_class),
                        "node_term": _render_term(example.node_term),
                        "constructs": list(example.constructs),
                    }
                    for example in bucket.fp_examples
                ],
                "false_negative_examples": [
                    {
                        "seed": example.seed,
                        "target_class": str(example.target_class),
                        "node_term": _render_term(example.node_term),
                        "constructs": list(example.constructs),
                    }
                    for example in bucket.fn_examples
                ],
            }
            for bucket_key, bucket in summary.bucket_stats.items()
        },
    }
    with open(os.path.join(summary.save_root, "run-summary.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    with open(os.path.join(summary.save_root, "run-summary.txt"), "w", encoding="utf-8") as handle:
        handle.write(format_coverage_summary(summary))


def print_coverage_summary(summary: CoverageSummary) -> None:
    print(format_coverage_summary(summary))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate small random OWL-like cases and compare engine outputs "
            "against a selectable OWLAPI reasoner on novel (node, target) pairs."
        )
    )
    parser.add_argument("--num-cases", type=int, default=10)
    parser.add_argument("--max-attempts", type=int, default=50)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--num-primitive-classes", type=int, default=5)
    parser.add_argument("--num-target-classes", type=int, default=4)
    parser.add_argument("--num-properties", type=int, default=3)
    parser.add_argument("--num-datatype-properties", type=int, default=2)
    parser.add_argument("--num-individuals", type=int, default=8)
    parser.add_argument("--min-axioms-per-target", type=int, default=1)
    parser.add_argument("--max-axioms-per-target", type=int, default=3)
    parser.add_argument("--type-probability", type=float, default=0.35)
    parser.add_argument("--edge-probability", type=float, default=0.18)
    parser.add_argument("--datatype-edge-probability", type=float, default=0.35)
    parser.add_argument("--disjoint-pair-probability", type=float, default=0.10)
    parser.add_argument("--domain-range-axiom-probability", type=float, default=0.35)
    parser.add_argument(
        "--target-witness-probability",
        type=float,
        default=0.35,
        help=(
            "Probability of adding a witnessable equivalent-class style target definition "
            "plus matching data, so coverage runs produce nontrivial positive target memberships."
        ),
    )
    parser.add_argument(
        "--signed-class-assertion-probability",
        type=float,
        default=0.35,
        help="Chance that an eligible target receives a consistency-safe signed complement witness.",
    )
    parser.add_argument(
        "--constructs",
        nargs="+",
        choices=[
            "subclass",
            "intersection",
            "union",
            "exists",
            "forall",
            "datatype",
            "has-value",
            "data-oneof",
            "nominal",
            "has-self",
            "reflexive",
            "geq-cardinality",
            "functional-data-property",
            "negative-object-property",
            "negative-data-property",
            "has-key",
            "signed-class-assertion",
            "complement",
            "ALC",
            "ALCN",
            "all",
            "disjoint",
            "domain",
            "range",
            "OWL-EL",
            "OWL_EL",
            "EL++",
        ],
        default=["OWL-EL"],
        help="Construct names and/or profile names to include in random generation.",
    )
    parser.add_argument("--engine-mode", choices=["stratified", "admissibility", "filtered_admissibility"], default="stratified")
    parser.add_argument("--engine-profile", default=DEFAULT_ENGINE_PROFILE)
    parser.add_argument(
        "--data-loader",
        choices=("rdflib", "fastkg", "both"),
        default="rdflib",
        help="Generated-case parser route; `both` checks fastkg member parity before oracle coverage.",
    )
    parser.add_argument("--threshold", type=float, default=0.999)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--timeout-seconds", type=float, default=30.0)
    parser.add_argument("--max-examples-per-bucket", type=int, default=3)
    parser.add_argument("--owlapi-home", default=str(DEFAULT_OWLAPI_HOME))
    parser.add_argument(
        "--oracle-reasoner",
        choices=["openllet", "hermit"],
        default="openllet",
        help="Direct OWLAPI oracle used for realization and consistency checks.",
    )
    parser.add_argument("--owlready2-reasoner", choices=["hermit", "pellet"], default="hermit")
    parser.add_argument("--no-save-cases", action="store_true")
    parser.add_argument(
        "--save-dir",
        default=os.path.join("data", "runs", "coverage-harness"),
        help="Directory under which successful harness runs are persisted.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = FragmentGeneratorConfig(
        num_primitive_classes=args.num_primitive_classes,
        num_target_classes=args.num_target_classes,
        num_properties=args.num_properties,
        num_datatype_properties=args.num_datatype_properties,
        num_individuals=args.num_individuals,
        min_axioms_per_target=args.min_axioms_per_target,
        max_axioms_per_target=args.max_axioms_per_target,
        type_probability=args.type_probability,
        edge_probability=args.edge_probability,
        datatype_edge_probability=args.datatype_edge_probability,
        disjoint_pair_probability=args.disjoint_pair_probability,
        domain_range_axiom_probability=args.domain_range_axiom_probability,
        target_witness_probability=args.target_witness_probability,
        signed_class_assertion_probability=args.signed_class_assertion_probability,
        allowed_constructs=expand_construct_specs(tuple(args.constructs)),
    )
    summary = run_coverage_harness(
        num_cases=args.num_cases,
        max_attempts=args.max_attempts,
        start_seed=args.start_seed,
        config=config,
        engine_mode=args.engine_mode,
        engine_profile=args.engine_profile,
        data_loader=args.data_loader,
        threshold=args.threshold,
        device=args.device,
        owlready2_reasoner=args.owlready2_reasoner,
        oracle_reasoner=args.oracle_reasoner,
        timeout_seconds=args.timeout_seconds,
        max_examples_per_bucket=args.max_examples_per_bucket,
        owlapi_home=args.owlapi_home,
        save_cases=not args.no_save_cases,
        save_dir=args.save_dir,
    )
    _write_run_summary(summary)
    print_coverage_summary(summary)


if __name__ == "__main__":
    main()
