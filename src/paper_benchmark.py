from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Callable, Dict, List, Optional, Sequence, Set

import torch
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS
from rdflib.term import Identifier

from .oracle_compare import (
    DEFAULT_OWLAPI_HOME,
    _build_engine_stage_summary,
    _format_elapsed_seconds,
    apply_engine_profile,
    build_oracle_query_graph,
    describe_rdflib_graph_load_source,
    format_engine_timing_breakdown,
    normalize_engine_profile_name,
    resolve_super_dag_mode,
    resolve_target_classes,
    run_elk_queries,
    run_engine_queries,
    run_konclude_assertion_confirmations,
    run_konclude_realization_queries,
    run_owlapi_reasoner_queries,
    resolve_konclude_command,
    validate_elk_backend,
    validate_owlapi_reasoner_backend,
)
from .ontology_parse import (
    aggregate_rdflib_graphs,
    attach_fastkg_native_store_if_available,
    collect_named_class_terms,
    load_data_graph,
    load_rdflib_graph,
)


DEFAULT_ENGINE_PROFILES = ("gpu-el-lite", "gpu-el", "gpu-el-full")
# GPU-DL is intentionally absent from the default paper sweep: its broader
# fragment has different coverage/performance goals.  It remains selectable
# for an explicit benchmark run.
SELECTABLE_ENGINE_PROFILES = (*DEFAULT_ENGINE_PROFILES, "gpu-dl")
DEFAULT_ENGINE_DEVICES = ("cpu", "cuda")
DEFAULT_ENGINE_MODES = ("stratified", "admissibility", "filtered_admissibility")
DEFAULT_TARGET_SPECS = ("all-defined-classes",)


def _dedupe_in_order(values: Sequence[str]) -> List[str]:
    seen: Set[str] = set()
    ordered: List[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


@dataclass(frozen=True)
class PlannedRun:
    run_index: int
    dataset_index: int
    dataset_path: str
    kind: str  # engine|reasoner
    label: str
    profile: Optional[str] = None
    device: Optional[str] = None
    engine_mode: Optional[str] = None
    reasoner: Optional[str] = None


@dataclass(frozen=True)
class DatasetSpec:
    """One benchmarkable schema/ABox pair.

    OWL2Bench uses a shared schema across many data files, while converted ORE
    inputs carry one schema beside each ABox.  Keeping that association here
    lets the rest of the benchmark runner retain its existing run/oracle
    orchestration.
    """

    name: str
    schema_paths: tuple[str, ...]
    data_path: str
    metadata: dict[str, object] | None = None


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _render_elapsed(total_seconds: float) -> str:
    total_seconds = max(0.0, total_seconds)
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _progress(start_t0: float, message: str) -> None:
    print(f"[{_render_elapsed(perf_counter() - start_t0)}] {message}", flush=True)


def _dataset_name(path_text: str) -> str:
    return Path(path_text).stem


def _load_dataset_manifest(path_text: str) -> list[DatasetSpec]:
    """Read the manifest emitted by :mod:`src.ore2015_prepare`."""
    manifest_path = Path(path_text)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Dataset manifest must contain a JSON list: {manifest_path}")
    specs: list[DatasetSpec] = []
    for index, item in enumerate(payload, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset manifest entry {index} is not an object.")
        schema_value, data_value = item.get("schema"), item.get("data")
        if not isinstance(schema_value, str) or not isinstance(data_value, str):
            raise ValueError(f"Dataset manifest entry {index} requires string 'schema' and 'data' fields.")
        # Preparation may have happened on Windows while benchmarking runs on
        # Linux.  Manifests intentionally contain repository-relative paths,
        # so normalize their separator spelling at the boundary instead of
        # requiring a second conversion pass on the target machine.
        schema_path = Path(schema_value.replace("\\", "/"))
        data_path = Path(data_value.replace("\\", "/"))
        if not schema_path.is_file() or not data_path.is_file():
            raise FileNotFoundError(
                f"Dataset manifest entry {index} refers to missing schema/data files: "
                f"{schema_path}, {data_path}"
            )
        source = item.get("source")
        name = Path(str(source)).stem if isinstance(source, str) and source else data_path.parent.name
        metadata = {key: value for key, value in item.items() if key not in {"schema", "data", "source"}}
        if source is not None:
            metadata["source"] = source
        specs.append(DatasetSpec(name=name, schema_paths=(str(schema_path),), data_path=str(data_path), metadata=metadata))
    if not specs:
        raise ValueError(f"Dataset manifest contains no entries: {manifest_path}")
    return specs


def _collect_candidate_terms(data_graph: Graph) -> Set[Identifier]:
    candidates: Set[Identifier] = set()
    for subj, _pred, obj in data_graph:
        if not isinstance(subj, Literal):
            candidates.add(subj)
        if not isinstance(obj, Literal):
            candidates.add(obj)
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


def _count_new_type_pairs(
    members_by_target: Dict[URIRef, Set[Identifier]],
    asserted_pairs: Set[tuple[Identifier, URIRef]],
) -> int:
    total = 0
    for target_term, members in members_by_target.items():
        for member in members:
            if (member, target_term) not in asserted_pairs:
                total += 1
    return total


def _new_type_pairs(
    members_by_target: Dict[URIRef, Set[Identifier]],
    asserted_pairs: Set[tuple[Identifier, URIRef]],
) -> Set[tuple[Identifier, URIRef]]:
    """Return non-asserted named-instance type facts for the selected targets."""
    return {
        (member, target_term)
        for target_term, members in members_by_target.items()
        for member in members
        if (member, target_term) not in asserted_pairs
    }


def _select_konclude_confirmation_pairs(
    assertion_pairs: Set[tuple[Identifier, URIRef]],
    *,
    limit: int,
    sampling_key: str,
) -> tuple[List[tuple[Identifier, URIRef]], int, int]:
    """Choose a deterministic, target-balanced confirmation sample.

    A non-positive limit retains every eligible pair.  Otherwise, selection is
    round-robin over target classes: the first pass takes one representative
    instance per class before any target gets a second check.  This makes a
    bounded Konclude run informative about coverage breadth rather than merely
    favoring whichever target URI sorts first.  Candidate order inside each
    target is a stable SHA-256 permutation derived from the dataset key and
    target URI, rather than lexical URI order.
    """
    by_target: Dict[URIRef, List[Identifier]] = {}
    for node_term, target_term in assertion_pairs:
        if isinstance(node_term, URIRef):
            by_target.setdefault(target_term, []).append(node_term)
    for target, members in by_target.items():
        members.sort(
            key=lambda member: (
                hashlib.sha256(
                    f"{sampling_key}\0{target}\0{member}".encode("utf-8")
                ).digest(),
                str(member),
            )
        )

    total_candidates = sum(len(members) for members in by_target.values())
    target_order = sorted(by_target, key=str)
    if limit <= 0 or limit >= total_candidates:
        return (
            [(member, target) for target in target_order for member in by_target[target]],
            total_candidates,
            len(target_order),
        )

    selected: List[tuple[Identifier, URIRef]] = []
    offsets = {target: 0 for target in target_order}
    while len(selected) < limit:
        made_progress = False
        for target in target_order:
            offset = offsets[target]
            members = by_target[target]
            if offset >= len(members):
                continue
            selected.append((members[offset], target))
            offsets[target] = offset + 1
            made_progress = True
            if len(selected) >= limit:
                break
        if not made_progress:
            break
    return selected, total_candidates, len(target_order)


def _count_property_terms(schema_graph: Graph) -> int:
    property_types = {
        RDF.Property,
        OWL.ObjectProperty,
        OWL.DatatypeProperty,
        OWL.AnnotationProperty,
        OWL.FunctionalProperty,
        OWL.TransitiveProperty,
        OWL.SymmetricProperty,
        OWL.AsymmetricProperty,
        OWL.InverseFunctionalProperty,
        OWL.ReflexiveProperty,
        OWL.IrreflexiveProperty,
    }
    props: Set[URIRef] = set()
    for subj, _pred, obj in schema_graph.triples((None, RDF.type, None)):
        if isinstance(subj, URIRef) and obj in property_types:
            props.add(subj)
    for subj, _pred, _obj in schema_graph.triples((None, RDFS.subPropertyOf, None)):
        if isinstance(subj, URIRef):
            props.add(subj)
    return len(props)


def _count_abox_individuals(data_graph: Graph) -> int:
    return len(_collect_candidate_terms(data_graph))


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")


def _append_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # A benchmark can be resumed after the harness gains a new measurement
    # column.  Rewrite the small append-only result table once in that case so
    # the new values are retained rather than silently ignored by DictWriter.
    existing_rows: List[dict] = []
    fieldnames = list(row.keys())
    path_existed = path.exists()
    if path_existed:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            existing_rows = list(reader)
            existing_fields = reader.fieldnames or []
        fieldnames = list(dict.fromkeys([*existing_fields, *fieldnames]))
        if set(row) - set(existing_fields):
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(existing_rows)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not path_existed:
            writer.writeheader()
        writer.writerow(row)


def _physical_memory_bytes() -> Optional[int]:
    """Return installed physical RAM without adding a benchmark dependency."""
    try:
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        page_size = os.sysconf("SC_PAGE_SIZE")
        page_count = os.sysconf("SC_PHYS_PAGES")
        return int(page_size * page_count)
    except (AttributeError, OSError, ValueError):
        return None


def _system_metadata() -> dict:
    """Capture a reproducible host/runtime fingerprint for timing rows."""
    cuda_available = bool(torch.cuda.is_available())
    gpu_name: Optional[str] = None
    gpu_memory: Optional[int] = None
    gpu_capability: Optional[str] = None
    if cuda_available:
        try:
            properties = torch.cuda.get_device_properties(0)
            gpu_name = properties.name
            gpu_memory = int(properties.total_memory)
            gpu_capability = f"{properties.major}.{properties.minor}"
        except Exception:
            # A CUDA runtime can be visible while device interrogation is
            # unavailable (for example, container permission restrictions).
            pass
    return {
        "system_os": platform.system(),
        "system_os_release": platform.release(),
        "system_machine": platform.machine(),
        "system_cpu_model": platform.processor() or None,
        "system_cpu_logical_cores": os.cpu_count(),
        "system_ram_bytes": _physical_memory_bytes(),
        "system_python_version": platform.python_version(),
        "system_torch_version": torch.__version__,
        "system_torch_cuda_version": torch.version.cuda,
        "system_cuda_available": cuda_available,
        "system_gpu_name": gpu_name,
        "system_gpu_total_memory_bytes": gpu_memory,
        "system_gpu_compute_capability": gpu_capability,
    }


def _safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _serialize_profile_summary(engine_result) -> dict:
    from .oracle_compare import _build_engine_profile_tree

    engine_result.profile_tree, engine_result.profile_summary = _build_engine_profile_tree(engine_result)
    stage_pairs = _build_engine_stage_summary(
        engine_result.profile_tree,
        engine_result,
    )
    stage_map = {label: elapsed_ms for label, elapsed_ms in stage_pairs}
    category_totals = (
        engine_result.profile_summary.category_totals_ms
        if engine_result.profile_summary is not None
        else {}
    )
    return {
        "graph_lowering_ms": stage_map.get("graph lowering", 0.0),
        "identity_normalization_ms": stage_map.get("identity normalization", 0.0),
        "engine_preprocessing_ms": stage_map.get("engine preprocessing", 0.0),
        "engine_iterations_ms": stage_map.get("engine iterations", 0.0),
        "engine_postprocessing_ms": stage_map.get("engine post-processing / reporting", 0.0),
        "tbox_cacheable_ms": float(category_totals.get("tbox_cacheable", 0.0)),
    }


def _serialize_engine_specifics(engine_result) -> dict:
    dag_stats = engine_result.dag_stats_by_target or {}
    total_dag_nodes = sum(stat.num_nodes for stat in dag_stats.values())
    total_dag_edges = sum(stat.num_edges for stat in dag_stats.values())
    max_dag_layers = max((stat.num_layers for stat in dag_stats.values()), default=0)
    dataset = engine_result.dataset
    kgraph = dataset.kg if dataset is not None else None
    score_rows = kgraph.num_nodes if kgraph is not None else None
    # ``eval_dag_score_matrix`` uses float32 [node, DAG-node] work matrices.
    # Super-DAG merging can structurally share nodes, so these are deliberately
    # conservative upper bounds derived from the per-target DAG statistics.
    max_score_columns_upper = max((stat.num_nodes for stat in dag_stats.values()), default=0)
    super_dag_max_columns_upper = max_score_columns_upper
    if engine_result.super_dag_plan is not None:
        super_dag_max_columns_upper = max(
            (
                sum(dag_stats[target].num_nodes for target in group.target_order if target in dag_stats)
                for group in engine_result.super_dag_plan.groups
            ),
            default=super_dag_max_columns_upper,
        )
    score_matrix_max_bytes_upper = (
        score_rows * super_dag_max_columns_upper * 4
        if score_rows is not None
        else None
    )
    return {
        "iterations": engine_result.materialization_iterations,
        "process_memory_peak_bytes": engine_result.process_memory_peak_bytes,
        "kgraph_host_bytes": engine_result.kgraph_host_bytes,
        "compiled_dag_estimated_bytes": engine_result.compiled_dag_estimated_bytes,
        "kgraph_num_nodes": kgraph.num_nodes if kgraph is not None else None,
        "kgraph_num_classes": int(kgraph.node_types.shape[1]) if kgraph is not None else None,
        "kgraph_num_edges": sum(int(neighbors.numel()) for neighbors in kgraph.neighbors_p) if kgraph is not None else None,
        "dag_score_matrix_rows": score_rows,
        "dag_score_matrix_max_columns_upper": super_dag_max_columns_upper,
        "dag_score_matrix_max_bytes_upper": score_matrix_max_bytes_upper,
        "cuda_start_allocated_bytes": engine_result.cuda_start_allocated_bytes,
        "cuda_start_reserved_bytes": engine_result.cuda_start_reserved_bytes,
        "cuda_peak_allocated_bytes": engine_result.cuda_peak_allocated_bytes,
        "cuda_peak_reserved_bytes": engine_result.cuda_peak_reserved_bytes,
        "dag_target_count": len(dag_stats),
        "dag_total_nodes": total_dag_nodes,
        "dag_total_edges": total_dag_edges,
        "dag_max_layers": max_dag_layers,
        "timing_groups_ms": {
            "ontology_merge": engine_result.ontology_merge_elapsed_ms,
            "schema_cache": engine_result.schema_cache_elapsed_ms,
            "preprocessing_plan": engine_result.preprocessing_plan_elapsed_ms,
            "sufficient_rule_extraction": engine_result.sufficient_rule_extraction_elapsed_ms,
            "sufficient_rule_index": engine_result.sufficient_rule_index_elapsed_ms,
            "dependency_closure": engine_result.dependency_closure_elapsed_ms,
            "sameas_state_init": engine_result.sameas_state_init_elapsed_ms,
            "dataset_build": engine_result.dataset_build_elapsed_ms,
            "data_copy": engine_result.data_copy_elapsed_ms,
            "hierarchy": engine_result.hierarchy_elapsed_ms,
            "atomic_domain_range": engine_result.atomic_domain_range_elapsed_ms,
            "horn_safe_domain_range": engine_result.horn_safe_domain_range_elapsed_ms,
            "sameas": engine_result.sameas_elapsed_ms,
            "reflexive": engine_result.reflexive_elapsed_ms,
            "target_roles": engine_result.target_role_elapsed_ms,
            "kgraph_build": engine_result.kgraph_build_elapsed_ms,
            "mapping_vocab_collect": engine_result.mapping_vocab_collect_elapsed_ms,
            "mapping_graph_scan": engine_result.mapping_graph_scan_elapsed_ms,
            "mapping_sort": engine_result.mapping_sort_elapsed_ms,
            "mapping_index": engine_result.mapping_index_elapsed_ms,
            "kgraph_edge_buckets": engine_result.kgraph_edge_bucket_elapsed_ms,
            "kgraph_negative_helpers": engine_result.kgraph_negative_helper_elapsed_ms,
            "kgraph_literal_features": engine_result.kgraph_literal_feature_elapsed_ms,
            "kgraph_adjacency": engine_result.kgraph_adjacency_elapsed_ms,
            "reasoner_setup": engine_result.stratified_positive_reasoner_setup_elapsed_ms,
            "dag_compile": engine_result.dag_compile_elapsed_ms,
            "dag_eval": engine_result.dag_eval_elapsed_ms,
            "assertion_update": engine_result.stratified_positive_assertion_update_elapsed_ms,
            "negative_blocker": engine_result.stratified_negative_blocker_elapsed_ms,
            "assignment_status": engine_result.stratified_assignment_status_elapsed_ms,
            "conflict_policy": engine_result.stratified_conflict_policy_elapsed_ms,
            "reporting_compile": engine_result.stratified_reporting_compile_elapsed_ms,
            "result_projection": engine_result.result_projection_elapsed_ms,
        },
        "dag_stats_by_target": {
            str(target): {
                "nodes": stat.num_nodes,
                "edges": stat.num_edges,
                "layers": stat.num_layers,
                "leaves": stat.num_leaves,
                "max_layer_width": stat.max_layer_width,
                "avg_layer_width": stat.avg_layer_width,
                "max_fan_in": stat.max_fan_in,
                "max_fan_out": stat.max_fan_out,
            }
            for target, stat in dag_stats.items()
        },
    }


def _build_benchmark_id(
    *,
    schema_paths: Sequence[str],
    dataset_paths: Sequence[str],
    dataset_specs: Sequence[DatasetSpec] | None,
    k: int,
    reasoners: Sequence[str],
    profiles: Sequence[str],
    devices: Sequence[str],
    engine_modes: Sequence[str],
    oracles: Sequence[str],
    timeout_seconds: float,
    start_index: int,
) -> str:
    payload = {
        "schema_paths": list(schema_paths),
        "dataset_paths": list(dataset_paths),
        "dataset_specs": (
            [
                {"name": spec.name, "schema_paths": list(spec.schema_paths), "data_path": spec.data_path}
                for spec in dataset_specs
            ]
            if dataset_specs is not None else None
        ),
        "k": k,
        "reasoners": list(reasoners),
        "profiles": list(profiles),
        "devices": list(devices),
        "engine_modes": list(engine_modes),
        "oracles": list(oracles),
        "timeout_seconds": timeout_seconds,
        "start_index": start_index,
        "default_target_specs": list(DEFAULT_TARGET_SPECS),
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:10]
    return f"{_now_stamp()}-{digest}"


def _plan_runs(
    dataset_specs: Sequence[DatasetSpec],
    reasoners: Sequence[str],
    profiles: Sequence[str],
    devices: Sequence[str],
    engine_modes: Sequence[str],
) -> List[PlannedRun]:
    runs: List[PlannedRun] = []
    run_index = 1
    for dataset_index, spec in enumerate(dataset_specs, start=1):
        dataset_path, dataset_name = spec.data_path, spec.name
        for profile in profiles:
            for device in devices:
                for engine_mode in engine_modes:
                    runs.append(
                        PlannedRun(
                            run_index=run_index,
                            dataset_index=dataset_index,
                            dataset_path=dataset_path,
                            kind="engine",
                            label=f"{dataset_name} | {profile} | {device} | {engine_mode}",
                            profile=profile,
                            device=device,
                            engine_mode=engine_mode,
                        )
                    )
                    run_index += 1
        for reasoner in reasoners:
            runs.append(
                PlannedRun(
                    run_index=run_index,
                    dataset_index=dataset_index,
                    dataset_path=dataset_path,
                    kind="reasoner",
                    label=f"{dataset_name} | {reasoner}",
                    reasoner=reasoner,
                    device="cpu",
                )
            )
            run_index += 1
    return runs


def _run_engine_attempt(
    *,
    schema_graph: Graph,
    data_graph: Graph,
    target_terms: Sequence[URIRef],
    profile: str,
    device: str,
    engine_mode: str,
) -> dict:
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
    super_dag = resolve_super_dag_mode("auto", profile)
    effective_include_literals = resolved_profile == "gpu-dl"
    engine_result = run_engine_queries(
        schema_graph=schema_graph,
        data_graph=data_graph,
        target_classes=target_terms,
        device=device,
        threshold=0.999,
        include_literals=effective_include_literals,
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
        engine_mode=engine_mode,
        conflict_policy="suppress_derived_keep_asserted",
        enable_negative_verification=profile_options.enable_negative_verification,
        enable_negative_materialization=profile_options.enable_negative_materialization,
        enable_super_dag=(super_dag == "on"),
    )
    if engine_result.profile_tree is None or engine_result.profile_summary is None:
        from .oracle_compare import _build_engine_profile_tree

        engine_result.profile_tree, engine_result.profile_summary = _build_engine_profile_tree(engine_result)
    return {
        "engine_result": engine_result,
        "stage_summary": _serialize_profile_summary(engine_result),
        "engine_specifics": _serialize_engine_specifics(engine_result),
        "timing_breakdown": format_engine_timing_breakdown(engine_result, verbose=False),
    }


def _run_reasoner_attempt(
    *,
    backend: str,
    query_graph: Graph,
    query_class_by_target: Dict[URIRef, URIRef],
    candidate_terms: Set[Identifier],
    timeout_seconds: float,
    owlapi_home: Optional[str],
    elk_classpath: Optional[str],
    elk_jar: Optional[str],
    java_command: str,
    javac_command: str,
) -> object:
    if backend == "elk":
        return run_elk_queries(
            query_graph=query_graph,
            query_class_by_target=query_class_by_target,
            candidate_terms=candidate_terms,
            elk_classpath=elk_classpath,
            elk_jar=elk_jar,
            owlapi_home=owlapi_home,
            java_command=java_command,
            javac_command=javac_command,
            timeout_seconds=timeout_seconds,
        )
    if backend == "openllet":
        return run_owlapi_reasoner_queries(
            query_graph=query_graph,
            query_class_by_target=query_class_by_target,
            candidate_terms=candidate_terms,
            backend_name="openllet",
            reasoner_name="openllet",
            owlapi_home=owlapi_home,
            java_command=java_command,
            javac_command=javac_command,
            timeout_seconds=timeout_seconds,
        )
    if backend == "hermit":
        return run_owlapi_reasoner_queries(
            query_graph=query_graph,
            query_class_by_target=query_class_by_target,
            candidate_terms=candidate_terms,
            backend_name="hermit",
            reasoner_name="hermit",
            owlapi_home=owlapi_home,
            java_command=java_command,
            javac_command=javac_command,
            timeout_seconds=timeout_seconds,
        )
    raise ValueError(f"Unsupported benchmark reasoner backend: {backend}")


def _oracle_coverage_columns(
    *,
    oracle_name: str,
    oracle_result: object,
    oracle_cache_hit: bool,
    engine_members_by_target: Dict[URIRef, Set[Identifier]],
    asserted_pairs: Set[tuple[Identifier, URIRef]],
    ontology_graph: Graph,
    timeout_seconds: float,
    owlapi_home: Optional[str],
    konclude_command: Optional[str],
    konclude_confirmation_limit: int,
    sampling_key: str,
    confirmation_cache: Optional[Dict[tuple[str, tuple[tuple[Identifier, URIRef], ...]], object]] = None,
    confirmation_cache_scope: str = "",
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Build comparable, target-scoped coverage measurements for one oracle.

    Konclude realization is retained as a lower bound.  Its engine-only facts
    are additionally checked using ``O ∪ {a : not C}`` consistency queries;
    the union of realized and confirmed facts is the hybrid comparison set.
    """
    prefix = oracle_name.replace("-", "_")
    engine_new = _new_type_pairs(engine_members_by_target, asserted_pairs)
    oracle_members = getattr(oracle_result, "members_by_target", {})
    oracle_new = _new_type_pairs(oracle_members, asserted_pairs)
    status = getattr(oracle_result, "status", "error")
    elapsed_ms = getattr(oracle_result, "elapsed_ms", None)
    columns = {
        f"{prefix}_status": status,
        # Realization is cached once per dataset/oracle.  Keep the actual
        # measured time only on the cache-miss row so CSV aggregation cannot
        # accidentally count a single oracle run once per engine profile.
        f"{prefix}_realization_ms": None if oracle_cache_hit else elapsed_ms,
        f"{prefix}_realization_cached_ms": elapsed_ms,
        f"{prefix}_realization_cache_hit": oracle_cache_hit,
        f"{prefix}_realization_new_type_assertions": len(oracle_new),
        f"{prefix}_dag_new_type_assertions": len(engine_new),
        f"{prefix}_realization_shared_new_type_assertions": len(engine_new & oracle_new),
        f"{prefix}_realization_dag_only_new_type_assertions": len(engine_new - oracle_new),
        f"{prefix}_realization_oracle_only_new_type_assertions": len(oracle_new - engine_new),
    }
    if oracle_name != "konclude" or status != "ok":
        columns.update(
            {
                f"{prefix}_consistency_ms": None,
                f"{prefix}_consistency_cached_ms": None,
                f"{prefix}_consistency_cache_hit": False,
                f"{prefix}_consistency_checks": 0,
                f"{prefix}_consistency_confirmed": 0,
                f"{prefix}_consistency_refuted": 0,
                f"{prefix}_consistency_timeouts": 0,
                f"{prefix}_consistency_errors": 0,
                f"{prefix}_new_type_assertions": len(oracle_new),
                f"{prefix}_shared_new_type_assertions": len(engine_new & oracle_new),
                f"{prefix}_dag_only_new_type_assertions": len(engine_new - oracle_new),
                f"{prefix}_oracle_only_new_type_assertions": len(oracle_new - engine_new),
                f"{prefix}_consistency_candidate_assertions": 0,
                f"{prefix}_consistency_candidate_target_classes": 0,
                f"{prefix}_consistency_sampled_target_classes": 0,
                f"{prefix}_consistency_sampling_strategy": "not_applicable",
                f"{prefix}_consistency_sampling_seed_fingerprint": None,
            }
        )
        return columns

    selected_pairs, candidate_count, candidate_target_count = _select_konclude_confirmation_pairs(
        engine_new - oracle_new,
        limit=konclude_confirmation_limit,
        sampling_key=sampling_key,
    )
    sampling_fingerprint = hashlib.sha256(sampling_key.encode("utf-8")).hexdigest()[:16]
    if progress is not None and candidate_count != 0:
        progress(
            "Konclude consistency confirmation: selected "
            f"{len(selected_pairs)}/{candidate_count} DAG-only candidate(s) across "
            f"{len({target for _node, target in selected_pairs})}/{candidate_target_count} "
            "target class(es) using deterministic target round-robin sampling."
        )
    # Include the complete DAG-only set, not merely the capped sample.  A
    # CPU/CUDA cache hit therefore certifies that their full output agrees.
    complete_candidate_key = tuple(
        sorted(engine_new - oracle_new, key=lambda pair: (str(pair[1]), str(pair[0])))
    )
    confirmation_key = (confirmation_cache_scope, complete_candidate_key)
    confirmation_cache_hit = (
        confirmation_cache is not None and confirmation_key in confirmation_cache
    )
    if confirmation_cache_hit:
        confirmation = confirmation_cache[confirmation_key]
        if progress is not None and candidate_count != 0:
            progress(
                "Konclude consistency confirmation: reused cached result for an "
                "identical profile/full candidate set."
            )
    else:
        confirmation = run_konclude_assertion_confirmations(
            ontology_graph,
            selected_pairs,
            owlapi_home=owlapi_home,
            konclude_command=konclude_command,
            timeout_seconds=timeout_seconds,
            # ``selected_pairs`` is already capped and deliberately ordered.
            max_assertions=0,
            progress=progress,
        )
        if confirmation_cache is not None:
            confirmation_cache[confirmation_key] = confirmation
    hybrid_new = oracle_new | confirmation.confirmed_pairs
    columns.update(
        {
            f"{prefix}_consistency_ms": None if confirmation_cache_hit else confirmation.elapsed_ms,
            f"{prefix}_consistency_cached_ms": confirmation.elapsed_ms,
            f"{prefix}_consistency_cache_hit": confirmation_cache_hit,
            f"{prefix}_consistency_checks": confirmation.checked,
            f"{prefix}_consistency_confirmed": confirmation.confirmed,
            f"{prefix}_consistency_refuted": confirmation.refuted,
            f"{prefix}_consistency_timeouts": confirmation.timed_out,
            f"{prefix}_consistency_errors": confirmation.errors,
            f"{prefix}_consistency_status": confirmation.status,
            f"{prefix}_consistency_candidate_assertions": candidate_count,
            f"{prefix}_consistency_candidate_target_classes": candidate_target_count,
            f"{prefix}_consistency_sampled_target_classes": len({target for _node, target in selected_pairs}),
            f"{prefix}_consistency_sampling_strategy": "seeded_target_round_robin_sha256",
            f"{prefix}_consistency_sampling_seed_fingerprint": sampling_fingerprint,
            f"{prefix}_new_type_assertions": len(hybrid_new),
            f"{prefix}_shared_new_type_assertions": len(engine_new & hybrid_new),
            f"{prefix}_dag_only_new_type_assertions": len(engine_new - hybrid_new),
            f"{prefix}_oracle_only_new_type_assertions": len(hybrid_new - engine_new),
        }
    )
    return columns


def run_paper_benchmark(
    *,
    schema_paths: Sequence[str],
    dataset_paths: Sequence[str],
    k: int,
    reasoners: Sequence[str],
    profiles: Sequence[str] = DEFAULT_ENGINE_PROFILES,
    devices: Sequence[str] = DEFAULT_ENGINE_DEVICES,
    engine_modes: Sequence[str] = DEFAULT_ENGINE_MODES,
    oracles: Sequence[str] = (),
    timeout_seconds: float,
    start_index: int = 1,
    csv_path: str,
    log_path: Optional[str] = None,
    owlapi_home: Optional[str] = None,
    elk_classpath: Optional[str] = None,
    elk_jar: Optional[str] = None,
    java_command: str = "java",
    javac_command: str = "javac",
    konclude_command: Optional[str] = None,
    konclude_confirmation_limit: int = 0,
    graph_load_cache: str = "on",
    graph_load_cache_dir: Optional[str] = None,
    data_loader: str = "auto",
    dataset_specs: Sequence[DatasetSpec] | None = None,
) -> None:
    oracles = _dedupe_in_order([oracle.strip().lower() for oracle in oracles])
    unsupported_oracles = set(oracles) - {"elk", "openllet", "hermit", "konclude"}
    if unsupported_oracles:
        raise ValueError("Unsupported coverage oracle(s): " + ", ".join(sorted(unsupported_oracles)))
    effective_specs = list(dataset_specs) if dataset_specs is not None else [
        DatasetSpec(
            name=_dataset_name(dataset_path),
            schema_paths=tuple(schema_paths),
            data_path=dataset_path,
        )
        for dataset_path in dataset_paths
    ]
    if not effective_specs:
        raise ValueError("At least one dataset specification is required.")
    start_t0 = perf_counter()
    benchmark_id = _build_benchmark_id(
        schema_paths=schema_paths,
        dataset_paths=dataset_paths,
        dataset_specs=effective_specs,
        k=k,
        reasoners=reasoners,
        profiles=profiles,
        devices=devices,
        engine_modes=engine_modes,
        oracles=oracles,
        timeout_seconds=timeout_seconds,
        start_index=start_index,
    )
    csv_output_path = Path(csv_path)
    log_output_path = Path(log_path) if log_path is not None else csv_output_path.with_suffix(".log.jsonl")
    planned_runs = _plan_runs(effective_specs, reasoners, profiles, devices, engine_modes)
    total_runs = len(planned_runs)
    system_metadata = _system_metadata()
    benchmark_include_literals = any(
        normalize_engine_profile_name(profile) == "gpu-dl" for profile in profiles
    )

    _progress(start_t0, f"Benchmark session {benchmark_id} starting ({total_runs} runs total, start index {start_index}).")

    resolved_elk_classpath = elk_classpath
    if "elk" in reasoners:
        _progress(start_t0, "Running one-time ELK preflight...")
        ok, error_text, resolved_classpath = validate_elk_backend(
            elk_classpath=elk_classpath,
            elk_jar=elk_jar,
            owlapi_home=owlapi_home,
            java_command=java_command,
            javac_command=javac_command,
        )
        if not ok:
            raise RuntimeError(f"ELK preflight failed: {error_text}")
        resolved_elk_classpath = resolved_classpath
        _progress(start_t0, "Finished ELK preflight.")
    if "openllet" in reasoners:
        _progress(start_t0, "Running one-time Openllet preflight...")
        ok, error_text, _resolved_classpath = validate_owlapi_reasoner_backend(
            reasoner_name="openllet",
            owlapi_home=owlapi_home,
            java_command=java_command,
            javac_command=javac_command,
        )
        if not ok:
            raise RuntimeError(f"Openllet preflight failed: {error_text}")
        _progress(start_t0, "Finished Openllet preflight.")
    if "hermit" in set(reasoners) | set(oracles):
        _progress(start_t0, "Running one-time HermiT preflight...")
        ok, error_text, _resolved_classpath = validate_owlapi_reasoner_backend(
            reasoner_name="hermit",
            owlapi_home=owlapi_home,
            java_command=java_command,
            javac_command=javac_command,
        )
        if not ok:
            raise RuntimeError(f"HermiT preflight failed: {error_text}")
        _progress(start_t0, "Finished HermiT preflight.")
    if "konclude" in oracles:
        # Fail before a long sweep when the optional external executable is absent.
        resolve_konclude_command(konclude_command)

    schema_cache: Dict[tuple[str, ...], tuple[Graph, int, int]] = {}

    runs_by_dataset: Dict[str, List[PlannedRun]] = {}
    for run in planned_runs:
        runs_by_dataset.setdefault(run.dataset_path, []).append(run)

    specs_by_data_path = {spec.data_path: spec for spec in effective_specs}
    if len(specs_by_data_path) != len(effective_specs):
        raise ValueError("Dataset specifications must have distinct data paths.")
    for dataset_path in (spec.data_path for spec in effective_specs):
        try: 
            dataset_runs = runs_by_dataset[dataset_path]
            if all(run.run_index < start_index for run in dataset_runs):
                continue

            spec = specs_by_data_path[dataset_path]
            dataset_name = spec.name
            schema_key = tuple(spec.schema_paths)
            cached_schema = schema_cache.get(schema_key)
            if cached_schema is None:
                schema_load_source = describe_rdflib_graph_load_source(
                    spec.schema_paths,
                    cache_mode=graph_load_cache,
                    cache_dir=graph_load_cache_dir,
                )
                _progress(start_t0, f"Loading schema for {dataset_name} from {schema_load_source}...")
                schema_graph = load_rdflib_graph(
                    spec.schema_paths,
                    cache_mode=graph_load_cache,
                    cache_dir=graph_load_cache_dir,
                )
                tbox_class_count = len(collect_named_class_terms(schema_graph))
                tbox_property_count = _count_property_terms(schema_graph)
                schema_cache[schema_key] = (schema_graph, tbox_class_count, tbox_property_count)
                _progress(start_t0, f"Finished loading schema for {dataset_name}.")
            else:
                schema_graph, tbox_class_count, tbox_property_count = cached_schema
                _progress(start_t0, f"Reusing cached schema graph for {dataset_name}.")
            data_load_source = describe_rdflib_graph_load_source(
                dataset_path,
                cache_mode=graph_load_cache,
                cache_dir=graph_load_cache_dir,
            )
            _progress(start_t0, f"Loading dataset {dataset_name} from {data_load_source}...")
            data_graph = load_data_graph(dataset_path, data_loader=data_loader)
            attach_fastkg_native_store_if_available(
                data_graph,
                schema_paths=spec.schema_paths,
                data_paths=[dataset_path],
                data_loader=data_loader,
            )
            _progress(start_t0, f"Finished loading dataset {dataset_name}.")

            resolution = resolve_target_classes(
                schema_graph=schema_graph,
                data_graph=data_graph,
                target_class_specs=DEFAULT_TARGET_SPECS,
                engine_mode="stratified",
                include_literals=benchmark_include_literals,
                include_type_edges=False,
                materialize_hierarchy=False,
                augment_property_domain_range=True,
            )
            target_terms = resolution.resolved_targets
            if not target_terms:
                raise RuntimeError(start_t0, f"No targets resolved for dataset {dataset_name}.")

            # The native ABox includes schema-side individuals too.  Use the same
            # complete input universe for asserted baselines and oracle candidates,
            # so a schema assertion is never misreported as a novel inference.
            ontology_graph = aggregate_rdflib_graphs((schema_graph, data_graph))
            asserted_target_pairs = _collect_asserted_target_pairs(ontology_graph, target_terms)
            candidate_terms = _collect_candidate_terms(ontology_graph)
            dataset_triple_count = len(data_graph)
            abox_individual_count = _count_abox_individuals(data_graph)
            query_graph, query_class_by_target = build_oracle_query_graph(
                ontology_graph,
                target_terms,
                mode="native",
            )
            oracle_discoveries: Dict[str, object] = {}
            # Confirmation is more expensive than realization. Cache only when a
            # profile emits the exact same full candidate set, which normally lets
            # CPU/CUDA repeats share the result without masking divergence.
            konclude_confirmation_cache: Dict[
                tuple[str, tuple[tuple[Identifier, URIRef], ...]], object
            ] = {}

            for run in dataset_runs:
                if run.run_index < start_index:
                    continue

                row_base = {
                    "benchmark_id": benchmark_id,
                    **system_metadata,
                    **({f"dataset_{key}": value for key, value in (spec.metadata or {}).items()}),
                    "run_index": run.run_index,
                    "dataset_name": dataset_name,
                    "schema_paths": json.dumps(list(spec.schema_paths)),
                    "data_path": dataset_path,
                    "target_class_count": len(target_terms),
                    "tbox_class_count": tbox_class_count,
                    "tbox_property_count": tbox_property_count,
                    "node_count": abox_individual_count,
                    "triple_count": dataset_triple_count,
                    "kind": run.kind,
                    "name": run.profile if run.kind == "engine" else run.reasoner,
                    "device": run.device or "cpu",
                    "engine_mode": run.engine_mode or "",
                    "k": k,
                    "timeout_seconds": timeout_seconds,
                }

                status = "ok"
                error_code = ""
                attempts_completed = 0
                total_elapsed_values: List[float] = []
                setup_values: List[float] = []
                reasoning_values: List[float] = []
                retrieval_values: List[float] = []
                inference_values: List[float] = []
                engine_stage_values: Dict[str, List[float]] = {
                    "graph_lowering_ms": [],
                    "identity_normalization_ms": [],
                    "engine_preprocessing_ms": [],
                    "engine_iterations_ms": [],
                    "engine_postprocessing_ms": [],
                    "tbox_cacheable_ms": [],
                }
                engine_extra_values: Dict[str, List[float]] = {
                    "iterations": [],
                    "process_memory_peak_bytes": [],
                    "kgraph_host_bytes": [],
                    "compiled_dag_estimated_bytes": [],
                    "kgraph_num_nodes": [],
                    "kgraph_num_classes": [],
                    "kgraph_num_edges": [],
                    "dag_score_matrix_rows": [],
                    "dag_score_matrix_max_columns_upper": [],
                    "dag_score_matrix_max_bytes_upper": [],
                    "cuda_start_allocated_bytes": [],
                    "cuda_start_reserved_bytes": [],
                    "cuda_peak_allocated_bytes": [],
                    "cuda_peak_reserved_bytes": [],
                    "dag_target_count": [],
                    "dag_total_nodes": [],
                    "dag_total_edges": [],
                    "dag_max_layers": [],
                    "dag_eval_ms": [],
                }
                last_timing_groups: Optional[dict] = None
                last_dag_stats_by_target: Optional[dict] = None
                last_timing_breakdown: Optional[str] = None
                last_engine_memory_metrics: Optional[dict] = None
                last_engine_result = None

                for attempt in range(1, k + 1):
                    attempt_t0 = perf_counter()
                    try:
                        if run.kind == "engine":
                            attempt_result = _run_engine_attempt(
                                schema_graph=schema_graph,
                                data_graph=data_graph,
                                target_terms=target_terms,
                                profile=run.profile or "gpu-el",
                                device=run.device or "cpu",
                                engine_mode=run.engine_mode or "stratified",
                            )
                            engine_result = attempt_result["engine_result"]
                            last_engine_result = engine_result
                            stage_summary = attempt_result["stage_summary"]
                            engine_specifics = attempt_result["engine_specifics"]
                            last_timing_breakdown = attempt_result["timing_breakdown"]
                            last_engine_memory_metrics = {
                                key: engine_specifics.get(key)
                                for key in (
                                    "kgraph_host_bytes",
                                    "kgraph_num_nodes",
                                    "kgraph_num_classes",
                                    "kgraph_num_edges",
                                    "dag_score_matrix_rows",
                                    "dag_score_matrix_max_columns_upper",
                                    "dag_score_matrix_max_bytes_upper",
                                    "cuda_start_allocated_bytes",
                                    "cuda_start_reserved_bytes",
                                    "cuda_peak_allocated_bytes",
                                    "cuda_peak_reserved_bytes",
                                )
                            }

                            setup_ms = stage_summary["graph_lowering_ms"]
                            reasoning_ms = (
                                stage_summary["identity_normalization_ms"]
                                + stage_summary["engine_preprocessing_ms"]
                                + stage_summary["engine_iterations_ms"]
                                - stage_summary["tbox_cacheable_ms"]
                            )
                            retrieval_ms = stage_summary["engine_postprocessing_ms"]
                            total_elapsed_ms = engine_result.elapsed_ms
                            new_type_inferences = _count_new_type_pairs(
                                engine_result.members_by_target,
                                asserted_target_pairs,
                            )

                            total_elapsed_values.append(total_elapsed_ms)
                            setup_values.append(setup_ms)
                            reasoning_values.append(reasoning_ms)
                            retrieval_values.append(retrieval_ms)
                            inference_values.append(float(new_type_inferences))
                            for key in engine_stage_values:
                                engine_stage_values[key].append(float(stage_summary[key]))
                            for key in engine_extra_values:
                                if key == "dag_eval_ms":
                                    value = engine_specifics["timing_groups_ms"].get("dag_eval")
                                else:
                                    value = engine_specifics.get(key)
                                if value is not None:
                                    engine_extra_values[key].append(float(value))
                            last_timing_groups = engine_specifics["timing_groups_ms"]
                            last_dag_stats_by_target = engine_specifics["dag_stats_by_target"]

                            if timeout_seconds > 0 and (total_elapsed_ms / 1000.0) > timeout_seconds:
                                status = "timeout"
                                error_code = f"ENGINE_TIMEOUT>{timeout_seconds}s"
                        else:
                            backend_result = _run_reasoner_attempt(
                                backend=run.reasoner or "elk",
                                query_graph=query_graph,
                                query_class_by_target=query_class_by_target,
                                candidate_terms=candidate_terms,
                                timeout_seconds=timeout_seconds,
                                owlapi_home=owlapi_home,
                                elk_classpath=resolved_elk_classpath,
                                elk_jar=elk_jar,
                                java_command=java_command,
                                javac_command=javac_command,
                            )
                            total_elapsed_ms = backend_result.elapsed_ms
                            setup_ms = backend_result.setup_elapsed_ms
                            reasoning_ms = backend_result.preprocess_elapsed_ms
                            retrieval_ms = backend_result.postprocess_elapsed_ms
                            new_type_inferences = _count_new_type_pairs(
                                backend_result.members_by_target,
                                asserted_target_pairs,
                            )

                            if backend_result.status != "ok":
                                status = "timeout" if backend_result.status == "timeout" else "error"
                                error_code = backend_result.error or backend_result.status.upper()
                            elif timeout_seconds > 0 and (total_elapsed_ms / 1000.0) > timeout_seconds:
                                status = "timeout"
                                error_code = f"REASONER_TIMEOUT>{timeout_seconds}s"
                            else:
                                total_elapsed_values.append(total_elapsed_ms)
                                setup_values.append(setup_ms)
                                reasoning_values.append(reasoning_ms)
                                retrieval_values.append(retrieval_ms)
                                inference_values.append(float(new_type_inferences))

                        attempts_completed += 1
                        _append_jsonl(
                            log_output_path,
                            {
                                "benchmark_id": benchmark_id,
                                "run_index": run.run_index,
                                "attempt": attempt,
                                "dataset_name": dataset_name,
                                "label": run.label,
                                "status": status,
                                "error_code": error_code,
                                "attempt_wall_seconds": perf_counter() - attempt_t0,
                                "engine_timing_breakdown": last_timing_breakdown,
                                "engine_timing_groups_ms": last_timing_groups,
                                "engine_dag_stats_by_target": last_dag_stats_by_target,
                                "engine_memory_metrics": last_engine_memory_metrics,
                            },
                        )
                        if status != "ok":
                            break
                    except torch.cuda.OutOfMemoryError as exc:
                        status = "error"
                        error_code = "CUDA_OOM"
                        _append_jsonl(
                            log_output_path,
                            {
                                "benchmark_id": benchmark_id,
                                "run_index": run.run_index,
                                "attempt": attempt,
                                "dataset_name": dataset_name,
                                "label": run.label,
                                "status": status,
                                "error_code": error_code,
                                "exception": str(exc),
                                "traceback": traceback.format_exc(),
                            },
                        )
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        break
                    except Exception as exc:
                        status = "error"
                        error_code = exc.__class__.__name__
                        _append_jsonl(
                            log_output_path,
                            {
                                "benchmark_id": benchmark_id,
                                "run_index": run.run_index,
                                "attempt": attempt,
                                "dataset_name": dataset_name,
                                "label": run.label,
                                "status": status,
                                "error_code": error_code,
                                "exception": str(exc),
                                "traceback": traceback.format_exc(),
                            },
                        )
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        break

                coverage_columns: dict = {}
                if run.kind == "engine" and status == "ok" and last_engine_result is not None:
                    for oracle_name in oracles:
                        oracle_cache_hit = oracle_name in oracle_discoveries
                        if not oracle_cache_hit:
                            if oracle_name == "konclude":
                                _progress(
                                    start_t0,
                                    "Starting Konclude realization for "
                                    f"{dataset_name}: {len(target_terms)} target class(es), "
                                    f"{len(candidate_terms)} candidate individual(s).",
                                )
                                oracle_discoveries[oracle_name] = run_konclude_realization_queries(
                                    ontology_graph,
                                    target_terms,
                                    candidate_terms,
                                    owlapi_home=owlapi_home,
                                    konclude_command=konclude_command,
                                    timeout_seconds=timeout_seconds,
                                    progress=lambda message: _progress(start_t0, f"{dataset_name}: {message}"),
                                )
                                konclude_result = oracle_discoveries[oracle_name]
                                _progress(
                                    start_t0,
                                    "Finished Konclude realization for "
                                    f"{dataset_name}: status={konclude_result.status}, "
                                    f"elapsed={konclude_result.elapsed_ms / 1000.0:.3f} s.",
                                )
                            else:
                                oracle_discoveries[oracle_name] = _run_reasoner_attempt(
                                    backend=oracle_name,
                                    query_graph=query_graph,
                                    query_class_by_target=query_class_by_target,
                                    candidate_terms=candidate_terms,
                                    timeout_seconds=timeout_seconds,
                                    owlapi_home=owlapi_home,
                                    elk_classpath=resolved_elk_classpath,
                                    elk_jar=elk_jar,
                                    java_command=java_command,
                                    javac_command=javac_command,
                                )
                        coverage_columns.update(
                            _oracle_coverage_columns(
                                oracle_name=oracle_name,
                                oracle_result=oracle_discoveries[oracle_name],
                                oracle_cache_hit=oracle_cache_hit,
                                engine_members_by_target=last_engine_result.members_by_target,
                                asserted_pairs=asserted_target_pairs,
                                ontology_graph=ontology_graph,
                                timeout_seconds=timeout_seconds,
                                owlapi_home=owlapi_home,
                                konclude_command=konclude_command,
                                konclude_confirmation_limit=konclude_confirmation_limit,
                                sampling_key=dataset_path,
                                confirmation_cache=konclude_confirmation_cache,
                                confirmation_cache_scope=run.profile or "",
                                progress=lambda message: _progress(start_t0, f"{dataset_name}: {message}"),
                            )
                        )

                row = dict(row_base)
                row.update(coverage_columns)
                row.update(
                    {
                        "status": status.upper(),
                        "error_code": error_code,
                        "attempts_completed": attempts_completed,
                        "setup_ms_avg": _safe_mean(setup_values),
                        "reasoning_ms_avg": _safe_mean(reasoning_values),
                        "retrieval_ms_avg": _safe_mean(retrieval_values),
                        "total_elapsed_ms_avg": _safe_mean(total_elapsed_values),
                        "total_type_inferences_avg": _safe_mean(inference_values),
                        "graph_lowering_ms_avg": _safe_mean(engine_stage_values["graph_lowering_ms"]),
                        "identity_normalization_ms_avg": _safe_mean(engine_stage_values["identity_normalization_ms"]),
                        "engine_preprocessing_ms_avg": _safe_mean(engine_stage_values["engine_preprocessing_ms"]),
                        "engine_iterations_ms_avg": _safe_mean(engine_stage_values["engine_iterations_ms"]),
                        "engine_postprocessing_ms_avg": _safe_mean(engine_stage_values["engine_postprocessing_ms"]),
                        "tbox_cacheable_ms_avg": _safe_mean(engine_stage_values["tbox_cacheable_ms"]),
                        "iterations_avg": _safe_mean(engine_extra_values["iterations"]),
                        "process_memory_peak_bytes_avg": _safe_mean(engine_extra_values["process_memory_peak_bytes"]),
                        "kgraph_host_bytes_avg": _safe_mean(engine_extra_values["kgraph_host_bytes"]),
                        "compiled_dag_estimated_bytes_avg": _safe_mean(engine_extra_values["compiled_dag_estimated_bytes"]),
                        "kgraph_num_nodes_avg": _safe_mean(engine_extra_values["kgraph_num_nodes"]),
                        "kgraph_num_classes_avg": _safe_mean(engine_extra_values["kgraph_num_classes"]),
                        "kgraph_num_edges_avg": _safe_mean(engine_extra_values["kgraph_num_edges"]),
                        "dag_score_matrix_rows_avg": _safe_mean(engine_extra_values["dag_score_matrix_rows"]),
                        "dag_score_matrix_max_columns_upper_avg": _safe_mean(engine_extra_values["dag_score_matrix_max_columns_upper"]),
                        "dag_score_matrix_max_bytes_upper_avg": _safe_mean(engine_extra_values["dag_score_matrix_max_bytes_upper"]),
                        "cuda_start_allocated_bytes_avg": _safe_mean(engine_extra_values["cuda_start_allocated_bytes"]),
                        "cuda_start_reserved_bytes_avg": _safe_mean(engine_extra_values["cuda_start_reserved_bytes"]),
                        "cuda_peak_allocated_bytes_avg": _safe_mean(engine_extra_values["cuda_peak_allocated_bytes"]),
                        "cuda_peak_reserved_bytes_avg": _safe_mean(engine_extra_values["cuda_peak_reserved_bytes"]),
                        "dag_target_count_avg": _safe_mean(engine_extra_values["dag_target_count"]),
                        "dag_total_nodes_avg": _safe_mean(engine_extra_values["dag_total_nodes"]),
                        "dag_total_edges_avg": _safe_mean(engine_extra_values["dag_total_edges"]),
                        "dag_max_layers_avg": _safe_mean(engine_extra_values["dag_max_layers"]),
                        "dag_eval_ms_avg": _safe_mean(engine_extra_values["dag_eval_ms"]),
                    }
                )
                if row["status"] != "OK":
                    for key in (
                        "setup_ms_avg",
                        "reasoning_ms_avg",
                        "retrieval_ms_avg",
                        "total_elapsed_ms_avg",
                        "total_type_inferences_avg",
                        "graph_lowering_ms_avg",
                        "identity_normalization_ms_avg",
                        "engine_preprocessing_ms_avg",
                        "engine_iterations_ms_avg",
                        "engine_postprocessing_ms_avg",
                        "tbox_cacheable_ms_avg",
                        "iterations_avg",
                        "process_memory_peak_bytes_avg",
                        "kgraph_host_bytes_avg",
                        "compiled_dag_estimated_bytes_avg",
                        "kgraph_num_nodes_avg",
                        "kgraph_num_classes_avg",
                        "kgraph_num_edges_avg",
                        "dag_score_matrix_rows_avg",
                        "dag_score_matrix_max_columns_upper_avg",
                        "dag_score_matrix_max_bytes_upper_avg",
                        "cuda_start_allocated_bytes_avg",
                        "cuda_start_reserved_bytes_avg",
                        "cuda_peak_allocated_bytes_avg",
                        "cuda_peak_reserved_bytes_avg",
                        "dag_target_count_avg",
                        "dag_total_nodes_avg",
                        "dag_total_edges_avg",
                        "dag_max_layers_avg",
                        "dag_eval_ms_avg",
                    ):
                        row[key] = None
                _append_csv_row(csv_output_path, row)

                summary_bits = [f"{run.run_index}/{total_runs}", dataset_name, run.kind]
                if run.kind == "engine":
                    summary_bits.extend([run.profile or "", run.device or "", run.engine_mode or ""])
                else:
                    summary_bits.append(run.reasoner or "")
                summary_bits.append(f"status={row['status']}")
                if row["total_elapsed_ms_avg"] is not None:
                    summary_bits.append(f"avg_total={_format_elapsed_seconds(float(row['total_elapsed_ms_avg']))}")
                _progress(start_t0, "Completed run " + " | ".join(summary_bits))
        except Exception as exc:
            _progress(start_t0, f"[DATASET ERROR] on {dataset_name}: {str(exc)}")
            _progress(start_t0, f"***SKIPPED DATASET {dataset_name}***")
            continue

def main() -> None:
    parser = argparse.ArgumentParser(description="Long-running benchmark harness for paper-quality measurements.")
    parser.add_argument("--schema", nargs="+", help="Shared schema / ontology RDF files (required without --dataset-manifest).")
    parser.add_argument("--datasets", nargs="+", help="Dataset RDF files to benchmark (required without --dataset-manifest).")
    parser.add_argument(
        "--dataset-manifest",
        help=(
            "JSON manifest of per-dataset schema/ABox pairs, as emitted by "
            "src.ore2015_prepare. Mutually exclusive with --schema/--datasets."
        ),
    )
    parser.add_argument("--data-loader", choices=["auto", "fastkg", "rdflib"], default="auto")
    parser.add_argument("-k", type=int, required=True, help="Number of repetitions per configuration.")
    parser.add_argument(
        "--reasoners",
        nargs="*",
        default=["elk", "openllet"],
        choices=["elk", "openllet", "hermit", "none"],
        help="Reasoners to time in independent benchmark rows. Use 'none' to skip those rows.",
    )
    parser.add_argument(
        "--oracles",
        nargs="*",
        default=[],
        choices=["elk", "openllet", "hermit", "konclude"],
        help=(
            "Optional coverage oracles compared with each engine row. Konclude uses "
            "realization plus pointwise consistency confirmation for engine-only facts."
        ),
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(DEFAULT_ENGINE_PROFILES),
        choices=list(SELECTABLE_ENGINE_PROFILES),
        help="Subset of engine profiles to benchmark; gpu-dl is available only when explicitly selected.",
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        default=list(DEFAULT_ENGINE_DEVICES),
        choices=list(DEFAULT_ENGINE_DEVICES),
        help="Subset of engine devices to benchmark.",
    )
    parser.add_argument(
        "--engine-modes",
        nargs="+",
        default=list(DEFAULT_ENGINE_MODES),
        choices=list(DEFAULT_ENGINE_MODES),
        help="Subset of engine modes to benchmark.",
    )
    parser.add_argument("--timeout-seconds", type=float, default=300.0, help="Timeout for each reasoner run; engine uses soft timeout only.")
    parser.add_argument("--start-index", type=int, default=1, help="Resume benchmark plan from this 1-based run index.")
    parser.add_argument("--csv-path", required=True, help="Append-only CSV output path.")
    parser.add_argument("--log-path", help="JSONL log output path. Defaults next to CSV.")
    parser.add_argument("--owlapi-home", default=str(DEFAULT_OWLAPI_HOME), help="OWLAPI/Openllet/ELK home directory.")
    parser.add_argument("--elk-classpath", help="Explicit ELK classpath override.")
    parser.add_argument("--elk-jar", help="Explicit ELK jar/path override.")
    parser.add_argument("--java-command", default="java")
    parser.add_argument("--javac-command", default="javac")
    parser.add_argument("--konclude-command", help="Konclude executable override.")
    parser.add_argument(
        "--konclude-confirmation-limit",
        type=int,
        default=0,
        help="Maximum engine-only facts to confirm with Konclude; 0 checks all eligible facts.",
    )
    parser.add_argument("--graph-load-cache", choices=["off", "on", "refresh"], default="on")
    parser.add_argument("--graph-load-cache-dir")
    args = parser.parse_args()
    if "none" in args.reasoners:
        if any(reasoner != "none" for reasoner in args.reasoners):
            parser.error("--reasoners none cannot be combined with other reasoners.")
        args.reasoners = []

    profiles = _dedupe_in_order(args.profiles)
    devices = _dedupe_in_order(args.devices)
    engine_modes = _dedupe_in_order(args.engine_modes)
    if args.dataset_manifest:
        if args.schema or args.datasets:
            parser.error("--dataset-manifest cannot be combined with --schema or --datasets.")
        dataset_specs = _load_dataset_manifest(args.dataset_manifest)
        schema_paths: Sequence[str] = ()
        dataset_paths: Sequence[str] = ()
    else:
        if not args.schema or not args.datasets:
            parser.error("Specify both --schema and --datasets, or specify --dataset-manifest.")
        dataset_specs = None
        schema_paths = args.schema
        dataset_paths = args.datasets

    run_paper_benchmark(
        schema_paths=schema_paths,
        dataset_paths=dataset_paths,
        k=args.k,
        reasoners=args.reasoners,
        profiles=profiles,
        devices=devices,
        engine_modes=engine_modes,
        oracles=_dedupe_in_order(args.oracles),
        timeout_seconds=args.timeout_seconds,
        start_index=args.start_index,
        csv_path=args.csv_path,
        log_path=args.log_path,
        owlapi_home=args.owlapi_home,
        elk_classpath=args.elk_classpath,
        elk_jar=args.elk_jar,
        java_command=args.java_command,
        javac_command=args.javac_command,
        konclude_command=args.konclude_command,
        konclude_confirmation_limit=args.konclude_confirmation_limit,
        graph_load_cache=args.graph_load_cache,
        graph_load_cache_dir=args.graph_load_cache_dir,
        data_loader=args.data_loader,
        dataset_specs=dataset_specs,
    )


if __name__ == "__main__":
    main()
