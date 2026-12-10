from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set

from rdflib import Graph, URIRef
from rdflib.term import Identifier

from .ontology_parse import (
    attach_fastkg_native_store_if_available,
    canonicalize_rdf_literals,
    discover_native_runtime_targets,
    evaluate_native_runtime_filtered_admissibility,
    evaluate_native_runtime_targets,
    load_data_graph,
    load_fastkg_combined_graphs,
    load_reasoning_dataset,
    materialize_native_runtime_sufficient_targets,
    materialize_native_runtime_target_roles,
    load_rdflib_graph,
)
from .oracle_compare import (
    EngineQueryResult,
    apply_engine_profile,
    normalize_engine_mode_name,
    normalize_engine_profile_name,
    resolve_super_dag_mode,
    resolve_target_classes,
    run_engine_queries,
)


@dataclass
class TensorKGResult:
    engine_result: EngineQueryResult
    target_classes: List[URIRef]

    @property
    def members_by_target(self) -> Dict[URIRef, Set[Identifier]]:
        return self.engine_result.members_by_target

    @property
    def scores_by_target(self) -> Dict[URIRef, Dict[Identifier, float]]:
        return self.engine_result.scores_by_target or {}

    @property
    def dataset(self):
        return self.engine_result.dataset

    def members_for(self, target_class: str | URIRef) -> Set[Identifier]:
        target_term = URIRef(str(target_class))
        return self.members_by_target.get(target_term, set())

    def scores_for(self, target_class: str | URIRef) -> Dict[Identifier, float]:
        target_term = URIRef(str(target_class))
        return self.scores_by_target.get(target_term, {})


class TensorKG:
    """
    Small prototype API for embedding TensorKG inside another Python project.

    This wrapper intentionally stays close to the existing engine behavior:
    users provide RDFLib graphs or file paths, choose a profile and mode, and
    then call `run()` or one of the mode-specific convenience methods.
    """

    def __init__(
        self,
        *,
        profile: str = "gpu-el",
        mode: str = "stratified",
        device: str = "cpu",
        threshold: float = 0.999,
        include_literals: Optional[bool] = None,
        include_type_edges: bool = False,
        data_loader: str = "auto",
        rdf_compatibility: str = "auto",
        native_materialize_hierarchy: Optional[bool] = None,
        native_materialize_reflexive_properties: Optional[bool] = None,
        native_materialize_sameas: Optional[bool] = None,
        native_materialize_haskey_equality: Optional[bool] = None,
        native_materialize_atomic_domain_range: bool = False,
        native_materialize_horn_safe_domain_range: Optional[bool] = None,
        native_materialize_target_roles: Optional[bool] = None,
        native_import_schema_individuals: bool = False,
        native_enable_negative_verification: Optional[bool] = None,
    ) -> None:
        self.profile = normalize_engine_profile_name(profile)
        self.mode = normalize_engine_mode_name(mode)
        self.device = device
        self.threshold = threshold
        self.include_literals = include_literals
        self.include_type_edges = include_type_edges
        self.data_loader = data_loader
        self.rdf_compatibility = rdf_compatibility
        self.native_materialize_hierarchy = native_materialize_hierarchy
        self.native_materialize_reflexive_properties = native_materialize_reflexive_properties
        self.native_materialize_sameas = native_materialize_sameas
        self.native_materialize_haskey_equality = native_materialize_haskey_equality
        self.native_materialize_atomic_domain_range = native_materialize_atomic_domain_range
        self.native_materialize_horn_safe_domain_range = native_materialize_horn_safe_domain_range
        self.native_materialize_target_roles = native_materialize_target_roles
        self.native_import_schema_individuals = native_import_schema_individuals
        self.native_enable_negative_verification = native_enable_negative_verification
        self.schema_graph: Optional[Graph] = None
        self.data_graph: Optional[Graph] = None
        self.native_dataset = None
        self.target_specs: List[str] = []

    def load_graphs(self, *, schema_graph: Graph, data_graph: Graph) -> "TensorKG":
        self.native_dataset = None
        self.schema_graph = canonicalize_rdf_literals(schema_graph)
        self.data_graph = canonicalize_rdf_literals(data_graph)
        return self

    def load_files(
        self,
        *,
        schema_paths: str | Sequence[str],
        data_paths: str | Sequence[str],
    ) -> "TensorKG":
        schema_list = [schema_paths] if isinstance(schema_paths, str) else list(schema_paths)
        data_list = [data_paths] if isinstance(data_paths, str) else list(data_paths)
        compatibility = self.rdf_compatibility.strip().lower()
        loader = self.data_loader.strip().lower()
        native_profiles = {"gpu-el-lite", "gpu-el", "gpu-el-full"}
        native_modes = {"admissibility", "scored_semantic_alignment", "stratified", "filtered_admissibility"}
        prefer_native = (
            compatibility == "auto"
            and loader in {"auto", "fastkg"}
            and self.profile in native_profiles
            and self.mode in native_modes
        )
        if compatibility == "forbid" or prefer_native:
            # The native route accepts the same supported profile defaults as
            # the regular runner. ``None`` means inherit the profile; an
            # explicit False remains an opt-out. Native atomic domain/range
            # and schema-individual import are graph-free extensions with no
            # profile default, so retain their direct switches below.
            native_profile = apply_engine_profile(
                profile=self.profile,
                materialize_hierarchy=self.native_materialize_hierarchy,
                materialize_horn_safe_domain_range=self.native_materialize_horn_safe_domain_range,
                materialize_reflexive_properties=self.native_materialize_reflexive_properties,
                materialize_sameas=self.native_materialize_sameas,
                materialize_haskey_equality=self.native_materialize_haskey_equality,
                materialize_target_roles=self.native_materialize_target_roles,
                augment_property_domain_range=False,
                enable_negative_verification=self.native_enable_negative_verification,
            )
            self.native_materialize_hierarchy = bool(native_profile.materialize_hierarchy)
            self.native_materialize_horn_safe_domain_range = bool(native_profile.materialize_horn_safe_domain_range)
            self.native_materialize_reflexive_properties = bool(native_profile.materialize_reflexive_properties)
            self.native_materialize_sameas = bool(native_profile.materialize_sameas)
            self.native_materialize_haskey_equality = bool(native_profile.materialize_haskey_equality)
            self.native_materialize_target_roles = bool(native_profile.materialize_target_roles)
            self.native_enable_negative_verification = bool(native_profile.enable_negative_verification)
            try:
                self.native_dataset = load_reasoning_dataset(
                    schema_paths=schema_list,
                    data_paths=data_list,
                    data_loader=self.data_loader,
                    rdf_compatibility="forbid",
                    include_literals=self._effective_include_literals(self.profile),
                    materialize_hierarchy=bool(self.native_materialize_hierarchy),
                    materialize_atomic_domain_range=self.native_materialize_atomic_domain_range,
                    materialize_horn_safe_domain_range=bool(self.native_materialize_horn_safe_domain_range),
                    materialize_sameas=bool(self.native_materialize_sameas),
                    materialize_haskey_equality=bool(self.native_materialize_haskey_equality),
                    materialize_reflexive_properties=bool(self.native_materialize_reflexive_properties),
                    materialize_target_roles=False,
                    import_schema_individuals=self.native_import_schema_individuals,
                )
                self.schema_graph = None
                self.data_graph = None
                return self
            except ImportError:
                # ``auto`` preserves the existing graceful fallback when the
                # optional native package is unavailable. Explicit fastkg and
                # forbid policies remain strict promises to the caller.
                if compatibility == "forbid" or loader == "fastkg":
                    raise
        if loader in {"auto", "fastkg"}:
            from .native_runtime import require_rdf_compatibility
            require_rdf_compatibility(
                self.rdf_compatibility,
                operation="TensorKG.load_files",
            )
            try:
                self.schema_graph, self.data_graph = load_fastkg_combined_graphs(
                    schema_list,
                    data_list,
                )
                return self
            except ImportError:
                if self.data_loader == "fastkg":
                    raise
        self.schema_graph = load_rdflib_graph(schema_list)
        self.data_graph = load_data_graph(data_list, data_loader=self.data_loader)
        attach_fastkg_native_store_if_available(
            self.data_graph,
            schema_paths=schema_list,
            data_paths=data_list,
            data_loader=self.data_loader,
        )
        return self

    def set_targets(self, targets: Iterable[str | URIRef]) -> "TensorKG":
        self.target_specs = [str(target) for target in targets]
        return self

    def clear_targets(self) -> "TensorKG":
        self.target_specs = []
        return self

    def resolve_targets(
        self,
        targets: Optional[Iterable[str | URIRef]] = None,
        *,
        mode: Optional[str] = None,
    ) -> List[URIRef]:
        if self.native_dataset is not None:
            target_specs = self._normalize_target_specs(targets)
            if target_specs == ["all-named-classes"]:
                return discover_native_runtime_targets(self.native_dataset)
            resolved = [URIRef(spec) for spec in target_specs]
            missing = [term for term in resolved if term not in self.native_dataset.mapping.class_to_idx]
            if missing:
                raise ValueError("Unknown native target class(es): " + ", ".join(map(str, missing)))
            return resolved
        schema_graph, data_graph = self._require_graphs()
        effective_mode = self.mode if mode is None else normalize_engine_mode_name(mode)
        target_specs = self._normalize_target_specs(targets)
        profile_options = apply_engine_profile(
            profile=self.profile,
            materialize_hierarchy=None,
            materialize_horn_safe_domain_range=None,
            materialize_reflexive_properties=None,
            materialize_sameas=None,
            materialize_haskey_equality=None,
            materialize_target_roles=None,
            augment_property_domain_range=None,
            enable_negative_verification=None,
        )
        resolution = resolve_target_classes(
            schema_graph=schema_graph,
            data_graph=data_graph,
            target_class_specs=target_specs,
            engine_mode=effective_mode,
            include_literals=self._effective_include_literals(),
            include_type_edges=self.include_type_edges,
            materialize_hierarchy=profile_options.materialize_hierarchy,
            augment_property_domain_range=profile_options.augment_property_domain_range,
        )
        if resolution.skipped_targets:
            skipped_text = "; ".join(
                f"{target}: {reason}" for target, reason in resolution.skipped_targets
            )
            raise ValueError(f"Some targets could not be compiled in mode {effective_mode}: {skipped_text}")
        return resolution.resolved_targets

    def run(
        self,
        *,
        targets: Optional[Iterable[str | URIRef]] = None,
        mode: Optional[str] = None,
        profile: Optional[str] = None,
    ) -> TensorKGResult:
        effective_profile = self.profile if profile is None else normalize_engine_profile_name(profile)
        effective_mode = self.mode if mode is None else normalize_engine_mode_name(mode)
        target_terms = self.resolve_targets(targets, mode=effective_mode)
        if self.native_dataset is not None:
            if effective_profile != self.profile:
                raise ValueError(
                    "Choose the graph-free profile before load_files(); changing it at run() "
                    "would require rebuilding native preprocessing."
                )
            if effective_mode not in {"admissibility", "scored_semantic_alignment", "stratified", "filtered_admissibility"}:
                raise ValueError(
                    "rdf_compatibility='forbid' currently supports admissibility, "
                    "scored_semantic_alignment, positive stratified EL execution, and "
                    "the positive stabilization stage of filtered_admissibility."
                )
            if self.native_materialize_target_roles:
                materialize_native_runtime_target_roles(self.native_dataset, target_terms)
            if effective_mode in {"stratified", "filtered_admissibility"}:
                if effective_profile not in {"gpu-el-lite", "gpu-el", "gpu-el-full"}:
                    raise ValueError(
                        "graph-free stratified/filtered execution currently supports the EL profiles only; "
                        "negative verification/materialization remains graph-backed."
                    )
                if effective_mode == "stratified":
                    members, scores, compile_ms, eval_ms, iterations = materialize_native_runtime_sufficient_targets(
                        self.native_dataset,
                        target_terms,
                        device=self.device,
                        threshold=self.threshold,
                    )
                else:
                    members, scores, compile_ms, eval_ms, iterations = evaluate_native_runtime_filtered_admissibility(
                        self.native_dataset,
                        target_terms,
                        device=self.device,
                        threshold=self.threshold,
                        enable_negative_verification=bool(self.native_enable_negative_verification),
                    )
            else:
                members, scores, compile_ms, eval_ms = evaluate_native_runtime_targets(
                    self.native_dataset,
                    target_terms,
                    device=self.device,
                    threshold=self.threshold,
                )
                iterations = None
            engine_result = EngineQueryResult(
                backend="native-graph-free",
                elapsed_ms=compile_ms + eval_ms,
                members_by_target=members,
                scores_by_target=scores,
                dataset=self.native_dataset,
                engine_mode=effective_mode,
                materialization_iterations=iterations,
                dag_compile_elapsed_ms=compile_ms,
                dag_eval_elapsed_ms=eval_ms,
                dataset_build_elapsed_ms=(
                    self.native_dataset.preprocessing_timings.dataset_build_elapsed_ms
                    if self.native_dataset.preprocessing_timings is not None
                    else 0.0
                ),
            )
            return TensorKGResult(engine_result=engine_result, target_classes=target_terms)
        schema_graph, data_graph = self._require_graphs()
        profile_options = apply_engine_profile(
            profile=effective_profile,
            materialize_hierarchy=None,
            materialize_horn_safe_domain_range=None,
            materialize_reflexive_properties=None,
            materialize_sameas=None,
            materialize_haskey_equality=None,
            materialize_target_roles=None,
            augment_property_domain_range=None,
            enable_negative_verification=None,
        )
        super_dag = resolve_super_dag_mode("auto", effective_profile)
        engine_result = run_engine_queries(
            schema_graph=schema_graph,
            data_graph=data_graph,
            target_classes=target_terms,
            device=self.device,
            threshold=self.threshold,
            include_literals=self._effective_include_literals(effective_profile),
            include_type_edges=self.include_type_edges,
            materialize_hierarchy=profile_options.materialize_hierarchy,
            materialize_horn_safe_domain_range=profile_options.materialize_horn_safe_domain_range,
            materialize_sameas=profile_options.materialize_sameas,
            materialize_haskey_equality=profile_options.materialize_haskey_equality,
            materialize_reflexive_properties=profile_options.materialize_reflexive_properties,
            materialize_target_roles=profile_options.materialize_target_roles,
            materialize_supported_types=False,
            augment_property_domain_range=profile_options.augment_property_domain_range,
            native_sameas_canonicalization=profile_options.native_sameas_canonicalization,
            engine_mode=effective_mode,
            conflict_policy="suppress_derived_keep_asserted",
            enable_negative_verification=profile_options.enable_negative_verification,
            enable_negative_materialization=profile_options.enable_negative_materialization,
            enable_super_dag=(super_dag == "on"),
        )
        return TensorKGResult(engine_result=engine_result, target_classes=target_terms)

    def materialize(self, *, targets: Optional[Iterable[str | URIRef]] = None) -> TensorKGResult:
        return self.run(targets=targets, mode="stratified")

    def admissibility(self, *, targets: Optional[Iterable[str | URIRef]] = None) -> TensorKGResult:
        return self.run(targets=targets, mode="admissibility")

    def filtered_admissibility(self, *, targets: Optional[Iterable[str | URIRef]] = None) -> TensorKGResult:
        return self.run(targets=targets, mode="filtered_admissibility")

    def score(self, *, targets: Optional[Iterable[str | URIRef]] = None) -> TensorKGResult:
        return self.run(targets=targets, mode="scored_semantic_alignment")

    def _effective_include_literals(self, profile: Optional[str] = None) -> bool:
        if self.include_literals is not None:
            return self.include_literals
        return (profile or self.profile) == "gpu-dl"

    def _normalize_target_specs(
        self,
        targets: Optional[Iterable[str | URIRef]],
    ) -> List[str]:
        if targets is not None:
            normalized = [str(target) for target in targets]
            if normalized:
                return normalized
        if self.target_specs:
            return list(self.target_specs)
        return ["all-named-classes"]

    def _require_graphs(self) -> tuple[Graph, Graph]:
        if self.schema_graph is None or self.data_graph is None:
            raise RuntimeError("No graphs loaded. Call load_graphs(...) or load_files(...) first.")
        return self.schema_graph, self.data_graph
