"""Small CI smoke checks for the Phase D native-runtime boundary."""
from __future__ import annotations

import argparse
from rdflib import URIRef

from .native_preprocessing_parity import (
    assert_native_sufficient_rule_closure_parity,
    assert_native_sufficient_rule_dag_parity,
    assert_native_unsupported_sufficient_shape_parity,
    assert_phase_c_native_schema_acceptance,
)
from .ontology_parse import (
    evaluate_native_runtime_targets,
    load_reasoning_dataset,
    materialize_native_runtime_negative_class_inferences,
    materialize_native_runtime_target_roles,
    materialize_negative_class_inferences,
)


_SCHEMA = ["data/toys/toy_target_role_closure_schema.ttl"]
_DATA = ["data/toys/toy_target_role_closure_data.ttl"]
_TARGET = "http://example.org/target-role-closure#Target"
_SUPER_PROPERTY = "http://example.org/target-role-closure#superP"
_REFLEXIVE_SCHEMA = ["data/toys/reflexive_people.owl.ttl"]
_REFLEXIVE_DATA = ["data/toys/reflexive_people_data.ttl"]
_REFLEXIVE_PROPERTY = "http://example.org/reflexive#knowsSelf"
_SAMEAS_SCHEMA = ["data/toys/toy_sameas_nominal_schema.ttl"]
_SAMEAS_DATA = ["data/toys/toy_sameas_nominal_data.ttl"]
_SAMEAS_PROPERTY = "http://example.org/sameas-nominal#likes"
_ATOMIC_DOMAIN_RANGE_SCHEMA = ["data/toys/toy_atomic_domain_range_schema.ttl"]
_ATOMIC_DOMAIN_RANGE_DATA = ["data/toys/toy_atomic_domain_range_data.ttl"]
_SEED_SUPER = "http://example.org/atomic-domain-range#SeedSuper"
_RANGE_SUPER = "http://example.org/atomic-domain-range#RangeSuper"
_HORN_SCHEMA = ["data/toys/domain_range_horn.owl.ttl"]
_HORN_DATA = ["data/toys/domain_range_horn_data.ttl"]
_HORN_VERIFIED = "http://example.org/domainrangehorn#Verified"
_SCHEMA_INDIVIDUAL_SCHEMA = ["data/toys/toy_schema_individual_closure_schema.ttl"]
_SCHEMA_INDIVIDUAL_DATA = ["data/toys/toy_schema_individual_closure_data.ttl"]
_SINGLETON_SCHEMA = ["data/toys/toy_singleton_nominal_schema.ttl"]
_SINGLETON_DATA = ["data/toys/toy_singleton_nominal_data.ttl"]
_HASKEY_SCHEMA = ["data/toys/toy_haskey_schema.ttl"]
_HASKEY_DATA = ["data/toys/toy_haskey_data.ttl"]
_STRATIFIED_SCHEMA = ["data/toys/toy_subclass_saturation_schema.ttl"]
_STRATIFIED_DATA = ["data/toys/toy_subclass_saturation_data.ttl"]
_STRATIFIED_TARGET = "http://example.org/subclass-saturation#Target"
_NEGATIVE_BLOCKER_SCHEMA = ["data/toys/toy_disjoint_blocker_schema.ttl"]
_NEGATIVE_BLOCKER_DATA = ["data/toys/toy_disjoint_blocker_data.ttl"]
_NEGATIVE_BLOCKER_TARGET = "http://example.org/disjoint-blocker#Target"
_NEGATIVE_CLOSURE_FIXTURES = (
    ("data/toys/toy_negative_contrapositive_schema.ttl", "data/toys/toy_negative_contrapositive_data.ttl"),
    ("data/toys/toy_negative_contrapositive_one_sided_schema.ttl", "data/toys/toy_negative_contrapositive_one_sided_data.ttl"),
    ("data/toys/toy_negative_contrapositive_disjoint_only_schema.ttl", "data/toys/toy_negative_contrapositive_disjoint_only_data.ttl"),
    ("data/toys/toy_negative_assertion_schema.ttl", "data/toys/toy_negative_assertion_data.ttl"),
    ("data/toys/toy_negative_conclusion_schema.ttl", "data/toys/toy_negative_conclusion_data.ttl"),
    ("data/toys/toy_negative_demorgan_probe_schema.ttl", "data/toys/toy_negative_demorgan_probe_data.ttl"),
    ("data/toys/toy_negative_demorgan_forward_gap_schema.ttl", "data/toys/toy_negative_demorgan_forward_gap_data.ttl"),
)


def run_native_graph_free_smoke() -> None:
    dataset = load_reasoning_dataset(
        schema_paths=_SCHEMA,
        data_paths=_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=False,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    if dataset.schema_graph is not None or dataset.data_graph is not None or dataset.ontology_graph is not None:
        raise AssertionError("native graph-free smoke unexpectedly materialized a compatibility Graph")
    members, scores, _compile_ms, _eval_ms = evaluate_native_runtime_targets(dataset, [_TARGET])
    if _TARGET not in {str(term) for term in scores} or _TARGET not in {str(term) for term in members}:
        raise AssertionError("native graph-free smoke did not evaluate the requested target")
    materialize_native_runtime_target_roles(dataset, [_TARGET])
    inverse_r = dataset.mapping.prop_to_idx[URIRef("http://example.org/target-role-closure#inverseR")]
    c = dataset.mapping.node_to_idx[URIRef("http://example.org/target-role-closure#c")]
    a = dataset.mapping.node_to_idx[URIRef("http://example.org/target-role-closure#a")]
    if not any(int(src) == c and int(prop) == inverse_r and int(dst) == a for src, prop, dst in zip(dataset.native_abox.edge_src, dataset.native_abox.edge_prop, dataset.native_abox.edge_dst)):
        raise AssertionError("native graph-free target-role closure missed inverse chain consequence")

    hierarchy_dataset = load_reasoning_dataset(
        schema_paths=_SCHEMA,
        data_paths=_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=True,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    super_property = hierarchy_dataset.mapping.prop_to_idx.get(URIRef(_SUPER_PROPERTY))
    if super_property is None or not (hierarchy_dataset.native_abox.edge_prop == super_property).any():
        raise AssertionError("native graph-free hierarchy closure missed the subproperty consequence")
    if hierarchy_dataset.preprocessing_timings.native_abox_hierarchy_elapsed_ms <= 0.0:
        raise AssertionError("native graph-free hierarchy timing was not recorded")

    reflexive_dataset = load_reasoning_dataset(
        schema_paths=_REFLEXIVE_SCHEMA,
        data_paths=_REFLEXIVE_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=False,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=True,
        materialize_target_roles=False,
    )
    reflexive_prop = reflexive_dataset.mapping.prop_to_idx.get(URIRef(_REFLEXIVE_PROPERTY))
    alice = reflexive_dataset.mapping.node_to_idx.get(URIRef("http://example.org/reflexive#alice"))
    if reflexive_prop is None or alice is None or not any(
        int(src) == alice and int(prop) == reflexive_prop and int(dst) == alice
        for src, prop, dst in zip(
            reflexive_dataset.native_abox.edge_src,
            reflexive_dataset.native_abox.edge_prop,
            reflexive_dataset.native_abox.edge_dst,
        )
    ):
        raise AssertionError("native graph-free reflexive closure missed alice's self edge")
    if reflexive_dataset.preprocessing_timings.native_abox_reflexive_elapsed_ms <= 0.0:
        raise AssertionError("native graph-free reflexive timing was not recorded")

    sameas_dataset = load_reasoning_dataset(
        schema_paths=_SAMEAS_SCHEMA,
        data_paths=_SAMEAS_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=False,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=True,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    likes = sameas_dataset.mapping.prop_to_idx.get(URIRef(_SAMEAS_PROPERTY))
    bob = sameas_dataset.mapping.node_to_idx.get(URIRef("http://example.org/sameas-nominal#bob"))
    anchor = sameas_dataset.mapping.node_to_idx.get(URIRef("http://example.org/sameas-nominal#anchor"))
    if likes is None or bob is None or anchor is None or not any(
        int(src) == bob and int(prop) == likes and int(dst) == anchor
        for src, prop, dst in zip(
            sameas_dataset.native_abox.edge_src,
            sameas_dataset.native_abox.edge_prop,
            sameas_dataset.native_abox.edge_dst,
        )
    ):
        raise AssertionError("native graph-free sameAs closure missed the alias-propagated edge")
    if sameas_dataset.preprocessing_timings.sameas_elapsed_ms <= 0.0:
        raise AssertionError("native graph-free sameAs timing was not recorded")

    domain_range_dataset = load_reasoning_dataset(
        schema_paths=_ATOMIC_DOMAIN_RANGE_SCHEMA,
        data_paths=_ATOMIC_DOMAIN_RANGE_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=True,
        materialize_atomic_domain_range=True,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    source = domain_range_dataset.mapping.node_to_idx[URIRef("http://example.org/atomic-domain-range#source")]
    target = domain_range_dataset.mapping.node_to_idx[URIRef("http://example.org/atomic-domain-range#target")]
    for node, class_term in ((source, _SEED_SUPER), (target, _RANGE_SUPER)):
        class_id = domain_range_dataset.mapping.class_to_idx[URIRef(class_term)]
        if not any(
            int(src) == node and int(cls) == class_id
            for src, cls in zip(domain_range_dataset.native_abox.type_src, domain_range_dataset.native_abox.type_cls)
        ):
            raise AssertionError("native graph-free atomic domain/range closure missed hierarchy-propagated type")
    if domain_range_dataset.preprocessing_timings.native_abox_domain_range_elapsed_ms <= 0.0:
        raise AssertionError("native graph-free atomic domain/range timing was not recorded")

    horn_dataset = load_reasoning_dataset(
        schema_paths=_HORN_SCHEMA,
        data_paths=_HORN_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=True,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=True,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    for term in ("alice", "bob"):
        node = horn_dataset.mapping.node_to_idx[URIRef(f"http://example.org/domainrangehorn#{term}")]
        verified = horn_dataset.mapping.class_to_idx[URIRef(_HORN_VERIFIED)]
        if not any(int(src) == node and int(cls) == verified for src, cls in zip(horn_dataset.native_abox.type_src, horn_dataset.native_abox.type_cls)):
            raise AssertionError("native graph-free Horn domain/range closure missed derived type")
    if horn_dataset.preprocessing_timings.horn_safe_domain_range_elapsed_ms <= 0.0:
        raise AssertionError("native graph-free Horn domain/range timing was not recorded")

    schema_individual_dataset = load_reasoning_dataset(
        schema_paths=_SCHEMA_INDIVIDUAL_SCHEMA,
        data_paths=_SCHEMA_INDIVIDUAL_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        import_schema_individuals=True,
        materialize_hierarchy=False,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    bob = schema_individual_dataset.mapping.node_to_idx[URIRef("http://example.org/schema-individual-closure#bob")]
    carol = schema_individual_dataset.mapping.node_to_idx[URIRef("http://example.org/schema-individual-closure#carol")]
    knows = schema_individual_dataset.mapping.prop_to_idx[URIRef("http://example.org/schema-individual-closure#knows")]
    if not any(int(src) == bob and int(prop) == knows and int(dst) == carol for src, prop, dst in zip(schema_individual_dataset.native_abox.edge_src, schema_individual_dataset.native_abox.edge_prop, schema_individual_dataset.native_abox.edge_dst)):
        raise AssertionError("native graph-free schema-individual closure missed recursive imported assertion")
    if schema_individual_dataset.preprocessing_timings.schema_individual_import_elapsed_ms <= 0.0:
        raise AssertionError("native graph-free schema-individual import timing was not recorded")

    singleton_dataset = load_reasoning_dataset(
        schema_paths=_SINGLETON_SCHEMA,
        data_paths=_SINGLETON_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=False,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=True,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    anchor = singleton_dataset.mapping.node_to_idx[URIRef("http://example.org/singleton-nominal#anchor")]
    obj = singleton_dataset.mapping.node_to_idx[URIRef("http://example.org/singleton-nominal#object")]
    prop = singleton_dataset.mapping.prop_to_idx[URIRef("http://example.org/singleton-nominal#p")]
    if not any(int(src) == anchor and int(pred) == prop and int(dst) == obj for src, pred, dst in zip(singleton_dataset.native_abox.edge_src, singleton_dataset.native_abox.edge_prop, singleton_dataset.native_abox.edge_dst)):
        raise AssertionError("native graph-free singleton-nominal equality missed propagated assertion")

    haskey_dataset = load_reasoning_dataset(
        schema_paths=_HASKEY_SCHEMA,
        data_paths=_HASKEY_DATA,
        data_loader="fastkg",
        rdf_compatibility="forbid",
        materialize_hierarchy=False,
        materialize_atomic_domain_range=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=True,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
    )
    keyed_object = haskey_dataset.mapping.node_to_idx[URIRef("http://example.org/haskey#object")]
    keyed_prop = haskey_dataset.mapping.prop_to_idx[URIRef("http://example.org/haskey#p")]
    if not any(int(src) == haskey_dataset.mapping.node_to_idx[URIRef("http://example.org/haskey#alias")] and int(pred) == keyed_prop and int(dst) == keyed_object for src, pred, dst in zip(haskey_dataset.native_abox.edge_src, haskey_dataset.native_abox.edge_prop, haskey_dataset.native_abox.edge_dst)):
        raise AssertionError("native graph-free HasKey equality missed propagated assertion")

    # Exercise the same contract through the public API, not only the lower
    # level dataset/evaluation helpers.
    from .api import TensorKG
    result = (
        TensorKG(
            profile="gpu-el-lite",
            mode="admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
            native_materialize_hierarchy=True,
        )
        .load_files(schema_paths=_SCHEMA, data_paths=_DATA)
        .run(targets=[_TARGET])
    )
    if result.dataset.schema_graph is not None or result.engine_result.backend != "native-graph-free":
        raise AssertionError("public graph-free API smoke used the compatibility path")
    nominal_result = (
        TensorKG(
            profile="gpu-el-lite",
            # This target depends on the derived ``Selected`` type, so use
            # the positive materialization mode rather than one-shot
            # admissibility evaluation.
            mode="stratified",
            data_loader="fastkg",
            rdf_compatibility="forbid",
            # EL-Lite intentionally leaves sameAs closure disabled by
            # default.  This smoke is specifically checking nominal/equality
            # propagation, so request that optional native pass explicitly.
            native_materialize_sameas=True,
        )
        .load_files(schema_paths=_SAMEAS_SCHEMA, data_paths=_SAMEAS_DATA)
        .run(targets=["http://example.org/sameas-nominal#LikesSelected"])
    )
    if URIRef("http://example.org/sameas-nominal#carol") not in nominal_result.members_for(
        "http://example.org/sameas-nominal#LikesSelected"
    ):
        raise AssertionError("native graph-free dependency materialization missed nominal-derived target")
    singleton_api = (
        TensorKG(
            profile="gpu-el-lite",
            mode="admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
            native_materialize_sameas=True,
        )
        .load_files(schema_paths=_SINGLETON_SCHEMA, data_paths=_SINGLETON_DATA)
    )
    singleton_abox = singleton_api.native_dataset.native_abox
    singleton_mapping = singleton_api.native_dataset.mapping
    api_anchor = singleton_mapping.node_to_idx[URIRef("http://example.org/singleton-nominal#anchor")]
    api_obj = singleton_mapping.node_to_idx[URIRef("http://example.org/singleton-nominal#object")]
    api_prop = singleton_mapping.prop_to_idx[URIRef("http://example.org/singleton-nominal#p")]
    if singleton_abox is None or not any(
        int(src) == api_anchor and int(pred) == api_prop and int(dst) == api_obj
        for src, pred, dst in zip(singleton_abox.edge_src, singleton_abox.edge_prop, singleton_abox.edge_dst)
    ):
        raise AssertionError("public graph-free singleton-nominal equality missed propagated assertion")
    haskey_api = (
        TensorKG(
            profile="gpu-el-lite",
            mode="admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
            native_materialize_haskey_equality=True,
        )
        .load_files(schema_paths=_HASKEY_SCHEMA, data_paths=_HASKEY_DATA)
    )
    haskey_abox = haskey_api.native_dataset.native_abox
    haskey_mapping = haskey_api.native_dataset.mapping
    api_keyed_alias = haskey_mapping.node_to_idx[URIRef("http://example.org/haskey#alias")]
    api_keyed_object = haskey_mapping.node_to_idx[URIRef("http://example.org/haskey#object")]
    api_keyed_prop = haskey_mapping.prop_to_idx[URIRef("http://example.org/haskey#p")]
    if haskey_abox is None or not any(
        int(src) == api_keyed_alias and int(pred) == api_keyed_prop and int(dst) == api_keyed_object
        for src, pred, dst in zip(haskey_abox.edge_src, haskey_abox.edge_prop, haskey_abox.edge_dst)
    ):
        raise AssertionError("public graph-free HasKey equality missed propagated assertion")
    profile_sameas = (
        TensorKG(
            profile="gpu-el",
            mode="admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
        )
        .load_files(schema_paths=_SINGLETON_SCHEMA, data_paths=_SINGLETON_DATA)
    )
    profile_sameas_abox = profile_sameas.native_dataset.native_abox
    profile_sameas_mapping = profile_sameas.native_dataset.mapping
    profile_anchor = profile_sameas_mapping.node_to_idx[URIRef("http://example.org/singleton-nominal#anchor")]
    profile_obj = profile_sameas_mapping.node_to_idx[URIRef("http://example.org/singleton-nominal#object")]
    profile_prop = profile_sameas_mapping.prop_to_idx[URIRef("http://example.org/singleton-nominal#p")]
    if profile_sameas_abox is None or not any(
        int(src) == profile_anchor and int(pred) == profile_prop and int(dst) == profile_obj
        for src, pred, dst in zip(profile_sameas_abox.edge_src, profile_sameas_abox.edge_prop, profile_sameas_abox.edge_dst)
    ):
        raise AssertionError("gpu-el profile did not enable graph-free sameAs by default")
    profile_haskey = (
        TensorKG(
            profile="gpu-el-full",
            mode="admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
        )
        .load_files(schema_paths=_HASKEY_SCHEMA, data_paths=_HASKEY_DATA)
    )
    profile_haskey_abox = profile_haskey.native_dataset.native_abox
    profile_haskey_mapping = profile_haskey.native_dataset.mapping
    profile_keyed_alias = profile_haskey_mapping.node_to_idx[URIRef("http://example.org/haskey#alias")]
    profile_keyed_object = profile_haskey_mapping.node_to_idx[URIRef("http://example.org/haskey#object")]
    profile_keyed_prop = profile_haskey_mapping.prop_to_idx[URIRef("http://example.org/haskey#p")]
    if profile_haskey_abox is None or not any(
        int(src) == profile_keyed_alias and int(pred) == profile_keyed_prop and int(dst) == profile_keyed_object
        for src, pred, dst in zip(profile_haskey_abox.edge_src, profile_haskey_abox.edge_prop, profile_haskey_abox.edge_dst)
    ):
        raise AssertionError("gpu-el-full profile did not enable graph-free HasKey equality by default")
    # Production GPU-DL equality-trigger parity: compare expanded logical
    # edges after stratified execution, not merely final class members.
    for schema_paths, data_paths, target in (
        (_SINGLETON_SCHEMA, _SINGLETON_DATA, "http://example.org/singleton-nominal#Singleton"),
        (_HASKEY_SCHEMA, _HASKEY_DATA, "http://example.org/haskey#Person"),
    ):
        def expanded_edges(result):
            abox = result.dataset.native_abox
            mapping = result.dataset.mapping
            return {
                (str(mapping.node_terms[int(src)]), str(mapping.prop_terms[int(prop)]), str(mapping.node_terms[int(dst)]))
                for src, prop, dst in zip(abox.edge_src, abox.edge_prop, abox.edge_dst)
            }
        fastkg = TensorKG(profile="gpu-dl", mode="stratified", device="cpu", data_loader="fastkg", rdf_compatibility="required").load_files(schema_paths=schema_paths, data_paths=data_paths).run(targets=[target])
        rdflib = TensorKG(profile="gpu-dl", mode="stratified", device="cpu", data_loader="rdflib", rdf_compatibility="required").load_files(schema_paths=schema_paths, data_paths=data_paths).run(targets=[target])
        if expanded_edges(fastkg) != expanded_edges(rdflib):
            raise AssertionError(f"GPU-DL equality-expanded edge parity failed: {target}")
        def status_snapshot(result):
            stratified = result.engine_result.stratified_result
            return (
                {(str(node), str(cls)) for node, cls in stratified.positive_result.inferred_assertions},
                {(str(item.node_term), str(item.target_class), str(item.blocker_class)) for item in stratified.negative_result.blocked_assertions},
                {(str(item.node_term), str(item.target_class), str(item.blocker_class)) for item in stratified.negative_result.conflicting_positive_assertions},
                {(str(item.node_term), str(item.target_class), item.asserted, item.positively_derived, item.blocked, item.conflicted) for item in stratified.assignment_statuses},
            )
        if status_snapshot(fastkg) != status_snapshot(rdflib):
            raise AssertionError(f"GPU-DL equality-trigger status parity failed: {target}")
        equality_iterations = [
            timing for timing in fastkg.engine_result.stratified_result.positive_result.timings.iteration_timings
            # Equality can fire during initial native lowering before a DAG
            # produces a new type assertion, so assertion-update time is not
            # a reliable equality marker.
            if timing.sameas_elapsed_ms > 0.0
        ]
        # The first iteration may build its initial dataset before evaluating
        # a trigger.  Native saturation must not add a *second* refresh after
        # that trigger has fired.
        if not equality_iterations or any(
            timing.dataset_refresh_count > 1
            or timing.native_abox_lowering_all_native is not True
            for timing in equality_iterations
        ):
            raise AssertionError(f"GPU-DL native equality trigger rebuilt a compatibility dataset: {target}")
    stratified_result = (
        TensorKG(
            profile="gpu-el-lite",
            mode="stratified",
            data_loader="fastkg",
            rdf_compatibility="forbid",
        )
        .load_files(schema_paths=_STRATIFIED_SCHEMA, data_paths=_STRATIFIED_DATA)
        .run(targets=[_STRATIFIED_TARGET])
    )
    if URIRef("http://example.org/subclass-saturation#alice") not in stratified_result.members_for(_STRATIFIED_TARGET):
        raise AssertionError("graph-free stratified EL execution missed sufficient-condition closure")
    if not stratified_result.engine_result.materialization_iterations:
        raise AssertionError("graph-free stratified EL execution did not report its fixpoint iterations")
    stratified_reference = (
        TensorKG(
            profile="gpu-el-lite",
            mode="stratified",
            data_loader="rdflib",
            rdf_compatibility="required",
        )
        .load_files(schema_paths=_STRATIFIED_SCHEMA, data_paths=_STRATIFIED_DATA)
        .run(targets=[_STRATIFIED_TARGET])
    )
    if stratified_result.members_for(_STRATIFIED_TARGET) != stratified_reference.members_for(_STRATIFIED_TARGET):
        raise AssertionError("graph-free stratified EL parity failed")
    auto_result = (
        TensorKG(profile="gpu-el-lite", mode="stratified")
        .load_files(schema_paths=_STRATIFIED_SCHEMA, data_paths=_STRATIFIED_DATA)
        .run(targets=[_STRATIFIED_TARGET])
    )
    if auto_result.engine_result.backend != "native-graph-free":
        raise AssertionError("supported TensorKG auto route did not prefer graph-free fastkg execution")
    if auto_result.members_for(_STRATIFIED_TARGET) != stratified_reference.members_for(_STRATIFIED_TARGET):
        raise AssertionError("TensorKG auto graph-free route parity failed")
    filtered_result = (
        TensorKG(
            profile="gpu-el-lite",
            mode="filtered_admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
        )
        .load_files(schema_paths=_SAMEAS_SCHEMA, data_paths=_SAMEAS_DATA)
        .run(targets=["http://example.org/sameas-nominal#LikesSelected"])
    )
    if URIRef("http://example.org/sameas-nominal#carol") not in filtered_result.members_for(
        "http://example.org/sameas-nominal#LikesSelected"
    ):
        raise AssertionError("graph-free filtered admissibility missed its stable candidate")
    if not filtered_result.engine_result.materialization_iterations:
        raise AssertionError("graph-free filtered admissibility did not report stabilization iterations")
    filtered_reference = (
        TensorKG(
            profile="gpu-el-lite",
            mode="filtered_admissibility",
            data_loader="rdflib",
            rdf_compatibility="required",
        )
        .load_files(schema_paths=_SAMEAS_SCHEMA, data_paths=_SAMEAS_DATA)
        .run(targets=["http://example.org/sameas-nominal#LikesSelected"])
    )
    if filtered_result.members_for("http://example.org/sameas-nominal#LikesSelected") != filtered_reference.members_for(
        "http://example.org/sameas-nominal#LikesSelected"
    ):
        raise AssertionError("graph-free filtered admissibility stabilization parity failed")
    negative_filtered_result = (
        TensorKG(
            profile="gpu-el-lite",
            mode="filtered_admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
            native_enable_negative_verification=True,
        )
        .load_files(schema_paths=_NEGATIVE_BLOCKER_SCHEMA, data_paths=_NEGATIVE_BLOCKER_DATA)
        .run(targets=[_NEGATIVE_BLOCKER_TARGET])
    )
    if negative_filtered_result.members_for(_NEGATIVE_BLOCKER_TARGET):
        raise AssertionError("graph-free negative blocker recheck did not remove the disjoint candidate")
    from .ontology_parse import load_rdflib_graph
    from .oracle_compare import run_engine_queries
    negative_reference = run_engine_queries(
        schema_graph=load_rdflib_graph(_NEGATIVE_BLOCKER_SCHEMA),
        data_graph=load_rdflib_graph(_NEGATIVE_BLOCKER_DATA),
        target_classes=[URIRef(_NEGATIVE_BLOCKER_TARGET)],
        device="cpu",
        include_literals=True,
        materialize_hierarchy=False,
        materialize_horn_safe_domain_range=False,
        materialize_sameas=False,
        materialize_haskey_equality=False,
        materialize_reflexive_properties=False,
        materialize_target_roles=False,
        augment_property_domain_range=False,
        engine_mode="filtered_admissibility",
        enable_negative_verification=True,
        enable_negative_materialization=False,
    )
    if negative_filtered_result.members_for(_NEGATIVE_BLOCKER_TARGET) != negative_reference.members_by_target[
        URIRef(_NEGATIVE_BLOCKER_TARGET)
    ]:
        raise AssertionError("graph-free negative blocker recheck parity failed")
    def normalize_negative(result):
        return (
            {(str(node), str(cls)) for node, cls in result.inferred_positive_assertions},
            {(str(item.node_term), str(item.target_class), str(item.blocker_class))
             for item in result.blocked_assertions},
            {(str(node), str(cls)) for node, cls in result.conflicting_positive_assertions},
        )

    for schema_path, data_path in _NEGATIVE_CLOSURE_FIXTURES:
        native_negative_dataset = load_reasoning_dataset(
            schema_paths=[schema_path], data_paths=[data_path], data_loader="fastkg",
            rdf_compatibility="forbid", materialize_hierarchy=False,
            materialize_atomic_domain_range=False, materialize_horn_safe_domain_range=False,
            materialize_sameas=False, materialize_haskey_equality=False,
            materialize_reflexive_properties=False, materialize_target_roles=False,
        )
        reference_negative_dataset = load_reasoning_dataset(
            schema_paths=[schema_path], data_paths=[data_path], data_loader="rdflib",
            materialize_hierarchy=False, materialize_horn_safe_domain_range=False,
            materialize_sameas=False, materialize_haskey_equality=False,
            materialize_reflexive_properties=False, materialize_target_roles=False,
        )
        native_negative = materialize_native_runtime_negative_class_inferences(native_negative_dataset)
        reference_negative = materialize_negative_class_inferences(dataset=reference_negative_dataset)
        if normalize_negative(native_negative) != normalize_negative(reference_negative):
            raise AssertionError(f"native GPU-DL negative closure parity failed: {data_path}")
        negative_targets = sorted(
            {
                class_term
                for _node, class_term in native_negative.inferred_positive_assertions
            }
            | {item.target_class for item in native_negative.blocked_assertions},
            key=str,
        )
        if negative_targets:
            fastkg_result = (
                TensorKG(
                    profile="gpu-dl", mode="stratified", device="cpu",
                    data_loader="fastkg", rdf_compatibility="required",
                )
                .load_files(schema_paths=[schema_path], data_paths=[data_path])
                .run(targets=negative_targets)
            )
            rdflib_result = (
                TensorKG(
                    profile="gpu-dl", mode="stratified", device="cpu",
                    data_loader="rdflib", rdf_compatibility="required",
                )
                .load_files(schema_paths=[schema_path], data_paths=[data_path])
                .run(targets=negative_targets)
            )
            for target in negative_targets:
                if fastkg_result.members_for(target) != rdflib_result.members_for(target):
                    raise AssertionError(
                        f"native GPU-DL production parity failed: {data_path}, target={target}"
                    )
    discovered = (
        TensorKG(
            profile="gpu-el-lite",
            mode="admissibility",
            data_loader="fastkg",
            rdf_compatibility="forbid",
        )
        .load_files(schema_paths=_SCHEMA, data_paths=_DATA)
        .resolve_targets()
    )
    if _TARGET not in {str(term) for term in discovered}:
        raise AssertionError("native graph-free target discovery missed the declared target")


def run_validation_smoke() -> None:
    assert_phase_c_native_schema_acceptance(
        ["data/owl2bench/UNIV-BENCH-OWL2EL.owl"],
        ["data/owl2bench/OWL2EL-1.owl"],
        [
            "http://benchmark/OWL2Bench#Student",
            "http://benchmark/OWL2Bench#Football",
            "http://benchmark/OWL2Bench#PGStudent",
        ],
        mixed_schema_paths=["data/toys/toy_schema_individual_closure_schema.ttl"],
        mixed_data_paths=["data/toys/toy_schema_individual_closure_data.ttl"],
    )
    for schema_path in (
        "data/owl2bench/OWL2EL-1.owl",
        "data/owl2bench/OWL2DL-1.owl",
        "data/toys/toy_negative_conclusion_schema.ttl",
    ):
        assert_native_unsupported_sufficient_shape_parity([schema_path])
    assert_native_sufficient_rule_dag_parity(
        ["data/toys/toy_target_role_closure_schema.ttl"],
        ["data/toys/toy_target_role_closure_data.ttl"],
        ["http://example.org/target-role-closure#Target"],
    )
    assert_native_sufficient_rule_dag_parity(
        ["data/toys/toy_datatype_facet_schema.ttl"],
        ["data/toys/toy_datatype_facet_data.ttl"],
        ["http://example.org/datatype-facet#Adult"],
    )
    assert_native_sufficient_rule_dag_parity(
        ["data/toys/toy_hobby_chain_schema.ttl"],
        ["data/toys/toy_hobby_chain_data.ttl"],
        ["http://example.org/hobby#PeopleWithHobbyFanFanFan"],
    )
    assert_native_sufficient_rule_dag_parity(
        ["data/toys/toy_disjunction_chain_schema.ttl"],
        ["data/toys/toy_disjunction_chain_data.ttl"],
        ["http://example.org/disjunction-chain#Covered"],
    )
    assert_native_sufficient_rule_closure_parity(
        ["data/toys/toy_target_role_closure_schema.ttl"],
        ["data/toys/toy_target_role_closure_data.ttl"],
        ["http://example.org/target-role-closure#Target"],
    )
    assert_native_sufficient_rule_closure_parity(
        ["data/toys/toy_disjunction_chain_schema.ttl"],
        ["data/toys/toy_disjunction_chain_data.ttl"],
        ["http://example.org/disjunction-chain#Covered"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("native-graph-free", "validation", "all"), default="all")
    args = parser.parse_args()
    if args.mode in {"native-graph-free", "all"}:
        run_native_graph_free_smoke()
        print("native graph-free smoke: PASS")
    if args.mode in {"validation", "all"}:
        run_validation_smoke()
        print("validation compatibility smoke: PASS")


if __name__ == "__main__":
    main()
