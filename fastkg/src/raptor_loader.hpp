#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ParsedKG {
    // ``native_schema_v1`` extends the original ABox payload without changing
    // any existing term or assertion IDs.
    int32_t payload_version = 1;
    int32_t num_nodes = 0;
    int32_t num_props = 0;
    int32_t num_classes = 0;

    std::vector<std::vector<int32_t>> offsets_p;
    std::vector<std::vector<int32_t>> neighbors_p;

    // De-duplicated COO edge view.  This matches TensorKG's NativeABox
    // handoff and avoids expanding CSR again in Python.
    std::vector<int32_t> edge_src;
    std::vector<int32_t> edge_prop;
    std::vector<int32_t> edge_dst;
    std::vector<int32_t> edge_file_ids;

    // Sparse type representation first. Easier and safer than dense.
    std::vector<int32_t> type_node_ids;
    std::vector<int32_t> type_class_ids;
    std::vector<int32_t> type_file_ids;

    // Indexes into the canonical COO/type arrays for RDF/OWL/RDFS structural
    // facts.  They provide a schema view over the same global IDs rather than
    // a second parsed graph.
    std::vector<int32_t> schema_edge_ids;
    std::vector<int32_t> schema_type_ids;

    // Semantic records decoded from owl:NegativePropertyAssertion structural
    // triples.  The property is a property-vocabulary ID; source/target are
    // node IDs.  No TensorKG-specific helper predicate is encoded here.
    std::vector<int32_t> negative_assertion_sources;
    std::vector<int32_t> negative_assertion_properties;
    std::vector<int32_t> negative_assertion_targets;
    std::vector<int32_t> negative_assertion_file_ids;

    // Normalized negative rdf:type assertions.  Targets are class-vocabulary
    // IDs, allowing TensorKG to feed its negative closure without decoding
    // structural blank nodes in Python.
    std::vector<int32_t> negative_type_sources;
    std::vector<int32_t> negative_type_class_ids;
    std::vector<int32_t> negative_type_file_ids;

    std::vector<int32_t> literal_datatype_idx;
    std::vector<double> literal_numeric_value;

    std::vector<std::string> node_terms;
    std::vector<std::string> property_terms;
    std::vector<std::string> class_terms;
    std::vector<std::string> datatype_terms;
};

ParsedKG load_rdfxml_file(const std::string& path);
ParsedKG load_file(const std::string& path, const std::string& format);
ParsedKG load_files(const std::vector<std::string>& paths, const std::vector<std::string>& formats);
