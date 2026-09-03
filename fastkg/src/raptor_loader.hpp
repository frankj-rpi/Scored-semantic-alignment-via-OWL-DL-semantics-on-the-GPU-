#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct ParsedKG {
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
