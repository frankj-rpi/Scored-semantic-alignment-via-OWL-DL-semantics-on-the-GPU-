#include "raptor_loader.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <vector>

namespace py = pybind11;

py::dict parsed_kg_to_python(ParsedKG kg);

template <typename T>
py::array_t<T> move_vector_to_numpy(std::vector<T>&& vec) {
    auto storage = std::make_shared<std::vector<T>>(std::move(vec));

    return py::array_t<T>(
        { static_cast<py::ssize_t>(storage->size()) },
        { static_cast<py::ssize_t>(sizeof(T)) },
        storage->data(),
        py::capsule(new std::shared_ptr<std::vector<T>>(storage), [](void* p) {
            delete static_cast<std::shared_ptr<std::vector<T>>*>(p);
        })
    );
}

py::dict load_rdfxml_py(const std::string& path) {
    ParsedKG kg = load_rdfxml_file(path);
    return parsed_kg_to_python(std::move(kg));
}

py::dict load_file_py(const std::string& path, const std::string& syntax) {
    ParsedKG kg = load_file(path, syntax);
    return parsed_kg_to_python(std::move(kg));
}

py::dict load_files_py(const std::vector<std::string>& paths, const std::vector<std::string>& syntaxes) {
    if (!syntaxes.empty() && syntaxes.size() != paths.size()) {
        throw std::invalid_argument("syntaxes must be empty or match paths");
    }
    std::vector<std::string> resolved = syntaxes;
    if (resolved.empty()) resolved.assign(paths.size(), "guess");
    return parsed_kg_to_python(load_files(paths, resolved));
}

py::dict parsed_kg_to_python(ParsedKG kg) {

    py::list offsets_p;
    py::list neighbors_p;

    for (auto& offsets : kg.offsets_p) {
        offsets_p.append(move_vector_to_numpy<int32_t>(std::move(offsets)));
    }

    for (auto& neighbors : kg.neighbors_p) {
        neighbors_p.append(move_vector_to_numpy<int32_t>(std::move(neighbors)));
    }

    py::dict d;
    d["payload_version"] = "native_schema_v2";
    d["num_nodes"] = kg.num_nodes;
    d["num_props"] = kg.num_props;
    d["num_classes"] = kg.num_classes;

    d["offsets_p"] = offsets_p;
    d["neighbors_p"] = neighbors_p;

    d["edge_src"] = move_vector_to_numpy<int32_t>(std::move(kg.edge_src));
    d["edge_prop"] = move_vector_to_numpy<int32_t>(std::move(kg.edge_prop));
    d["edge_dst"] = move_vector_to_numpy<int32_t>(std::move(kg.edge_dst));
    d["edge_file_ids"] = move_vector_to_numpy<int32_t>(std::move(kg.edge_file_ids));

    d["type_node_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.type_node_ids));
    d["type_class_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.type_class_ids));
    d["type_file_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.type_file_ids));
    d["schema_edge_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.schema_edge_ids));
    d["schema_type_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.schema_type_ids));
    d["negative_assertion_sources"] =
        move_vector_to_numpy<int32_t>(std::move(kg.negative_assertion_sources));
    d["negative_assertion_properties"] =
        move_vector_to_numpy<int32_t>(std::move(kg.negative_assertion_properties));
    d["negative_assertion_targets"] =
        move_vector_to_numpy<int32_t>(std::move(kg.negative_assertion_targets));
    d["negative_assertion_file_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.negative_assertion_file_ids));
    d["negative_type_sources"] =
        move_vector_to_numpy<int32_t>(std::move(kg.negative_type_sources));
    d["negative_type_class_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.negative_type_class_ids));
    d["negative_type_file_ids"] =
        move_vector_to_numpy<int32_t>(std::move(kg.negative_type_file_ids));

    d["literal_datatype_idx"] =
        move_vector_to_numpy<int32_t>(std::move(kg.literal_datatype_idx));
    d["literal_numeric_value"] =
        move_vector_to_numpy<double>(std::move(kg.literal_numeric_value));

    d["node_terms"] = std::move(kg.node_terms);
    d["property_terms"] = std::move(kg.property_terms);
    d["class_terms"] = std::move(kg.class_terms);
    d["datatype_terms"] = std::move(kg.datatype_terms);

    return d;
}

PYBIND11_MODULE(_fastkg, m) {
    m.doc() = "Fast RDF parser to CSR arrays using Raptor2";
    m.def("load_rdfxml", &load_rdfxml_py, py::arg("path"));
    m.def("load_file", &load_file_py, py::arg("path"), py::arg("syntax") = "guess");
    m.def("load_files", &load_files_py, py::arg("paths"), py::arg("syntaxes") = std::vector<std::string>{});
}
