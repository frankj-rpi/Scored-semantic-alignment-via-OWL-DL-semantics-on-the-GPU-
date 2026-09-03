#include "raptor_loader.hpp"

#include <raptor2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

static constexpr std::string_view RDF_TYPE =
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";

class Interner {
public:
    int32_t intern(const std::string& s) {
        auto it = ids_.find(s);
        if (it != ids_.end()) {
            return it->second;
        }

        int32_t id = static_cast<int32_t>(terms_.size());
        terms_.push_back(s);
        ids_.emplace(terms_.back(), id);
        return id;
    }

    const std::vector<std::string>& terms() const {
        return terms_;
    }

    size_t size() const {
        return terms_.size();
    }

private:
    std::unordered_map<std::string, int32_t> ids_;
    std::vector<std::string> terms_;
};

struct LoaderState {
    Interner node_interner;
    Interner prop_interner;
    Interner class_interner;
    Interner datatype_interner;

    std::vector<std::vector<std::pair<int32_t, int32_t>>> edges_by_prop;

    std::vector<int32_t> type_node_ids;
    std::vector<int32_t> type_class_ids;

    std::vector<int32_t> literal_datatype_idx;
    std::vector<double> literal_numeric_value;
};

static void ensure_node_metadata(LoaderState& st, int32_t node_id) {
    while (static_cast<size_t>(node_id) >= st.literal_datatype_idx.size()) {
        st.literal_datatype_idx.push_back(-1);
        st.literal_numeric_value.push_back(
            std::numeric_limits<double>::quiet_NaN()
        );
    }
}

static double parse_numeric_or_nan(const std::string& lexical) {
    try {
        size_t consumed = 0;
        double v = std::stod(lexical, &consumed);
        if (consumed == lexical.size()) {
            return v;
        }
    } catch (...) {
    }
    return std::numeric_limits<double>::quiet_NaN();
}

static std::string term_to_string(raptor_term* term) {
    if (!term) {
        return {};
    }

    switch (term->type) {
        case RAPTOR_TERM_TYPE_URI:
            return reinterpret_cast<const char*>(
                raptor_uri_as_string(term->value.uri)
            );

        case RAPTOR_TERM_TYPE_BLANK:
            return std::string("_:") +
                reinterpret_cast<const char*>(term->value.blank.string);

        case RAPTOR_TERM_TYPE_LITERAL:
            return reinterpret_cast<const char*>(term->value.literal.string);

        case RAPTOR_TERM_TYPE_UNKNOWN:
        default:
            return {};
    }
}

static int32_t intern_object_node(LoaderState& st, raptor_term* object) {
    std::string value = term_to_string(object);
    int32_t node_id = st.node_interner.intern(value);
    ensure_node_metadata(st, node_id);

    if (object && object->type == RAPTOR_TERM_TYPE_LITERAL) {
        int32_t datatype_id = -1;

        if (object->value.literal.datatype) {
            std::string datatype =
                reinterpret_cast<const char*>(
                    raptor_uri_as_string(object->value.literal.datatype)
                );
            datatype_id = st.datatype_interner.intern(datatype);
        }

        st.literal_datatype_idx[node_id] = datatype_id;
        st.literal_numeric_value[node_id] = parse_numeric_or_nan(value);
    }

    return node_id;
}

static void on_statement(void* user_data, raptor_statement* statement) {
    auto* st = static_cast<LoaderState*>(user_data);

    std::string p = term_to_string(statement->predicate);

    int32_t s_id = st->node_interner.intern(term_to_string(statement->subject));
    ensure_node_metadata(*st, s_id);

    if (p == RDF_TYPE) {
        int32_t c_id = st->class_interner.intern(term_to_string(statement->object));
        st->type_node_ids.push_back(s_id);
        st->type_class_ids.push_back(c_id);
        return;
    }

    int32_t p_id = st->prop_interner.intern(p);

    if (static_cast<size_t>(p_id) >= st->edges_by_prop.size()) {
        st->edges_by_prop.resize(static_cast<size_t>(p_id) + 1);
    }

    int32_t o_id = intern_object_node(*st, statement->object);

    st->edges_by_prop[p_id].emplace_back(s_id, o_id);
}

static void build_csr_for_edges(
    int32_t num_nodes,
    std::vector<std::pair<int32_t, int32_t>>& edges,
    std::vector<int32_t>& offsets,
    std::vector<int32_t>& neighbors
) {
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

    offsets.assign(static_cast<size_t>(num_nodes) + 1, 0);
    neighbors.resize(edges.size());

    for (auto [src, dst] : edges) {
        offsets[static_cast<size_t>(src) + 1] += 1;
    }

    for (size_t i = 1; i < offsets.size(); ++i) {
        offsets[i] += offsets[i - 1];
    }

    std::vector<int32_t> cursor = offsets;

    for (auto [src, dst] : edges) {
        int32_t pos = cursor[static_cast<size_t>(src)]++;
        neighbors[static_cast<size_t>(pos)] = dst;
    }
}

ParsedKG load_file_as(const std::string& path, const std::string& format) {
    LoaderState st;

    raptor_world* world = raptor_new_world();
    if (!world) {
        throw std::runtime_error("Failed to create Raptor2 world");
    }

    raptor_parser* parser = raptor_new_parser(world, format.c_str());
    if (!parser) {
        raptor_free_world(world);
        throw std::runtime_error("Failed to create Raptor2 "+format+" parser");
    }

    raptor_parser_set_statement_handler(parser, &st, on_statement);

    unsigned char* uri_string = raptor_uri_filename_to_uri_string(path.c_str());

    raptor_uri* file_uri = raptor_new_uri(world, uri_string);
    raptor_uri* base_uri = raptor_new_uri(world, uri_string);

    raptor_free_memory(uri_string);

    int rc = raptor_parser_parse_file(parser, file_uri, base_uri);

    raptor_free_uri(file_uri);
    raptor_free_uri(base_uri);
    raptor_free_parser(parser);
    raptor_free_world(world);

    if (rc != 0) {
        throw std::runtime_error("Raptor2 failed to parse file as "+format+": " + path);
    }

    ParsedKG out;
    out.num_nodes = static_cast<int32_t>(st.node_interner.size());
    out.num_props = static_cast<int32_t>(st.prop_interner.size());
    out.num_classes = static_cast<int32_t>(st.class_interner.size());

    out.node_terms = st.node_interner.terms();
    out.property_terms = st.prop_interner.terms();
    out.class_terms = st.class_interner.terms();
    out.datatype_terms = st.datatype_interner.terms();

    out.literal_datatype_idx = std::move(st.literal_datatype_idx);
    out.literal_numeric_value = std::move(st.literal_numeric_value);

    out.type_node_ids = std::move(st.type_node_ids);
    out.type_class_ids = std::move(st.type_class_ids);

    out.offsets_p.resize(st.edges_by_prop.size());
    out.neighbors_p.resize(st.edges_by_prop.size());

    for (size_t p = 0; p < st.edges_by_prop.size(); ++p) {
        build_csr_for_edges(
            out.num_nodes,
            st.edges_by_prop[p],
            out.offsets_p[p],
            out.neighbors_p[p]
        );
    }

    return out;
}

ParsedKG load_rdfxml_file(const std::string& path) {
  return load_file_as(path,"rdfxml");
}