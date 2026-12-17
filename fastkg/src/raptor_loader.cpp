#include "raptor_loader.hpp"

#include <raptor2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

static constexpr std::string_view RDF_TYPE =
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
static constexpr std::string_view RDF_LANG_STRING =
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#langString";
static constexpr std::string_view XSD_STRING =
    "http://www.w3.org/2001/XMLSchema#string";
static constexpr std::string_view XSD_NS =
    "http://www.w3.org/2001/XMLSchema#";
static constexpr std::string_view RDF_NS =
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
static constexpr std::string_view RDFS_NS =
    "http://www.w3.org/2000/01/rdf-schema#";
static constexpr std::string_view OWL_NS =
    "http://www.w3.org/2002/07/owl#";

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
    std::vector<std::vector<int32_t>> edge_files_by_prop;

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

// Literal metadata is a typed feature, not a lexical heuristic.  In
// particular, ``\"123\"^^xsd:string`` is a string and must not enter a
// numeric datatype-facet comparison merely because std::stod accepts it.
// Keep this set aligned with ontology_parse._NUMERIC_XSD_TYPES.
static bool is_numeric_xsd_datatype(std::string_view datatype) {
    static const std::set<std::string_view> numeric_local_names = {
        "integer", "int", "long", "short", "byte",
        "nonNegativeInteger", "nonPositiveInteger", "positiveInteger",
        "negativeInteger", "unsignedLong", "unsignedInt", "unsignedShort",
        "unsignedByte", "decimal", "float", "double",
    };
    if (datatype.size() <= XSD_NS.size() ||
        datatype.compare(0, XSD_NS.size(), XSD_NS) != 0) {
        return false;
    }
    return numeric_local_names.find(datatype.substr(XSD_NS.size())) !=
        numeric_local_names.end();
}

// RDF terms must be interned by their RDF identity, not merely their lexical
// spelling: the URI <urn:x> and literal "urn:x" are distinct nodes, as are
// literals with different language/datatype annotations.  N-Triples is a
// compact, self-describing representation that the Python bridge can restore
// exactly with rdflib's from_n3().
static std::string escape_literal_lexical(const unsigned char* value) {
    std::string out;
    for (const unsigned char* p = value; *p; ++p) {
        switch (*p) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += static_cast<char>(*p); break;
        }
    }
    return out;
}

static std::string term_to_ntriples(const raptor_term* term) {
    if (!term) {
        return {};
    }

    switch (term->type) {
        case RAPTOR_TERM_TYPE_URI:
            return "<" + std::string(reinterpret_cast<const char*>(
                raptor_uri_as_string(term->value.uri))) + ">";

        case RAPTOR_TERM_TYPE_BLANK:
            return std::string("_:") + reinterpret_cast<const char*>(term->value.blank.string);

        case RAPTOR_TERM_TYPE_LITERAL:
            {
                std::string out = "\"" + escape_literal_lexical(term->value.literal.string) + "\"";
                if (term->value.literal.language) {
                    out += "@" + std::string(reinterpret_cast<const char*>(term->value.literal.language));
                } else if (term->value.literal.datatype) {
                    out += "^^<" + std::string(reinterpret_cast<const char*>(
                        raptor_uri_as_string(term->value.literal.datatype))) + ">";
                } else {
                    // RDF 1.1 canonical form: a plain literal is xsd:string.
                    out += "^^<" + std::string(XSD_STRING) + ">";
                }
                return out;
            }

        case RAPTOR_TERM_TYPE_UNKNOWN:
        default:
            return {};
    }
}

static int32_t intern_object_node(LoaderState& st, raptor_term* object) {
    std::string value = term_to_ntriples(object);
    int32_t node_id = st.node_interner.intern(value);
    ensure_node_metadata(st, node_id);

    if (object && object->type == RAPTOR_TERM_TYPE_LITERAL) {
        int32_t datatype_id = -1;
        std::string datatype;

        if (object->value.literal.language) {
            datatype = std::string(RDF_LANG_STRING);
            datatype_id = st.datatype_interner.intern("<" + datatype + ">");
        } else if (object->value.literal.datatype) {
            datatype =
                reinterpret_cast<const char*>(
                    raptor_uri_as_string(object->value.literal.datatype)
                );
            datatype_id = st.datatype_interner.intern("<" + datatype + ">");
        } else {
            datatype = std::string(XSD_STRING);
            datatype_id = st.datatype_interner.intern("<" + datatype + ">");
        }

        st.literal_datatype_idx[node_id] = datatype_id;
        if (is_numeric_xsd_datatype(datatype)) {
            st.literal_numeric_value[node_id] = parse_numeric_or_nan(
                reinterpret_cast<const char*>(object->value.literal.string)
            );
        }
    }

    return node_id;
}

static bool is_uri_term(const raptor_term* term) {
    return term && term->type == RAPTOR_TERM_TYPE_URI;
}

static bool begins_with(const std::string& value, std::string_view prefix) {
    return value.size() >= prefix.size() &&
        value.compare(0, prefix.size(), prefix.data(), prefix.size()) == 0;
}

static bool is_schema_predicate(const std::string& predicate) {
    static const std::set<std::string> xsd_facet_predicates = {
        "http://www.w3.org/2001/XMLSchema#minInclusive",
        "http://www.w3.org/2001/XMLSchema#minExclusive",
        "http://www.w3.org/2001/XMLSchema#maxInclusive",
        "http://www.w3.org/2001/XMLSchema#maxExclusive",
        "http://www.w3.org/2001/XMLSchema#minLength",
        "http://www.w3.org/2001/XMLSchema#maxLength",
        "http://www.w3.org/2001/XMLSchema#length",
        "http://www.w3.org/2001/XMLSchema#pattern",
        "http://www.w3.org/2001/XMLSchema#totalDigits",
        "http://www.w3.org/2001/XMLSchema#fractionDigits",
    };
    return begins_with(predicate, RDF_NS) || begins_with(predicate, RDFS_NS) ||
        begins_with(predicate, OWL_NS) ||
        xsd_facet_predicates.find(predicate) != xsd_facet_predicates.end();
}

static bool is_class_role_predicate(const std::string& predicate) {
    return predicate == "http://www.w3.org/2000/01/rdf-schema#subClassOf" ||
        predicate == "http://www.w3.org/2000/01/rdf-schema#domain" ||
        predicate == "http://www.w3.org/2000/01/rdf-schema#range" ||
        predicate == "http://www.w3.org/2002/07/owl#equivalentClass" ||
        predicate == "http://www.w3.org/2002/07/owl#disjointWith" ||
        predicate == "http://www.w3.org/2002/07/owl#disjointUnionOf" ||
        predicate == "http://www.w3.org/2002/07/owl#complementOf" ||
        predicate == "http://www.w3.org/2002/07/owl#someValuesFrom" ||
        predicate == "http://www.w3.org/2002/07/owl#allValuesFrom" ||
        predicate == "http://www.w3.org/2002/07/owl#onClass" ||
        predicate == "http://www.w3.org/2002/07/owl#onDataRange";
}

static bool is_property_role_predicate(const std::string& predicate) {
    return predicate == "http://www.w3.org/2000/01/rdf-schema#subPropertyOf" ||
        predicate == "http://www.w3.org/2000/01/rdf-schema#domain" ||
        predicate == "http://www.w3.org/2000/01/rdf-schema#range" ||
        predicate == "http://www.w3.org/2002/07/owl#equivalentProperty" ||
        predicate == "http://www.w3.org/2002/07/owl#propertyDisjointWith" ||
        predicate == "http://www.w3.org/2002/07/owl#inverseOf" ||
        predicate == "http://www.w3.org/2002/07/owl#onProperty" ||
        predicate == "http://www.w3.org/2002/07/owl#assertionProperty";
}

static void intern_schema_edge_roles(
    LoaderState& st, const std::string& predicate,
    const raptor_term* subject, const raptor_term* object
) {
    if (is_class_role_predicate(predicate)) {
        st.class_interner.intern(term_to_ntriples(subject));
        st.class_interner.intern(term_to_ntriples(object));
    }
    if (is_property_role_predicate(predicate)) {
        if (is_uri_term(subject)) st.prop_interner.intern(term_to_ntriples(subject));
        if (is_uri_term(object)) st.prop_interner.intern(term_to_ntriples(object));
    }
}

static void intern_schema_type_roles(
    LoaderState& st, const raptor_term* subject, const raptor_term* object
) {
    if (!is_uri_term(subject) || !is_uri_term(object)) return;
    const std::string kind = term_to_ntriples(object);
    const std::string subject_term = term_to_ntriples(subject);
    if (kind == "<http://www.w3.org/2002/07/owl#Class>" ||
        kind == "<http://www.w3.org/2000/01/rdf-schema#Class>") {
        st.class_interner.intern(subject_term);
    } else if (kind == "<http://www.w3.org/2002/07/owl#ObjectProperty>" ||
        kind == "<http://www.w3.org/2002/07/owl#DatatypeProperty>" ||
        kind == "<http://www.w3.org/1999/02/22-rdf-syntax-ns#Property>") {
        st.prop_interner.intern(subject_term);
    } else if (kind == "<http://www.w3.org/2000/01/rdf-schema#Datatype>") {
        st.datatype_interner.intern(subject_term);
    }
}

static void build_schema_indexes(ParsedKG& out) {
    for (size_t index = 0; index < out.edge_prop.size(); ++index) {
        const std::string& predicate = out.property_terms[out.edge_prop[index]];
        if (predicate.size() >= 2 && predicate.front() == '<' && predicate.back() == '>' &&
            is_schema_predicate(predicate.substr(1, predicate.size() - 2))) {
            out.schema_edge_ids.push_back(static_cast<int32_t>(index));
        }
    }
    for (size_t index = 0; index < out.type_class_ids.size(); ++index) {
        const std::string& class_term = out.class_terms[out.type_class_ids[index]];
        if (class_term.size() >= 2 && class_term.front() == '<' && class_term.back() == '>' &&
            is_schema_predicate(class_term.substr(1, class_term.size() - 2))) {
            out.schema_type_ids.push_back(static_cast<int32_t>(index));
        }
    }
}

static int32_t find_term(const std::vector<std::string>& terms, const std::string& term) {
    auto it = std::find(terms.begin(), terms.end(), term);
    return it == terms.end() ? -1 : static_cast<int32_t>(it - terms.begin());
}

static void build_negative_property_assertion_records(ParsedKG& out) {
    const int32_t negative_type = find_term(
        out.class_terms, "<http://www.w3.org/2002/07/owl#NegativePropertyAssertion>"
    );
    const int32_t source_pred = find_term(
        out.property_terms, "<http://www.w3.org/2002/07/owl#sourceIndividual>"
    );
    const int32_t property_pred = find_term(
        out.property_terms, "<http://www.w3.org/2002/07/owl#assertionProperty>"
    );
    const int32_t target_individual_pred = find_term(
        out.property_terms, "<http://www.w3.org/2002/07/owl#targetIndividual>"
    );
    const int32_t target_value_pred = find_term(
        out.property_terms, "<http://www.w3.org/2002/07/owl#targetValue>"
    );
    if (negative_type < 0 || source_pred < 0 || property_pred < 0 ||
        (target_individual_pred < 0 && target_value_pred < 0)) return;

    std::unordered_map<std::string, int32_t> property_ids;
    for (size_t index = 0; index < out.property_terms.size(); ++index) {
        property_ids.emplace(out.property_terms[index], static_cast<int32_t>(index));
    }
    struct Parts { int32_t source = -1, property_node = -1, target = -1; };
    std::unordered_map<int32_t, Parts> parts;
    std::unordered_map<int32_t, int32_t> assertion_file_ids;
    for (size_t index = 0; index < out.type_node_ids.size(); ++index) {
        if (out.type_class_ids[index] == negative_type) {
            assertion_file_ids.emplace(out.type_node_ids[index], out.type_file_ids[index]);
        }
    }
    for (size_t index = 0; index < out.edge_src.size(); ++index) {
        const int32_t prop = out.edge_prop[index];
        if (prop != source_pred && prop != property_pred &&
            prop != target_individual_pred && prop != target_value_pred) continue;
        Parts& record = parts[out.edge_src[index]];
        if (prop == source_pred) record.source = out.edge_dst[index];
        else if (prop == property_pred) record.property_node = out.edge_dst[index];
        else record.target = out.edge_dst[index];
    }
    for (const auto& [assertion, file_id] : assertion_file_ids) {
        const auto found = parts.find(assertion);
        if (found == parts.end()) continue;
        const Parts& record = found->second;
        if (record.source < 0 || record.property_node < 0 || record.target < 0) continue;
        const auto property = property_ids.find(out.node_terms[record.property_node]);
        if (property == property_ids.end()) continue;
        out.negative_assertion_sources.push_back(record.source);
        out.negative_assertion_properties.push_back(property->second);
        out.negative_assertion_targets.push_back(record.target);
        out.negative_assertion_file_ids.push_back(file_id);
    }
}

static void build_negative_type_records(ParsedKG& out) {
    const int32_t rdf_type = find_term(
        out.property_terms, "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
    );
    const int32_t complement = find_term(
        out.property_terms, "<http://www.w3.org/2002/07/owl#complementOf>"
    );
    std::unordered_map<std::string, int32_t> class_ids;
    std::unordered_map<std::string, int32_t> node_ids;
    for (size_t index = 0; index < out.class_terms.size(); ++index)
        class_ids.emplace(out.class_terms[index], static_cast<int32_t>(index));
    for (size_t index = 0; index < out.node_terms.size(); ++index)
        node_ids.emplace(out.node_terms[index], static_cast<int32_t>(index));
    std::unordered_map<int32_t, int32_t> complement_targets;
    if (complement >= 0) {
        for (size_t index = 0; index < out.edge_src.size(); ++index) {
            if (out.edge_prop[index] == complement)
                complement_targets.emplace(out.edge_src[index], out.edge_dst[index]);
        }
    }
    std::set<std::tuple<int32_t, int32_t, int32_t>> records;
    // Structural owl:NegativePropertyAssertion using rdf:type.
    if (rdf_type >= 0) {
        for (size_t index = 0; index < out.negative_assertion_sources.size(); ++index) {
            if (out.negative_assertion_properties[index] != rdf_type) continue;
            const int32_t target_node = out.negative_assertion_targets[index];
            const auto cls = class_ids.find(out.node_terms[target_node]);
            if (cls != class_ids.end()) {
                records.emplace(out.negative_assertion_sources[index], cls->second,
                                out.negative_assertion_file_ids[index]);
            }
        }
    }
    // x rdf:type [ owl:complementOf C ].  The class vocabulary and node
    // vocabulary intentionally share canonical blank-node spellings.
    for (size_t index = 0; index < out.type_node_ids.size(); ++index) {
        const auto expression_node = node_ids.find(out.class_terms[out.type_class_ids[index]]);
        if (expression_node == node_ids.end()) continue;
        const auto complement_target = complement_targets.find(expression_node->second);
        if (complement_target == complement_targets.end()) continue;
        const auto cls = class_ids.find(out.node_terms[complement_target->second]);
        if (cls != class_ids.end()) {
            records.emplace(out.type_node_ids[index], cls->second, out.type_file_ids[index]);
        }
    }
    for (const auto& [source, cls, file_id] : records) {
        out.negative_type_sources.push_back(source);
        out.negative_type_class_ids.push_back(cls);
        out.negative_type_file_ids.push_back(file_id);
    }
}

static void on_statement(void* user_data, raptor_statement* statement) {
    auto* st = static_cast<LoaderState*>(user_data);

    std::string p = reinterpret_cast<const char*>(raptor_uri_as_string(statement->predicate->value.uri));

    int32_t s_id = st->node_interner.intern(term_to_ntriples(statement->subject));
    ensure_node_metadata(*st, s_id);

    if (p == RDF_TYPE) {
        int32_t c_id = st->class_interner.intern(term_to_ntriples(statement->object));
        st->type_node_ids.push_back(s_id);
        st->type_class_ids.push_back(c_id);
        intern_schema_type_roles(*st, statement->subject, statement->object);
        return;
    }

    int32_t p_id = st->prop_interner.intern("<" + p + ">");

    if (static_cast<size_t>(p_id) >= st->edges_by_prop.size()) {
        st->edges_by_prop.resize(static_cast<size_t>(p_id) + 1);
        st->edge_files_by_prop.resize(static_cast<size_t>(p_id) + 1);
    }

    int32_t o_id = intern_object_node(*st, statement->object);
    intern_schema_edge_roles(*st, p, statement->subject, statement->object);

    st->edges_by_prop[p_id].emplace_back(s_id, o_id);
    st->edge_files_by_prop[p_id].push_back(0);
}

static void build_csr_for_edges(
    int32_t num_nodes,
    std::vector<std::pair<int32_t, int32_t>>& edges,
    std::vector<int32_t>& offsets,
    std::vector<int32_t>& neighbors,
    std::vector<int32_t>* edge_src = nullptr,
    std::vector<int32_t>* edge_dst = nullptr,
    int32_t prop_id = -1,
    std::vector<int32_t>* edge_prop = nullptr
    , std::vector<int32_t>* edge_file = nullptr
    , const std::vector<int32_t>* input_file_ids = nullptr
) {
    std::vector<size_t> order(edges.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (edges[a] != edges[b]) return edges[a] < edges[b];
        const int32_t file_a = input_file_ids ? (*input_file_ids)[a] : 0;
        const int32_t file_b = input_file_ids ? (*input_file_ids)[b] : 0;
        return file_a < file_b;
    });
    std::vector<std::pair<int32_t, int32_t>> unique_edges;
    std::vector<int32_t> unique_files;
    unique_edges.reserve(edges.size()); unique_files.reserve(edges.size());
    for (size_t index : order) {
        if (!unique_edges.empty() && unique_edges.back() == edges[index]) continue;
        unique_edges.push_back(edges[index]);
        unique_files.push_back(input_file_ids ? (*input_file_ids)[index] : 0);
    }
    edges = std::move(unique_edges);

    if (edge_src && edge_dst && edge_prop && prop_id >= 0) {
        for (size_t edge_index = 0; edge_index < edges.size(); ++edge_index) {
            const auto& [src, dst] = edges[edge_index];
            edge_src->push_back(src);
            edge_prop->push_back(prop_id);
            edge_dst->push_back(dst);
            if (edge_file) edge_file->push_back(unique_files[edge_index]);
        }
    }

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

    // Schema-only properties have stable vocabulary IDs even when no ABox
    // edge uses them, so preserve empty CSR slots for them.
    st.edges_by_prop.resize(st.prop_interner.size());
    st.edge_files_by_prop.resize(st.prop_interner.size());
    out.offsets_p.resize(st.edges_by_prop.size());
    out.neighbors_p.resize(st.edges_by_prop.size());

    for (size_t p = 0; p < st.edges_by_prop.size(); ++p) {
        build_csr_for_edges(
            out.num_nodes,
            st.edges_by_prop[p],
            out.offsets_p[p],
            out.neighbors_p[p],
            &out.edge_src,
            &out.edge_dst,
            static_cast<int32_t>(p),
            &out.edge_prop,
            &out.edge_file_ids,
            &st.edge_files_by_prop[p]
        );
    }
    out.type_file_ids.assign(out.type_node_ids.size(), 0);
    build_schema_indexes(out);
    build_negative_property_assertion_records(out);
    build_negative_type_records(out);

    return out;
}

ParsedKG load_file(const std::string& path, const std::string& format) {
  return load_file_as(path, format);
}

ParsedKG load_files(const std::vector<std::string>& paths, const std::vector<std::string>& formats) {
    if (paths.size() != formats.size()) {
        throw std::runtime_error("paths and formats must have matching lengths");
    }
    LoaderState merged;
    std::vector<int32_t> merged_type_file_ids;
    for (size_t file_index = 0; file_index < paths.size(); ++file_index) {
        ParsedKG part = load_file(paths[file_index], formats[file_index]);
        std::vector<int32_t> node_remap(part.node_terms.size());
        std::vector<int32_t> prop_remap(part.property_terms.size());
        std::vector<int32_t> class_remap(part.class_terms.size());
        std::vector<int32_t> dtype_remap(part.datatype_terms.size());
        const std::string blank_prefix = "_:fastkg_file" + std::to_string(file_index) + "_";
        for (size_t i = 0; i < part.node_terms.size(); ++i) {
            std::string term = part.node_terms[i];
            if (term.rfind("_:", 0) == 0) term = blank_prefix + term.substr(2);
            node_remap[i] = merged.node_interner.intern(term);
            ensure_node_metadata(merged, node_remap[i]);
        }
        for (size_t i = 0; i < part.property_terms.size(); ++i) prop_remap[i] = merged.prop_interner.intern(part.property_terms[i]);
        // Class expressions may themselves be blank nodes (for example an
        // anonymous owl:complementOf expression used as the object of
        // rdf:type).  They must share the same per-file spelling as node
        // terms: otherwise a type row cannot be joined to the structural
        // triples which describe that expression after multi-file merging.
        for (size_t i = 0; i < part.class_terms.size(); ++i) {
            std::string term = part.class_terms[i];
            if (term.rfind("_:", 0) == 0) term = blank_prefix + term.substr(2);
            class_remap[i] = merged.class_interner.intern(term);
        }
        for (size_t i = 0; i < part.datatype_terms.size(); ++i) dtype_remap[i] = merged.datatype_interner.intern(part.datatype_terms[i]);
        for (size_t i = 0; i < part.type_node_ids.size(); ++i) {
            merged.type_node_ids.push_back(node_remap[part.type_node_ids[i]]);
            merged.type_class_ids.push_back(class_remap[part.type_class_ids[i]]);
            merged_type_file_ids.push_back(static_cast<int32_t>(file_index));
        }
        for (size_t i = 0; i < part.node_terms.size(); ++i) {
            const int32_t dst = node_remap[i];
            if (part.literal_datatype_idx[i] >= 0) merged.literal_datatype_idx[dst] = dtype_remap[part.literal_datatype_idx[i]];
            if (!std::isnan(part.literal_numeric_value[i])) merged.literal_numeric_value[dst] = part.literal_numeric_value[i];
        }
        for (size_t i = 0; i < part.edge_src.size(); ++i) {
            const int32_t prop = prop_remap[part.edge_prop[i]];
            if (static_cast<size_t>(prop) >= merged.edges_by_prop.size()) merged.edges_by_prop.resize(static_cast<size_t>(prop) + 1);
            if (static_cast<size_t>(prop) >= merged.edge_files_by_prop.size()) merged.edge_files_by_prop.resize(static_cast<size_t>(prop) + 1);
            merged.edges_by_prop[prop].emplace_back(node_remap[part.edge_src[i]], node_remap[part.edge_dst[i]]);
            merged.edge_files_by_prop[prop].push_back(static_cast<int32_t>(file_index));
        }
    }
    ParsedKG out;
    out.num_nodes = static_cast<int32_t>(merged.node_interner.size());
    out.num_props = static_cast<int32_t>(merged.prop_interner.size());
    out.num_classes = static_cast<int32_t>(merged.class_interner.size());
    out.node_terms = merged.node_interner.terms(); out.property_terms = merged.prop_interner.terms();
    out.class_terms = merged.class_interner.terms(); out.datatype_terms = merged.datatype_interner.terms();
    out.literal_datatype_idx = std::move(merged.literal_datatype_idx); out.literal_numeric_value = std::move(merged.literal_numeric_value);
    out.type_node_ids = std::move(merged.type_node_ids); out.type_class_ids = std::move(merged.type_class_ids);
    out.type_file_ids = std::move(merged_type_file_ids);
    // Keep empty CSR slots for property vocabulary introduced only by TBox
    // declarations or restrictions.
    merged.edges_by_prop.resize(merged.prop_interner.size());
    merged.edge_files_by_prop.resize(merged.prop_interner.size());
    out.offsets_p.resize(merged.edges_by_prop.size()); out.neighbors_p.resize(merged.edges_by_prop.size());
    for (size_t p = 0; p < merged.edges_by_prop.size(); ++p) {
        build_csr_for_edges(out.num_nodes, merged.edges_by_prop[p], out.offsets_p[p], out.neighbors_p[p], &out.edge_src, &out.edge_dst, static_cast<int32_t>(p), &out.edge_prop, &out.edge_file_ids, &merged.edge_files_by_prop[p]);
    }
    build_schema_indexes(out);
    build_negative_property_assertion_records(out);
    build_negative_type_records(out);
    return out;
}

ParsedKG load_rdfxml_file(const std::string& path) {
  return load_file(path, "rdfxml");
}
