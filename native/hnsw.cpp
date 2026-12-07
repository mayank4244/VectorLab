#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <queue>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
struct Node {
    int id;
    std::vector<float> value;
    std::vector<std::vector<int>> links;
};

struct Candidate {
    float distance;
    int node;
};
struct NearFirst { bool operator()(const Candidate& a, const Candidate& b) const { return a.distance > b.distance; } };
struct FarFirst { bool operator()(const Candidate& a, const Candidate& b) const { return a.distance < b.distance; } };

class HNSW {
public:
    HNSW(int dims, int m, int efc, int efs, int metric)
        : dims_(dims), m_(std::max(2, m)), efc_(std::max(m_, efc)), efs_(std::max(1, efs)), metric_(metric),
          rng_(std::random_device{}()), uniform_(0.0f, 1.0f) {}

    int add(int id, const float* data) {
        if (!data || ids_.count(id)) return -1;
        Node node;
        node.id = id;
        node.value.assign(data, data + dims_);
        int level = random_level();
        node.links.resize(level + 1);
        int new_index = static_cast<int>(nodes_.size());
        nodes_.push_back(std::move(node));
        ids_[id] = new_index;
        if (new_index == 0) {
            entry_ = 0;
            max_level_ = level;
            return 0;
        }

        int current = entry_;
        for (int layer = max_level_; layer > level; --layer)
            current = greedy(current, new_index, layer);

        for (int layer = std::min(level, max_level_); layer >= 0; --layer) {
            auto candidates = search_layer({current}, new_index, efc_, layer);
            int limit = m_;
            if (static_cast<int>(candidates.size()) > limit) candidates.resize(limit);
            nodes_[new_index].links[layer].reserve(candidates.size());
            for (const auto& c : candidates) {
                int neighbor = c.node;
                nodes_[new_index].links[layer].push_back(neighbor);
                nodes_[neighbor].links[layer].push_back(new_index);
                prune(neighbor, layer, m_);
            }
            if (!candidates.empty()) current = candidates.front().node;
        }
        if (level > max_level_) {
            entry_ = new_index;
            max_level_ = level;
        }
        return 0;
    }

    std::vector<Candidate> search(const float* query, int k) const {
        if (!query || nodes_.empty() || k <= 0) return {};
        int current = entry_;
        for (int layer = max_level_; layer > 0; --layer)
            current = greedy_query(current, query, layer);
        auto found = search_query_layer(current, query, std::max(k, efs_), 0);
        if (static_cast<int>(found.size()) > k) found.resize(k);
        return found;
    }

    int size() const { return static_cast<int>(nodes_.size()); }
    int id_at(int index) const { return nodes_[index].id; }

private:
    int dims_, m_, efc_, efs_, metric_, entry_ = -1, max_level_ = -1;
    std::vector<Node> nodes_;
    std::unordered_map<int, int> ids_;
    mutable std::mt19937 rng_;
    mutable std::uniform_real_distribution<float> uniform_;

    float distance(const float* a, const std::vector<float>& b) const {
        if (metric_ == 1) {
            double sum = 0.0;
            for (int i = 0; i < dims_; ++i) { double d = a[i] - b[i]; sum += d * d; }
            return static_cast<float>(std::sqrt(sum));
        }
        if (metric_ == 2) {
            double sum = 0.0;
            for (int i = 0; i < dims_; ++i) sum += std::abs(static_cast<double>(a[i]) - b[i]);
            return static_cast<float>(sum);
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < dims_; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
        }
        if (na <= 1e-20 || nb <= 1e-20) return 1.0f;
        return static_cast<float>(1.0 - dot / (std::sqrt(na) * std::sqrt(nb)));
    }
    float distance(int a, int b) const { return distance(nodes_[a].value.data(), nodes_[b].value); }
    int random_level() {
        int level = 0;
        const float p = 1.0f / static_cast<float>(m_);
        while (level < 16 && uniform_(rng_) < p) ++level;
        return level;
    }
    int greedy(int current, int query_node, int layer) const {
        bool changed = true;
        float best = distance(current, query_node);
        while (changed) {
            changed = false;
            if (layer >= static_cast<int>(nodes_[current].links.size())) break;
            for (int next : nodes_[current].links[layer]) {
                float d = distance(next, query_node);
                if (d < best) { best = d; current = next; changed = true; }
            }
        }
        return current;
    }
    int greedy_query(int current, const float* query, int layer) const {
        bool changed = true;
        float best = distance(query, nodes_[current].value);
        while (changed) {
            changed = false;
            if (layer >= static_cast<int>(nodes_[current].links.size())) break;
            for (int next : nodes_[current].links[layer]) {
                float d = distance(query, nodes_[next].value);
                if (d < best) { best = d; current = next; changed = true; }
            }
        }
        return current;
    }
    std::vector<Candidate> search_layer(std::vector<int> entries, int query, int ef, int layer) const {
        std::priority_queue<Candidate, std::vector<Candidate>, NearFirst> candidates;
        std::priority_queue<Candidate, std::vector<Candidate>, FarFirst> best;
        std::vector<unsigned char> seen(nodes_.size(), 0);
        for (int e : entries) {
            float d = distance(e, query);
            candidates.push({d, e}); best.push({d, e}); seen[e] = 1;
        }
        while (!candidates.empty()) {
            Candidate current = candidates.top(); candidates.pop();
            if (best.size() >= static_cast<size_t>(ef) && current.distance > best.top().distance) break;
            if (layer >= static_cast<int>(nodes_[current.node].links.size())) continue;
            for (int next : nodes_[current.node].links[layer]) {
                if (seen[next]) continue;
                seen[next] = 1;
                float d = distance(next, query);
                if (best.size() < static_cast<size_t>(ef) || d < best.top().distance) {
                    candidates.push({d, next}); best.push({d, next});
                    if (best.size() > static_cast<size_t>(ef)) best.pop();
                }
            }
        }
        std::vector<Candidate> out;
        while (!best.empty()) { out.push_back(best.top()); best.pop(); }
        std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; });
        return out;
    }
    std::vector<Candidate> search_query_layer(int entry, const float* query, int ef, int layer) const {
        std::priority_queue<Candidate, std::vector<Candidate>, NearFirst> candidates;
        std::priority_queue<Candidate, std::vector<Candidate>, FarFirst> best;
        std::vector<unsigned char> seen(nodes_.size(), 0);
        float initial = distance(query, nodes_[entry].value);
        candidates.push({initial, entry}); best.push({initial, entry}); seen[entry] = 1;
        while (!candidates.empty()) {
            Candidate current = candidates.top(); candidates.pop();
            if (best.size() >= static_cast<size_t>(ef) && current.distance > best.top().distance) break;
            for (int next : nodes_[current.node].links[layer]) {
                if (seen[next]) continue;
                seen[next] = 1;
                float d = distance(query, nodes_[next].value);
                if (best.size() < static_cast<size_t>(ef) || d < best.top().distance) {
                    candidates.push({d, next}); best.push({d, next});
                    if (best.size() > static_cast<size_t>(ef)) best.pop();
                }
            }
        }
        std::vector<Candidate> out;
        while (!best.empty()) { out.push_back(best.top()); best.pop(); }
        std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; });
        return out;
    }
    void prune(int node, int layer, int limit) {
        auto& neighbors = nodes_[node].links[layer];
        std::sort(neighbors.begin(), neighbors.end(), [this, node](int a, int b) {
            return distance(node, a) < distance(node, b);
        });
        neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
        if (static_cast<int>(neighbors.size()) > limit) neighbors.resize(limit);
    }
};
}

API void* hnsw_create(int dims, int m, int efc, int efs, int metric) {
    if (dims <= 0) return nullptr;
    try { return new HNSW(dims, m, efc, efs, metric); } catch (...) { return nullptr; }
}
API void hnsw_destroy(void* handle) { delete static_cast<HNSW*>(handle); }
API int hnsw_add(void* handle, int id, const float* vector) {
    if (!handle) return -1;
    try { return static_cast<HNSW*>(handle)->add(id, vector); } catch (...) { return -2; }
}
API int hnsw_search(void* handle, const float* query, int k, int* ids, float* distances) {
    if (!handle || !ids || !distances) return -1;
    try {
        auto result = static_cast<HNSW*>(handle)->search(query, k);
        for (size_t i = 0; i < result.size(); ++i) {
            ids[i] = static_cast<HNSW*>(handle)->id_at(result[i].node);
            distances[i] = result[i].distance;
        }
        return static_cast<int>(result.size());
    } catch (...) { return -2; }
}
API int hnsw_size(void* handle) { return handle ? static_cast<HNSW*>(handle)->size() : 0; }
