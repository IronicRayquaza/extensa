#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

namespace extensa {

// Deduplicated Multi-Branch Radix Prefix Cache (SGLang-style) for hybrid GDN + QSA engines.
// - Compresses shared token prefixes into a Radix Tree for O(prompt_len) longest-prefix lookup.
// - Deduplicates completed 1,024-token KV pages across sibling/child branches via shared_ptr
//   (10 branches sharing a 32K repo prompt store those 32 KV pages ONCE instead of 10x!).
// - Evicts stale LRU leaf checkpoints first so hot shared ancestor prompts stay resident.
struct PrefixCheckpoint {
    std::vector<int32_t> tokens;
    int32_t pos{0};
    int32_t prev_tok1{-1};
    int32_t prev_tok2{-1};
    std::vector<uint8_t> state_bytes;
    std::vector<uint8_t> dflash_ring_bytes;
    uint32_t kv_pages{0};
    std::vector<std::shared_ptr<std::vector<uint8_t>>> kv_page_data;
    uint64_t last_used_seq{0};

    uint64_t logical_bytes() const {
        uint64_t b = state_bytes.size() + dflash_ring_bytes.size();
        for (const auto& p : kv_page_data) {
            if (p) b += p->size();
        }
        return b;
    }
};

struct RadixCacheStats {
    uint32_t checkpoints{0};
    uint32_t radix_nodes{0};
    uint32_t unique_kv_pages{0};
    uint32_t logical_kv_pages{0};
    uint64_t unique_ram_bytes{0};
    uint64_t logical_ram_bytes{0};
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t cached_tokens_total{0};
    uint64_t evictions{0};
};

class RadixPrefixCache {
public:
    struct Node {
        std::vector<int32_t> edge;
        std::unique_ptr<PrefixCheckpoint> ckpt;
        std::vector<std::unique_ptr<Node>> children;
    };

    RadixPrefixCache() : root_(std::make_unique<Node>()) {}

    void clear() {
        root_ = std::make_unique<Node>();
        lru_seq_ = 0;
        hits_ = 0;
        misses_ = 0;
        cached_tokens_total_ = 0;
        evictions_ = 0;
    }

    uint64_t next_lru() { return ++lru_seq_; }
    void record_hit(uint32_t cached_tokens) {
        ++hits_;
        cached_tokens_total_ += cached_tokens;
    }
    void record_miss() { ++misses_; }

    // Find the deepest checkpoint whose token sequence is a strict prefix of `prompt` (or exact match if allow_exact).
    PrefixCheckpoint* find_longest_prefix(const std::vector<int32_t>& prompt, bool allow_exact = false) {
        if (!root_ || prompt.empty()) return nullptr;
        Node* cur = root_.get();
        size_t pos = 0;
        PrefixCheckpoint* best = nullptr;
        while (pos < prompt.size()) {
            Node* next = nullptr;
            for (auto& ch : cur->children) {
                if (!ch->edge.empty() && ch->edge[0] == prompt[pos]) {
                    next = ch.get();
                    break;
                }
            }
            if (!next) break;
            if (pos + next->edge.size() > prompt.size()) break;
            if (!std::equal(next->edge.begin(), next->edge.end(), prompt.begin() + static_cast<ptrdiff_t>(pos))) {
                break;
            }
            pos += next->edge.size();
            cur = next;
            if (cur->ckpt && (pos < prompt.size() || (allow_exact && pos == prompt.size()))) {
                best = cur->ckpt.get();
                cur->ckpt->last_used_seq = ++lru_seq_;
            }
        }
        return best;
    }

    // Find exact checkpoint for `tokens` if already present, else nullptr.
    PrefixCheckpoint* find_exact(const std::vector<int32_t>& tokens) {
        if (!root_ || tokens.empty()) return nullptr;
        Node* cur = root_.get();
        size_t pos = 0;
        while (pos < tokens.size()) {
            Node* next = nullptr;
            for (auto& ch : cur->children) {
                if (!ch->edge.empty() && ch->edge[0] == tokens[pos]) {
                    next = ch.get();
                    break;
                }
            }
            if (!next || pos + next->edge.size() > tokens.size()) return nullptr;
            if (!std::equal(next->edge.begin(), next->edge.end(), tokens.begin() + static_cast<ptrdiff_t>(pos))) {
                return nullptr;
            }
            pos += next->edge.size();
            cur = next;
        }
        return cur->ckpt.get();
    }

    // Insert or overwrite a checkpoint at `cp->tokens` in the compressed Radix Tree.
    // Returns raw pointer to the stored checkpoint.
    PrefixCheckpoint* insert(std::unique_ptr<PrefixCheckpoint> cp) {
        if (!cp || cp->tokens.empty()) return nullptr;
        if (!root_) root_ = std::make_unique<Node>();
        const auto& toks = cp->tokens;
        Node* cur = root_.get();
        size_t pos = 0;

        while (pos < toks.size()) {
            Node* matched = nullptr;
            for (auto& ch : cur->children) {
                if (!ch->edge.empty() && ch->edge[0] == toks[pos]) {
                    matched = ch.get();
                    break;
                }
            }
            if (!matched) {
                auto leaf = std::make_unique<Node>();
                leaf->edge.assign(toks.begin() + static_cast<ptrdiff_t>(pos), toks.end());
                leaf->ckpt = std::move(cp);
                PrefixCheckpoint* ret = leaf->ckpt.get();
                cur->children.push_back(std::move(leaf));
                return ret;
            }

            // Find common prefix length between matched->edge and toks[pos..]
            size_t lcp = 0;
            const size_t max_lcp = std::min(matched->edge.size(), toks.size() - pos);
            while (lcp < max_lcp && matched->edge[lcp] == toks[pos + lcp]) ++lcp;

            if (lcp == matched->edge.size()) {
                pos += lcp;
                cur = matched;
                continue;
            }

            // Split `matched` edge at `lcp`!
            auto split_child = std::make_unique<Node>();
            split_child->edge.assign(matched->edge.begin() + static_cast<ptrdiff_t>(lcp), matched->edge.end());
            split_child->ckpt = std::move(matched->ckpt);
            split_child->children = std::move(matched->children);

            matched->edge.resize(lcp);
            matched->children.clear();
            matched->children.push_back(std::move(split_child));

            pos += lcp;
            if (pos == toks.size()) {
                matched->ckpt = std::move(cp);
                return matched->ckpt.get();
            }
            auto new_leaf = std::make_unique<Node>();
            new_leaf->edge.assign(toks.begin() + static_cast<ptrdiff_t>(pos), toks.end());
            new_leaf->ckpt = std::move(cp);
            PrefixCheckpoint* ret = new_leaf->ckpt.get();
            matched->children.push_back(std::move(new_leaf));
            return ret;
        }

        cur->ckpt = std::move(cp);
        return cur->ckpt.get();
    }

    // Evict stale checkpoints until checkpoints <= max_ckpts AND unique_ram_bytes <= max_ram_bytes.
    // Prefers evicting leaf checkpoints before internal ancestor checkpoints (keeping shared repo prompts alive!),
    // never evicting `protect`.
    void evict_to_budget(uint32_t max_ckpts, uint64_t max_ram_bytes, const PrefixCheckpoint* protect = nullptr) {
        while (true) {
            const RadixCacheStats st = stats();
            if (st.checkpoints <= 1u) break;
            if (st.checkpoints <= max_ckpts && st.unique_ram_bytes <= max_ram_bytes) break;

            Node* best_leaf = nullptr;
            uint64_t best_leaf_seq = UINT64_MAX;
            Node* best_any = nullptr;
            uint64_t best_any_seq = UINT64_MAX;

            find_victim(root_.get(), protect, best_leaf, best_leaf_seq, best_any, best_any_seq);
            Node* victim = best_leaf ? best_leaf : best_any;
            if (!victim) break;
            victim->ckpt.reset();
            ++evictions_;
            prune_empty(root_.get());
        }
    }

    PrefixCheckpoint* find_most_recent() {
        PrefixCheckpoint* best = nullptr;
        uint64_t best_seq = 0;
        find_newest(root_.get(), best, best_seq);
        return best;
    }

    RadixCacheStats stats() const {
        RadixCacheStats st{};
        st.hits = hits_;
        st.misses = misses_;
        st.cached_tokens_total = cached_tokens_total_;
        st.evictions = evictions_;
        std::unordered_set<const void*> seen_pages;
        collect_stats(root_.get(), st, seen_pages);
        return st;
    }

private:
    static void find_newest(Node* n, PrefixCheckpoint*& best, uint64_t& best_seq) {
        if (!n) return;
        if (n->ckpt && n->ckpt->last_used_seq >= best_seq) {
            best_seq = n->ckpt->last_used_seq;
            best = n->ckpt.get();
        }
        for (auto& ch : n->children) find_newest(ch.get(), best, best_seq);
    }

    static bool has_descendant_ckpt(const Node* n) {
        if (!n) return false;
        for (const auto& ch : n->children) {
            if (ch->ckpt || has_descendant_ckpt(ch.get())) return true;
        }
        return false;
    }

    static void find_victim(Node* n,
                            const PrefixCheckpoint* protect,
                            Node*& best_leaf,
                            uint64_t& best_leaf_seq,
                            Node*& best_any,
                            uint64_t& best_any_seq) {
        if (!n) return;
        if (n->ckpt && n->ckpt.get() != protect) {
            const uint64_t seq = n->ckpt->last_used_seq;
            const bool is_leaf = !has_descendant_ckpt(n);
            if (is_leaf && seq < best_leaf_seq) {
                best_leaf_seq = seq;
                best_leaf = n;
            }
            if (seq < best_any_seq) {
                best_any_seq = seq;
                best_any = n;
            }
        }
        for (auto& ch : n->children) {
            find_victim(ch.get(), protect, best_leaf, best_leaf_seq, best_any, best_any_seq);
        }
    }

    // Prune empty leaf nodes and re-compress single-child internal nodes without checkpoints!
    static bool prune_empty(Node* n) {
        if (!n) return true;
        for (auto it = n->children.begin(); it != n->children.end();) {
            if (prune_empty(it->get())) {
                it = n->children.erase(it);
            } else {
                // Re-merge single-child non-checkpoint child into parent if possible
                ++it;
            }
        }
        if (!n->ckpt && n->children.size() == 1u && !n->edge.empty()) {
            auto only = std::move(n->children[0]);
            n->edge.insert(n->edge.end(), only->edge.begin(), only->edge.end());
            n->ckpt = std::move(only->ckpt);
            n->children = std::move(only->children);
        }
        return (!n->ckpt && n->children.empty() && !n->edge.empty());
    }

    static void collect_stats(const Node* n, RadixCacheStats& st, std::unordered_set<const void*>& seen_pages) {
        if (!n) return;
        ++st.radix_nodes;
        if (n->ckpt) {
            ++st.checkpoints;
            const uint64_t base_bytes = n->ckpt->state_bytes.size() + n->ckpt->dflash_ring_bytes.size();
            st.unique_ram_bytes += base_bytes;
            st.logical_ram_bytes += base_bytes;
            for (const auto& p : n->ckpt->kv_page_data) {
                if (!p) continue;
                ++st.logical_kv_pages;
                st.logical_ram_bytes += p->size();
                if (seen_pages.insert(p.get()).second) {
                    ++st.unique_kv_pages;
                    st.unique_ram_bytes += p->size();
                }
            }
        }
        for (const auto& ch : n->children) {
            collect_stats(ch.get(), st, seen_pages);
        }
    }

    std::unique_ptr<Node> root_;
    uint64_t lru_seq_{0};
    uint64_t hits_{0};
    uint64_t misses_{0};
    uint64_t cached_tokens_total_{0};
    uint64_t evictions_{0};
};

}  // namespace extensa
