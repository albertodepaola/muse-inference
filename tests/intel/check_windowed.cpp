// SPDX-License-Identifier: Apache-2.0
// Replay the same sequence operations on bounded and full-history caches.
// Stand in for the GPU by storing a unique token id at each physical write.
#include <executorch/extension/llm/cache/cell_cache.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace kv = executorch::extension::llm::cache;

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

class Cache : public kv::CellCache {
public:
    Cache(const kv::CacheGeometry & geometry, const kv::CacheConfig & config, bool positions = false)
        : CellCache(geometry, config) {
        mask_query_rows_only();
        allow_causal_prefix();
        if (positions) {
            allow_key_positions();
        }
    }
};

static kv::CacheGeometry layers(bool draft) {
    kv::CacheGeometry geometry;
    for (int window : {7, 4, 7, draft ? 7 : 0}) {
        geometry.layers.push_back({
            {window ? kv::LayerPolicy::Kind::Ring : kv::LayerPolicy::Kind::Flat, window}, 2, 8});
    }
    if (draft) {
        geometry.dflash_block_size = 2;
    }
    return geometry;
}

static kv::CacheConfig config(bool bounded) {
    kv::CacheConfig result{4096, 0};
    if (bounded) {
        result.max_seqs = 4;
        result.max_write = 12;
        result.window_rewind = 3;
    }
    return result;
}

static void limits() {
    auto cfg = config(false);
    cfg.window_rewind = 0;
    check(!kv::valid(cfg), "missing limits accepted");
    cfg.max_write = 4;
    check(!kv::valid(cfg), "missing owner count accepted");
    cfg.max_seqs = 1;
    cfg.window_rewind = -1;
    check(!kv::valid(cfg), "negative reserve accepted");
    cfg.window_rewind = 0;
    auto geometry = layers(false);
    check(kv::valid(geometry, cfg), "zero reserve refused");
    Cache zero(geometry, cfg);
    check(zero.window_capacity() == 10, "zero reserve budget");
    const int32_t pos[] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    check(zero.seq_new() == 0, "missing owner");
    for (int i : {0, 4}) {
        check(zero.declare_step({0, 0, 0, 0}) && zero.place_step(0, pos + i, 4),
              "rejected block");
        zero.end_step();
    }
    check(zero.declare_step({0}) && zero.place_step(0, pos + 8, 1), "rejected token");
    zero.abandon_step();
    check(!zero.rewind(0, 7) && zero.pos(0) == 8, "rewound into an evicted row");
    check(zero.rewind(0, 0) && zero.declare_step({0}) && zero.place_step(0, pos, 1),
          "empty restart");
    zero.end_step();
    cfg.capacity = 10;
    Cache small(geometry, cfg);
    check(!small.window_capacity(), "remapped a short cache");
    cfg.capacity = 4096;
    geometry.layers.erase(geometry.layers.begin(), geometry.layers.end() - 1);
    Cache flat(geometry, cfg);
    check(!flat.window_capacity(), "remapped global attention");
    check(!flat.window_read_rows() && !small.window_read_rows(), "unexpected window view");
}

static std::vector<int> visible(const kv::CellStep & step, const std::vector<int> & pool, int q) {
    std::vector<int> ids;
    for (int j = 0; j < step.read_len; ++j) {
        if (step.mask_bits[q * step.read_len + j]) {
            check(pool.at(j) > 0, "read an unwritten row");
            ids.push_back(pool[j]);
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

static void compare(bool draft) {
    const auto geometry = layers(draft);
    Cache full(geometry, config(false));
    Cache bounded(geometry, config(true));
    check(!full.window_capacity() && bounded.window_capacity() == 48, "unexpected slot budget");
    std::vector<int> flat(full.capacity()), local(bounded.window_capacity());
    int serial = 1;
    auto run = [&](const std::vector<int32_t> & ids, bool abort = false) {
        std::vector<int32_t> pos;
        std::vector<int> added(4);
        for (int id : ids) {
            check(full.pos(id) == bounded.pos(id), "cursor divergence");
            pos.push_back(full.pos(id) + added.at(id)++);
        }
        check(full.declare_step(ids) && bounded.declare_step(ids), "valid step refused");
        int extent = 0;
        for (int layer : {0, 3, 1, 2, 0}) {
            const auto * a = full.place_step(layer, pos.data(), ids.size());
            const auto * b = bounded.place_step(layer, pos.data(), ids.size());
            check(a && b && a->query_rows == b->query_rows, "query order changed");
            extent = std::max(extent, b->read_len);
            if (layer == 0) {
                for (size_t i = 0; i < ids.size(); ++i) {
                    flat.at(a->cells.at(i)) = serial + i;
                    local.at(b->cells.at(i)) = serial + i;
                }
            }
            const bool sliding = geometry.layers[layer].policy.window > 0;
            if (sliding) {
                check(b->read_len <= bounded.window_capacity(), "window overflow");
                check(b->read_len == bounded.window_read_rows(), "wrong window extent");
            } else {
                check(a->cells == b->cells && a->read_len == b->read_len, "global rows changed");
            }
            const int n = draft ? b->query_rows.size() : ids.size();
            check(b->mask_bits.size() == static_cast<size_t>(n * b->read_len), "mask shape");
            for (int q = 0; q < n; ++q) {
                check(visible(*a, flat, q) == visible(*b, sliding ? local : flat, q),
                      "visible tokens changed after eviction");
            }
        }
        check(bounded.read_rows() == extent, "wrong graph extent");
        serial += ids.size();
        if (abort) {
            full.abandon_step();
            bounded.abandon_step();
        } else {
            full.end_step();
            bounded.end_step();
        }
        check(full.free_cells() == bounded.free_cells(), "logical allocation diverged");
    };
    auto clone = [&](int src, int upto) {
        auto next = bounded.seq_clone(src, upto);
        check(next && full.seq_clone(src, upto) == next, "clone refused");
    };
    auto drop = [&](int id) {
        check(full.seq_rm(id) && bounded.seq_rm(id), "drop failed");
    };
    auto rewind = [&](int id, int upto) {
        check(full.rewind(id, upto) && bounded.rewind(id, upto), "safe rewind refused");
    };

    check(full.seq_new() == 0 && bounded.seq_new() == 0, "initial owner");
    run(std::vector<int32_t>(12, 0));
    clone(0, 10);
    for (int i = 0; i < 8; ++i) {
        run(std::vector<int32_t>(12, 0));
    }
    check(!bounded.rewind(0, 20) && !bounded.seq_clone(0, 20), "evicted prefix reused");
    clone(0, bounded.pos(0) - 3);
    clone(1, 10);
    check(!bounded.seq_new(), "owner limit missing");
    check(!bounded.declare_step(std::vector<int32_t>(13, 0)), "write limit missing");
    run({0, 0, 1, 1, 2, 2, 3, 3}, true);
    run({3, 3, 2, 2, 1, 1, 0, 0});
    std::mt19937 rng(4096);
    for (int i = 0; i < 500; ++i) {
        const int a = rng() % 4, b = (a + 1 + rng() % 3) % 4;
        if (i % 17 == 0) {
            drop(a);
            clone(b, bounded.pos(b));
        }
        if (i % 23 == 0) {
            rewind(a, 0);
        }
        std::vector<int32_t> ids(3 + rng() % 4, a);
        ids.insert(ids.end(), 3 + rng() % 4, b);
        if (!draft && i % 2) {
            std::shuffle(ids.begin(), ids.end(), rng);
        }
        const bool abort = i % 11 == 0;
        run(ids, abort);
        if (!abort && (draft || i % 3 == 0)) {
            rewind(a, bounded.pos(a) - 2);
            rewind(b, bounded.pos(b) - 2);
        }
    }
    bounded.clear();
    full.clear();
    check(full.seq_new() == 0 && bounded.seq_new() == 0, "clear lost owner");
    run({0, 0, 0, 0});
    std::printf("%s passed (%d simulated writes)\n", draft ? "DFlash" : "mixed layers", serial - 1);
}

// Fill every slot and exercise the top bit in the shared ownership mask.
static void all_owners() {
    constexpr int owners = 64;
    auto cfg = config(true);
    cfg.max_seqs = cfg.max_write = owners;
    Cache cache(layers(false), cfg);
    const int budget = owners * (7 - 1 + 3) + owners;
    check(cache.window_capacity() == budget, "all-owner budget");
    std::vector<int> pool(budget);
    std::vector<int32_t> ids;
    for (int id = 0; id < owners; ++id) {
        check(cache.seq_new() == id, "owner refused");
        ids.push_back(id);
    }
    check(!cache.seq_new(), "owner mask overflow");
    for (int t = 0; t < 24; ++t) {
        std::vector<int32_t> positions(owners, t);
        check(cache.declare_step(ids), "owner batch refused");
        const auto * step = cache.place_step(0, positions.data(), owners);
        check(step && step->read_len == std::min(budget, (t + 1) * owners), "slot leak");
        for (int id : ids) {
            pool.at(step->cells.at(id)) = 1 + t * owners + id;
        }
        for (int id : ids) {
            std::vector<int> expected;
            for (int k = std::max(0, t - 6); k <= t; ++k) {
                expected.push_back(1 + k * owners + id);
            }
            check(visible(*step, pool, id) == expected, "cross-owner visibility");
        }
        cache.end_step();
    }
    std::puts("64 owners at full slot capacity passed");
}

static void prompt_positions(bool draft) {
    auto cfg = config(true);
    cfg.max_write = 64;
    const auto geometry = layers(draft);
    Cache ref(geometry, cfg), fast(geometry, cfg, true);
    check(ref.seq_new() == 0 && fast.seq_new() == 0, "missing owner");
    auto run = [&](std::vector<int32_t> ids, bool abort = false) {
        int offset[2]{};
        std::vector<int32_t> pos;
        for (int id : ids) {
            pos.push_back(ref.pos(id) + offset[id]++);
        }
        check(ref.declare_step(ids) && fast.declare_step(ids), "declare prompt");
        for (int layer : {3, 1, 0, 2}) {
            auto * a = ref.place_step(layer, pos.data(), ids.size());
            auto * b = fast.place_step(layer, pos.data(), ids.size());
            check(a && b && a->cells == b->cells && a->read_len == b->read_len,
                  "prompt placement changed");
            if (draft || ids.size() <= 16 || offset[0] * offset[1] != 0) {
                check(b->key_positions.empty() && a->mask_bits == b->mask_bits, "wrong fallback");
                continue;
            }
            check(b->key_positions.size() == static_cast<size_t>(a->read_len) &&
                  b->mask_bits.empty(), "expected key positions");
            const int w = geometry.layers[layer].policy.window;
            const int first = w ? std::max(0, pos.front() - w + 1) : 0;
            auto rows = b->visible_rows(first, pos.back(), 16);
            check(!rows.empty() && rows.size() % 16 == 0, "wrong attention tile count");
            std::vector<bool> selected(a->read_len);
            int last = -1;
            for (size_t j = 0; j < rows.size(); ++j) {
                int row = rows[j];
                if (row >= 0) {
                    check(row > last && row < a->read_len && size_t(row % 16) == j % 16,
                          "shifted or repeated KV row");
                    selected.at(row) = true;
                    last = row;
                }
            }
            for (size_t i = 0; i < ids.size(); ++i) {
                for (int j = 0; j < a->read_len; ++j) {
                    int k = b->key_positions.at(j);
                    bool visible = k >= 0 && k <= pos[i] && (!w || pos[i] - k < w);
                    check(selected[j] == (k >= first && k <= pos.back()), "wrong attention row");
                    check(a->mask_bits.at(i * a->read_len + j) == visible, "prompt mask changed");
                }
            }
        }
        if (abort) {
            ref.abandon_step();
            fast.abandon_step();
        } else {
            ref.end_step();
            fast.end_step();
        }
    };
    run(std::vector<int32_t>(17, 0));
    check(ref.seq_clone(0, 16) == 1 && fast.seq_clone(0, 16) == 1, "prompt fork");
    run(std::vector<int32_t>(64, 1));
    run(std::vector<int32_t>(16, 0));
    run(std::vector<int32_t>(37, 0), true);
    run(std::vector<int32_t>(37, 0));
    std::vector<int32_t> both(32, 0);
    std::fill(both.begin() + 17, both.end(), 1);
    run(both);
    check(ref.rewind(0, 0) && fast.rewind(0, 0), "prompt reset");
    run(std::vector<int32_t>(64, 1));
    run(std::vector<int32_t>(33, 0));
}

static void long_context() {
    constexpr int capacity = 1 << 20;
    constexpr int window = 2048;
    kv::CacheGeometry geometry{{
        {{kv::LayerPolicy::Kind::Ring, window}, 2, 128},
        {{kv::LayerPolicy::Kind::Flat, 0}, 2, 128},
    }};
    kv::CacheConfig cfg{capacity, 0};
    cfg.max_write = 511;
    cfg.max_seqs = 1;
    cfg.window_rewind = 64;
    Cache cache(geometry, cfg);
    check(cache.seq_new() == 0 && cache.window_capacity() == 2622, "single owner bound");
    for (int first = 0; first < capacity;) {
        int count = std::min(*cfg.max_write, capacity - first);
        std::vector<int32_t> positions(count);
        std::iota(positions.begin(), positions.end(), first);
        check(cache.declare_step(std::vector<int32_t>(count, 0)), "full prefix rejected");
        const auto * full = cache.place_step(1, positions.data(), count);
        check(full && full->causal_prefix && full->cells == positions &&
              full->mask_bits.empty() && cache.read_rows() == first + count, "causal extent");
        if (first % (511 * 256) == 0 || first + count == capacity) {
            const auto * ring = cache.place_step(0, positions.data(), count);
            check(ring && !ring->causal_prefix && ring->read_len <= 2622, "unbounded layer");
            check(ring->read_len == cache.window_read_rows(), "wrong sliding view");
            for (int q : {0, count - 1}) {
                const auto start = ring->mask_bits.begin() + q * ring->read_len;
                check(std::count(start, start + ring->read_len, 1) ==
                      std::min(window, first + q + 1), "wrong sliding mask width");
            }
        }
        cache.end_step();
        first += count;
    }
    check(!cache.declare_step({0}), "overflow accepted");
    check(!cache.rewind(0, 8) && cache.rewind(0, capacity - 3), "rollback floor");
    const int32_t last[] = {capacity - 3, capacity - 2, capacity - 1};
    check(cache.declare_step({0, 0, 0}) && cache.place_step(1, last, 3), "replacement");
    cache.abandon_step();
    check(cache.pos(0) == capacity - 3 && cache.free_cells() == 3, "abandon lost prefix");
    check(cache.rewind(0, 0) && cache.pos(0) == 0 && cache.free_cells() == capacity,
          "reset lost capacity");
    std::puts("1,048,576 logical positions passed");
}

int main() {
    limits();
    compare(false);
    compare(true);
    prompt_positions(false);
    prompt_positions(true);
    all_owners();
    long_context();
}
