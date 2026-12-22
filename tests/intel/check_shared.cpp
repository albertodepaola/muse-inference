// SPDX-License-Identifier: Apache-2.0
// Verify optional in-batch sharing without a GPU, model or worker.
#include <executorch/extension/llm/batching/decode_first_scheduler.h>
#include <executorch/extension/llm/cache/cell_cache.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kv = executorch::extension::llm::cache;
namespace batch = executorch::extension::llm::batching;

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static batch::Task prompt(int id, int length, int common) {
    std::vector<batch::Token> tokens;
    for (int i = 0; i < length; ++i) {
        tokens.push_back(i < common ? i : (id + 1) * 1000 + i);
    }
    auto data = std::make_shared<const std::vector<batch::Token>>(std::move(tokens));
    return {id, false, {id, true, 0, data->size(), data, 0}, false};
}

static void scheduling() {
    const auto a = prompt(0, 170, 149);
    const auto b = prompt(1, 165, 149);
    const auto c = prompt(2, 164, 149);
    const auto d = prompt(3, 165, 149);
    for (bool enabled : {false, true}) {
        auto scheduler = batch::DecodeFirstScheduler::create(511, 4, 507, enabled);
        check(scheduler && scheduler->submit({a, b, c, d}), "scheduler setup");
        auto tasks = scheduler->get_work();
        check(tasks.size() == (enabled ? 4u : 3u), "wrong admission");
        check(scheduler->has_work() != enabled, "lost or duplicated task");
        if (!enabled) {
            auto rest = scheduler->get_work();
            check(rest.size() == 1 && rest[0].tid == d.tid, "wrong deferred task");
        }
    }
    check(batch::SharedPrefill::fits({a, b, c}, d, 217), "exact fit refused");
    check(!batch::SharedPrefill::fits({a, b, c}, d, 216), "over budget");
    check(!batch::SharedPrefill::fits({a}, a, 511), "duplicate session");
    check(!batch::SharedPrefill::fits({a}, prompt(3, 170, 63), 511), "short prefix");
    check(batch::SharedPrefill::fits({a}, prompt(3, 170, 64), 511), "threshold");
    for (int mutation = 0; mutation < 6; ++mutation) {
        auto x = d;
        switch (mutation) {
            case 0: x.input.position = 1; break;
            case 1: x.input.offset = 1; break;
            case 2: x.input.produce_output = false; break;
            case 3: --x.input.size; break;
            case 4: x.input.payload = batch::PreparedInputPtr{}; break;
            case 5: x.input.payload = batch::TokenInputPtr{}; break;
        }
        check(!batch::SharedPrefill::fits({a}, x, 511), "ineligible input");
    }
    auto scheduler = batch::DecodeFirstScheduler::create(511, 4, 507, true);
    auto decode = prompt(4, 1, 0);
    decode.is_decode = true;
    check(scheduler->submit({a, b, c, d, decode}), "mixed submit");
    auto mixed = scheduler->get_work();
    check(mixed.size() == 4 && mixed.front().is_decode, "decode priority");
    check(scheduler->cancel(d.input.sid).size() == 1 && !scheduler->has_work(), "cancel");
    auto far = prompt(3, 165, 0);
    check(scheduler->submit({a, b, c, far}) && scheduler->get_work().size() == 3,
          "dissimilar starts");
    check(scheduler->clear().size() == 1, "deferred prompt lost");
    check(scheduler->submit({prompt(1, 320, 310), prompt(2, 320, 310),
                             prompt(3, 320, 310)}) &&
          scheduler->get_work().size() == 2 && scheduler->clear().size() == 1,
          "more than one extra chunk admitted");
}

static void consecutive_prefill() {
    check(!batch::DecodeFirstScheduler::create(511, 4, 507, false, 0), "zero turn limit");
    auto chunks = [](int owner, int count) {
        std::vector<batch::Task> tasks;
        for (int i = 0; i < count; ++i) {
            auto t = prompt(owner, 507, 0);
            t.tid = 1000 * owner + i;
            t.input.position = 507 * i;
            t.input.produce_output = i + 1 == count;
            tasks.push_back(t);
        }
        return tasks;
    };
    for (int width : {1, 2, 8, 64}) {
        auto scheduler = batch::DecodeFirstScheduler::create(511, 4, 507, false, width);
        for (int owner = 0; owner < 4; ++owner) {
            check(scheduler->submit(chunks(owner, width * 2)), "prefill submit");
        }
        for (int step = 0; step < 8 * width; ++step) {
            auto decode = prompt(9, 1, 0);
            decode.tid = 9000 + step;
            decode.is_decode = true;
            check(scheduler->submit({decode}), "decode submit");
            auto work = scheduler->get_work();
            int owner = step / width % 4;
            int part = step / (4 * width) * width + step % width;
            check(work.size() == 2 && work.front().is_decode, "decode deferred");
            check(work.back().input.sid == owner && work.back().tid == 1000 * owner + part,
                  "wrong consecutive prompt order");
        }
        check(!scheduler->has_work(), "stranded prompt");
    }
    auto scheduler = batch::DecodeFirstScheduler::create(511, 4, 507, false, 8);
    check(scheduler->submit(chunks(0, 9)) && scheduler->submit(chunks(1, 4)), "cancel setup");
    check(scheduler->get_work().front().input.sid == 0, "first turn");
    check(scheduler->cancel(0).size() == 8, "cancel turn");
    check(scheduler->get_work().front().input.sid == 1, "cancelled session ran");
    check(scheduler->clear().size() == 3, "clear turn");
    check(scheduler->submit(chunks(1, 9)) && scheduler->submit(chunks(0, 1)), "reuse setup");
    for (int i = 0; i < 8; ++i) {
        check(scheduler->get_work().front().input.sid == 1, "stale credit");
    }
    check(scheduler->get_work().front().input.sid == 0, "turn exceeded");
    check(scheduler->clear().size() == 1, "lost final chunk");
    std::puts("Bounded consecutive prefill, decode priority, cancel and clear passed");
}

static void tap_order() {
    std::mt19937 rng(64132);
    for (int trial = 0; trial < 4000; ++trial) {
        const int clients = 2 + rng() % 7;
        const int common = 64 + rng() % 155;
        std::vector<batch::Task> tasks;
        std::vector<batch::Token> original;
        for (int i = 0; i < clients; ++i) {
            // Include identical prompts and suffixes wider than the prefix.
            const int length = common + 1 + (trial % 5 ? rng() % 250 : 0);
            tasks.push_back(prompt(i, length, trial % 5 ? common : length));
            auto data = std::get<batch::TokenInputPtr>(tasks.back().input.payload);
            original.insert(original.end(), data->begin(), data->end());
        }
        auto layout = batch::SharedPrefill::plan(
            tasks.size(), original.size(),
            [&](size_t i) -> const batch::Input & { return tasks[i].input; });
        check(layout.common == common, "wrong prefix length or missing private logit");
        auto rows = original;
        layout.compact(rows);
        check(rows.size() == original.size() - (clients - 1) * common, "wrong savings");
        for (int i = 0; i < clients; ++i) {
            const int last = layout.bounds[i + 1] - 1;
            check(rows.at(last - i * common) == original.at(last), "logit row");
        }
        rows.resize(original.size(), 0);
        layout.expand([&](int src, int n, int dst) {
            check(src >= 0 && n > 0 && src + n <= dst &&
                  dst + n <= static_cast<int>(rows.size()), "overlapping tap copy");
            std::copy_n(rows.data() + src, n, rows.data() + dst);
        });
        check(rows == original, "wrong tap order");
    }
}

static void ownership(bool bounded) {
    kv::CacheGeometry geometry{{
        {{kv::LayerPolicy::Kind::Ring, 4}, 2, 8},
        {{kv::LayerPolicy::Kind::Flat, 0}, 2, 8},
    }};
    kv::CacheConfig cfg{128, 0};
    if (bounded) {
        cfg.max_seqs = 4;
        cfg.max_write = 10;
        cfg.window_rewind = 2;
    }
    kv::CellCache cache(geometry, cfg);
    auto * shared = cache.as<kv::SharedBatchControl>();
    check(shared, "missing shared cache control");
    for (int i = 0; i < 4; ++i) {
        check(cache.seq_new() == i, "new owner");
    }
    const std::vector<int32_t> ids{2, 2, 2, 2, 2, 0, 0, 3, 3, 3};
    const int32_t pos[] = {0, 1, 2, 3, 4, 3, 4, 3, 4, 5};
    const int32_t bad[] = {0, 1, 2, 3, 4, 0, 1, 3, 4, 5};
    for (int trial = 0; trial < 2; ++trial) {
        check(shared->declare_shared_step(ids, 3), "shared declaration");
        check(!shared->declare_shared_step(ids, 5) &&
              !shared->declare_shared_step({0, 0, 1, 0}, 1) &&
              !shared->declare_shared_step({0, 0}, 1) &&
              !shared->declare_shared_step({0, 0, 4}, 1), "invalid declaration");
        check(!cache.place_step(0, bad, 10), "misaligned positions");
        for (int layer : {0, 1}) {
            auto * s = cache.place_step(layer, pos, 10);
            check(s && s->length == 10 && !s->causal_prefix, "place");
            for (int i = 0; i < 10; ++i) {
                for (int j = 0; j < 10; ++j) {
                    const bool allowed = (j < 3 || ids[i] == ids[j]) &&
                        pos[j] <= pos[i] && (layer == 1 || pos[j] > pos[i] - 4);
                    check(s->mask_bits.at(i * s->read_len + s->cells.at(j)) == allowed,
                          "incorrect private or shared mask");
                }
            }
        }
        check(cache.pos(0) == 5 && cache.pos(1) == 0 && cache.pos(2) == 5 &&
              cache.pos(3) == 6 && cache.free_cells() == 118, "logical positions");
        if (trial == 0) {
            cache.abandon_step();
            for (int x = 0; x < 4; ++x) {
                check(cache.pos(x) == 0, "partial rollback");
            }
            check(cache.free_cells() == 128, "rollback leak");
        } else {
            cache.end_step();
        }
    }
    check(!shared->declare_shared_step(ids, 3), "resumed session");
    check(cache.rewind(2, 1) && cache.seq_rm(0) && cache.seq_rm(1), "release");
    check(cache.free_cells() == 122 && cache.pos(3) == 6, "lost sibling");
    auto clone = cache.seq_clone(3, 2);
    check(clone && cache.pos(*clone) == 2, "clone");
    for (int32_t i = 6; i < 46; ++i) {
        check(cache.declare_step({3}) && cache.place_step(0, &i, 1), "advance");
        cache.end_step();
    }
    check(cache.seq_rm(3) && cache.free_cells() == 126, "orphaned prefix");
    const int32_t next[] = {1, 2};
    check(cache.declare_step({2, *clone}), "private step");
    auto * step = cache.place_step(0, next, 2);
    check(step, "private placement");
    auto read = [&](int row) {
        auto begin = step->mask_bits.begin() + row * step->read_len;
        return std::count(begin, begin + step->read_len, 1);
    };
    check(read(0) == 2 && read(1) == 3, "evicted a slower owner's rows");
    cache.end_step();
    check(cache.seq_rm(2) && cache.seq_rm(*clone) && cache.free_cells() == 128, "leak");
}

int main() {
    scheduling();
    consecutive_prefill();
    tap_order();
    ownership(false);
    ownership(true);
    std::puts("Shared prefill admission, 4000 tap layouts and cache ownership passed");
}
