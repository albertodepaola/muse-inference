// SPDX-License-Identifier: Apache-2.0
// Hardware check for the ggml module shipped in the Intel wheel.
// Compare each output with a CPU calculation on the same stored weights.
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Floats = std::vector<float>;

static Floats samples(size_t count) {
    static std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    Floats result(count);
    for (auto & value : result) {
        value = dist(rng);
    }
    return result;
}

static void check(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

struct Graph {
    ggml_backend_t gpu;
    ggml_context * ctx;
    ggml_cgraph * graph;
    ggml_backend_buffer_t buffer = nullptr;

    explicit Graph(ggml_backend_t device) : gpu(device), ctx(ggml_init({4 << 20, nullptr, true})),
                                           graph(ggml_new_graph(ctx)) {}

    ~Graph() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    void allocate(ggml_tensor * output) {
        ggml_build_forward_expand(graph, output);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, gpu);
        check(buffer, "GPU buffer allocation failed");
    }

    void set(ggml_tensor * tensor, const Floats & data) {
        check(data.size() * sizeof(float) == ggml_nbytes(tensor), "wrong input size");
        ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
    }

    void set_half(ggml_tensor * tensor, Floats & data) {
        std::vector<ggml_fp16_t> values(data.size());
        ggml_fp32_to_fp16_row(data.data(), values.data(), data.size());
        ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
        ggml_fp16_to_fp32_row(values.data(), data.data(), data.size());
    }

    void compare(ggml_tensor * out, const Floats & reference, const std::string & name, double tolerance) {
        check(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS, "GPU compute failed");
        Floats result(ggml_nelements(out));
        check(result.size() == reference.size(), "wrong result size");
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
        double error = 0, magnitude = 0;
        for (size_t i = 0; i < result.size(); ++i) {
            double diff = double(result[i]) - reference[i];
            error += diff * diff;
            magnitude += double(reference[i]) * reference[i];
        }
        double relative = std::sqrt(error / magnitude);
        std::printf("%s relative_rms=%.8g\n", name.c_str(), relative);
        check(relative <= tolerance, name + " outside tolerance");
    }
};

// Growing the cache increases the stride between heads. Copy each old
// prefix to the new stride and leave all newly allocated rows empty.
static void grow_kv(ggml_backend_t gpu) {
    Graph g(gpu);
    std::vector<ggml_tensor *> old, next;
    std::vector<const ggml_tensor *> sources;
    std::vector<ggml_tensor *> destinations;
    for (auto type : {GGML_TYPE_Q4_1, GGML_TYPE_F16}) {
        for (int i = 0; i < 2; ++i) {
            old.push_back(ggml_new_tensor_3d(g.ctx, type, 128, 1024, 2));
            next.push_back(ggml_new_tensor_3d(g.ctx, type, 128, 2048, 2));
        }
    }
    g.buffer = ggml_backend_alloc_ctx_tensors(g.ctx, gpu);
    check(g.buffer, "cache allocation failed");
    ggml_backend_buffer_clear(g.buffer, 0);
    auto view = [&](ggml_tensor * src, int head) {
        auto * part = ggml_view_2d(g.ctx, src, 128, 1024, src->nb[1], head * src->nb[2]);
        check(ggml_backend_view_init(part) == GGML_STATUS_SUCCESS, "cache view failed");
        return part;
    };
    std::vector<std::vector<uint8_t>> expected;
    for (size_t i = 0; i < old.size(); ++i) {
        std::vector<uint8_t> bytes(ggml_nbytes(old[i]));
        expected.emplace_back(ggml_nbytes(next[i]), 0);
        size_t width = old[i]->nb[2];
        for (int h = 0; h < 2; ++h) {
            for (size_t j = 0; j < width; ++j) {
                bytes[h * width + j] = uint8_t(1 + (17 * i + 7 * h + j) % 253);
            }
            std::copy_n(bytes.data() + h * width, width, expected.back().data() + h * next[i]->nb[2]);
            sources.push_back(view(old[i], h));
            destinations.push_back(view(next[i], h));
        }
        ggml_backend_tensor_set(old[i], bytes.data(), 0, bytes.size());
    }
    ggml_backend_tensor_copy_n(sources.data(), destinations.data(), sources.size());
    for (size_t i = 0; i < next.size(); ++i) {
        std::vector<uint8_t> bytes(ggml_nbytes(next[i]));
        ggml_backend_tensor_get(next[i], bytes.data(), 0, bytes.size());
        check(bytes == expected[i], "cache growth changed the old rows or overwrote new rows");
    }
    std::puts("Batched cache growth passed.");
}

// Rotate (1, 0) at absolute positions around the cache and context boundaries.
// The reference uses the same f32 phase as the model, with host sin/cos.
static void long_rope(ggml_backend_t gpu, int mode) {
    constexpr int d = 128, pairs = d / 2;
    constexpr int32_t positions[] = {
        0, 2047, 2048, 32767, 32768, 65535, 65536, 100000, 130816, 131071,
        131072, 262144, 524288, 1048320, 1048574, 1048575,
    };
    constexpr int n = sizeof(positions) / sizeof(positions[0]);
    Graph g(gpu);
    auto * x = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d, 1, n);
    auto * pos = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, n);
    auto * ff = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, pairs);
    auto * out = ggml_rope_ext(g.ctx, x, pos, ff, d, mode, 0, 1, 1, 0, 1, 0, 0);
    g.allocate(out);
    Floats input(d * n), factors(pairs), expected(d * n);
    for (int h = 0; h < pairs; ++h) {
        factors[h] = std::pow(500000.0, double(h) / pairs);
        for (int t = 0; t < n; ++t) {
            const int i = t * d + (mode == GGML_ROPE_TYPE_NORMAL ? 2 * h : h);
            const int j = i + (mode == GGML_ROPE_TYPE_NORMAL ? 1 : pairs);
            const float phase = positions[t] / factors[h];
            input[i] = 1;
            expected[i] = std::cos(phase);
            expected[j] = std::sin(phase);
        }
    }
    g.set(x, input);
    g.set(ff, factors);
    ggml_backend_tensor_set(pos, positions, 0, sizeof(positions));
    g.compare(out, expected, "RoPE mode=" + std::to_string(mode), 0.001);
}

// Include non-contiguous inputs and a fused bias. Dequantize exactly what
// went on the GPU, so weight compression is absent from the comparison.
static void product(ggml_backend_t gpu, ggml_type type, int k, int m, int n,
                    int owners = 1, bool strided = false, bool bias = false) {
    Graph g(gpu);
    const int pitch = k + (strided ? 16 : 0);
    auto * w = ggml_new_tensor_2d(g.ctx, type, k, m);
    auto * data = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, pitch, n, owners);
    auto * x = strided ? ggml_view_3d(g.ctx, data, k, n, owners, data->nb[1], data->nb[2], 0) : data;
    auto * out = ggml_mul_mat(g.ctx, w, x);
    ggml_tensor * add = nullptr;
    if (bias) {
        add = ggml_dup_tensor(g.ctx, out);
        out = ggml_add(g.ctx, out, add);
    }
    g.allocate(out);
    auto weights = samples(size_t(m) * k);
    auto input = samples(pitch * n * owners);
    auto expected = bias ? samples(m * n * owners) : Floats(m * n * owners, 0);
    if (add) {
        g.set(add, expected);
    }
    g.set(data, input);
    if (type == GGML_TYPE_F32) {
        g.set(w, weights);
    } else if (type == GGML_TYPE_F16) {
        g.set_half(w, weights);
    } else {
        std::vector<uint8_t> packed(ggml_nbytes(w));
        auto bytes = ggml_quantize_chunk(type, weights.data(), packed.data(), 0, m, k, nullptr);
        check(bytes == packed.size(), "wrong packed size");
        ggml_backend_tensor_set(w, packed.data(), 0, bytes);
        ggml_get_type_traits(type)->to_float(packed.data(), weights.data(), size_t(m) * k);
    }
    for (int j = 0; j < n * owners; ++j) {
        for (int i = 0; i < m; ++i) {
            const float * a = weights.data() + i * k;
            const float * b = input.data() + j * pitch;
            expected[j * m + i] += std::inner_product(a, a + k, b, 0.);
        }
    }
    const std::string shape = std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n) +
                              "x" + std::to_string(owners) + (strided ? " strided" : "") + (bias ? " bias" : "");
    g.compare(out, expected, std::string(ggml_type_name(type)) + " " + shape, 0.01);
}

static void attention(ggml_backend_t gpu, int n, int group, int length, bool interleaved = false) {
    Graph g(gpu);
    constexpr int d = 128, kv_heads = 2;
    const int heads = group * kv_heads;
    const float scale = 1.f / std::sqrt(float(d));
    auto * q = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d, n, heads);
    auto * k = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F16, d, length, kv_heads);
    auto * v = ggml_dup_tensor(g.ctx, k);
    auto * mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, length, n);
    auto * out = ggml_flash_attn_ext(g.ctx, q, k, v, mask, scale, 0, 0);
    g.allocate(out);
    auto qs = samples(ggml_nelements(q)), ks = samples(ggml_nelements(k)), vs = samples(ggml_nelements(v));
    Floats masks(length * n, 0), expected(d * n * heads, 0);
    g.set(q, qs);
    g.set_half(k, ks);
    g.set_half(v, vs);
    for (int j = 0; j < n; ++j) {
        // Different visible keys in each query catch cross-request leakage.
        const int visible = length - n + j;
        if (interleaved) {
            for (int t = 0; t < visible; ++t) {
                masks[length * j + t] = t % n == j ? -0.25f * (t % 3) : -std::numeric_limits<float>::infinity();
            }
        }
        std::fill(masks.begin() + length * j + visible, masks.begin() + length * (j + 1),
                  -std::numeric_limits<float>::infinity());
        for (int h = 0; h < heads; ++h) {
            const auto * a = qs.data() + (h * n + j) * d;
            const int offset = h / group * length * d;
            Floats prob(visible);
            for (int t = 0; t < visible; ++t) {
                prob[t] = std::inner_product(a, a + d, ks.data() + offset + t * d, 0.) * scale
                        + masks[length * j + t];
            }
            const float highest = *std::max_element(prob.begin(), prob.end());
            for (float & x : prob) {
                x = std::exp(x - highest);
            }
            const double total = std::accumulate(prob.begin(), prob.end(), 0.);
            for (int t = 0; t < visible; ++t) {
                for (int i = 0; i < d; ++i) {
                    expected[(j * heads + h) * d + i] += vs[offset + t * d + i] * prob[t] / total;
                }
            }
        }
    }
    g.set_half(mask, masks);
    g.compare(out, expected, "attention n=" + std::to_string(n) + " group=" + std::to_string(group), 0.003);
}

// Indexed attention is optional. Unsupported shapes must be declined before
// a graph tries to read a compact mask as a full physical cache.
static void indexed_shapes(ggml_backend_t gpu, ggml_type type, bool enabled) {
    Graph g(gpu);
    auto supports = [&](int queries, int heads, int keys, float softcap = 0.f) {
        auto * q = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, 128, queries, heads);
        auto * k = ggml_new_tensor_3d(g.ctx, type, 128, 4096, 2);
        auto * v = ggml_dup_tensor(g.ctx, k);
        auto * mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, keys, queries);
        auto * rows = ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, keys);
        auto * out = ggml_flash_attn_ext_rows(g.ctx, q, k, v, mask, rows, 1.f, 0.f, softcap);
        return ggml_backend_supports_op(gpu, out);
    };
    check(supports(17, 32, 256) == enabled && supports(512, 32, 4096) == enabled,
          "indexed capability mismatch");
    check(!supports(16, 32, 256) && !supports(513, 32, 512) &&
          !supports(17, 16, 256) && !supports(17, 32, 272) &&
          !supports(17, 32, 512, 0.5f), "unsupported indexed shape accepted");
}

// Compare the Xe kernels with a CPU calculation on the same stored values.
// Leave padding between heads, as in a growing batched cache.
static void packed_attention(ggml_backend_t gpu, int n, int length, int stride,
                             ggml_type type = GGML_TYPE_Q4_1, bool indexed = false) {
    Graph g(gpu);
    constexpr int d = 128, heads = 32;
    const float scale = 1.f / std::sqrt(float(d));
    auto * data = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, d, heads, n);
    auto * q = ggml_permute(g.ctx, data, 0, 2, 1, 3);
    auto * k = ggml_new_tensor_3d(g.ctx, type, d, stride, 2);
    auto * v = ggml_dup_tensor(g.ctx, k);
    auto * mask = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F16, length, n);
    int extent = indexed ? stride - 37 : length;
    auto active = [&](ggml_tensor * cache) {
        return ggml_view_3d(g.ctx, cache, d, extent, 2, cache->nb[1], cache->nb[2], 0);
    };
    auto * indices = indexed ? ggml_new_tensor_1d(g.ctx, GGML_TYPE_I32, length) : nullptr;
    auto * out = indexed
        ? ggml_flash_attn_ext_rows(g.ctx, q, active(k), active(v), mask, indices, scale, 0, 0)
        : ggml_flash_attn_ext(g.ctx, q, active(k), active(v), mask, scale, 0, 0);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    check(ggml_backend_supports_op(gpu, out), "attention unavailable");
    ggml_tensor * dense = nullptr, * dense_k = nullptr, * dense_v = nullptr;
    if (indexed) {
        dense_k = ggml_new_tensor_3d(g.ctx, type, d, length, 2);
        dense_v = ggml_dup_tensor(g.ctx, dense_k);
        dense = ggml_flash_attn_ext(g.ctx, q, dense_k, dense_v, mask, scale, 0, 0);
        ggml_prec_set_acc(dense, GGML_PREC_F32);
        ggml_build_forward_expand(g.graph, dense);
    }
    g.allocate(out);
    std::vector<int32_t> rows(length);
    std::iota(rows.begin(), rows.end(), 0);
    if (indexed) {
        for (int j = 0; j < length; ++j) {
            rows[j] = j % 17 == 3 || j + 7 >= length ? -1 : (j * 71 + 11) % extent;
        }
        ggml_backend_tensor_set(indices, rows.data(), 0, ggml_nbytes(indices));
    }
    auto fill = [&](ggml_tensor * tensor) {
        auto values = samples(ggml_nelements(tensor));
        if (type == GGML_TYPE_F16) {
            g.set_half(tensor, values);
            return values;
        }
        std::vector<uint8_t> bytes(ggml_nbytes(tensor));
        size_t size = ggml_quantize_chunk(GGML_TYPE_Q4_1, values.data(), bytes.data(),
                                          0, 2 * stride, d, nullptr);
        check(size == bytes.size(), "wrong Q4_1 size");
        ggml_backend_tensor_set(tensor, bytes.data(), 0, size);
        ggml_get_type_traits(GGML_TYPE_Q4_1)->to_float(bytes.data(), values.data(), values.size());
        return values;
    };
    auto qs = samples(ggml_nelements(q)), ks = fill(k), vs = fill(v);
    if (indexed) {
        auto gather = [&](ggml_tensor * src, ggml_tensor * dst) {
            const size_t width = src->nb[1];
            std::vector<uint8_t> source(ggml_nbytes(src)), target(ggml_nbytes(dst));
            ggml_backend_tensor_get(src, source.data(), 0, source.size());
            for (int head = 0; head < 2; ++head) {
                for (int t = 0; t < length; ++t) {
                    if (rows[t] >= 0) {
                        std::copy_n(source.data() + (head * stride + rows[t]) * width, width,
                                    target.data() + (head * length + t) * width);
                    }
                }
            }
            ggml_backend_tensor_set(dst, target.data(), 0, target.size());
        };
        gather(k, dense_k);
        gather(v, dense_v);
    }
    g.set(data, qs);
    Floats masks(length * n, 0);
    for (int j = 0; j < n; ++j) {
        // Empty splits, interleaved owners, and a nonzero additive bias.
        for (int t = 0; t < length; ++t) {
            masks[j * length + t] = rows[t] < 0 || t < length / 4 || (t + j) % 3 == 1
                ? -std::numeric_limits<float>::infinity()
                : (t % 7 == 0 ? -0.5f : 0.f);
        }
        auto end = masks.begin() + length * (j + 1);
        std::fill(end - (n - j - 1), end, -std::numeric_limits<float>::infinity());
    }
    g.set_half(mask, masks);
    check(ggml_backend_graph_compute(gpu, g.graph) == GGML_STATUS_SUCCESS, "attention failed");
    Floats result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    if (indexed) {
        Floats reference(result.size());
        ggml_backend_tensor_get(dense, reference.data(), 0, ggml_nbytes(dense));
        check(result == reference, "indexed attention differs from physically gathered cache");
    }
    double error = 0, magnitude = 0;
    // Cover every lane on small tiles. Sample both KV heads on larger ones.
    const bool sample = n > 32 || length > 16384;
    for (int h = 0; h < heads; ++h) {
        if (sample && h != 0 && h != heads - 1) {
            continue;
        }
        for (int j = 0; j < n; ++j) {
            if (sample && j != 0 && j != n / 2 && j != n - 1) {
                continue;
            }
            auto * query = qs.data() + (j * heads + h) * d;
            double total = 0, sum[d] = {};
            for (int t = 0; t < length - n + j + 1; ++t) {
                if (rows[t] < 0) {
                    continue;
                }
                int offset = (h / 16 * stride + rows[t]) * d;
                double weight = std::exp(scale * std::inner_product(query, query + d, ks.data() + offset, 0.) +
                                         masks[j * length + t]);
                total += weight;
                for (int i = 0; i < d; ++i) {
                    sum[i] += weight * vs[offset + i];
                }
            }
            for (int i = 0; i < d; ++i) {
                double want = sum[i] / total;
                double diff = result[(j * heads + h) * d + i] - want;
                error += diff * diff;
                magnitude += want * want;
            }
        }
    }
    double relative = std::sqrt(error / magnitude);
    std::printf("%s attention n=%d keys=%d indexed=%d relative_rms=%.8g\n",
                ggml_type_name(type), n, length, int(indexed), relative);
    check(relative <= 0.003, "attention outside tolerance");
}

// PTN leaves the heads and tokens in opposite order. Normalize one
// contiguous row at a time and check the resulting layout explicitly.
static void head_norm(ggml_backend_t gpu, int n, bool query) {
    Graph g(gpu);
    constexpr int k = 128;
    const int heads = query ? 32 : 2;
    auto * x = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, k, heads, n);
    auto * rows = ggml_permute(g.ctx, x, 0, 2, 1, 3);
    auto * out = ggml_rms_norm(g.ctx, rows, 1e-5f);
    auto * scalar = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, 1);
    if (query) {
        out = ggml_mul(g.ctx, out, scalar);
    }
    g.allocate(out);
    auto xs = samples(k * heads * n);
    Floats expected(xs.size());
    g.set(x, xs);
    const float scale = query ? 0.375f : 1.f;
    g.set(scalar, {scale});
    for (int h = 0; h < heads; ++h) {
        for (int j = 0; j < n; ++j) {
            auto * a = xs.data() + (j * heads + h) * k;
            const double rms = std::sqrt(std::inner_product(a, a + k, a, 0.) / k + 1e-5);
            for (int i = 0; i < k; ++i) {
                expected[(h * n + j) * k + i] = a[i] * scale / rms;
            }
        }
    }
    g.compare(out, expected, (query ? "query norm n=" : "key norm n=") + std::to_string(n), 1e-5);
}

static void norm(ggml_backend_t gpu, int n, bool residual) {
    Graph g(gpu);
    constexpr int k = 6656;
    auto * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, k, n);
    auto * w = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, k);
    auto * add = ggml_dup_tensor(g.ctx, x);
    auto * out = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, x, 1e-5f), w);
    if (residual) {
        out = ggml_add(g.ctx, out, add);
    }
    g.allocate(out);
    auto xs = samples(k * n), ws = samples(k), expected = samples(k * n);
    g.set(x, xs);
    g.set(w, ws);
    g.set(add, expected);
    for (int j = 0; j < n; ++j) {
        auto * a = xs.data() + j * k;
        double rms = std::sqrt(std::inner_product(a, a + k, a, 0.) / k + 1e-5);
        for (int i = 0; i < k; ++i) {
            auto & value = expected[j * k + i];
            value = a[i] * ws[i] / rms + (residual ? value : 0.);
        }
    }
    g.compare(out, expected, residual ? "norm + residual" : "norm", 1e-5);
}

// Both outputs are live. The residual stream feeds the next attention
// block while the normalized stream feeds its matrix products.
static void residual_norm(ggml_backend_t gpu, int n, bool reverse) {
    Graph g(gpu);
    constexpr int k = 6656;
    auto * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, k, n);
    auto * w0 = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, k);
    auto * w1 = ggml_dup_tensor(g.ctx, w0);
    auto * residual = ggml_dup_tensor(g.ctx, x);
    auto * y = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, x, 1e-5f), w0);
    auto * sum = reverse ? ggml_add(g.ctx, residual, y) : ggml_add(g.ctx, y, residual);
    auto * result = ggml_mul(g.ctx, ggml_rms_norm(g.ctx, sum, 1e-4f), w1);
    auto * out = ggml_add(g.ctx, result, sum);
    g.allocate(out);
    auto xs = samples(k * n), ws0 = samples(k), ws1 = samples(k), rs = samples(k * n);
    g.set(x, xs);
    g.set(w0, ws0);
    g.set(w1, ws1);
    g.set(residual, rs);
    for (int j = 0; j < n; ++j) {
        const float * a = xs.data() + j * k;
        float * r = rs.data() + j * k;
        double rms = std::sqrt(std::inner_product(a, a + k, a, 0.) / k + 1e-5);
        for (int i = 0; i < k; ++i) {
            r[i] += a[i] * ws0[i] / rms;
        }
        rms = std::sqrt(std::inner_product(r, r + k, r, 0.) / k + 1e-4);
        for (int i = 0; i < k; ++i) {
            r[i] += r[i] * ws1[i] / rms;
        }
    }
    g.compare(out, rs, "residual and normalization n=" + std::to_string(n), 1e-5);
}

// ggml_top_k promises the set of highest scoring IDs, in any order.
// Exercise ties, a partial last tile, and all-negative rows.
static void top16(ggml_backend_t gpu, int k, int n) {
    Graph g(gpu);
    auto * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, k, n);
    auto * out = ggml_top_k(g.ctx, x, 16);
    g.allocate(out);
    auto data = samples(k * n);
    for (int row = 0; row < n; ++row) {
        float * scores = data.data() + k * row;
        scores[k - 1 - row] = 2;
        if (row == 1) {
            std::fill_n(scores, k, -std::numeric_limits<float>::infinity());
        } else if (row == 2) {
            for (int j = 1; j < k; j += 13) {
                scores[j] = 2;
            }
        } else if (row == 3) {
            std::fill_n(scores, k, -1.f);
        }
    }
    g.set(x, data);
    check(ggml_backend_graph_compute(gpu, g.graph) == GGML_STATUS_SUCCESS, "top16 failed");
    std::vector<int32_t> ids(n * 16);
    ggml_backend_tensor_get(out, ids.data(), 0, ggml_nbytes(out));
    for (int row = 0; row < n; ++row) {
        float * scores = data.data() + row * k;
        auto first = ids.begin() + row * 16;
        std::sort(first, first + 16);
        check(*first >= 0 && first[15] < k, "top16 out of range");
        check(std::adjacent_find(first, first + 16) == first + 16, "duplicate top16 ID");
        Floats actual(16);
        for (int i = 0; i < 16; ++i) {
            actual[i] = scores[first[i]];
        }
        std::sort(actual.begin(), actual.end(), std::greater<float>());
        std::partial_sort(scores, scores + 16, scores + k, std::greater<float>());
        check(std::equal(actual.begin(), actual.end(), scores), "incorrect top16 scores");
    }
    std::printf("top16 k=%d n=%d passed\n", k, n);
}

static void argmax(ggml_backend_t gpu, int k) {
    Graph g(gpu);
    constexpr int n = 16;
    auto * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, k, n);
    auto * out = ggml_argmax(g.ctx, x);
    g.allocate(out);
    auto data = samples(k * n);
    for (int i = 0; i < n; ++i) {
        data[i * k + k - 1 - i] = 2;
    }
    // A late maximum in a lower-numbered lane must lose to an earlier
    // equal maximum. Verify NaNs and a fully masked row against the CPU.
    data[1] = 2;
    data[k] = std::numeric_limits<float>::quiet_NaN();
    data[2 * k + 2] = std::numeric_limits<float>::quiet_NaN();
    std::fill_n(data.data() + 3 * k, k, -std::numeric_limits<float>::infinity());
    if (k > 1024) {
        data[4 * k + 511] = data[4 * k + 512] = 3.f;
        data[5 * k + 7] = std::numeric_limits<float>::quiet_NaN();
        data[5 * k + 519] = 3.f;
    }
    g.set(x, data);
    check(ggml_backend_graph_compute(gpu, g.graph) == GGML_STATUS_SUCCESS, "argmax compute failed");
    int32_t result[n];
    ggml_backend_tensor_get(out, result, 0, sizeof(result));
    for (int i = 0; i < n; ++i) {
        auto * row = data.data() + i * k;
        auto expected = std::max_element(row, row + k) - row;
        check(result[i] == expected, "wrong maximum index at row " + std::to_string(i));
    }
    std::printf("argmax k=%d passed\n", k);
}

static void projections(ggml_backend_t gpu, int n, ggml_type value_type, bool feed_forward = false) {
    constexpr int k = 6656;
    const int count = feed_forward ? 2 : 3;
    const int width = feed_forward ? 19968 : 256;
    const int channels[] = {width, width, 4096};
    Graph g(gpu);
    auto * x = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * weights[3], * out[3];
    for (int i = 0; i < count; ++i) {
        auto type = i == 1 ? value_type : GGML_TYPE_Q4_K;
        weights[i] = ggml_new_tensor_2d(g.ctx, type, k, channels[i]);
        out[i] = ggml_mul_mat(g.ctx, weights[i], x);
        ggml_set_output(out[i]);
        if (i + 1 < count) {
            ggml_build_forward_expand(g.graph, out[i]);
        }
    }
    g.allocate(out[count - 1]);
    auto xs = samples(k * n);
    g.set(x, xs);
    Floats expected[3];
    for (int i = 0; i < count; ++i) {
        auto type = weights[i]->type;
        constexpr int unique = 64;
        auto a = samples(k * unique);
        std::vector<uint8_t> packed(ggml_nbytes(weights[i]));
        auto bytes = ggml_quantize_chunk(type, a.data(), packed.data(), 0, unique, k, nullptr);
        for (size_t p = bytes; p < packed.size(); p += bytes) {
            std::copy_n(packed.data(), bytes, packed.data() + p);
        }
        ggml_backend_tensor_set(weights[i], packed.data(), 0, packed.size());
        ggml_get_type_traits(type)->to_float(packed.data(), a.data(), a.size());
        expected[i].resize(channels[i] * n);
        for (int j = 0; j < n; ++j) {
            float * dst = expected[i].data() + j * channels[i];
            for (int r = 0; r < unique; ++r) {
                auto * w = a.data() + r * k;
                dst[r] = std::inner_product(w, w + k, xs.data() + j * k, 0.);
            }
            for (int r = unique; r < channels[i]; r += unique) {
                std::copy_n(dst, unique, dst + r);
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        const std::string layer = feed_forward ? "FFN" : "QKV";
        g.compare(out[i], expected[i], layer + " projection " + std::to_string(i) + " n=" + std::to_string(n), 0.01);
    }
}

static void gated_product(ggml_backend_t gpu, int n, ggml_type type, bool swiglu, bool square = false,
                          bool keep_gate = false) {
    constexpr int m = 6656, unique = 64;
    const int k = swiglu ? 19968 : 4096;
    Graph g(gpu);
    auto * a = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, k, n);
    auto * b = ggml_dup_tensor(g.ctx, a);
    auto * w = ggml_new_tensor_2d(g.ctx, type, k, m);
    auto * sigmoid = swiglu ? nullptr : ggml_sigmoid(g.ctx, a);
    auto * x = swiglu ? ggml_swiglu_split(g.ctx, a, b) : ggml_mul(g.ctx, square ? sigmoid : b, sigmoid);
    auto * out = ggml_mul_mat(g.ctx, w, x);
    if (keep_gate) {
        ggml_set_output(x);
    }
    g.allocate(out);
    auto xs = samples(k * n), ys = samples(k * n);
    g.set(a, xs);
    if (!square) {
        g.set(b, ys);
    }
    for (int i = 0; i < k * n; ++i) {
        float gate = (swiglu ? xs[i] : 1.f) / (1.f + std::exp(-xs[i]));
        xs[i] = gate * (square ? gate : ys[i]);
    }
    auto weights = samples(k * unique);
    std::vector<uint8_t> packed(ggml_nbytes(w));
    auto bytes = ggml_quantize_chunk(type, weights.data(), packed.data(), 0, unique, k, nullptr);
    for (size_t p = bytes; p < packed.size(); p += bytes) {
        std::copy_n(packed.data(), bytes, packed.data() + p);
    }
    ggml_backend_tensor_set(w, packed.data(), 0, packed.size());
    ggml_get_type_traits(type)->to_float(packed.data(), weights.data(), weights.size());
    Floats expected(n * m);
    for (int j = 0; j < n; ++j) {
        auto * dst = expected.data() + j * m;
        for (int r = 0; r < unique; ++r) {
            auto * row = weights.data() + r * k;
            dst[r] = std::inner_product(row, row + k, xs.data() + j * k, 0.);
        }
        for (int r = unique; r < m; r += unique) {
            std::copy_n(dst, unique, dst + r);
        }
    }
    const std::string op = swiglu ? "SwiGLU" : square ? "sigmoid squared" : "sigmoid";
    g.compare(out, expected, op + " " + ggml_type_name(type) + " n=" + std::to_string(n), 0.01);
    if (keep_gate) {
        g.compare(x, xs, op + " exposed activation n=" + std::to_string(n), 0.00001);
    }
}

static void prompt_checks(ggml_backend_t gpu, bool packed) {
    // Short products can include a ragged final tile, or several owners
    // flattened into a single dispatch. Check both sides of the cutoff.
    for (int n : {6, 7, 8, 9, 12, 15, 16, 17, 23, 24, 25, 31, 32, 33}) {
        projections(gpu, n, GGML_TYPE_Q4_K);
        projections(gpu, n, GGML_TYPE_Q4_K, true);
    }
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        product(gpu, type, 6656, 256, 31, 1, true);
        product(gpu, type, 6656, 256, 32, 1, false, true);
        product(gpu, type, 6656, 256, 5, 4);
    }
    // Multi-owner DFlash inputs can have fewer than eight rows or a
    // partially filled second tile after a request finishes.
    product(gpu, GGML_TYPE_Q4_K, 6656, 256, 3, 2);
    product(gpu, GGML_TYPE_Q4_K, 6656, 4096, 4, 3);
    product(gpu, GGML_TYPE_Q4_K, 6656, 256, 15, 1, true);
    gated_product(gpu, 9, GGML_TYPE_Q4_K, false);
    gated_product(gpu, 12, GGML_TYPE_Q4_K, true);
    product(gpu, GGML_TYPE_F16, 6656, 256, 8, 4);
    product(gpu, GGML_TYPE_F32, 6656, 1664, 5, 4);
    gated_product(gpu, 31, GGML_TYPE_Q4_K, false);
    gated_product(gpu, 32, GGML_TYPE_Q4_K, true);
    gated_product(gpu, 32, GGML_TYPE_Q6_K, true);
    // Include rows with strided inputs and pairs that exceed the short limit.
    product(gpu, GGML_TYPE_Q4_K, 4096, 4096, 17);
    product(gpu, GGML_TYPE_Q4_K, 4096, 4096, 17, 1, true);
    // Narrow keys and values. The 512-row shape lies outside one PTN
    // chunk. Exercise both contiguous and strided activations.
    product(gpu, GGML_TYPE_Q4_K, 6656, 256, 17);
    product(gpu, GGML_TYPE_Q4_K, 6656, 256, 17, 1, true);
    projections(gpu, 127, GGML_TYPE_Q4_K);
    projections(gpu, 507, GGML_TYPE_Q4_K);
    projections(gpu, 510, GGML_TYPE_Q6_K);
    projections(gpu, 511, GGML_TYPE_Q4_K);
    product(gpu, GGML_TYPE_Q4_K, 6656, 256, 512);
    gated_product(gpu, 128, GGML_TYPE_Q4_K, false);
    projections(gpu, 129, GGML_TYPE_Q4_K, true);
    // Full chunks from four-client and one-client runs. Up and gate
    // project the same source. Down reads a different activation tensor.
    projections(gpu, 507, GGML_TYPE_Q4_K, true);
    gated_product(gpu, 17, GGML_TYPE_Q4_K, true);
    // An exposed activation must survive even if the down projection is eligible.
    gated_product(gpu, 19, GGML_TYPE_Q4_K, true, false, true);
    gated_product(gpu, 33, GGML_TYPE_Q6_K, true);
    gated_product(gpu, 510, GGML_TYPE_Q4_K, true);
    if (packed) {
        packed_attention(gpu, 1, 256, 4096);
        packed_attention(gpu, 16, 272, 4096);
        packed_attention(gpu, 17, 512, 4096);
        packed_attention(gpu, 507, 2048, 4096);
        packed_attention(gpu, 510, 4080, 4096);
    }
}

int main(int argc, char ** argv) {
    const bool prompt_only = argc == 3 && std::string(argv[2]) == "--prefill";
    if (argc != 2 && !prompt_only) {
        std::fprintf(stderr, "Usage: check_vulkan /path/to/libggml-vulkan.so [--prefill]\n");
        return 2;
    }
    auto reg = ggml_backend_load(argv[1]);
    check(reg && ggml_backend_reg_dev_count(reg), "missing Vulkan device");
    auto device = ggml_backend_reg_dev_get(reg, 0);
    std::printf("device=%s\n", ggml_backend_dev_description(device));
    auto gpu = ggml_backend_dev_init(device, nullptr);
    check(gpu, "could not initialize device");
    grow_kv(gpu);
    using Xe2 = bool (*)(ggml_backend_t);
    auto xe2 = reinterpret_cast<Xe2>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_xe2_decode"));
    const bool packed = xe2 && xe2(gpu) && !std::getenv("GGML_VK_DISABLE_XE2_Q4_ATTENTION");
    using Indexed = bool (*)(ggml_backend_t, ggml_type);
    auto indexed = reinterpret_cast<Indexed>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_xe2_kv_rows"));
    for (auto type : {GGML_TYPE_F16, GGML_TYPE_Q4_1}) {
        const bool enabled = indexed && indexed(gpu, type);
        indexed_shapes(gpu, type, enabled);
        if (enabled) {
            packed_attention(gpu, 17, 512, 4096, type, true);
            packed_attention(gpu, 507, 2816, 16384, type, true);
            packed_attention(gpu, 422, 8192, 32768, type, true);
        }
    }
    if (prompt_only) {
        prompt_checks(gpu, packed);
        ggml_backend_free(gpu);
        std::puts("All prompt comparisons passed.");
        return 0;
    }
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int n = 1; n <= 17; ++n) {
            product(gpu, type, 6656, 256, n);
        }
        product(gpu, type, 19968, 128, 4, 1, false, true);
        product(gpu, type, 19968, 128, 4, 4);
        product(gpu, type, 6656, 128, 4, 2, true);
        product(gpu, type, 4096, 129, 9);
    }
    product(gpu, GGML_TYPE_Q4_K, 6656, 6656, 4);
    product(gpu, GGML_TYPE_F32, 6656, 1664, 4, 4);
    for (int n = 1; n <= 5; ++n) {
        projections(gpu, n, GGML_TYPE_Q4_K);
        projections(gpu, n, GGML_TYPE_Q6_K);
        projections(gpu, n, GGML_TYPE_Q4_K, true);
    }
    attention(gpu, 4, 16, 512, true);
    attention(gpu, 4, 16, 1536, true);
    attention(gpu, 4, 16, 1792, true);
    attention(gpu, 3, 4, 768, true);
    // Prefill with a partial last query tile and noncausal holes. Exercise
    // the padded sliding extent, the unaligned tail and a different group.
    attention(gpu, 19, 16, 2624, true);
    // Disjoint owners leave whole tiles empty. Check a partial group and
    // a final iteration with only two key tiles after the last full group.
    attention(gpu, 49, 16, 4128, true);
    attention(gpu, 23, 16, 2622, true);
    attention(gpu, 19, 4, 2624, true);
    long_rope(gpu, GGML_ROPE_TYPE_NORMAL);
    long_rope(gpu, GGML_ROPE_TYPE_NEOX);
    if (xe2 && xe2(gpu)) {
        check(ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(gpu)) >= 16,
              "Xe scratch alignment");
    }
    gated_product(gpu, 1, GGML_TYPE_Q4_K, true);
    gated_product(gpu, 4, GGML_TYPE_Q4_K, true);
    gated_product(gpu, 4, GGML_TYPE_Q6_K, true);
    gated_product(gpu, 4, GGML_TYPE_Q4_K, false);
    // Each live output must survive a grouped dispatch. Include a ragged
    // tile, 16 positions at verification and mixed-precision values.
    for (int n : {6, 8, 11, 16}) {
        projections(gpu, n, GGML_TYPE_Q4_K);
        projections(gpu, n, GGML_TYPE_Q6_K);
        projections(gpu, n, GGML_TYPE_Q4_K, true);
        gated_product(gpu, n, GGML_TYPE_Q4_K, true);
        gated_product(gpu, n, GGML_TYPE_Q6_K, true);
        gated_product(gpu, n, GGML_TYPE_Q4_K, false);
    }
    // This multiply needs the sigmoid on both inputs. It must stay unfused.
    gated_product(gpu, 4, GGML_TYPE_Q4_K, false, true);
    gated_product(gpu, 8, GGML_TYPE_Q4_K, false, true);
    argmax(gpu, 17);
    argmax(gpu, 202048);
    top16(gpu, 257, 6);
    top16(gpu, 4099, 6);
    top16(gpu, 202048, 12);
    for (int owners = 1; owners <= 4; ++owners) {
        product(gpu, GGML_TYPE_F16, 6656, 1664, 4, owners);
        product(gpu, GGML_TYPE_F16, 6656, 256, 3, owners, true);
    }
    for (int n : {1, 4, 8, 9, 12, 15, 16}) {
        residual_norm(gpu, n, true);
        residual_norm(gpu, n, false);
        head_norm(gpu, n, false);
        head_norm(gpu, n, true);
        norm(gpu, n, false);
        norm(gpu, n, true);
        attention(gpu, n, 16, 256);
        attention(gpu, n, 4, 384);
    }
    if (packed) {
        packed_attention(gpu, 1, 4096, 8192);
        packed_attention(gpu, 3, 4112, 8192);
        packed_attention(gpu, 4, 131072, 262144);
        packed_attention(gpu, 5, 8192, 8192);
        packed_attention(gpu, 16, 8192, 16384);
        packed_attention(gpu, 17, 8192, 8192);
        packed_attention(gpu, 25, 65552, 131072);
        packed_attention(gpu, 510, 32768, 65536);
        packed_attention(gpu, 511, 65792, 131072);
        packed_attention(gpu, 512, 8192, 8192);
        packed_attention(gpu, 4, 262400, 262400);
    }
    prompt_checks(gpu, packed);
    ggml_backend_free(gpu);
    std::puts("All comparisons passed.");
    return 0;
}
