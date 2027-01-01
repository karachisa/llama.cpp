// checks the MUL_MAT+ADD packs of the Metal graph reorder (devices, pack readers, src1 rows), and that the encoder fuses
// no MUL_MAT+ADD the reorder leaves unpacked
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"

#include <cmath>
#include <cstdio>
#include <vector>

static constexpr int     n_tensors = 64;
static constexpr float   scale     = 2.0f;
static constexpr float   norm_eps  = 1e-6f;
// a mat-mul the few-row MMA kernels take: K a multiple of their 64-weight step, 2..16 src1 rows
static constexpr int64_t n_k       = 64;
static constexpr int64_t n_m       = 16;
static constexpr int64_t n_rows    = 8;
// src1 row counts below, inside and above the 2..16 rows of the few-row MMA kernels
static const std::vector<int64_t> batch_rows = { 1, 4, 9, 64, 512 };

struct device_case {
    const char * name;

    bool has_native_simdgroup_mm;
    bool packed;
};

// a device with probed simdgroup matrices that are native (MTLGPUFamilyApple7+) only if has_native_simdgroup_mm
static ggml_metal_device_props device_props(bool has_native_simdgroup_mm) {
    ggml_metal_device_props props = {};
    props.has_simdgroup_mm = has_native_simdgroup_mm;
    return props;
}

// the index of t in the nodes of graph, -1 if absent
static int node_index(ggml_cgraph * graph, const ggml_tensor * t) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i) == t) {
            return i;
        }
    }
    return -1;
}

// the reordered positions of the tracked nodes
static std::vector<int> node_positions(ggml_cgraph * graph, const std::vector<ggml_tensor *> & tracked) {
    std::vector<int> res;
    for (const ggml_tensor * t : tracked) {
        res.push_back(node_index(graph, t));
    }
    return res;
}

// allocates the tensors of ctx in a CPU buffer marked as weights, as the model loader does
static ggml_backend_buffer_t alloc_weights(ggml_context * ctx) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

// what the add sums with the mat-mul
enum add_operand_kind {
    ADD_RESIDUAL,  // a same-shape activation
    ADD_BIAS,      // a one-row bias weight
    ADD_BIAS_VIEW, // a view of a bias weight
};

static const char * add_operand_name(add_operand_kind kind) {
    switch (kind) {
        case ADD_RESIDUAL:  return "residual";
        case ADD_BIAS:      return "bias";
        case ADD_BIAS_VIEW: return "bias view";
    }
    return "?";
}

static ggml_tensor * new_add_operand(ggml_context * ctx, ggml_context * ctx_w, add_operand_kind kind, int64_t rows) {
    switch (kind) {
        case ADD_RESIDUAL:  return ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, rows);
        case ADD_BIAS:      return ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_m, 1);
        case ADD_BIAS_VIEW: return ggml_reshape_2d(ctx, ggml_new_tensor_1d(ctx_w, GGML_TYPE_F32, n_m), n_m, 1);
    }
    return nullptr;
}

// the reordered positions of a mat-mul with rows src1 rows, the add of an operand of kind to it and an independent
// mat-mul, which the reorder runs between the first mat-mul and the add unless the pair is packed
static std::vector<int> reorder_mul_mat_add(int64_t rows, add_operand_kind kind) {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, rows);
    ggml_tensor * mm    = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add   = ggml_add(ctx, mm, new_add_operand(ctx, ctx_w, kind, rows));
    ggml_tensor * other = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_backend_buffer_t weights = alloc_weights(ctx_w);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, add);
    ggml_build_forward_expand(graph, other);
    ggml_graph_optimize(graph);
    const std::vector<int> res = node_positions(graph, { mm, add, other });

    ggml_backend_buffer_free(weights);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return res;
}

// true if the independent mat-mul of reorder_mul_mat_add does not run between the mat-mul and the add
static bool add_packed(const std::vector<int> & pos) {
    return !(pos[0] < pos[2] && pos[2] < pos[1]);
}

static bool check_pack(const device_case & c) {
    const std::vector<int> pos = reorder_mul_mat_add(n_rows, ADD_RESIDUAL);
    const bool packed = add_packed(pos);

    const bool ok = packed == c.packed;
    std::printf("%s: mat-mul and add packed %d (expected %d): %s\n", c.name, packed, c.packed, ok ? "OK" : "FAIL");
    return ok;
}

static int run_pack_cases(const std::vector<device_case> & cases) {
    int failures = 0;
    for (const device_case & c : cases) {
        failures += check_pack(c) ? 0 : 1;
    }
    return failures;
}

// true if every row count in rows gives the reorder of the first one, on a device that fuses MUL_MAT+ADD
static bool same_reorder_for_rows(const std::vector<int64_t> & rows, add_operand_kind kind) {
    const std::vector<int> first = reorder_mul_mat_add(rows.front(), kind);
    for (auto r = rows.begin() + 1; r != rows.end(); ++r) {
        if (reorder_mul_mat_add(*r, kind) != first) {
            return false;
        }
    }
    return true;
}

// the pack must not depend on the batch size, or graphs with the same nodes get another allocation per ubatch size,
// and a bias add, which the encoder never fuses, must stay free to run next to independent nodes
static bool check_row_independent_pack(add_operand_kind kind) {
    const bool same = same_reorder_for_rows(batch_rows, kind);
    const bool packed = add_packed(reorder_mul_mat_add(batch_rows.front(), kind));
    const bool expected = kind == ADD_RESIDUAL;
    const bool ok = same && packed == expected;
    std::printf("MUL_MAT+ADD of a %s, reorder independent of src1 rows %d, packed %d (expected %d): %s\n",
        add_operand_name(kind), same, packed, expected, ok ? "OK" : "FAIL");
    return ok;
}

static int run_row_independent_pack_cases() {
    int failures = 0;
    for (add_operand_kind kind : { ADD_RESIDUAL, ADD_BIAS, ADD_BIAS_VIEW }) {
        failures += check_row_independent_pack(kind) ? 0 : 1;
    }
    return failures;
}

// true if the encoder's check fuses a few-row MUL_MAT with a same-shape residual, which is a weight if weight_res;
// the check compares Metal buffer ranges, so the tensors live in Metal buffers
static bool encoder_fuses_mul_mat_add(bool weight_res) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU));
    ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx   = ggml_init(params);
    ggml_context * ctx_w = ggml_init(params);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows);
    ggml_tensor * mm  = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * add = ggml_add(ctx, mm, ggml_new_tensor_2d(weight_res ? ctx_w : ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_backend_buffer_t buffer  = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    ggml_backend_buffer_t weights = ggml_backend_alloc_ctx_tensors_from_buft(ctx_w, buft);
    ggml_backend_buffer_set_usage(weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params params_gf = { ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_gf = ggml_init(params_gf);
    ggml_cgraph * gf = ggml_new_graph(ctx_gf);
    ggml_build_forward_expand(gf, add);

    const int idxs[] = { 0, 1 };
    int n_fused = 1;
    const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, 2, 0, GGML_METAL_FUSION_FULL, &n_fused);
    const bool fused = fusion != nullptr && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MAT_ADD;
    ggml_free(ctx_gf);

    ggml_backend_buffer_free(weights);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx_w);
    ggml_free(ctx);
    return fused;
}

// the encoder may fuse only what the reorder packs, so it must leave a same-shape residual alone when it is a weight
static bool check_encoder_skips_weight_residual() {
    const bool fuses_residual = encoder_fuses_mul_mat_add(false);
    const bool fuses_weight   = encoder_fuses_mul_mat_add(true);
    const bool ok = fuses_residual && !fuses_weight;
    std::printf("encoder fuses MUL_MAT+ADD of a residual %d (expected 1), of a weight %d (expected 0): %s\n",
        fuses_residual, fuses_weight, ok ? "OK" : "FAIL");
    return ok;
}

static ggml_context * graph_ctx() {
    ggml_init_params params = { n_tensors*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    return ggml_init(params);
}

static void expand_all(ggml_cgraph * graph, const std::vector<ggml_tensor *> & outputs) {
    for (ggml_tensor * t : outputs) {
        ggml_build_forward_expand(graph, t);
    }
}

// the graph of outputs in build order, reordered for a device that fuses MUL_MAT+ADD
static ggml_cgraph * optimized_graph(ggml_context * ctx, const std::vector<ggml_tensor *> & outputs) {
    ggml_cgraph * graph = ggml_new_graph(ctx);
    expand_all(graph, outputs);
    ggml_graph_optimize(graph);
    return graph;
}

// the position of t among the nodes the encoder runs (views are skipped), -1 if absent
static int encoded_index(ggml_cgraph * graph, const ggml_tensor * t) {
    int res = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node == t) {
            return res;
        }
        res += ggml_op_is_empty(node->op) ? 0 : 1;
    }
    return -1;
}

// true if the encoder runs the nodes back to back in this order, so they fuse
static bool encoded_in_a_row(ggml_cgraph * graph, const std::vector<ggml_tensor *> & nodes) {
    const int first = encoded_index(graph, nodes[0]);
    for (size_t j = 1; j < nodes.size(); ++j) {
        if (encoded_index(graph, nodes[j]) != first + (int) j) {
            return false;
        }
    }
    return true;
}

static bool report_reader(const char * name, bool packed, bool reader_after) {
    const bool ok = packed && reader_after;
    std::printf("%s: packed %d, reader after the write %d (expected 1, 1): %s\n", name, packed, reader_after, ok ? "OK" : "FAIL");
    return ok;
}

// x feeds a MUL_MAT+ADD pack chained with RMS_NORM+MUL, and c reads the residual sum h, an output inside the pack
static bool check_chained_pack_reader() {
    ggml_context * ctx = graph_ctx();
    ggml_tensor * x  = ggml_scale(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_rows), scale);
    ggml_tensor * mm = ggml_mul_mat(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_k, n_m), x);
    ggml_tensor * h  = ggml_add(ctx, mm, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_m, n_rows));
    ggml_tensor * n  = ggml_rms_norm(ctx, h, norm_eps);
    ggml_tensor * m  = ggml_mul(ctx, n, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_m));
    ggml_tensor * c  = ggml_scale(ctx, h, scale);

    ggml_cgraph * graph = optimized_graph(ctx, { m, c });
    const bool packed = encoded_in_a_row(graph, { mm, h, n, m });
    const bool after  = encoded_index(graph, c) > encoded_index(graph, h);
    ggml_free(ctx);

    return report_reader("reader of a chained MUL_MAT+ADD sum", packed, after);
}

// verify ggml_graph_clear() and ggml_graph_cpy() reset uid = 0 so a mutated graph with the same
// n_nodes (e.g. [VIEW, RELU] -> [SQR, RELU]) never hits a stale fusion cache entry and skips node 0
static bool check_mutable_graph_uid_invalidation() {
    ggml_backend_dev_t dev_gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev_gpu) {
        std::printf("mutable graph uid invalidation: skipped (no GPU device)\n");
        return true;
    }

    ggml_backend_t be_gpu = ggml_backend_dev_init(dev_gpu, nullptr);
    if (!be_gpu) {
        std::printf("mutable graph uid invalidation: FAIL (backend init failed)\n");
        return false;
    }

    constexpr int64_t ne0 = 64;
    ggml_init_params params = {
        n_tensors * ggml_tensor_overhead() +
            3 * ggml_graph_overhead() +
            ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, true),
        nullptr,
        true,
    };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
    ggml_tensor * v      = ggml_view_1d(ctx, x, ne0, 0);
    ggml_tensor * r_view = ggml_relu(ctx, v);
    ggml_tensor * s      = ggml_sqr(ctx, x);
    ggml_tensor * r_sqr  = ggml_relu(ctx, s);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be_gpu);
    bool ok = (buf != nullptr);

    std::vector<float> h_x(ne0), h_zero(ne0, 0.0f), h_out(ne0, 0.0f);
    for (int64_t i = 0; i < ne0; ++i) {
        h_x[i] = (i % 2 == 0) ? -2.0f - 0.25f * (float) (i % 7) : 1.5f + 0.25f * (float) (i % 5);
    }

    auto verify_sqr_relu = [&](const char * label, ggml_tensor * out_t) -> bool {
        ggml_backend_tensor_get(out_t, h_out.data(), 0, ne0 * sizeof(float));
        for (int64_t i = 0; i < ne0; ++i) {
            const float expected = h_x[i] * h_x[i];
            if (std::fabs(h_out[i] - expected) > 1e-4f) {
                std::printf("%s: mismatch at %lld: got %f expected %f (stale filtered index?): FAIL\n",
                        label, (long long) i, h_out[i], expected);
                return false;
            }
        }
        return true;
    };

    if (ok) {
        ggml_backend_tensor_set(x, h_x.data(), 0, ne0 * sizeof(float));

        // 1. [VIEW, RELU] (uid != 0) -> ggml_graph_clear() -> [SQR, RELU] (same n_nodes = 2)
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, r_view);
        const bool n1_ok = (gf->n_nodes == 2);
        gf->uid = 0x1000001ULL;
        ok = ok && n1_ok && (ggml_backend_graph_compute(be_gpu, gf) == GGML_STATUS_SUCCESS);

        ggml_graph_clear(gf);
        const bool clear_uid_ok = (gf->uid == 0);
        ok = ok && clear_uid_ok;
        if (!clear_uid_ok) {
            std::printf("ggml_graph_clear did not reset uid (got %llu): FAIL\n", (unsigned long long) gf->uid);
        }

        // Poison s and r_sqr buffers with 0 so skipping SQR would yield 0 instead of x^2.
        ggml_backend_tensor_set(s,     h_zero.data(), 0, ne0 * sizeof(float));
        ggml_backend_tensor_set(r_sqr, h_zero.data(), 0, ne0 * sizeof(float));

        ggml_build_forward_expand(gf, r_sqr);
        ok = ok && (gf->n_nodes == 2) && (gf->uid == 0) &&
             (ggml_backend_graph_compute(be_gpu, gf) == GGML_STATUS_SUCCESS) &&
             verify_sqr_relu("after ggml_graph_clear", r_sqr);

        // 2. [VIEW, RELU] (uid != 0) -> ggml_graph_cpy(src=[SQR, RELU], dst) -> compute dst
        ggml_cgraph * gf_dst = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_dst, r_view);
        gf_dst->uid = 0x1000002ULL;
        ok = ok && (gf_dst->n_nodes == 2) && (ggml_backend_graph_compute(be_gpu, gf_dst) == GGML_STATUS_SUCCESS);

        ggml_cgraph * gf_src = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf_src, r_sqr);
        gf_src->uid = 0x1000003ULL;

        ggml_graph_cpy(gf_src, gf_dst);
        const bool cpy_uid_ok = (gf_dst->uid == 0);
        ok = ok && cpy_uid_ok;
        if (!cpy_uid_ok) {
            std::printf("ggml_graph_cpy did not reset dst->uid (got %llu): FAIL\n", (unsigned long long) gf_dst->uid);
        }

        ggml_backend_tensor_set(s,     h_zero.data(), 0, ne0 * sizeof(float));
        ggml_backend_tensor_set(r_sqr, h_zero.data(), 0, ne0 * sizeof(float));
        ok = ok && (gf_dst->n_nodes == 2) &&
             (ggml_backend_graph_compute(be_gpu, gf_dst) == GGML_STATUS_SUCCESS) &&
             verify_sqr_relu("after ggml_graph_cpy", r_sqr);

        // 3. ggml_graph_add_node resets uid, while ggml_graph_reset preserves uid
        ggml_cgraph * gf_grad = ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, true);
        ggml_build_forward_expand(gf_grad, r_sqr);
        const uint64_t saved_uid = 0x1000004ULL;
        gf_grad->uid = saved_uid;
        ggml_graph_reset(gf_grad);
        if (gf_grad->uid != saved_uid) {
            std::printf("ggml_graph_reset unexpectedly cleared uid: FAIL\n");
            ok = false;
        }
        ggml_graph_add_node(gf_grad, r_view);
        if (gf_grad->uid != 0) {
            std::printf("ggml_graph_add_node did not reset uid: FAIL\n");
            ok = false;
        }
    }

    if (buf) {
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    ggml_backend_free(be_gpu);

    std::printf("mutable graph uid invalidation (clear/cpy/add_node/reset): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

int main() {
    const std::vector<device_case> devices = {
        { "native simdgroup matrices",       true,  true },
        { "probed or no simdgroup matrices", false, true },
    };
    const int failures = run_pack_cases(devices) + (check_chained_pack_reader() ? 0 : 1) + run_row_independent_pack_cases() +
        (check_encoder_skips_weight_residual() ? 0 : 1) + (check_mutable_graph_uid_invalidation() ? 0 : 1);

    return failures == 0 ? 0 : 1;
}
