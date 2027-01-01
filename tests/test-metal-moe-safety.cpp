#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_fails = 0;

static void check(bool cond, const char * name, const char * detail = nullptr) {
    if (!cond) {
        if (detail) {
            fprintf(stderr, "[FAIL] %s: %s\n", name, detail);
        } else {
            fprintf(stderr, "[FAIL] %s\n", name);
        }
        g_fails++;
    }
}

static void fill_valid_bytes(ggml_backend_t backend, ggml_tensor * t, uint8_t pattern) {
    const size_t nb = ggml_nbytes(t);
    std::vector<uint8_t> buf(nb, pattern);
    if (t->type == GGML_TYPE_F32) {
        const size_t n = ggml_nelements(t);
        std::vector<float> f(n);
        for (size_t i = 0; i < n; ++i) {
            f[i] = 0.01f * (float) ((int) (i % 17) - 8);
        }
        ggml_backend_tensor_set(t, f.data(), 0, nb);
        return;
    }
    if (t->type == GGML_TYPE_Q6_K) {
        const size_t blk = ggml_type_size(GGML_TYPE_Q6_K);
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.125f);
        for (size_t off = 0; off + blk <= nb; off += blk) {
            std::memset(buf.data() + off, 0x11, 128);
            std::memset(buf.data() + off + 128, 0xAA, 64);
            std::memset(buf.data() + off + 192, 1, 16);
            std::memcpy(buf.data() + off + 208, &d, sizeof(d));
        }
    } else if (t->type == GGML_TYPE_Q5_K) {
        const size_t blk = ggml_type_size(GGML_TYPE_Q5_K);
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.125f);
        const ggml_fp16_t d0 = ggml_fp32_to_fp16(0.0f);
        const uint8_t sc[12] = { 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1 };
        for (size_t off = 0; off + blk <= nb; off += blk) {
            std::memcpy(buf.data() + off, &d, sizeof(d));
            std::memcpy(buf.data() + off + 2, &d0, sizeof(d0));
            std::memcpy(buf.data() + off + 4, sc, sizeof(sc));
            std::memset(buf.data() + off + 16, 0x00, 32);
            std::memset(buf.data() + off + 48, 0x11, 128);
        }
    } else if (t->type == GGML_TYPE_Q4_K) {
        const size_t blk = ggml_type_size(GGML_TYPE_Q4_K);
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.125f);
        const ggml_fp16_t d0 = ggml_fp32_to_fp16(0.0f);
        const uint8_t sc[12] = { 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1 };
        for (size_t off = 0; off + blk <= nb; off += blk) {
            std::memcpy(buf.data() + off, &d, sizeof(d));
            std::memcpy(buf.data() + off + 2, &d0, sizeof(d0));
            std::memcpy(buf.data() + off + 4, sc, sizeof(sc));
            std::memset(buf.data() + off + 16, 0x11, 128);
        }
    } else if (t->type == GGML_TYPE_IQ4_XS) {
        const size_t blk = ggml_type_size(GGML_TYPE_IQ4_XS);
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.125f);
        for (size_t off = 0; off + blk <= nb; off += blk) {
            std::memcpy(buf.data() + off, &d, sizeof(d));
            std::memset(buf.data() + off + 2, 0, 2);
            std::memset(buf.data() + off + 4, 0x11, 4);
            std::memset(buf.data() + off + 8, 0x33, 128);
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, nb);
    (void) backend;
}

static void test_topk_nonfinite_and_chain(
        ggml_backend_t backend,
        int64_t n_expert,
        int64_t n_rows,
        int pattern,
        bool chain_moe,
        ggml_type gu_type,
        ggml_type dn_type) {
    constexpr int64_t n_used = 8;
    constexpr int64_t k_m    = 64;
    constexpr int64_t k_k    = 256;

    ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph(ctx);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_rows);
    ggml_tensor * probs  = ggml_soft_max(ctx, logits);
    ggml_tensor * ids    = ggml_argsort_top_k(ctx, probs, n_used);
    ggml_tensor * w      = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, n_expert, n_rows), ids);
    w = ggml_reshape_2d(ctx, w, n_used, n_rows);
    ggml_tensor * ws = ggml_clamp(ctx, ggml_sum_rows(ctx, w), 6.103515625e-5f, INFINITY);
    ggml_tensor * weights = ggml_reshape_3d(ctx, ggml_div(ctx, w, ws), 1, n_used, n_rows);
    ggml_build_forward_expand(gf, weights);

    ggml_tensor * x_in = nullptr;
    ggml_tensor * w_gate = nullptr;
    ggml_tensor * w_up = nullptr;
    ggml_tensor * w_down = nullptr;
    ggml_tensor * act_pad = nullptr;
    ggml_tensor * gu_out = nullptr;
    ggml_tensor * dn_out = nullptr;

    if (chain_moe) {
        x_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_k, 1, n_rows);
        w_gate = ggml_new_tensor_3d(ctx, gu_type, k_k, k_m, n_expert);
        w_up   = ggml_new_tensor_3d(ctx, gu_type, k_k, k_m, n_expert);
        w_down = ggml_new_tensor_3d(ctx, dn_type, k_k, k_m, n_expert);

        ggml_tensor * mm_up   = ggml_mul_mat_id(ctx, w_up,   x_in, ids);
        ggml_tensor * mm_gate = ggml_mul_mat_id(ctx, w_gate, x_in, ids);
        ggml_build_forward_expand(gf, mm_up);
        ggml_build_forward_expand(gf, mm_gate);
        gu_out = ggml_swiglu_split(ctx, mm_gate, mm_up);
        ggml_build_forward_expand(gf, gu_out);
        ggml_set_output(gu_out);

        act_pad = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_k, n_used, n_rows);
        ggml_tensor * down = ggml_mul_mat_id(ctx, w_down, act_pad, ids);
        ggml_build_forward_expand(gf, down);
        ggml_tensor * weighted = ggml_mul(ctx, down, weights);
        ggml_build_forward_expand(gf, weighted);
        std::vector<ggml_tensor *> views(n_used);
        for (int e = 0; e < n_used; ++e) {
            views[e] = ggml_view_2d(ctx, weighted, k_m, n_rows, weighted->nb[2], (size_t) e * weighted->nb[1]);
            ggml_build_forward_expand(gf, views[e]);
        }
        dn_out = views[0];
        for (int e = 1; e < n_used; ++e) {
            dn_out = ggml_add(ctx, dn_out, views[e]);
            ggml_build_forward_expand(gf, dn_out);
        }
        ggml_set_output(dn_out);
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> logits_h((size_t) n_rows * n_expert, 0.0f);
    for (int64_t r = 0; r < n_rows; ++r) {
        float * row = logits_h.data() + (size_t) r * n_expert;
        if (pattern == 0) {
            for (int i = 0; i < n_expert; ++i) row[i] = -2.0f + 0.01f * (float) i;
            row[n_expert == 256 ? 173 : 93] = INFINITY;
        } else if (pattern == 1) {
            for (int i = 0; i < n_expert; ++i) row[i] = -3.0f + 0.005f * (float) i;
            row[12] = INFINITY;
            row[n_expert == 256 ? 99 : 55] = INFINITY;
            row[n_expert == 256 ? 200 : 120] = INFINITY;
        } else if (pattern == 2) {
            for (int i = 0; i < n_expert; ++i) row[i] = -INFINITY;
        } else if (pattern == 3) {
            for (int i = 0; i < n_expert; ++i) row[i] = -4.0f + 0.02f * (float) (i % 64);
            row[5] = NAN;
            row[50] = NAN;
            row[n_expert - 1] = NAN;
        } else if (pattern == 4) {
            for (int i = 0; i < n_expert; ++i) row[i] = -5.0f;
            row[7] = NAN;
            row[n_expert == 256 ? 130 : 70] = INFINITY;
            row[n_expert - 6] = NAN;
        } else {
            for (int i = 0; i < n_expert; ++i) row[i] = NAN;
        }
    }
    ggml_backend_tensor_set(logits, logits_h.data(), 0, ggml_nbytes(logits));

    if (chain_moe) {
        fill_valid_bytes(backend, x_in, 0);
        fill_valid_bytes(backend, w_gate, 0);
        fill_valid_bytes(backend, w_up, 0);
        fill_valid_bytes(backend, w_down, 0);
        fill_valid_bytes(backend, act_pad, 0);
    }

    ggml_status st = ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    char tag[128];
    snprintf(tag, sizeof(tag), "topk_ne%lld_r%lld_p%d_ch%d_%s_%s",
             (long long) n_expert, (long long) n_rows, pattern, chain_moe ? 1 : 0,
             ggml_type_name(gu_type), ggml_type_name(dn_type));
    check(st == GGML_STATUS_SUCCESS, tag, "compute failed");

    std::vector<int32_t> ids_out((size_t) n_rows * n_expert);
    ggml_backend_tensor_get(ids, ids_out.data(), 0, ggml_nbytes(ids));
    std::vector<float> w_out((size_t) n_rows * n_used);
    ggml_backend_tensor_get(weights, w_out.data(), 0, ggml_nbytes(weights));

    for (int64_t r = 0; r < n_rows; ++r) {
        bool seen[256] = {};
        double wsum = 0.0;
        for (int k = 0; k < n_used; ++k) {
            const int32_t id = ids_out[(size_t) r * n_expert + k];
            const float   wv = w_out[(size_t) r * n_used + k];
            check(id >= 0 && id < n_expert && !seen[id], tag, "OOB or duplicate expert id");
            if (id >= 0 && id < n_expert) {
                seen[id] = true;
            }
            check(std::isfinite(wv) && wv >= 0.0f, tag, "non-finite or negative weight");
            wsum += wv;
        }
        if (pattern == 0) {
            check(ids_out[(size_t) r * n_expert + 0] == (n_expert == 256 ? 173 : 93), tag, "single +Inf id");
            check(std::fabs(w_out[(size_t) r * n_used + 0] - 1.0f) < 1e-5f, tag, "single +Inf w0");
        } else if (pattern == 1) {
            check(ids_out[(size_t) r * n_expert + 0] == 12 &&
                  ids_out[(size_t) r * n_expert + 1] == (n_expert == 256 ? 99 : 55) &&
                  ids_out[(size_t) r * n_expert + 2] == (n_expert == 256 ? 200 : 120),
                  tag, "multi +Inf ids");
            for (int k = 0; k < 3; ++k) {
                check(std::fabs(w_out[(size_t) r * n_used + k] - (1.0f / 3.0f)) < 1e-5f, tag, "multi +Inf w");
            }
        } else if (pattern == 2) {
            for (int k = 0; k < n_used; ++k) {
                check(ids_out[(size_t) r * n_expert + k] == k, tag, "all -Inf ids");
                check(w_out[(size_t) r * n_used + k] == 0.0f, tag, "all -Inf w");
            }
        } else if (pattern == 4) {
            check(ids_out[(size_t) r * n_expert + 0] == (n_expert == 256 ? 130 : 70), tag, "mixed NaN +Inf id");
            check(std::fabs(w_out[(size_t) r * n_used + 0] - 1.0f) < 1e-5f, tag, "mixed NaN +Inf w0");
        } else {
            check(std::fabs(wsum - 1.0) < 1e-4, tag, "weight sum");
        }
    }

    if (chain_moe) {
        std::vector<float> gu_h(ggml_nelements(gu_out));
        std::vector<float> dn_h(ggml_nelements(dn_out));
        ggml_backend_tensor_get(gu_out, gu_h.data(), 0, ggml_nbytes(gu_out));
        ggml_backend_tensor_get(dn_out, dn_h.data(), 0, ggml_nbytes(dn_out));
        for (float v : gu_h) {
            check(std::isfinite(v), tag, "non-finite MOE_GATE_UP_SWIGLU output");
        }
        for (float v : dn_h) {
            check(std::isfinite(v), tag, "non-finite MOE_DOWN_REDUCE output");
            if (pattern == 2) {
                check(v == 0.0f, tag, "all -Inf MOE_DOWN_REDUCE must be 0.0f");
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void run_oob_gate_up(ggml_backend_t backend, ggml_type qt, int64_t n_tok) {
    constexpr int64_t n_expert = 16;
    constexpr int64_t n_used   = 8;
    constexpr int64_t k_k      = 512;
    constexpr int64_t k_m      = 64;

    auto run_once = [&](bool use_oob, std::vector<float> & out_vec) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * w_gate = ggml_new_tensor_3d(ctx, qt, k_k, k_m, n_expert);
        ggml_tensor * w_up   = ggml_new_tensor_3d(ctx, qt, k_k, k_m, n_expert);
        ggml_tensor * src1   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_k, 1, n_tok);
        ggml_tensor * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);

        ggml_tensor * mm_up   = ggml_mul_mat_id(ctx, w_up,   src1, ids);
        ggml_tensor * mm_gate = ggml_mul_mat_id(ctx, w_gate, src1, ids);
        ggml_build_forward_expand(gf, mm_up);
        ggml_build_forward_expand(gf, mm_gate);
        ggml_tensor * glu = ggml_swiglu_split(ctx, mm_gate, mm_up);
        ggml_build_forward_expand(gf, glu);
        ggml_set_output(glu);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        fill_valid_bytes(backend, w_gate, 0);
        fill_valid_bytes(backend, w_up, 0);
        fill_valid_bytes(backend, src1, 0);

        std::vector<int32_t> ids_h(n_used * n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t e = 0; e < n_used; ++e) {
                if (e < 4) {
                    const int32_t oob[4] = { -1, (int32_t) n_expert, (int32_t) n_expert + 7, -5 };
                    ids_h[t * n_used + e] = use_oob ? oob[e] : -1;
                } else {
                    ids_h[t * n_used + e] = (int32_t) ((t * 3 + e * 5) % n_expert);
                }
            }
        }
        ggml_backend_tensor_set(ids, ids_h.data(), 0, ggml_nbytes(ids));
        ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        check(st == GGML_STATUS_SUCCESS, "oob_gu_compute");
        out_vec.resize(ggml_nelements(glu));
        ggml_backend_tensor_get(glu, out_vec.data(), 0, ggml_nbytes(glu));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref, oob;
    run_once(false, ref);
    run_once(true,  oob);

    char tag[64];
    snprintf(tag, sizeof(tag), "oob_gu_%s_T%lld", ggml_type_name(qt), (long long) n_tok);
    check(ref.size() == oob.size() && std::memcmp(ref.data(), oob.data(), ref.size() * sizeof(float)) == 0,
          tag, "OOB expert ids did not match -1 skip");
}

static void run_oob_down_reduce(ggml_backend_t backend, ggml_type qt, int64_t n_tok) {
    constexpr int64_t n_expert = 16;
    constexpr int64_t n_used   = 8;
    constexpr int64_t k_k      = 512;
    constexpr int64_t k_m      = 64;

    auto run_once = [&](bool use_oob, std::vector<float> & out_vec) {
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph(ctx);

        ggml_tensor * a   = ggml_new_tensor_3d(ctx, qt, k_k, k_m, n_expert);
        ggml_tensor * act = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k_k, n_used, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tok);

        ggml_tensor * down = ggml_mul_mat_id(ctx, a, act, ids);
        ggml_build_forward_expand(gf, down);
        ggml_tensor * weighted = ggml_mul(ctx, down, w);
        ggml_build_forward_expand(gf, weighted);
        std::vector<ggml_tensor *> views(n_used);
        for (int e = 0; e < n_used; ++e) {
            views[e] = ggml_view_2d(ctx, weighted, k_m, n_tok, weighted->nb[2], (size_t) e * weighted->nb[1]);
            ggml_build_forward_expand(gf, views[e]);
        }
        ggml_tensor * out = views[0];
        for (int e = 1; e < n_used; ++e) {
            out = ggml_add(ctx, out, views[e]);
            ggml_build_forward_expand(gf, out);
        }
        ggml_set_output(out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        fill_valid_bytes(backend, a, 0);
        fill_valid_bytes(backend, act, 0);
        fill_valid_bytes(backend, w, 0);

        std::vector<int32_t> ids_h(n_used * n_tok);
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t e = 0; e < n_used; ++e) {
                if (e < 4) {
                    const int32_t oob[4] = { -1, (int32_t) n_expert, (int32_t) n_expert + 7, -5 };
                    ids_h[t * n_used + e] = use_oob ? oob[e] : -1;
                } else {
                    ids_h[t * n_used + e] = (int32_t) ((t * 3 + e * 5) % n_expert);
                }
            }
        }
        ggml_backend_tensor_set(ids, ids_h.data(), 0, ggml_nbytes(ids));
        ggml_status st = ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        check(st == GGML_STATUS_SUCCESS, "oob_dn_compute");
        out_vec.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, out_vec.data(), 0, ggml_nbytes(out));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref, oob;
    run_once(false, ref);
    run_once(true,  oob);

    char tag[64];
    snprintf(tag, sizeof(tag), "oob_dn_%s_T%lld", ggml_type_name(qt), (long long) n_tok);
    check(ref.size() == oob.size() && std::memcmp(ref.data(), oob.data(), ref.size() * sizeof(float)) == 0,
          tag, "OOB expert ids did not match -1 skip");
}

int main() {
    ggml_backend_t backend = ggml_backend_metal_init();
    if (!backend) {
        fprintf(stderr, "Failed to initialize Metal backend\n");
        return 1;
    }

    for (int pattern = 0; pattern <= 5; ++pattern) {
        for (int64_t r : { 1, 4, 5 }) {
            test_topk_nonfinite_and_chain(backend, 256, r, pattern, false, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K);
        }
        test_topk_nonfinite_and_chain(backend, 128, 4, pattern, false, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K);
        test_topk_nonfinite_and_chain(backend, 256, 4, pattern, true,  GGML_TYPE_Q4_K, GGML_TYPE_Q6_K);
        test_topk_nonfinite_and_chain(backend, 256, 4, pattern, true,  GGML_TYPE_Q5_K, GGML_TYPE_Q5_K);
    }

    for (int64_t t : { 4, 8 }) {
        run_oob_gate_up(backend, GGML_TYPE_Q4_K, t);
        run_oob_gate_up(backend, GGML_TYPE_Q5_K, t);
    }
    run_oob_gate_up(backend, GGML_TYPE_IQ4_XS, 4);

    for (int64_t t : { 1, 4, 8 }) {
        run_oob_down_reduce(backend, GGML_TYPE_Q6_K, t);
        run_oob_down_reduce(backend, GGML_TYPE_Q5_K, t);
    }

    ggml_backend_free(backend);
    printf("test-metal-moe-safety: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
