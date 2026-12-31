#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static bool run_top_k_1(ggml_backend_t backend, const std::vector<float> & data, int64_t ne0, int64_t ne1, std::vector<int32_t> & out) {
    const size_t ctx_size = ggml_tensor_overhead() * 4 + ggml_graph_overhead();
    std::vector<uint8_t> buf(ctx_size);

    ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ buf.data(),
        /*.no_alloc   =*/ true,
    };

    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    ggml_tensor * y = ggml_top_k(ctx, x, 1);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!b) {
        fprintf(stderr, "alloc failed\n");
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(x, data.data(), 0, data.size() * sizeof(float));
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "compute failed\n");
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return false;
    }

    out.resize((size_t) ne1);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(int32_t));

    ggml_backend_buffer_free(b);
    ggml_free(ctx);
    return true;
}

static float bits_to_f32(uint32_t bits) {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t metal = ggml_backend_metal_init();
    if (!cpu || !metal) {
        fprintf(stderr, "failed to init cpu=%p metal=%p\n", (void *) cpu, (void *) metal);
        return 1;
    }

    int fails = 0;

    auto check_case = [&](const char * name, const std::vector<float> & data, int64_t ne0, int64_t ne1,
                          const std::vector<int32_t> & expected, bool strict_match_cpu, bool strict_expected) {
        std::vector<int32_t> out_cpu, out_mtl;
        if (!run_top_k_1(cpu, data, ne0, ne1, out_cpu) || !run_top_k_1(metal, data, ne0, ne1, out_mtl)) {
            fprintf(stderr, "[FAIL] %s: backend execution failed\n", name);
            fails++;
            return;
        }

        bool ok_exp = true;
        bool ok_cpu = (out_cpu == out_mtl);
        if (strict_expected) {
            ok_exp = (out_mtl == expected);
        }
        bool in_bounds = true;
        for (int32_t v : out_mtl) {
            if (v < 0 || v >= ne0) {
                in_bounds = false;
            }
        }

        const bool ok = in_bounds && ok_exp && (!strict_match_cpu || ok_cpu);
        printf("[%s] %-32s cpu=%d mtl=%d exp=%d (ne0=%lld ne1=%lld match_cpu=%d)\n",
                ok ? "PASS" : "FAIL", name,
                out_cpu[0], out_mtl[0], expected.empty() ? -1 : expected[0],
                (long long) ne0, (long long) ne1, (int) ok_cpu);
        if (!ok) {
            fails++;
        }
    };

    // 1. Finite basic and multi-row
    {
        std::vector<float> d(16, -1.0f);
        d[5] = 3.5f;
        check_case("finite_single_16", d, 16, 1, {5}, true, true);
    }
    {
        std::vector<float> d(4 * 256, -2.0f);
        d[0 * 256 + 17] = 4.0f;
        d[1 * 256 + 255] = 9.0f;
        d[2 * 256 + 0] = 1.0f;
        d[3 * 256 + 128] = 7.0f;
        check_case("finite_multirow_4x256", d, 256, 4, {17, 255, 0, 128}, true, true);
    }

    // 2. Ties: must break toward lowest ID (same simdgroup, cross simdgroup, all equal, large vocab)
    {
        std::vector<float> d(64, -5.0f);
        d[3] = 2.0f;
        d[7] = 2.0f;
        check_case("tie_same_simdgroup", d, 64, 1, {3}, true, true);
    }
    {
        std::vector<float> d(1025, -5.0f);
        d[31] = 2.0f;
        d[32] = 2.0f;
        d[1024] = 2.0f;
        check_case("tie_cross_simdgroup_1025", d, 1025, 1, {31}, true, true);
    }
    {
        std::vector<float> d(2048, 0.5f);
        check_case("tie_all_equal_pos_2048", d, 2048, 1, {0}, true, true);
    }
    {
        std::vector<float> d(2048, -3.0f);
        check_case("tie_all_equal_neg_2048", d, 2048, 1, {0}, true, true);
    }
    {
        const int64_t vocab = 151936;
        std::vector<float> d(vocab, -1.5f);
        d[12345] = 12.25f;
        d[98765] = 12.25f;
        d[151935] = 12.25f;
        check_case("tie_large_vocab_151936", d, vocab, 1, {12345}, true, true);
    }
    {
        const int64_t vocab = 202048;
        std::vector<float> d(vocab, -4.0f);
        d[50000] = 6.0f;
        d[190000] = 6.0f;
        check_case("tie_large_vocab_202048", d, vocab, 1, {50000}, true, true);
    }

    // 3. -inf edge cases
    {
        const float ninf = -std::numeric_limits<float>::infinity();
        std::vector<float> d(256, ninf);
        check_case("all_neg_inf", d, 256, 1, {0}, true, true);

        d[137] = -std::numeric_limits<float>::max();
        check_case("neg_inf_vs_neg_flt_max", d, 256, 1, {137}, true, true);
    }

    // 4. Signed zero (+0.0f vs -0.0f) on both bitonic (ne0=64) and radix (ne0=151936) paths.
    {
        const float pz = +0.0f;
        const float nz = -0.0f;
        std::vector<float> d1(64, -1.0f);
        d1[5] = pz;
        d1[12] = nz;
        check_case("signed_zero_pos_first_64", d1, 64, 1, {5}, true, true);

        std::vector<float> d2(64, -1.0f);
        d2[5] = nz;
        d2[12] = pz;
        check_case("signed_zero_neg_first_64_info", d2, 64, 1, {5}, false, false);

        std::vector<float> d3(151936, -1.0f);
        d3[5] = nz;
        d3[12] = pz;
        // Radix top_k==1 path maps +0.0f (0x80000000) > -0.0f (0x7FFFFFFF), so 12 wins on Metal.
        check_case("signed_zero_neg_first_radix_info", d3, 151936, 1, {12}, false, false);
    }

    // 5. NaN edge cases on both bitonic (ne0=64) and radix (ne0=151936) paths:
    // verify no crash / out-of-bounds / shader validation fault and report exact result.
    {
        const float qnan_pos = bits_to_f32(0x7FC00000u);
        const float qnan_neg = bits_to_f32(0xFFC00000u);
        std::vector<float> d1(64, 1.0f);
        d1[10] = qnan_pos;
        d1[20] = 2.0f;
        check_case("nan_pos_mixed_64_info", d1, 64, 1, {}, false, false);

        std::vector<float> d2(64, 1.0f);
        d2[10] = qnan_neg;
        d2[20] = 2.0f;
        check_case("nan_neg_mixed_64_info", d2, 64, 1, {}, false, false);

        std::vector<float> d3(151936, 1.0f);
        d3[10] = qnan_pos;
        d3[20] = 2.0f;
        check_case("nan_pos_mixed_radix_info", d3, 151936, 1, {}, false, false);

        std::vector<float> d4(151936, 1.0f);
        d4[10] = qnan_neg;
        d4[20] = 2.0f;
        check_case("nan_neg_mixed_radix_info", d4, 151936, 1, {}, false, false);
    }

    ggml_backend_free(metal);
    ggml_backend_free(cpu);

    printf("test-mtp-unroll-topk: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
