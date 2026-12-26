#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool FC_gated_delta_net_tensor_rep [[function_constant(FC_GATED_DELTA_NET + 3)]];

// Unroll cooperative_tensor loops with a compile-time bound to keep elements in registers, with a portable tail loop.
#define GDN_FOR_CT(ct, max_cap, idx_var, ...)                              \
    do {                                                                   \
        const uint16_t _ct_cap = (ct).get_capacity();                      \
        FOR_UNROLL (uint16_t idx_var = 0; idx_var < (max_cap); ++idx_var) {\
            if (idx_var < _ct_cap && (ct).is_valid_element(idx_var)) {     \
                __VA_ARGS__                                                \
            }                                                              \
        }                                                                  \
        for (uint16_t idx_var = (max_cap); idx_var < _ct_cap; ++idx_var) { \
            if ((ct).is_valid_element(idx_var)) {                          \
                __VA_ARGS__                                                \
            }                                                              \
        }                                                                  \
    } while (0)

// Chunked Metal 4 tensor_ops Gated Delta Net prefill kernel (G == 1, K == 1, D in {64, 128}, FP32 data/accumulation path, C = 16, split-K = 2).
template <int D, short NSG_V>
kernel void kernel_gated_delta_net_tensor_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * pk,
        device const char * pv,
        device const char * pgb,
        device const char * n_rep,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort sgitg [[simdgroup_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr int      C         = 16;
    constexpr int      LDK       = D + 4;           // +4 padding avoids bank conflicts on transposed K loads
    constexpr int      LDQ       = D;               // Q is only read row-wise
    constexpr int      HALF_D    = D / 2;
    constexpr uint16_t S_CAP     = HALF_D / 2;      // 16 (D=64) or 32 (D=128) elements per lane
    constexpr uint16_t CAP_16x16 = (C * C) / 32;    // 8 elements per lane for 16x16 tiles
    constexpr uint16_t CAP_16x32 = (C * 32) / 32;   // 16 elements per lane for 16x32 / 32x16 tiles
    constexpr short    NSG       = 2 * NSG_V;
    constexpr int      NT        = 32 * NSG;

    const uint  i23   = tgpig.z; // seq
    const uint  i21   = tgpig.y; // head
    const short sg_v  = (short) (sgitg >> 1); // 0 .. NSG_V - 1
    const short sg_k  = (short) (sgitg & 1);  // 0 (dk 0..HALF_D-1) or 1 (dk HALF_D..D-1)
    const int   tiitg = (int) sgitg * 32 + (int) tiisg;

    const int dv_idx  = (int) (tgpig.x * NSG_V + sg_v) * 16;
    const int dk_base = (int) sg_k * HALF_D;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;
    const uint i03 = i23 / (args.ne23 / args.ne03);
    const uint i13 = i23 / (args.ne23 / args.ne13);

    const float scale = 1.0f / sqrt((float) D);

    // state layout in memory: M[dv][dk] = S[dk][dv] (row dv contiguous in dk)
    const uint64_t state_base = ((uint64_t) i23 * args.ne21 + i21) * (uint64_t) D * D + (uint64_t) dv_idx * D + (uint64_t) dk_base;
    const uint64_t attn_size  = (uint64_t) args.ne22 * args.ne21 * D * args.ne23;
    const bool fused = args.nb_out > 0;

    device const float * i_state = (device const float *) s + state_base;
    device       float * o_state = (fused ? (device float *) dst_fuse : (device float *) dst + attn_size) + state_base;

    device const float * q_ptr = (device const float *) (q + (uint64_t) i03 * args.nb03 + (uint64_t) i01 * args.nb01);
    device const float * k_ptr = (device const float *) (k + (uint64_t) i13 * args.nb13 + (uint64_t) i11 * args.nb11);
    device const float * v_ptr = (device const float *) (v + (uint64_t) i23 * args.nb23 + (uint64_t) i21 * args.nb21) + dv_idx;

    device const float * g_ptr = (device const float *) g + (uint64_t) i23 * args.ne22 * args.ne21 + i21;
    device const float * b_ptr = (device const float *) b + (uint64_t) i23 * args.ne22 * args.ne21 + i21;

    device       float * y_ptr = (device       float *) dst + ((uint64_t) i23 * args.ne22 * args.ne21 + i21) * D + dv_idx;

    alignas(16) threadgroup float sk[C * LDK];
    alignas(16) threadgroup float sq[C * LDQ];
    alignas(16) threadgroup float s_tinv_d[C * C];
    alignas(16) threadgroup float s_qkt_d[C * C];
    alignas(16) threadgroup float s_red[NSG_V * 2 * C * C];
    alignas(16) threadgroup float s_gamma[C];
    alignas(16) threadgroup float s_exp_g[C];
    alignas(16) threadgroup float s_exp_g_end[C];
    alignas(16) threadgroup float s_beta[C];

    threadgroup float * my_ks_red = s_red + (sg_v * 2 + 0) * C * C;
    threadgroup float * my_qs_red = s_red + (sg_v * 2 + 1) * C * C;

    using tg_16x16_t = metal::tensor<threadgroup float, extents<int32_t, C, C>, metal::tensor_inline>;
    using tg_k_t     = metal::tensor<threadgroup float, extents<int32_t, D, C>, metal::tensor_inline>;

    auto t_ks_red = tg_16x16_t(my_ks_red, extents<int32_t, C, C>());
    auto t_sk     = tg_k_t(sk, extents<int32_t, D, C>(), array<int, 2>({1, LDK}));
    auto t_sq     = tg_k_t(sq, extents<int32_t, D, C>());

    auto tk_half = t_sk.template slice<HALF_D, C>(dk_base, 0);
    auto tq_half = t_sq.template slice<HALF_D, C>(dk_base, 0);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(C, C, HALF_D, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> mm_ks;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(HALF_D, C, C, true, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> mm_upd;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(C, C, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> mm_16x16x32;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(C, 32, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroup> mm_16x32x16_acc;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(C, 32, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroup> mm_16x32x16_mul;

    using ks_right_t  = decltype(mm_ks.template get_right_input_cooperative_tensor<float, float, float>());
    using k32_left_t  = decltype(mm_16x16x32.template get_left_input_cooperative_tensor<float, float, float>());
    using k32_right_t = decltype(mm_16x16x32.template get_right_input_cooperative_tensor<float, float, float>());
    using n32_left_t  = decltype(mm_16x32x16_acc.template get_left_input_cooperative_tensor<float, float, float>());
    using n32_right_t = decltype(mm_16x32x16_acc.template get_right_input_cooperative_tensor<float, float, float>());

    // hold state S[dk_base .. dk_base + HALF_D - 1, dv_idx .. dv_idx + 15] in a cooperative tensor
    auto S_ct = mm_upd.template get_destination_cooperative_tensor<decltype(tk_half), tg_16x16_t, float>();

    GDN_FOR_CT(S_ct, S_CAP, i, {
        const auto idx = S_ct.get_multidimensional_index(i);
        S_ct[i] = i_state[(int64_t) idx[0] * D + idx[1]];
    });

    // replay of pending tokens (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_tensor_rep) {
        const int n_r = clamp(((device const int32_t *) n_rep)[i23], 0, max(0, args.n_pend));

        device const char * pk_ptr  = pk  + (uint64_t) i23 * args.nb63 + (uint64_t) i11 * args.nb61;
        device const char * pv_ptr  = pv  + (uint64_t) i23 * args.nb73 + (uint64_t) i21 * args.nb71;
        device const char * pgb_ptr = pgb + (uint64_t) i23 * args.nb83 + (uint64_t) i21 * args.nb81;

        for (int t = 0; t < n_r; ++t) {
            device const float * k_t = (device const float *) (pk_ptr  + (uint64_t) t * args.nb62) + dk_base;
            device const float * v_t = (device const float *) (pv_ptr  + (uint64_t) t * args.nb72) + dv_idx;
            device const float * g_t = (device const float *) (pgb_ptr + (uint64_t) t * args.nb82);
            const float beta_t = *(device const float *) (pgb_ptr + (uint64_t) ((int64_t) args.n_pend + t) * args.nb82);
            const float g_exp  = exp(g_t[0]);

            float s_k_local[C];
            FOR_UNROLL (short c = 0; c < C; ++c) {
                s_k_local[c] = 0.0f;
            }

            GDN_FOR_CT(S_ct, S_CAP, i, {
                const auto idx = S_ct.get_multidimensional_index(i);
                S_ct[i] *= g_exp;
                s_k_local[idx[0]] += S_ct[i] * k_t[idx[1]];
            });

            threadgroup float * dst_sk = s_red + (sg_v * 2 + sg_k) * C;
            FOR_UNROLL (short c = 0; c < C; ++c) {
                const float tot = simd_sum(s_k_local[c]);
                if (tiisg == 0) {
                    dst_sk[c] = tot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const float * sk0 = s_red + (sg_v * 2 + 0) * C;
            threadgroup const float * sk1 = s_red + (sg_v * 2 + 1) * C;

            GDN_FOR_CT(S_ct, S_CAP, i, {
                const auto idx = S_ct.get_multidimensional_index(i);
                const short col = idx[0];
                const float d = (v_t[col] - (sk0[col] + sk1[col])) * beta_t;
                S_ct[i] += k_t[idx[1]] * d;
            });
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (args.keep) {
            GDN_FOR_CT(S_ct, S_CAP, i, {
                const auto idx = S_ct.get_multidimensional_index(i);
                o_state[(int64_t) idx[0] * D + idx[1]] = S_ct[i];
            });
        }
    }

    const int64_t lq = (int64_t) args.ns02;
    const int64_t lk = (int64_t) args.ns12;
    const int64_t lv = (int64_t) args.ns22;
    const int64_t ly = (int64_t) args.ne21 * D;

    const bool k_vec4 = ((((uint64_t) k_ptr) & 15) == 0) && ((lk & 3) == 0);
    const bool q_vec4 = ((((uint64_t) q_ptr) & 15) == 0) && ((lq & 3) == 0);

    for (int t = 0; t < args.ne22; t += C) {
        const short valid_rows = (short) min((int) C, args.ne22 - t);
        const bool  bounded    = valid_rows < C;

        // 1. stage K[16, D] and Q[16, D] into threadgroup memory
        if (!bounded && k_vec4 && q_vec4) {
            for (int idx4 = tiitg; idx4 < (C * D) / 4; idx4 += NT) {
                const int row  = idx4 / (D / 4);
                const int col4 = idx4 % (D / 4);
                *(threadgroup float4 *) (sk + row * LDK + col4 * 4) = ((device const float4 *) (k_ptr + (int64_t) row * lk))[col4];
                *(threadgroup float4 *) (sq + row * LDQ + col4 * 4) = ((device const float4 *) (q_ptr + (int64_t) row * lq))[col4];
            }
        } else {
            for (int idx = tiitg; idx < C * D; idx += NT) {
                const int row = idx / D;
                const int col = idx % D;
                const bool in_b = row < (int) valid_rows;
                sk[row * LDK + col] = in_b ? k_ptr[(int64_t) row * lk + col] : 0.0f;
                sq[row * LDQ + col] = in_b ? q_ptr[(int64_t) row * lq + col] : 0.0f;
            }
        }

        // g is in log space (g <= 0): clamp extreme negative decay at -104 (FP32 exp == 0) to prevent (-inf)-(-inf) NaN and extreme negative overflow
        if (sgitg == 0) {
            const float gv    = (tiisg < (uint) valid_rows) ? g_ptr[(uint64_t) tiisg * args.ne21] : 0.0f;
            const float gv_c  = (gv < -104.0f) ? -104.0f : gv;
            const float gsum  = simd_prefix_inclusive_sum(gv_c);
            const float g_end = simd_broadcast(gsum, C - 1);
            if (tiisg < C) {
                s_gamma[tiisg]     = gsum;
                s_exp_g[tiisg]     = exp(gsum);
                s_exp_g_end[tiisg] = exp(g_end - gsum);
                s_beta[tiisg]      = (tiisg < (uint) valid_rows) ? b_ptr[(uint64_t) tiisg * args.ne21] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. each simdgroup computes its dk half of KS = K * S and QS = Q * S
        auto ct_ks = mm_ks.template get_destination_cooperative_tensor<decltype(tk_half), ks_right_t, float>();
        auto ct_qs = mm_ks.template get_destination_cooperative_tensor<decltype(tq_half), ks_right_t, float>();
        {
            auto S_right = mm_ks.template get_right_input_cooperative_tensor<float, float, float>(S_ct);
            mm_ks.run(tk_half, S_right, ct_ks);
            mm_ks.run(tq_half, S_right, ct_qs);
        }

        if (sg_k == 1) {
            GDN_FOR_CT(ct_ks, CAP_16x16, i, {
                const auto idx = ct_ks.get_multidimensional_index(i);
                my_ks_red[idx[1] * C + idx[0]] = ct_ks[i];
                my_qs_red[idx[1] * C + idx[0]] = ct_qs[i];
            });
        }

        // 3. sg 0 computes decayed Tinv_d = (I + A_d)^-1; sg 1 computes QKt_d
        if (sgitg == 0) {
            auto ct_kkt = mm_16x16x32.template get_destination_cooperative_tensor<k32_left_t, k32_right_t, float>();
            GDN_FOR_CT(ct_kkt, CAP_16x16, i, {
                ct_kkt[i] = 0.0f;
            });
            FOR_UNROLL (int kk = 0; kk < D; kk += 32) {
                auto ck  = mm_16x16x32.template get_left_input_cooperative_tensor<float, float, float>();
                auto ckt = mm_16x16x32.template get_right_input_cooperative_tensor<float, float, float>();
                GDN_FOR_CT(ck, CAP_16x32, i, {
                    const auto idx = ck.get_multidimensional_index(i);
                    ck[i] = sk[idx[1] * LDK + (kk + idx[0])];
                });
                GDN_FOR_CT(ckt, CAP_16x32, i, {
                    const auto idx = ckt.get_multidimensional_index(i);
                    ckt[i] = sk[idx[0] * LDK + (kk + idx[1])];
                });
                mm_16x16x32.run(ck, ckt, ct_kkt);
            }

            // A_d = tril_strict(diag(beta) * (K * K^T) * exp(gamma[r] - gamma[c]))
            GDN_FOR_CT(ct_kkt, CAP_16x16, i, {
                const auto idx = ct_kkt.get_multidimensional_index(i);
                const short col = idx[0];
                const short row = idx[1];
                const bool strict_lower = col < row;
                const float dg = strict_lower ? (s_gamma[row] - s_gamma[col]) : 0.0f;
                const float a_val = strict_lower ? (ct_kkt[i] * s_beta[row] * exp(dg)) : 0.0f;
                ct_kkt[i] = a_val;
                s_tinv_d[row * C + col] = a_val;
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto ct_a_mul = mm_16x32x16_mul.template get_left_input_cooperative_tensor<float, float, float>(ct_kkt);
            auto ct_a_acc = mm_16x32x16_acc.template get_left_input_cooperative_tensor<float, float, float>(ct_kkt);

            auto ct_b_mul = mm_16x32x16_mul.template get_right_input_cooperative_tensor<float, float, float>();
            GDN_FOR_CT(ct_b_mul, CAP_16x32, i, {
                const auto idx = ct_b_mul.get_multidimensional_index(i);
                ct_b_mul[i] = (idx[0] < C) ? (((idx[0] == idx[1]) ? 1.0f : 0.0f) - s_tinv_d[idx[1] * C + idx[0]]) : 0.0f;
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 2 Neumann steps + band <= 3 mask: T0 matches (I + A_d)^-1 on diagonals 0..3, so E = I - (I + A_d)*T0 has band >= 4 and E^4 = 0 on 16x16
            auto ct_t0 = mm_16x32x16_mul.template get_destination_cooperative_tensor<decltype(ct_a_mul), decltype(ct_b_mul), float>();
            mm_16x32x16_mul.run(ct_a_mul, ct_b_mul, ct_t0);
            GDN_FOR_CT(ct_t0, CAP_16x32, i, {
                const auto idx = ct_t0.get_multidimensional_index(i);
                ct_t0[i] = (idx[0] < C) ? (((idx[0] == idx[1]) ? 1.0f : 0.0f) - ct_t0[i]) : 0.0f;
            });

            ct_b_mul = mm_16x32x16_mul.template get_right_input_cooperative_tensor<float, float, float>(ct_t0);
            mm_16x32x16_mul.run(ct_a_mul, ct_b_mul, ct_t0);
            GDN_FOR_CT(ct_t0, CAP_16x32, i, {
                const auto idx = ct_t0.get_multidimensional_index(i);
                float val = 0.0f;
                if (idx[0] < C) {
                    val = ((idx[0] == idx[1]) ? 1.0f : 0.0f) - ct_t0[i];
                    if (idx[1] - idx[0] > 3) {
                        val = 0.0f;
                    }
                    s_tinv_d[idx[1] * C + idx[0]] = val;
                }
                ct_t0[i] = val;
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // E = I - (T0 + A_d * T0)
            auto ct_t0_acc = mm_16x32x16_acc.template get_destination_cooperative_tensor<n32_left_t, n32_right_t, float>();
            GDN_FOR_CT(ct_t0_acc, CAP_16x32, i, {
                const auto idx = ct_t0_acc.get_multidimensional_index(i);
                ct_t0_acc[i] = (idx[0] < C) ? s_tinv_d[idx[1] * C + idx[0]] : 0.0f;
            });
            auto ct_e    = ct_t0_acc;
            auto ct_t0_r = mm_16x32x16_acc.template get_right_input_cooperative_tensor<float, float, float>(ct_t0_acc);
            mm_16x32x16_acc.run(ct_a_acc, ct_t0_r, ct_e);
            GDN_FOR_CT(ct_e, CAP_16x32, i, {
                const auto idx = ct_e.get_multidimensional_index(i);
                ct_e[i] = (idx[0] < C) ? (((idx[0] == idx[1]) ? 1.0f : 0.0f) - ct_e[i]) : 0.0f;
            });

            // TMP = T0 + T0 * E
            auto ct_l_acc = mm_16x32x16_acc.template get_left_input_cooperative_tensor<float, float, float>();
            GDN_FOR_CT(ct_l_acc, CAP_16x16, i, {
                const auto idx = ct_l_acc.get_multidimensional_index(i);
                ct_l_acc[i] = s_tinv_d[idx[1] * C + idx[0]];
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto ct_e_r = mm_16x32x16_acc.template get_right_input_cooperative_tensor<float, float, float>(ct_e);
            mm_16x32x16_acc.run(ct_l_acc, ct_e_r, ct_t0_acc);

            // E2 = E * E
            GDN_FOR_CT(ct_e, CAP_16x32, i, {
                const auto idx = ct_e.get_multidimensional_index(i);
                if (idx[0] < C) {
                    s_tinv_d[idx[1] * C + idx[0]] = ct_e[i];
                }
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);

            GDN_FOR_CT(ct_a_mul, CAP_16x16, i, {
                const auto idx = ct_a_mul.get_multidimensional_index(i);
                ct_a_mul[i] = s_tinv_d[idx[1] * C + idx[0]];
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);
            ct_b_mul = mm_16x32x16_mul.template get_right_input_cooperative_tensor<float, float, float>(ct_e);
            mm_16x32x16_mul.run(ct_a_mul, ct_b_mul, ct_t0);

            // Tinv_d = TMP + TMP * E2
            GDN_FOR_CT(ct_t0_acc, CAP_16x32, i, {
                const auto idx = ct_t0_acc.get_multidimensional_index(i);
                if (idx[0] < C) {
                    s_tinv_d[idx[1] * C + idx[0]] = ct_t0_acc[i];
                }
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);

            GDN_FOR_CT(ct_l_acc, CAP_16x16, i, {
                const auto idx = ct_l_acc.get_multidimensional_index(i);
                ct_l_acc[i] = s_tinv_d[idx[1] * C + idx[0]];
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto ct_e2_r = mm_16x32x16_acc.template get_right_input_cooperative_tensor<float, float, float>(ct_t0);
            mm_16x32x16_acc.run(ct_l_acc, ct_e2_r, ct_t0_acc);
            GDN_FOR_CT(ct_t0_acc, CAP_16x32, i, {
                const auto idx = ct_t0_acc.get_multidimensional_index(i);
                if (idx[0] < C) {
                    s_tinv_d[idx[1] * C + idx[0]] = ct_t0_acc[i];
                }
            });
        }

        if (sgitg == 1) {
            auto ct_qkt = mm_16x16x32.template get_destination_cooperative_tensor<k32_left_t, k32_right_t, float>();
            GDN_FOR_CT(ct_qkt, CAP_16x16, i, {
                ct_qkt[i] = 0.0f;
            });
            FOR_UNROLL (int kk = 0; kk < D; kk += 32) {
                auto cq  = mm_16x16x32.template get_left_input_cooperative_tensor<float, float, float>();
                auto ckt = mm_16x16x32.template get_right_input_cooperative_tensor<float, float, float>();
                GDN_FOR_CT(cq, CAP_16x32, i, {
                    const auto idx = cq.get_multidimensional_index(i);
                    cq[i] = sq[idx[1] * LDQ + (kk + idx[0])];
                });
                GDN_FOR_CT(ckt, CAP_16x32, i, {
                    const auto idx = ckt.get_multidimensional_index(i);
                    ckt[i] = sk[idx[0] * LDK + (kk + idx[1])];
                });
                mm_16x16x32.run(cq, ckt, ct_qkt);
            }

            GDN_FOR_CT(ct_qkt, CAP_16x16, i, {
                const auto idx = ct_qkt.get_multidimensional_index(i);
                const short col = idx[0];
                const short row = idx[1];
                const bool valid = col <= row;
                const float dg = valid ? (s_gamma[row] - s_gamma[col]) : 0.0f;
                s_qkt_d[row * C + col] = valid ? (ct_qkt[i] * exp(dg)) : 0.0f;
            });
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float exp_gamma_end = s_exp_g[C - 1];

        // 4. sg_k == 0 reduces KS/QS, computes delta = Tinv_d * (beta * (V - exp(gamma) * KS)), writes Y, broadcasts delta_scaled
        if (sg_k == 0) {
            GDN_FOR_CT(ct_ks, CAP_16x16, i, {
                const auto idx = ct_ks.get_multidimensional_index(i);
                const short col = idx[0];
                const short row = idx[1];
                const float eg  = s_exp_g[row];
                const float v_val = (!bounded || row < valid_rows) ? v_ptr[(int64_t) row * lv + col] : 0.0f;
                const float ks_tot = ct_ks[i] + my_ks_red[row * C + col];
                const float qs_tot = (ct_qs[i] + my_qs_red[row * C + col]) * eg;
                my_ks_red[row * C + col] = s_beta[row] * (v_val - eg * ks_tot);
                my_qs_red[row * C + col] = qs_tot;
            });
            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto ct_l_mul = mm_16x32x16_mul.template get_left_input_cooperative_tensor<float, float, float>();
            auto ct_r_mul = mm_16x32x16_mul.template get_right_input_cooperative_tensor<float, float, float>();
            GDN_FOR_CT(ct_l_mul, CAP_16x16, i, {
                const auto idx = ct_l_mul.get_multidimensional_index(i);
                ct_l_mul[i] = s_tinv_d[idx[1] * C + idx[0]];
            });
            GDN_FOR_CT(ct_r_mul, CAP_16x32, i, {
                const auto idx = ct_r_mul.get_multidimensional_index(i);
                ct_r_mul[i] = (idx[0] < C) ? my_ks_red[idx[1] * C + idx[0]] : 0.0f;
            });
            auto ct_delta = mm_16x32x16_mul.template get_destination_cooperative_tensor<decltype(ct_l_mul), decltype(ct_r_mul), float>();
            mm_16x32x16_mul.run(ct_l_mul, ct_r_mul, ct_delta);

            // Y = exp(gamma) * QS + QKt_d * delta
            auto ct_l_acc = mm_16x32x16_acc.template get_left_input_cooperative_tensor<float, float, float>();
            auto ct_r_acc = mm_16x32x16_acc.template get_right_input_cooperative_tensor<float, float, float>(ct_delta);
            auto ct_y     = mm_16x32x16_acc.template get_destination_cooperative_tensor<n32_left_t, n32_right_t, float>();
            GDN_FOR_CT(ct_l_acc, CAP_16x16, i, {
                const auto idx = ct_l_acc.get_multidimensional_index(i);
                ct_l_acc[i] = s_qkt_d[idx[1] * C + idx[0]];
            });
            GDN_FOR_CT(ct_y, CAP_16x32, i, {
                const auto idx = ct_y.get_multidimensional_index(i);
                ct_y[i] = (idx[0] < C) ? my_qs_red[idx[1] * C + idx[0]] : 0.0f;
            });
            mm_16x32x16_acc.run(ct_l_acc, ct_r_acc, ct_y);

            GDN_FOR_CT(ct_y, CAP_16x32, i, {
                const auto idx = ct_y.get_multidimensional_index(i);
                if (idx[0] < C && (!bounded || idx[1] < (int) valid_rows)) {
                    y_ptr[(int64_t) idx[1] * ly + idx[0]] = ct_y[i] * scale;
                }
            });

            simdgroup_barrier(mem_flags::mem_threadgroup);
            GDN_FOR_CT(ct_delta, CAP_16x32, i, {
                const auto idx = ct_delta.get_multidimensional_index(i);
                if (idx[0] < C) {
                    my_ks_red[idx[1] * C + idx[0]] = ct_delta[i] * s_exp_g_end[idx[1]];
                }
            });
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. state update: S = exp(gamma_end) * S + K^T * delta_scaled
        GDN_FOR_CT(S_ct, S_CAP, i, {
            S_ct[i] *= exp_gamma_end;
        });
        mm_upd.run(tk_half, t_ks_red, S_ct);

        q_ptr += (int64_t) C * lq;
        k_ptr += (int64_t) C * lk;
        v_ptr += (int64_t) C * lv;
        g_ptr += (int64_t) C * args.ne21;
        b_ptr += (int64_t) C * args.ne21;
        y_ptr += (int64_t) C * ly;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!(FC_gated_delta_net_tensor_rep && args.keep)) {
        GDN_FOR_CT(S_ct, S_CAP, i, {
            const auto idx = S_ct.get_multidimensional_index(i);
            o_state[(int64_t) idx[0] * D + idx[1]] = S_ct[i];
        });
    }
}

#undef GDN_FOR_CT

typedef decltype(kernel_gated_delta_net_tensor_impl<128, 4>) kernel_gated_delta_net_tensor_t;

template [[host_name("kernel_gated_delta_net_tensor_f32_d64_nsg8")]]  kernel kernel_gated_delta_net_tensor_t kernel_gated_delta_net_tensor_impl<64,  4>;
template [[host_name("kernel_gated_delta_net_tensor_f32_d128_nsg8")]] kernel kernel_gated_delta_net_tensor_t kernel_gated_delta_net_tensor_impl<128, 4>;

#endif // GGML_METAL_HAS_TENSOR
