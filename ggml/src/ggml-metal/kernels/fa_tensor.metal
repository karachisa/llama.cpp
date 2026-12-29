#include "common.h"
#include "dequantize.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool    FC_flash_attn_ext_tensor_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 0)]];
constant bool    FC_flash_attn_ext_tensor_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 1)]];
constant bool    FC_flash_attn_ext_tensor_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 2)]];
constant bool    FC_flash_attn_ext_tensor_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 3)]];
constant int32_t FC_flash_attn_ext_tensor_nwg       [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 4)]];

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename T,                                 // Q, K, V and P types
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    static_assert(DK % 4 == 0,  "DK must be divisible by 4");
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup float * ss = (threadgroup float *) (sq + Q*DK); // [Q, C]  scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);  // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);

        float4 q4 = 0.0f;
        if (iq1 + j < args.ne01) {
            q4 = ((device const float4 *) (q + j*args.nb01))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm[jj] = (device const half *) (mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int nblk1 = (args.ne01 + Q - 1)/Q;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0
    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // Q*K^T
        {
            auto tk = tensor((device T *) (k + (uint64_t) ic*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && blk_cur != 2 && iq1 + j < args.ne31) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] += slope*(float) pm[jj][ic + ii*NW + tiisg];
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        {
            auto tv = tensor((device T *) (v + (uint64_t) ic*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[iq2];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    // store to global memory - rows past ne01 are clipped by the tensor extents
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

    auto td = tensor(pdst, dextents<int32_t, 2>(DV, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

    co.store(td);
}

// GQA-folded Metal 4 tensor_ops Flash Attention reading directly through kv_rows lists.
// Folds (query_in_slice, gqa_head) into one query tile of QT rows per KV head so grouped sparse
// attention (e.g. QSA nb=8, gqa=8 -> 64 queries/KV head) runs on NAX without a multi-GB global gather
// buffer and skips all-padding (-1) or all-masked (-inf) chunks with zero threadgroup barriers.
template<
    typename T,        // compute/staging type (half for F16/Q8_0, bfloat for BF16)
    bool  KV_Q8_0,     // true: dequantize Q8_0 K/V rows on-the-fly into threadgroup half
    short DK,          // K head size
    short DV,          // V head size (== DK)
    short QT,          // folded queries per threadgroup (32)
    short C,           // KV rows per chunk (16 for DK=256, 32 for DK<=128)
    short NSG = 8>     // simdgroups per threadgroup
kernel void kernel_flash_attn_ext_tensor_rows(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const int  * rows,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW * NSG;

    static_assert(DK == DV, "DK must equal DV");
    static_assert(DK % 8 == 0, "DK must be divisible by 8");
    static_assert(C == 16 || C == 32, "C must be 16 or 32");
    static_assert(QT % NSG == 0, "QT must be divisible by NSG");
    static_assert(((C * DK) / 16) % NW == 0, "Q8_0 half-block count must be divisible by NW");
    static_assert(((C * DK) / 8)  % NW == 0, "F16 uint4 count must be divisible by NW");

    const int NWG   = FC_flash_attn_ext_tensor_nwg;
    const int iwg   = (NWG > 1) ? ((int) tgpig[2] % NWG) : 0;
    const int iq3   = (NWG > 1) ? ((int) tgpig[2] / NWG) : (int) tgpig[2]; // slice
    const int ikv2  = (int) tgpig[1]; // KV head
    const int G     = args.ne02 / args.ne_12_2;
    const int M_tot = args.ne01 * G;
    const int jq0   = (int) tgpig[0] * QT;

    const short tiitg = (short) (sgitg * NW + tiisg);

    threadgroup T          * sq  = (threadgroup T          *) shmem;          // [QT, DK]
    threadgroup T          * skv = (threadgroup T          *) (sq  + QT*DK);  // [C,  DK]
    threadgroup float      * ss  = (threadgroup float      *) (skv + C*DK);   // [QT, C]
    threadgroup T          * sp  = (threadgroup T          *) (ss  + QT*C);   // [QT, C]
    threadgroup float      * sr  = (threadgroup float      *) (sp  + QT*C);   // [QT]
    threadgroup atomic_int * sf  = (threadgroup atomic_int *) (sr  + QT);     // [1]

    device const char * q_slice    = q + (uint64_t) iq3 * args.nb03;
    device const char * k_head     = k + (uint64_t) ikv2 * args.nb12;
    device const char * v_head     = v + (uint64_t) ikv2 * args.nb22;
    device const char * mask_slice = mask + (uint64_t) (iq3 % args.ne33) * args.nb33;
    device const int  * rows_list  = rows + (int64_t) iq3 * args.ne11;

    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // 1. Load QT folded queries: jq = iq1 * G + ig
    for (int i = tiitg; i < (QT * DK) / 4; i += NT) {
        const int j  = i / (DK / 4);
        const int jq = jq0 + j;

        float4 q4 = 0.0f;
        if (jq < M_tot) {
            const int iq1 = jq / G;
            const int iq2 = ikv2 * G + (jq % G);
            q4 = ((device const float4 *) (q_slice + (uint64_t) iq1 * args.nb01 + (uint64_t) iq2 * args.nb02))[i % (DK / 4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4 * qscale);
    }

    auto tq  = tensor(sq,  extents<int32_t, DK, QT>());
    auto tkv = tensor(skv, extents<int32_t, DK, C>());
    auto ts  = tensor(ss,  extents<int32_t, C,  QT>());
    auto tp  = tensor(sp,  extents<int32_t, C,  QT>());

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(QT, C,  DK, false, true,  false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(QT, DV, C,  false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tkv), float>();

    FOR_UNROLL (short i = 0; i < (short) co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    constexpr short NQ_PER_SG = (C == 32) ? (QT / NSG) : ((QT / NSG) / 2);

    float M[NQ_PER_SG];
    float S[NQ_PER_SG];

    FOR_UNROLL (short p = 0; p < NQ_PER_SG; ++p) {
        M[p] = -FLT_MAX / 2;
        S[p] = 0.0f;
    }

    const int iq1_min = jq0 / G;
    const int iq1_max = min(args.ne01 - 1, (min(M_tot, jq0 + QT) - 1) / G);

    const bool k_u4 = !KV_Q8_0 && ((((uintptr_t) k_head) & 15) == 0) && ((args.nb11 & 15) == 0);
    const bool v_u4 = !KV_Q8_0 && ((((uintptr_t) v_head) & 15) == 0) && ((args.nb21 & 15) == 0);

    if (tiitg == 0) {
        atomic_store_explicit(&sf[0], 0, memory_order_relaxed);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic0 = iwg, ic = iwg * C; ic < args.ne11; ic0 += NWG, ic += NWG * C) {
        // Zero-barrier uniform skip: every SG checks the C row indices in L1.
        // Note: kv_rows can contain -1 mid-array, so always continue (never break).
        const int r_lane = (tiisg < (ushort) C && ic + (int) tiisg < args.ne11) ? rows_list[ic + tiisg] : -1;
        if (simd_max(r_lane) < 0) {
            continue;
        }

        // Zero-barrier uniform skip if all mask entries for this TG's active queries are -INF/NaN
        // Check raw IEEE-754 half bits so fast-math cannot fold isfinite/-INFINITY away
        {
            uint has_live = 0u;
            if (r_lane >= 0) {
                for (int q1 = iq1_min; q1 <= iq1_max; ++q1) {
                    device const half * pm = (device const half *) (mask_slice + (uint64_t) q1 * args.nb31);
                    const ushort u = as_type<ushort>(pm[ic + tiisg]);
                    if (u != 0xFC00u && (u & 0x7FFFu) <= 0x7C00u) {
                        has_live = 1u;
                        break;
                    }
                }
            }
            if (simd_max(has_live) == 0u) {
                continue;
            }
        }

        // Gather K[C, DK] into threadgroup skv (reuse r_lane across simdgroup via shuffle)
        if constexpr (KV_Q8_0) {
            for (int hb = tiitg; hb < (C * DK) / 16; hb += NT) {
                const int r      = hb / (DK / 16);
                const int sub    = hb % (DK / 16);
                const int blk    = sub >> 1;
                const int half_b = sub & 1;
                const int row_id = simd_shuffle(r_lane, (ushort) r);
                threadgroup T4 * dst4 = (threadgroup T4 *) (skv + r * DK + sub * 16);
                if (row_id >= 0) {
                    device const block_q8_0 * xb = (device const block_q8_0 *) (k_head + (uint64_t) row_id * args.nb11) + blk;
                    device const packed_char4 * qs = (device const packed_char4 *) xb->qs + half_b * 4;
                    const float d = xb->d;
                    FOR_UNROLL (int j = 0; j < 4; ++j) {
                        dst4[j] = (T4) (float4(qs[j]) * d);
                    }
                } else {
                    FOR_UNROLL (int j = 0; j < 4; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        } else if (k_u4) {
            for (int i = tiitg; i < (C * DK) / 8; i += NT) {
                const int r = i / (DK / 8);
                const int row_id = simd_shuffle(r_lane, (ushort) r);
                uint4 k8 = uint4(0u);
                if (row_id >= 0) {
                    k8 = ((device const uint4 *) (k_head + (uint64_t) row_id * args.nb11))[i % (DK / 8)];
                }
                ((threadgroup uint4 *) skv)[i] = k8;
            }
        } else {
            for (int i = tiitg; i < C * DK; i += NT) {
                const int r = i / DK;
                const int row_id = simd_shuffle(r_lane, (ushort) r);
                skv[i] = (row_id >= 0)
                    ? ((device const T *) (k_head + (uint64_t) row_id * args.nb11))[i % DK]
                    : (T) 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Q * K^T -> ss[QT, C]
        mm_qk.run(tq, tkv, ts);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Prefetch V into registers before softmax to overlap DRAM latency with exp()
        constexpr int V_ITERS_U4 = ((C * DV) / 8 + NT - 1) / NT;
        uint4 v_reg_u4[V_ITERS_U4];
        T4    v_reg_q8[4];

        if constexpr (KV_Q8_0) {
            if (tiitg < (C * DV) / 16) {
                const int r      = tiitg / (DV / 16);
                const int sub    = tiitg % (DV / 16);
                const int blk    = sub >> 1;
                const int half_b = sub & 1;
                const int row_id = simd_shuffle(r_lane, (ushort) r);
                if (row_id >= 0) {
                    device const block_q8_0 * xb = (device const block_q8_0 *) (v_head + (uint64_t) row_id * args.nb21) + blk;
                    device const packed_char4 * qs = (device const packed_char4 *) xb->qs + half_b * 4;
                    const float d = xb->d;
                    FOR_UNROLL (int j = 0; j < 4; ++j) {
                        v_reg_q8[j] = (T4) (float4(qs[j]) * d);
                    }
                } else {
                    FOR_UNROLL (int j = 0; j < 4; ++j) {
                        v_reg_q8[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        } else if (v_u4) {
            FOR_UNROLL (int k_it = 0; k_it < V_ITERS_U4; ++k_it) {
                const int i = tiitg + k_it * NT;
                uint4 v8 = uint4(0u);
                if (i < (C * DV) / 8) {
                    const int r = i / (DV / 8);
                    const int row_id = simd_shuffle(r_lane, (ushort) r);
                    if (row_id >= 0) {
                        v8 = ((device const uint4 *) (v_head + (uint64_t) row_id * args.nb21))[i % (DV / 8)];
                    }
                }
                v_reg_u4[k_it] = v8;
            }
        }

        // Online softmax with lazy rescaling
        if constexpr (C == 32) {
            const int c_idx = ic + (int) tiisg;
            const bool col_ok = (c_idx < args.ne11) && (r_lane >= 0);

            FOR_UNROLL (short p = 0; p < NQ_PER_SG; ++p) {
                const short j  = p * NSG + sgitg;
                const int   jq = jq0 + j;

                float s = ss[j * C + tiisg];
                if (FC_flash_attn_ext_tensor_has_scap) {
                    s = args.logit_softcap * precise::tanh(s * args.scale);
                }
                if (jq < M_tot && col_ok) {
                    const int iq1 = jq / G;
                    device const half * pm = (device const half *) (mask_slice + (uint64_t) iq1 * args.nb31);
                    s += (float) pm[c_idx];
                } else {
                    s = -INFINITY;
                }

                const float m = simd_max(max(M[p], s));
                float ms = 1.0f;
                if (m > M[p] + 8.0f) {
                    ms   = exp(M[p] - m);
                    M[p] = m;
                    if (tiisg == 0) {
                        atomic_store_explicit(&sf[0], ic0 + 1, memory_order_relaxed);
                    }
                }

                const T pv = (T) exp(s - M[p]);
                sp[j * C + tiisg] = pv;
                S[p] = S[p] * ms + simd_sum((float) pv);

                if (tiisg == 0) {
                    sr[j] = ms;
                }
            }
        } else {
            // C == 16: two rows per simdgroup pass (lanes 0..15 and 16..31)
            const ushort half_id = tiisg >> 4;
            const ushort col     = tiisg & 15;
            const int    c_idx   = ic + (int) col;
            const bool   col_ok  = simd_shuffle(r_lane, col) >= 0;

            FOR_UNROLL (short p = 0; p < NQ_PER_SG; ++p) {
                const short j  = (p * NSG + sgitg) * 2 + half_id;
                const int   jq = jq0 + j;

                float s = ss[j * C + col];
                if (FC_flash_attn_ext_tensor_has_scap) {
                    s = args.logit_softcap * precise::tanh(s * args.scale);
                }
                if (jq < M_tot && col_ok) {
                    const int iq1 = jq / G;
                    device const half * pm = (device const half *) (mask_slice + (uint64_t) iq1 * args.nb31);
                    s += (float) pm[c_idx];
                } else {
                    s = -INFINITY;
                }

                float m = max(M[p], s);
                m = max(m, simd_shuffle_xor(m, ushort(8)));
                m = max(m, simd_shuffle_xor(m, ushort(4)));
                m = max(m, simd_shuffle_xor(m, ushort(2)));
                m = max(m, simd_shuffle_xor(m, ushort(1)));

                float ms = 1.0f;
                if (m > M[p] + 8.0f) {
                    ms   = exp(M[p] - m);
                    M[p] = m;
                    if (col == 0) {
                        atomic_store_explicit(&sf[0], ic0 + 1, memory_order_relaxed);
                    }
                }

                const T pv = (T) exp(s - M[p]);
                sp[j * C + col] = pv;

                float ps = (float) pv;
                ps += simd_shuffle_xor(ps, ushort(8));
                ps += simd_shuffle_xor(ps, ushort(4));
                ps += simd_shuffle_xor(ps, ushort(2));
                ps += simd_shuffle_xor(ps, ushort(1));

                S[p] = S[p] * ms + ps;

                if (col == 0) {
                    sr[j] = ms;
                }
            }
        }

        // Write V into skv
        if constexpr (KV_Q8_0) {
            if (tiitg < (C * DV) / 16) {
                const int r   = tiitg / (DV / 16);
                const int sub = tiitg % (DV / 16);
                threadgroup T4 * dst4 = (threadgroup T4 *) (skv + r * DV + sub * 16);
                FOR_UNROLL (int j = 0; j < 4; ++j) {
                    dst4[j] = v_reg_q8[j];
                }
            }
            for (int hb = tiitg + NT; hb < (C * DV) / 16; hb += NT) {
                const int r      = hb / (DV / 16);
                const int sub    = hb % (DV / 16);
                const int blk    = sub >> 1;
                const int half_b = sub & 1;
                const int row_id = simd_shuffle(r_lane, (ushort) r);
                threadgroup T4 * dst4 = (threadgroup T4 *) (skv + r * DV + sub * 16);
                if (row_id >= 0) {
                    device const block_q8_0 * xb = (device const block_q8_0 *) (v_head + (uint64_t) row_id * args.nb21) + blk;
                    device const packed_char4 * qs = (device const packed_char4 *) xb->qs + half_b * 4;
                    const float d = xb->d;
                    FOR_UNROLL (int j = 0; j < 4; ++j) {
                        dst4[j] = (T4) (float4(qs[j]) * d);
                    }
                } else {
                    FOR_UNROLL (int j = 0; j < 4; ++j) {
                        dst4[j] = (T4) ((float4) 0.0f);
                    }
                }
            }
        } else if (v_u4) {
            FOR_UNROLL (int k_it = 0; k_it < V_ITERS_U4; ++k_it) {
                const int i = tiitg + k_it * NT;
                if (i < (C * DV) / 8) {
                    ((threadgroup uint4 *) skv)[i] = v_reg_u4[k_it];
                }
            }
        } else {
            for (int i = tiitg; i < C * DV; i += NT) {
                const int r = i / DV;
                const int row_id = simd_shuffle(r_lane, (ushort) r);
                skv[i] = (row_id >= 0)
                    ? ((device const T *) (v_head + (uint64_t) row_id * args.nb21))[i % DV]
                    : (T) 0.0f;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms) * O + P * V
        if (atomic_load_explicit(&sf[0], memory_order_relaxed) == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < (short) co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        mm_pv.run(tp, tkv, co);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (NWG == 1) {
        // Final normalization (with optional sinks)
        if constexpr (C == 32) {
            FOR_UNROLL (short p = 0; p < NQ_PER_SG; ++p) {
                const short j  = p * NSG + sgitg;
                const int   jq = jq0 + j;
                float ms = 1.0f;
                if (FC_flash_attn_ext_tensor_has_sinks && jq < M_tot) {
                    const int   iq2 = ikv2 * G + (jq % G);
                    const float sk  = ((device const float *) sinks)[iq2];
                    const float m   = max(M[p], sk);
                    ms   = exp(M[p] - m);
                    S[p] = S[p] * ms + exp(sk - m);
                }
                if (tiisg == 0) {
                    sr[j] = S[p] == 0.0f ? 0.0f : ms / S[p];
                }
            }
        } else {
            const ushort half_id = tiisg >> 4;
            const ushort col     = tiisg & 15;
            FOR_UNROLL (short p = 0; p < NQ_PER_SG; ++p) {
                const short j  = (p * NSG + sgitg) * 2 + half_id;
                const int   jq = jq0 + j;
                float ms = 1.0f;
                if (FC_flash_attn_ext_tensor_has_sinks && jq < M_tot) {
                    const int   iq2 = ikv2 * G + (jq % G);
                    const float sk  = ((device const float *) sinks)[iq2];
                    const float m   = max(M[p], sk);
                    ms   = exp(M[p] - m);
                    S[p] = S[p] * ms + exp(sk - m);
                }
                if (col == 0) {
                    sr[j] = S[p] == 0.0f ? 0.0f : ms / S[p];
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float * dst_f32 = (device float *) dst;
        FOR_UNROLL (short i = 0; i < (short) co.get_capacity(); ++i) {
            if (co.is_valid_element(i)) {
                const auto idx = co.get_multidimensional_index(i);
                const int  j   = idx[1];
                const int  jq  = jq0 + j;
                if (jq < M_tot) {
                    const int iq1 = jq / G;
                    const int iq2 = ikv2 * G + (jq % G);
                    dst_f32[(((uint64_t) iq3 * args.ne2 + iq1) * args.ne1 + iq2) * DV + idx[0]] = co[i] * sr[j];
                }
            }
        }
    } else {
        // Split-KV epilogue: write interleaved partial O and (S, M) for kernel_flash_attn_ext_vec_reduce
        const uint64_t nrows = (uint64_t) args.ne3 * args.ne2 * args.ne1;
        device float * dst1  = (device float *) dst + nrows * DV * NWG;

        if constexpr (C == 32) {
            FOR_UNROLL (short p = 0; p < NQ_PER_SG; ++p) {
                const short j  = p * NSG + sgitg;
                const int   jq = jq0 + j;
                float ms = 1.0f;
                if (FC_flash_attn_ext_tensor_has_sinks && iwg == 0 && jq < M_tot) {
                    const int   iq2 = ikv2 * G + (jq % G);
                    const float sk  = ((device const float *) sinks)[iq2];
                    const float m   = max(M[p], sk);
                    ms   = exp(M[p] - m);
                    M[p] = m;
                    S[p] = S[p] * ms + exp(sk - m);
                }
                if (tiisg == 0) {
                    if (FC_flash_attn_ext_tensor_has_sinks && iwg == 0) {
                        sr[j] = ms;
                    }
                    if (jq < M_tot) {
                        const int iq1 = jq / G;
                        const int iq2 = ikv2 * G + (jq % G);
                        const uint64_t rid = ((uint64_t) iq3 * args.ne2 + iq1) * args.ne1 + iq2;
                        dst1[rid * (2 * NWG) + 2 * iwg + 0] = S[p];
                        dst1[rid * (2 * NWG) + 2 * iwg + 1] = M[p];
                    }
                }
            }
        } else {
            const ushort half_id = tiisg >> 4;
            const ushort col     = tiisg & 15;
            FOR_UNROLL (short p = 0; p < NQ_PER_SG; ++p) {
                const short j  = (p * NSG + sgitg) * 2 + half_id;
                const int   jq = jq0 + j;
                float ms = 1.0f;
                if (FC_flash_attn_ext_tensor_has_sinks && iwg == 0 && jq < M_tot) {
                    const int   iq2 = ikv2 * G + (jq % G);
                    const float sk  = ((device const float *) sinks)[iq2];
                    const float m   = max(M[p], sk);
                    ms   = exp(M[p] - m);
                    M[p] = m;
                    S[p] = S[p] * ms + exp(sk - m);
                }
                if (col == 0) {
                    if (FC_flash_attn_ext_tensor_has_sinks && iwg == 0) {
                        sr[j] = ms;
                    }
                    if (jq < M_tot) {
                        const int iq1 = jq / G;
                        const int iq2 = ikv2 * G + (jq % G);
                        const uint64_t rid = ((uint64_t) iq3 * args.ne2 + iq1) * args.ne1 + iq2;
                        dst1[rid * (2 * NWG) + 2 * iwg + 0] = S[p];
                        dst1[rid * (2 * NWG) + 2 * iwg + 1] = M[p];
                    }
                }
            }
        }

        if (FC_flash_attn_ext_tensor_has_sinks && iwg == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short i = 0; i < (short) co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        constexpr short DV4 = DV / 4;
        if constexpr (QT <= C) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float * so = (threadgroup float *) shmem; // [QT, DV] fits in sq + skv
            FOR_UNROLL (short i = 0; i < (short) co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    const auto idx = co.get_multidimensional_index(i);
                    so[idx[1] * DV + idx[0]] = co[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            device float4 * dst4 = (device float4 *) dst;
            for (int k = tiitg; k < QT * DV4; k += NT) {
                const int j  = k / DV4;
                const int d4 = k % DV4;
                const int jq = jq0 + j;
                if (jq < M_tot) {
                    const int iq1 = jq / G;
                    const int iq2 = ikv2 * G + (jq % G);
                    const uint64_t rid = ((uint64_t) iq3 * args.ne2 + iq1) * args.ne1 + iq2;
                    dst4[(rid * DV4 + d4) * NWG + iwg] = ((threadgroup float4 *) so)[k];
                }
            }
        } else {
            device float * dst_f32 = (device float *) dst;
            FOR_UNROLL (short i = 0; i < (short) co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    const auto idx = co.get_multidimensional_index(i);
                    const int  j   = idx[1];
                    const int  jq  = jq0 + j;
                    if (jq < M_tot) {
                        const int iq1 = jq / G;
                        const int iq2 = ikv2 * G + (jq % G);
                        const uint64_t rid = ((uint64_t) iq3 * args.ne2 + iq1) * args.ne1 + iq2;
                        dst_f32[((rid * DV4 + (idx[0] >> 2)) * NWG + iwg) * 4 + (idx[0] & 3)] = co[i];
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_flash_attn_ext_tensor<half, 64, 64>) flash_attn_ext_tensor_t;
typedef decltype(kernel_flash_attn_ext_tensor_rows<half, false, 64, 64, 32, 32, 8>) flash_attn_ext_tensor_rows_t;

template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64"  )]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk512_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk576_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_rows_f16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, false, 64,  64,  32, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_f16_dk128_dv128")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, false, 128, 128, 32, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_f16_dk256_dv256")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, false, 256, 256, 32, 16, 8>;

template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_f16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, false, 64,  64,  8, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_f16_dk128_dv128")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, false, 128, 128, 8, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_f16_dk256_dv256")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, false, 256, 256, 8, 32, 8>;

template [[host_name("kernel_flash_attn_ext_tensor_rows_q8_0_dk64_dv64"  )]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, true, 64,  64,  32, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_q8_0_dk128_dv128")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, true, 128, 128, 32, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_q8_0_dk256_dv256")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, true, 256, 256, 32, 16, 8>;

template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_q8_0_dk64_dv64"  )]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, true, 64,  64,  8, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_q8_0_dk128_dv128")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, true, 128, 128, 8, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_q8_0_dk256_dv256")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<half, true, 256, 256, 8, 32, 8>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_rows_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<bfloat, false, 64,  64,  32, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<bfloat, false, 128, 128, 32, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<bfloat, false, 256, 256, 32, 16, 8>;

template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<bfloat, false, 64,  64,  8, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<bfloat, false, 128, 128, 8, 32, 8>;
template [[host_name("kernel_flash_attn_ext_tensor_rows_qt8_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_rows_t kernel_flash_attn_ext_tensor_rows<bfloat, false, 256, 256, 8, 32, 8>;
#endif

#endif // GGML_METAL_HAS_TENSOR
