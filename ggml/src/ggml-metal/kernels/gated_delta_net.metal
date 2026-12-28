#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant bool  FC_gated_delta_net_rep  [[function_constant(FC_GATED_DELTA_NET + 3)]];

#if 1
template<short NSG>
kernel void kernel_gated_delta_net_impl(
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
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x*NSG + ty; // row within S_v

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    // input state layout [S_v, S_v, H, n_seqs] (s0 only): per-seq stride is H*D.
    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const float * s_ptr = (device const float *) (s) + state_in_base;

    float ls[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        ls[j] = s_ptr[is];
    }

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K, only slots 0..n_tokens-1 are written; older slots are caller-owned.

    // output state base offset: after attention scores
    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    // output state per-slot size: S_v * S_v * H * n_seqs
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    // per-(seq,head) offset within a slot
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + attn_size;
    const uint slot_stride = fused ? (uint)args.nb_out : state_size_per_snap;

    // replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + i23*args.nb63 + i11*args.nb61;
        device const char * pv_ptr  = pv  + i23*args.nb73 + i21*args.nb71;
        device const char * pgb_ptr = pgb + i23*args.nb83 + i21*args.nb81;

        for (int t = 0; t < n_r; t++) {
            device const float * k_t = (device const float *) (pk_ptr  + t*args.nb62);
            device const float * g_t = (device const float *) (pgb_ptr + t*args.nb82);

            const float v_t    = ((device const float *) (pv_ptr + t*args.nb72))[i20];
            const float beta_t = *(device const float *) (pgb_ptr + (args.n_pend + t)*args.nb82);

            // same update as below, without the attention output
            float s_k = 0.0f;

            if (G == 1) {
                const float g_exp = exp(g_t[0]);

                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= g_exp;

                    s_k += ls[j]*k_t[is];
                }
            } else {
                // KDA
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    ls[j] *= exp(g_t[is]);

                    s_k += ls[j]*k_t[is];
                }
            }

            s_k = simd_sum(s_k);

            const float d = (v_t - s_k)*beta_t;

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] += k_t[is]*d;
            }
        }

        if (args.keep && !(fused && args.in_place && n_r == 0)) {
            device float * dst_state = (device float *)state_out + state_out_base;
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                dst_state[is] = ls[j];
            }
        }
    }

    for (short t = 0; t < args.ne22; t++) {
        float s_k = 0.0f;

        if (G == 1) {
            const float g_exp = exp(g_ptr[0]);

            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= g_exp;

                s_k += ls[j]*k_ptr[is];
            }
        } else {
            // KDA
            FOR_UNROLL (short j = 0; j < NSG; j++) {
                const short is = tx*NSG + j;
                ls[j] *= exp(g_ptr[is]);

                s_k += ls[j]*k_ptr[is];
            }
        }

        s_k = simd_sum(s_k);

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        float y = 0.0f;

        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            ls[j] += k_ptr[is]*d;

            y += ls[j]*q_ptr[is];
        }

        y = simd_sum(y);

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        if (K > 1) {
            const int target_slot = (int)args.ne22 - 1 - (int)t;
            if (target_slot >= 0 && target_slot < (int)K) {
                device float * dst_state = (device float *)state_out + (uint)target_slot * slot_stride + state_out_base;
                FOR_UNROLL (short j = 0; j < NSG; j++) {
                    const short is = tx*NSG + j;
                    dst_state[is] = ls[j];
                }
            }
        }
    }

    // replay with keep: the state output is the state after the replay
    if (K == 1 && !(FC_gated_delta_net_rep && args.keep)) {
        device float * dst_state = (device float *)state_out + state_out_base;
        FOR_UNROLL (short j = 0; j < NSG; j++) {
            const short is = tx*NSG + j;
            dst_state[is] = ls[j];
        }
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;

#ifdef GGML_METAL_HAS_TENSOR

// Chunked M5 Metal 4 tensor_ops Gated Delta Net kernel for prefill (G == 1, K == 1, D in {64, 128}).
// Uses full-precision FP32 (relaxed_precision = false) 16x16x32 and 32x16x16 NN simdgroup matmul2d
// operations with chunk size C = 16, Split-K = 2 across simdgroup pairs (32 state regs/SG for D=128,
// 16 for D=64), threadgroup-staged K/Q, and TG-shared Neumann + residual inversion
// (I + A)^-1 = T0 * (I + E) * (I + E^2). State is held in S[Dk, Dv] orientation so every matmul
// is non-transposed (TA = false, TB = false) with zero register transposes.

typedef metal::vec<float, 8> gdn_nax_frag_t;

static inline short2 gdn_nax_base_coord(ushort tiisg) {
    const short qid = tiisg >> 2;
    const short fm  = ((qid & 4) | ((tiisg >> 1) & 3));
    const short fn  = ((qid & 2) | (tiisg & 1)) * 2;
    return short2(fn, fm);
}

static inline short2 gdn_nax_elem_coord(short2 sc, short idx) {
    // 16x16 FP32 strict cooperative_tensor layout:
    // idx 0..3 -> row fm,     cols fn + {0, 1, 8, 9}
    // idx 4..7 -> row fm + 8, cols fn + {0, 1, 8, 9}
    const short col = sc.x + (idx & 1) + ((idx & 2) << 2);
    const short row = sc.y + ((idx >> 2) << 3);
    return short2(col, row);
}

static inline gdn_nax_frag_t gdn_tg_load_16x16(threadgroup const float * src, int ld, short2 sc) {
    const int r0 = sc.y * ld;
    const int r1 = (sc.y + 8) * ld;
    const int c0 = sc.x;
    const float2 a = *(threadgroup const float2 *) (src + r0 + c0);
    const float2 b = *(threadgroup const float2 *) (src + r0 + c0 + 8);
    const float2 c = *(threadgroup const float2 *) (src + r1 + c0);
    const float2 d = *(threadgroup const float2 *) (src + r1 + c0 + 8);
    return gdn_nax_frag_t(a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y);
}

static inline void gdn_tg_store_16x16(threadgroup float * dst, int ld, short2 sc, const thread gdn_nax_frag_t & f) {
    const int r0 = sc.y * ld;
    const int r1 = (sc.y + 8) * ld;
    const int c0 = sc.x;
    *(threadgroup float2 *) (dst + r0 + c0)     = float2(f[0], f[1]);
    *(threadgroup float2 *) (dst + r0 + c0 + 8) = float2(f[2], f[3]);
    *(threadgroup float2 *) (dst + r1 + c0)     = float2(f[4], f[5]);
    *(threadgroup float2 *) (dst + r1 + c0 + 8) = float2(f[6], f[7]);
}

// Load transposed 16x16 block from threadgroup memory: dst[row, col] = src[col * ld + row]
static inline gdn_nax_frag_t gdn_tg_load_16x16_T(threadgroup const float * src, int ld, short2 sc) {
    const int r0 = sc.y;
    const int r1 = sc.y + 8;
    const int c0 = sc.x;
    gdn_nax_frag_t f;
    f[0] = src[(c0 + 0) * ld + r0];
    f[1] = src[(c0 + 1) * ld + r0];
    f[2] = src[(c0 + 8) * ld + r0];
    f[3] = src[(c0 + 9) * ld + r0];
    f[4] = src[(c0 + 0) * ld + r1];
    f[5] = src[(c0 + 1) * ld + r1];
    f[6] = src[(c0 + 8) * ld + r1];
    f[7] = src[(c0 + 9) * ld + r1];
    return f;
}

static inline gdn_nax_frag_t gdn_frag_load_rows(device const float * src, int64_t ld, short valid_rows, short2 sc) {
    gdn_nax_frag_t dst = gdn_nax_frag_t(0.0f);
    const int c0 = sc.x;
    const int c1 = sc.x + 8;
    if (sc.y < valid_rows) {
        const int64_t r0 = (int64_t) sc.y * ld;
        dst[0] = src[r0 + c0];
        dst[1] = src[r0 + c0 + 1];
        dst[2] = src[r0 + c1];
        dst[3] = src[r0 + c1 + 1];
    }
    if (sc.y + 8 < valid_rows) {
        const int64_t r1 = (int64_t) (sc.y + 8) * ld;
        dst[4] = src[r1 + c0];
        dst[5] = src[r1 + c0 + 1];
        dst[6] = src[r1 + c1];
        dst[7] = src[r1 + c1 + 1];
    }
    return dst;
}

// Load transposed 16x16 state block from device memory: dst[row, col] = src[col * ld + row]
static inline gdn_nax_frag_t gdn_state_load_T(device const float * src, int64_t ld, short2 sc) {
    gdn_nax_frag_t dst;
    const short r0 = sc.y;
    const short r1 = sc.y + 8;
    const short cols[4] = { sc.x, (short) (sc.x + 1), (short) (sc.x + 8), (short) (sc.x + 9) };
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        device const float * p = src + (int64_t) cols[j] * ld;
        dst[j]     = p[r0];
        dst[4 + j] = p[r1];
    }
    return dst;
}

// Store transposed 16x16 state block to device memory: dst[col * ld + row] = src[row, col]
static inline void gdn_state_store_T(device float * dst, int64_t ld, const thread gdn_nax_frag_t & src, short2 sc) {
    const short r0 = sc.y;
    const short r1 = sc.y + 8;
    const short cols[4] = { sc.x, (short) (sc.x + 1), (short) (sc.x + 8), (short) (sc.x + 9) };
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        device float * p = dst + (int64_t) cols[j] * ld;
        p[r0] = src[j];
        p[r1] = src[4 + j];
    }
}

// C(16x16) += A(16x32) * B(32x16), NN
static inline void gdn_nax_mma_16x16x32_nn(
        thread gdn_nax_frag_t & C,
        const thread gdn_nax_frag_t & A0,
        const thread gdn_nax_frag_t & A1,
        const thread gdn_nax_frag_t & B0,
        const thread gdn_nax_frag_t & B1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 32, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<float, float, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<float, float, float>());

    auto ct_a = op.template get_left_input_cooperative_tensor<float, float, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<float, float, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    FOR_UNROLL (short i = 0; i < 4; ++i) {
        ct_a[i]      = A0[i];
        ct_a[4 + i]  = A1[i];
        ct_a[8 + i]  = A0[4 + i];
        ct_a[12 + i] = A1[4 + i];
    }
    FOR_UNROLL (short i = 0; i < 8; ++i) {
        ct_b[i]     = B0[i];
        ct_b[8 + i] = B1[i];
        ct_c[i]     = C[i];
    }

    op.run(ct_a, ct_b, ct_c);

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        C[i] = ct_c[i];
    }
}

// C(32x16) += A(32x16) * B(16x16), NN
static inline void gdn_nax_mma_32x16x16_nn(
        thread gdn_nax_frag_t & Cm0,
        thread gdn_nax_frag_t & Cm1,
        const thread gdn_nax_frag_t & Am0,
        const thread gdn_nax_frag_t & Am1,
        const thread gdn_nax_frag_t & B) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 16, 16, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<float, float, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<float, float, float>());

    auto ct_a = op.template get_left_input_cooperative_tensor<float, float, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<float, float, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        ct_a[i]     = Am0[i];
        ct_a[8 + i] = Am1[i];
        ct_b[i]     = B[i];
        ct_c[i]     = Cm0[i];
        ct_c[8 + i] = Cm1[i];
    }

    op.run(ct_a, ct_b, ct_c);

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        Cm0[i] = ct_c[i];
        Cm1[i] = ct_c[8 + i];
    }
}

// C(16x16) = / += A(16x16) * B(16x16), NN
template <mpp::tensor_ops::matmul2d_descriptor::mode Mode>
static inline void gdn_nax_mm_16x16x16_nn(
        thread gdn_nax_frag_t & C,
        const thread gdn_nax_frag_t & A,
        const thread gdn_nax_frag_t & B) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 16, 16, false, false, false, Mode);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;

    using ct_a_t = decltype(op.template get_left_input_cooperative_tensor<float, float, float>());
    using ct_b_t = decltype(op.template get_right_input_cooperative_tensor<float, float, float>());

    auto ct_a = op.template get_left_input_cooperative_tensor<float, float, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<float, float, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<ct_a_t, ct_b_t, float>();

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        ct_a[i]     = A[i];
        ct_a[8 + i] = 0.0f;
        ct_b[i]     = B[i];
        if constexpr (Mode == mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate) {
            ct_c[i]     = C[i];
            ct_c[8 + i] = 0.0f;
        }
    }

    op.run(ct_a, ct_b, ct_c);

    FOR_UNROLL (short i = 0; i < 8; ++i) {
        C[i] = ct_c[i];
    }
}

// Split-K = 2 across simdgroup pairs: NSG_V dv-tiles of 16 columns per TG, total NSG = 2 * NSG_V.
// Each SG owns half of Dk (D / 2 rows, i.e., D / 32 fragments of 16x16).
template <int D, short NSG_V>
kernel void kernel_gated_delta_net_nax_impl(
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
        uint3  tpitg [[thread_position_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr int   C      = 16;
    constexpr int   LDK    = D + 4;      // +4 padding eliminates bank conflicts on transposed K loads
    constexpr int   LDQ    = D;          // Q is only read row-wise (float2)
    constexpr int   HALF_D = D / 2;
    constexpr int   NF     = HALF_D / 16; // 2 (D=64) or 4 (D=128)
    constexpr short NSG    = 2 * NSG_V;
    constexpr int   NT     = 32 * NSG;

    const uint  i23   = tgpig.z; // seq
    const uint  i21   = tgpig.y; // head
    const short sgitg = (short) tpitg.y;
    const short sg_v  = sgitg >> 1;      // 0 .. NSG_V - 1
    const short sg_k  = sgitg & 1;       // 0 (dk 0..HALF_D-1) or 1 (dk HALF_D..D-1)
    const int   tiitg = (int) sgitg * 32 + (int) tiisg;

    const int dv_idx  = (int) (tgpig.x * NSG_V + sg_v) * 16;
    const int dk_base = (int) sg_k * HALF_D;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;
    const uint i03 = i23 / (args.ne23 / args.ne03);
    const uint i13 = i23 / (args.ne23 / args.ne13);

    const float scale = 1.0f / sqrt((float) D);

    const short2 sc = gdn_nax_base_coord(tiisg);
    const short  fm = sc.y;
    const short  fn = sc.x;

    // Input/output state layout in memory: M[dv][dk] = S[dk][dv] (row dv contiguous in dk)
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

    // Threadgroup memory (~27.4 KB for D=128, NSG_V=4; ~19.4 KB for D=64, NSG_V=4)
    threadgroup float sk[C * LDK];
    threadgroup float sq[C * LDQ];
    threadgroup float s_tinv[C * C];
    threadgroup float s_tinv_d[C * C];
    threadgroup float s_qkt_d[C * C];
    threadgroup float s_red[NSG_V * 2 * C * C];
    threadgroup float s_gamma[C];
    threadgroup float s_beta[C];

    threadgroup float * my_ks_red = s_red + (sg_v * 2 + 0) * C * C;
    threadgroup float * my_qs_red = s_red + (sg_v * 2 + 1) * C * C;

    // S_frag[f] holds S[dk_base + f*16 .. +15, dv_idx .. +15]
    gdn_nax_frag_t S_frag[NF];
    FOR_UNROLL (short f = 0; f < NF; ++f) {
        S_frag[f] = gdn_state_load_T(i_state + f * 16, D, sc);
    }

    // Replay of pending tokens (see ggml_gated_delta_net_ext)
    if (FC_gated_delta_net_rep) {
        const int n_r = ((device const int32_t *) n_rep)[i23];

        device const char * pk_ptr  = pk  + (uint64_t) i23 * args.nb63 + (uint64_t) i11 * args.nb61;
        device const char * pv_ptr  = pv  + (uint64_t) i23 * args.nb73 + (uint64_t) i21 * args.nb71;
        device const char * pgb_ptr = pgb + (uint64_t) i23 * args.nb83 + (uint64_t) i21 * args.nb81;

        const short local_cols[4] = {
            fn,
            (short) (fn + 1),
            (short) (fn + 8),
            (short) (fn + 9),
        };

        for (int t = 0; t < n_r; ++t) {
            device const float * k_t = (device const float *) (pk_ptr  + (uint64_t) t * args.nb62) + dk_base;
            device const float * v_t = (device const float *) (pv_ptr  + (uint64_t) t * args.nb72) + dv_idx;
            device const float * g_t = (device const float *) (pgb_ptr + (uint64_t) t * args.nb82);
            const float beta_t = *(device const float *) (pgb_ptr + (uint64_t) (args.n_pend + t) * args.nb82);
            const float g_exp  = exp(g_t[0]);

            float s_k[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            FOR_UNROLL (short f = 0; f < NF; ++f) {
                const float k0 = k_t[f * 16 + fm];
                const float k1 = k_t[f * 16 + fm + 8];
                S_frag[f] *= g_exp;
                FOR_UNROLL (short c = 0; c < 4; ++c) {
                    s_k[c] += S_frag[f][c] * k0 + S_frag[f][4 + c] * k1;
                }
            }

            // 8 lanes share each fn (bits 1, 2, 4 select fm = 0..7)
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                s_k[c] += simd_shuffle_xor(s_k[c], ushort(2));
                s_k[c] += simd_shuffle_xor(s_k[c], ushort(4));
                s_k[c] += simd_shuffle_xor(s_k[c], ushort(16));
            }

            // Combine both dk halves via s_red
            if (fm == 0) {
                threadgroup float * dst_sk = s_red + (sg_v * 2 + sg_k) * 16;
                FOR_UNROLL (short c = 0; c < 4; ++c) {
                    dst_sk[local_cols[c]] = s_k[c];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const float * sk0 = s_red + (sg_v * 2 + 0) * 16;
            threadgroup const float * sk1 = s_red + (sg_v * 2 + 1) * 16;

            float d[4];
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                const short col = local_cols[c];
                d[c] = (v_t[col] - (sk0[col] + sk1[col])) * beta_t;
            }

            FOR_UNROLL (short f = 0; f < NF; ++f) {
                const float k0 = k_t[f * 16 + fm];
                const float k1 = k_t[f * 16 + fm + 8];
                FOR_UNROLL (short c = 0; c < 4; ++c) {
                    S_frag[f][c]     += k0 * d[c];
                    S_frag[f][4 + c] += k1 * d[c];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (args.keep && !(fused && args.in_place && n_r == 0)) {
            FOR_UNROLL (short f = 0; f < NF; ++f) {
                gdn_state_store_T(o_state + f * 16, D, S_frag[f], sc);
            }
        }
    }

    const int64_t lq = (int64_t) args.ns02;
    const int64_t lk = (int64_t) args.ns12;
    const int64_t lv = (int64_t) args.ns22;
    const int64_t ly = (int64_t) args.ne21 * D;

    const bool k_vec4 = ((((uintptr_t) k_ptr) & 15) == 0) && ((lk & 3) == 0);
    const bool q_vec4 = ((((uintptr_t) q_ptr) & 15) == 0) && ((lq & 3) == 0);

    for (int t = 0; t < args.ne22; t += C) {
        const short valid_rows = (short) min((int) C, args.ne22 - t);
        const bool  bounded    = valid_rows < C;

        // 1. Coalesced load of K[16, D] and Q[16, D] into threadgroup memory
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

        // g is already in log space in llama.cpp: gamma[i] = sum_{u<=i} g[u]
        if (sgitg == 0) {
            const float gv   = (tiisg < (uint) valid_rows) ? g_ptr[(uint64_t) tiisg * args.ne21] : 0.0f;
            const float gsum = simd_prefix_inclusive_sum(gv);
            if (tiisg < C) {
                s_gamma[tiisg] = gsum;
                s_beta[tiisg]  = (tiisg < (uint) valid_rows) ? b_ptr[(uint64_t) tiisg * args.ne21] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_r0 = s_gamma[fm];
        const float g_r1 = s_gamma[fm + 8];
        const float b_r0 = s_beta[fm];
        const float b_r1 = s_beta[fm + 8];

        // 2. All SGs compute their dk half of KS = K * S and QS = Q * S
        gdn_nax_frag_t KS = gdn_nax_frag_t(0.0f);
        gdn_nax_frag_t QS = gdn_nax_frag_t(0.0f);
        FOR_UNROLL (short f = 0; f < NF; f += 2) {
            const int off0 = dk_base + f * 16;
            const int off1 = off0 + 16;
            const gdn_nax_frag_t k0 = gdn_tg_load_16x16(sk + off0, LDK, sc);
            const gdn_nax_frag_t k1 = gdn_tg_load_16x16(sk + off1, LDK, sc);
            gdn_nax_mma_16x16x32_nn(KS, k0, k1, S_frag[f], S_frag[f + 1]);
            const gdn_nax_frag_t q0 = gdn_tg_load_16x16(sq + off0, LDQ, sc);
            const gdn_nax_frag_t q1 = gdn_tg_load_16x16(sq + off1, LDQ, sc);
            gdn_nax_mma_16x16x32_nn(QS, q0, q1, S_frag[f], S_frag[f + 1]);
        }

        if (sg_k == 1) {
            gdn_tg_store_16x16(my_ks_red, C, sc, KS);
            gdn_tg_store_16x16(my_qs_red, C, sc, QS);
        }

        // 3. SG 0 computes KKt + Tinv + Tinv_d; SG 1 computes QKt_d (shared across entire TG!)
        if (sgitg == 0) {
            gdn_nax_frag_t KKt = gdn_nax_frag_t(0.0f);
            FOR_UNROLL (int kk = 0; kk < D; kk += 32) {
                const gdn_nax_frag_t k0  = gdn_tg_load_16x16  (sk + kk,      LDK, sc);
                const gdn_nax_frag_t k1  = gdn_tg_load_16x16  (sk + kk + 16, LDK, sc);
                const gdn_nax_frag_t kt0 = gdn_tg_load_16x16_T(sk + kk,      LDK, sc);
                const gdn_nax_frag_t kt1 = gdn_tg_load_16x16_T(sk + kk + 16, LDK, sc);
                gdn_nax_mma_16x16x32_nn(KKt, k0, k1, kt0, kt1);
            }

            // A = tril_strict(diag(beta) * K * K^T)
            gdn_nax_frag_t A;
            gdn_nax_frag_t T0;
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                const short2 c = gdn_nax_elem_coord(sc, i);
                const float a_val = (c.x >= c.y) ? 0.0f : KKt[i] * ((i < 4) ? b_r0 : b_r1);
                A[i]  = a_val;
                T0[i] = ((c.x == c.y) ? 1.0f : 0.0f) - a_val;
            }

            // Exact inverse Tinv = (I + A)^-1 via masked Neumann T0 (band <= 3) and residual E (E^4 = 0 on 16x16)
            FOR_UNROLL (short step = 0; step < 2; ++step) {
                gdn_nax_frag_t tmp;
                gdn_nax_mm_16x16x16_nn<mpp::tensor_ops::matmul2d_descriptor::mode::multiply>(tmp, A, T0);
                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    const short2 c = gdn_nax_elem_coord(sc, i);
                    T0[i] = ((c.x == c.y) ? 1.0f : 0.0f) - tmp[i];
                }
            }
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                const short2 c = gdn_nax_elem_coord(sc, i);
                if (c.y - c.x > 3) {
                    T0[i] = 0.0f;
                }
            }

            // E = I - (I + A) * T0; fuse TMP = T0 + T0*E and E2 = E*E into one 32x16x16 MMA!
            gdn_nax_frag_t E = T0;
            gdn_nax_mm_16x16x16_nn<mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>(E, A, T0);
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                const short2 c = gdn_nax_elem_coord(sc, i);
                E[i] = ((c.x == c.y) ? 1.0f : 0.0f) - E[i];
            }
            gdn_nax_frag_t TMP = T0;
            gdn_nax_frag_t E2  = gdn_nax_frag_t(0.0f);
            gdn_nax_mma_32x16x16_nn(TMP, E2, T0, E, E);
            gdn_nax_frag_t Tinv = TMP;
            gdn_nax_mm_16x16x16_nn<mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>(Tinv, TMP, E2);
            gdn_tg_store_16x16(s_tinv, C, sc, Tinv);

            gdn_nax_frag_t Tinv_d;
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                const short2 c = gdn_nax_elem_coord(sc, i);
                Tinv_d[i] = (c.x > c.y) ? 0.0f : Tinv[i] * exp(((i < 4) ? g_r0 : g_r1) - s_gamma[c.x]);
            }
            gdn_tg_store_16x16(s_tinv_d, C, sc, Tinv_d);
        }

        if (sgitg == 1) {
            gdn_nax_frag_t QKt = gdn_nax_frag_t(0.0f);
            FOR_UNROLL (int kk = 0; kk < D; kk += 32) {
                const gdn_nax_frag_t q0  = gdn_tg_load_16x16  (sq + kk,      LDQ, sc);
                const gdn_nax_frag_t q1  = gdn_tg_load_16x16  (sq + kk + 16, LDQ, sc);
                const gdn_nax_frag_t kt0 = gdn_tg_load_16x16_T(sk + kk,      LDK, sc);
                const gdn_nax_frag_t kt1 = gdn_tg_load_16x16_T(sk + kk + 16, LDK, sc);
                gdn_nax_mma_16x16x32_nn(QKt, q0, q1, kt0, kt1);
            }
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                const short2 c = gdn_nax_elem_coord(sc, i);
                QKt[i] = (c.x > c.y) ? 0.0f : QKt[i] * exp(((i < 4) ? g_r0 : g_r1) - s_gamma[c.x]);
            }
            gdn_tg_store_16x16(s_qkt_d, C, sc, QKt);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float gamma_end     = s_gamma[C - 1];
        const float exp_gamma_end = exp(gamma_end);

        // 4. sg_k == 0 reduces KS/QS, computes WS, U, delta, writes Y, broadcasts delta_scaled
        gdn_nax_frag_t delta_scaled;
        if (sg_k == 0) {
            KS += gdn_tg_load_16x16(my_ks_red, C, sc);
            QS += gdn_tg_load_16x16(my_qs_red, C, sc);

            gdn_nax_frag_t Vb;
            if (bounded) {
                Vb = gdn_frag_load_rows(v_ptr, lv, valid_rows, sc);
            } else {
                const int64_t r0 = (int64_t) fm * lv;
                const int64_t r1 = (int64_t) (fm + 8) * lv;
                Vb[0] = v_ptr[r0 + fn];
                Vb[1] = v_ptr[r0 + fn + 1];
                Vb[2] = v_ptr[r0 + fn + 8];
                Vb[3] = v_ptr[r0 + fn + 9];
                Vb[4] = v_ptr[r1 + fn];
                Vb[5] = v_ptr[r1 + fn + 1];
                Vb[6] = v_ptr[r1 + fn + 8];
                Vb[7] = v_ptr[r1 + fn + 9];
            }
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                KS[i]     *= b_r0;
                KS[4 + i] *= b_r1;
                Vb[i]     *= b_r0;
                Vb[4 + i] *= b_r1;
            }

            const gdn_nax_frag_t Tinv   = gdn_tg_load_16x16(s_tinv,   C, sc);
            const gdn_nax_frag_t Tinv_d = gdn_tg_load_16x16(s_tinv_d, C, sc);

            gdn_nax_frag_t WS;
            gdn_nax_frag_t U;
            gdn_nax_mm_16x16x16_nn<mpp::tensor_ops::matmul2d_descriptor::mode::multiply>(WS, Tinv,   KS);
            gdn_nax_mm_16x16x16_nn<mpp::tensor_ops::matmul2d_descriptor::mode::multiply>(U,  Tinv_d, Vb);

            const float eg0 = exp(g_r0);
            const float eg1 = exp(g_r1);

            gdn_nax_frag_t delta;
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                delta[i]     = U[i]     - eg0 * WS[i];
                delta[4 + i] = U[4 + i] - eg1 * WS[4 + i];
                QS[i]     *= eg0;
                QS[4 + i] *= eg1;
            }

            const gdn_nax_frag_t QKt_d = gdn_tg_load_16x16(s_qkt_d, C, sc);
            gdn_nax_mm_16x16x16_nn<mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate>(QS, QKt_d, delta);

            if (!bounded || fm < valid_rows) {
                device float * y0 = y_ptr + (int64_t) fm * ly;
                y0[fn]     = QS[0] * scale;
                y0[fn + 1] = QS[1] * scale;
                y0[fn + 8] = QS[2] * scale;
                y0[fn + 9] = QS[3] * scale;
            }
            if (!bounded || fm + 8 < valid_rows) {
                device float * y1 = y_ptr + (int64_t) (fm + 8) * ly;
                y1[fn]     = QS[4] * scale;
                y1[fn + 1] = QS[5] * scale;
                y1[fn + 8] = QS[6] * scale;
                y1[fn + 9] = QS[7] * scale;
            }

            const float ed0 = exp(gamma_end - g_r0);
            const float ed1 = exp(gamma_end - g_r1);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                delta_scaled[i]     = delta[i]     * ed0;
                delta_scaled[4 + i] = delta[4 + i] * ed1;
            }
            gdn_tg_store_16x16(my_ks_red, C, sc, delta_scaled);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_k == 1) {
            delta_scaled = gdn_tg_load_16x16(my_ks_red, C, sc);
        }

        // 5. State update: S = exp(gamma_end) * S + K^T * delta_scaled
        FOR_UNROLL (short f = 0; f < NF; f += 2) {
            S_frag[f]     *= exp_gamma_end;
            S_frag[f + 1] *= exp_gamma_end;
            const gdn_nax_frag_t kt0 = gdn_tg_load_16x16_T(sk + dk_base + f * 16,      LDK, sc);
            const gdn_nax_frag_t kt1 = gdn_tg_load_16x16_T(sk + dk_base + (f + 1) * 16, LDK, sc);
            gdn_nax_mma_32x16x16_nn(S_frag[f], S_frag[f + 1], kt0, kt1, delta_scaled);
        }

        q_ptr += (int64_t) C * lq;
        k_ptr += (int64_t) C * lk;
        v_ptr += (int64_t) C * lv;
        g_ptr += (int64_t) C * args.ne21;
        b_ptr += (int64_t) C * args.ne21;
        y_ptr += (int64_t) C * ly;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!(FC_gated_delta_net_rep && args.keep)) {
        FOR_UNROLL (short f = 0; f < NF; ++f) {
            gdn_state_store_T(o_state + f * 16, D, S_frag[f], sc);
        }
    }
}

typedef decltype(kernel_gated_delta_net_nax_impl<128, 4>) kernel_gated_delta_net_nax_t;

template [[host_name("kernel_gated_delta_net_nax_f32_d64_nsg8")]]  kernel kernel_gated_delta_net_nax_t kernel_gated_delta_net_nax_impl<64,  4>;
template [[host_name("kernel_gated_delta_net_nax_f32_d128_nsg8")]] kernel kernel_gated_delta_net_nax_t kernel_gated_delta_net_nax_impl<128, 4>;

#endif // GGML_METAL_HAS_TENSOR

#else
// a simplified version of the above
// no performance improvement, so keep the above version for now

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B
    const uint i21 = tgpig.y; // H
    const uint i20 = tgpig.x*NSG + ty;

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f / sqrt((float)S_v);

    device const float * s_ptr = (device const float *) (s) + (i23*args.ne21 + i21)*S_v*S_v + i20;

    float lsf[NSG];

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        lsf[j] = s_ptr[is*S_v];
    }

    thread T * ls = (thread T *) (lsf);

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + i23*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i23*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    device const float * b_ptr  = (device const float *) (b) + (i23*args.ne22*args.ne21 + i21);
    device const float * g_ptr  = (device const float *) (g) + (i23*args.ne22*args.ne21 + i21)*G;

    for (short t = 0; t < args.ne22; t++) {
        device const T * qt_ptr = (device const T *) (q_ptr);
        device const T * kt_ptr = (device const T *) (k_ptr);
        device const T * gt_ptr = (device const T *) (g_ptr);

        if (G == 1) {
            *ls *= exp(g_ptr[0]);
        } else {
            // KDA
            *ls *= exp(gt_ptr[tx]);
        }

        const float s_k = simd_sum(dot(*ls, kt_ptr[tx]));

        const float d = (v_ptr[i20] - s_k)*b_ptr[0];

        *ls += kt_ptr[tx]*d;

        const float y = simd_sum(dot(*ls, qt_ptr[tx]));

        if (tx == 0) {
            *dst_attn = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.ne21;
        g_ptr += args.ne21*G;

        dst_attn += args.ne21*S_v;
    }

    // when fused with the cache cpy, write the snapshots straight into the cache buffer using
    // the slot stride; otherwise append them after the attn scores (nb_out == 0)
    const bool fused = args.nb_out > 0;
    const device float * state_out = fused ? (device float *)dst_fuse : (device float *)dst + args.ne23*args.ne22*args.ne21*S_v;
    const uint slot_stride = fused ? (uint)args.nb_out : S_v*S_v;

    device float * dst_state  = (device float *)state_out + (i23*args.ne21 + i21)*slot_stride + i20;
    device T     * dstt_state = (device T     *) (dst_state);

    FOR_UNROLL (short j = 0; j < NSG; j++) {
        const short is = tx*NSG + j;
        dst_state[is*S_v] = lsf[j];
    }

#undef S_v
#undef G
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;
#endif

kernel void kernel_gdn_store_pending(
        constant ggml_metal_kargs_gdn_store & args,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device       char * dk,
        device       char * dv,
        device       char * dg,
        device       char * db,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t h = (int32_t) tgpig.x;
    const int32_t t = (int32_t) tgpig.y;
    const int32_t s = (int32_t) tgpig.z;

    const int32_t tid = (int32_t) tpitg.x;
    const int32_t nth = (int32_t) ntg.x;

    if (h < args.H_k) {
        device const float * src_k = (device const float *) (k  + (uint64_t) s*args.nb_k3  + (uint64_t) t*args.nb_k2  + (uint64_t) h*args.nb_k1);
        device       float * dst_k = (device       float *) (dk + (uint64_t) s*args.nb_dk3 + (uint64_t) t*args.nb_dk2 + (uint64_t) h*args.nb_dk1);
        for (int32_t i = tid; i < args.S_k; i += nth) {
            dst_k[i] = src_k[i];
        }
    }

    {
        device const float * src_v = (device const float *) (v  + (uint64_t) s*args.nb_v3  + (uint64_t) t*args.nb_v2  + (uint64_t) h*args.nb_v1);
        device       float * dst_v = (device       float *) (dv + (uint64_t) s*args.nb_dv3 + (uint64_t) t*args.nb_dv2 + (uint64_t) h*args.nb_dv1);
        for (int32_t i = tid; i < args.S_v; i += nth) {
            dst_v[i] = src_v[i];
        }
    }

    {
        device const float * src_g = (device const float *) (g  + (uint64_t) s*args.nb_g3  + (uint64_t) t*args.nb_g2  + (uint64_t) h*args.nb_g1);
        device       float * dst_g = (device       float *) (dg + (uint64_t) s*args.nb_dg3 + (uint64_t) t*args.nb_dg2 + (uint64_t) h*args.nb_dg1);
        for (int32_t i = tid; i < args.g0; i += nth) {
            dst_g[i] = src_g[i];
        }
    }

    if (tid == 0) {
        device const float * src_b = (device const float *) (b  + (uint64_t) s*args.nb_b3  + (uint64_t) t*args.nb_b2  + (uint64_t) h*args.nb_b1);
        device       float * dst_b = (device       float *) (db + (uint64_t) s*args.nb_db3 + (uint64_t) t*args.nb_db2 + (uint64_t) h*args.nb_db1);
        dst_b[0] = src_b[0];
    }
}
