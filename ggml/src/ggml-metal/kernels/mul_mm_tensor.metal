#include "common.h"
#include "dequantize.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool    FC_mul_mm_bc_inp       [[function_constant(FC_MUL_MM + 0)]];
constant bool    FC_mul_mm_bc_out       [[function_constant(FC_MUL_MM + 1)]];
constant short   FC_mul_mm_ne12         [[function_constant(FC_MUL_MM + 2)]];
constant short   FC_mul_mm_ne13         [[function_constant(FC_MUL_MM + 3)]];
constant short   FC_mul_mm_r2           [[function_constant(FC_MUL_MM + 4)]];
constant short   FC_mul_mm_r3           [[function_constant(FC_MUL_MM + 5)]];
constant bool    FC_mul_mm_split_k      [[function_constant(FC_MUL_MM + 6)]];
constant int32_t FC_mul_mm_id_map0_ne02 [[function_constant(FC_MUL_MM + 7)]];

// each block_q contains 16*nl weights
template<
    typename SA, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1>
struct mul_mm_tensor_dequant {
    static inline void apply(device const block_q * x, short il, thread typename value_type_4x4<SA>::type & reg, threadgroup const SA * lut) {
        dequantize_func(x, il, reg);
    }
};

template<typename SA, short nl, void (*dequantize_func)(device const block_f8_e4m3 *, short, thread typename value_type_4x4<SA>::type &), typename T0, typename T1>
struct mul_mm_tensor_dequant<SA, block_f8_e4m3, nl, dequantize_func, T0, T1> {
    static inline void apply(device const block_f8_e4m3 * x, short il, thread typename value_type_4x4<SA>::type & reg, threadgroup const SA * lut) {
        device const uint8_t * q = x->qs + 16*il;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                reg[i][j] = lut[q[4*i + j]];
            }
        }
    }
};

#define N_MM_TENSOR_NK 64

template<
    typename SA, typename SB,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<SA>::type &),
    typename T0, typename T1,
    int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y,
    int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X,
    int NK  = N_MM_TENSOR_NK,
    int NSG = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>
kernel void kernel_mul_mm_tensor(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    using SA_4x4 = typename value_type_4x4<SA>::type;
    using SA_8x8 = typename value_type_8x8<SA>::type;
    using SB_2x4 = typename value_type_2x4<SB>::type;
    using SB_8x8 = typename value_type_8x8<SB>::type;
    using T0_4x4 = typename value_type_4x4<T0>::type;
    using T1_2x4 = typename value_type_2x4<T1>::type;

    (void) sgitg;

    // Matrix dimensions: A(M,K) x B(K,N) -> C(M,N)
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    // Batch and split-K dimension handling (K-partition-major for L2 reuse)
    const int batch = FC_mul_mm_ne12 * FC_mul_mm_ne13;
    const int im    = FC_mul_mm_split_k ? (tgpig.z % batch) : tgpig.z;
    const int split = FC_mul_mm_split_k ? (tgpig.z / batch) : 0;

    const int k_begin = FC_mul_mm_split_k ? (split * args.nk) : 0;
    const int k_end   = FC_mul_mm_split_k ? min(K, k_begin + args.nk) : K;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    // Batch offsets for srcA and srcB
    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    // Tile offsets in output matrix
    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // Threadgroup memory for dequantized A tile only
    threadgroup SA * sa = (threadgroup SA *)(shmem);

    // Work-item count for A loading
    constexpr int N_NK_CHUNKS = NK / 16;
    constexpr int A_WORK_ITEMS = NRA * N_NK_CHUNKS;
    constexpr int NUM_THREADS = N_SIMDWIDTH * NSG;

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<SA, half>::value || is_same<SA, bfloat>::value);
#else
    constexpr bool use_lut = is_same<SA, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup SA * lut = (threadgroup SA *)(shmem + NRA*NK*sizeof(SA));
    if (use_lut) {
        for (int i = tiitg; i < 256; i += NUM_THREADS) {
            lut[i] = (SA) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // tA wraps threadgroup memory
    auto tA = tensor(sa, dextents<int32_t, 2>(NK, NRA));

    // tB wraps device memory directly
    device T1 * ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    // Configure matmul operation
    // note: K is dynamic_extent (clamped to the valid range in PHASE 2), since a static
    //       NK K tile would read src1 out of bounds when K % NK != 0
    // ref: https://github.com/ggml-org/llama.cpp/pull/27064
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    // Accumulate partial results over K dimension
    for (int loop_k = k_begin; loop_k < k_end; loop_k += NK) {
        // === PHASE 1: Dequantization of A into threadgroup memory ===
        for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
            const int row = work / N_NK_CHUNKS;
            const int k_chunk = work % N_NK_CHUNKS;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = k_chunk * 16;

            // Bounds check: skip device read if row or K chunk is out of matrix bounds
            if (ra + row < M && k_pos < k_end) {
                if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                    // Element-wise reads when K is not aligned (nb01 not aligned for half4x4/float4x4).
                    // MSL spec Table 2.5: half4x4 requires 8-byte alignment. When K is odd,
                    // nb01 = K*2 is not 8-byte aligned, so odd-row pointers are misaligned.
                    // Mirrors the legacy kernel's existing guard.
                    device const T0 * row_ptr = (device const T0 *)(srcA + args.nb01 * (ra + row) + offset0);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * NK + (k_base + i)] = (k_pos + i < k_end) ? (SA) row_ptr[k_pos + i] : (SA)0;
                    }
                } else {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;

                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row) + offset0);

                    SA_4x4 temp_a;
                    mul_mm_tensor_dequant<SA, block_q, nl, dequantize_func, T0, T1>::apply(row_ptr + block_idx, il, temp_a, lut);

                    if (!FC_mul_mm_bc_inp && k_pos + 16 <= k_end) {
                        threadgroup vec<SA, 4> * dst4 = (threadgroup vec<SA, 4> *)(sa + row * NK + k_base);
                        dst4[0] = temp_a[0];
                        dst4[1] = temp_a[1];
                        dst4[2] = temp_a[2];
                        dst4[3] = temp_a[3];
                    } else {
                        FOR_UNROLL (short i = 0; i < 16; i++) {
                            // Zero-pad A for K positions beyond valid range (handles partial K iterations)
                            sa[row * NK + (k_base + i)] = (k_pos + i < k_end) ? temp_a[i/4][i%4] : (SA)0;
                        }
                    }
                }
            } else {
                // Zero-pad rows/K beyond matrix bounds
                threadgroup vec<SA, 4> * dst4 = (threadgroup vec<SA, 4> *)(sa + row * NK + k_base);
                dst4[0] = vec<SA, 4>(0);
                dst4[1] = vec<SA, 4>(0);
                dst4[2] = vec<SA, 4>(0);
                dst4[3] = vec<SA, 4>(0);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === PHASE 2: Tensor matmul ===
        // Clamp the K extent of both operand tensors to the remaining valid K range so
        // the dynamic-K op never reads past the K extent of src1 (or the staged A tile).
        const int kExt = min(NK, k_end - loop_k);

        auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, NK}));
        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store result tile to output matrix (with batch and optional split-K offset)
    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    const uint64_t split_off = FC_mul_mm_split_k ? (uint64_t) split * args.stride : 0;
    device float * dstTile = (device float *)dst + split_off + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

// src0 is already stored in the operand type, so the A operand can wrap device memory directly
template<
    typename SA, typename T1,
    int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y,
    int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X,
    int NSG = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>
kernel void kernel_mul_mm_tensor_direct(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        uint3  tgpig [[threadgroup_position_in_grid]]) {
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    const int batch = FC_mul_mm_ne12 * FC_mul_mm_ne13;
    const int im    = FC_mul_mm_split_k ? (tgpig.z % batch) : tgpig.z;
    const int split = FC_mul_mm_split_k ? (tgpig.z / batch) : 0;

    const int k_begin = FC_mul_mm_split_k ? (split * args.nk) : 0;
    const int k_end   = FC_mul_mm_split_k ? min(K, k_begin + args.nk) : K;
    const int k_len   = k_end - k_begin;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // clamp the tiles so that the device reads stay in bounds
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    const int strideA = args.nb01 / sizeof(SA);
    const int strideB = args.nb11 / sizeof(T1);

    auto tA = tensor((device SA *)(srcA + offset0 + (uint64_t) ra * args.nb01) + k_begin,
                     dextents<int32_t, 2>(k_len, tileM), array<int, 2>({1, strideA}));

    auto tB = tensor((device T1 *)(srcB + args.nb12*i12 + args.nb13*i13 + (uint64_t) rb * args.nb11) + k_begin,
                     dextents<int32_t, 2>(k_len, tileN), array<int, 2>({1, strideB}));

    // note: K is dynamic_extent, the op reads it from the operand extents
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    mm.run(tB, tA, cT);

    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    const uint64_t split_off = FC_mul_mm_split_k ? (uint64_t) split * args.stride : 0;
    device float * dstTile = (device float *)dst + split_off + (uint64_t) im * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

// Fast 32-weight vectorized dequantization for NK=64 in kernel_mul_mm_id_tensor.
// Each thread handles 32 weights of one row (col = 0 or 1 within a 64-weight K tile).
template<
    typename S0, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &),
    typename T0, typename T1>
struct mul_mm_id_dequant32 {
    using S0_4   = vec<S0, 4>;
    using S0_4x4 = typename value_type_4x4<S0>::type;

    static inline void load(
            device const char * row_base,
            int loop_k,
            int ne00,
            short col,
            threadgroup const S0 * lut,
            thread S0_4 (&v0)[4],
            thread S0_4 (&v1)[4]) {
        const int k0 = loop_k + 32*col;
        const int k1 = k0 + 16;

        if (is_same<typename value_type_4x4<T0>::type, block_q>::value && FC_mul_mm_bc_inp) {
            device const T0 * p = (device const T0 *) row_base;
            FOR_UNROLL (short w = 0; w < 4; ++w) {
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const int i0 = k0 + 4*w + j;
                    const int i1 = k1 + 4*w + j;
                    v0[w][j] = i0 < ne00 ? (S0) p[i0] : (S0) 0;
                    v1[w][j] = i1 < ne00 ? (S0) p[i1] : (S0) 0;
                }
            }
        } else {
            device const block_q * bx = (device const block_q *) row_base;
            S0_4x4 t0, t1;
            if (!FC_mul_mm_bc_inp || k0 < ne00) {
                const int b0 = k0 / (16 * nl);
                const short l0 = (k0 / 16) % nl;
                mul_mm_tensor_dequant<S0, block_q, nl, dequantize_func, T0, T1>::apply(bx + b0, l0, t0, lut);
                FOR_UNROLL (short w = 0; w < 4; ++w) {
                    v0[w] = S0_4(t0[w][0], t0[w][1], t0[w][2], t0[w][3]);
                }
            } else {
                FOR_UNROLL (short w = 0; w < 4; ++w) { v0[w] = S0_4(0); }
            }
            if (!FC_mul_mm_bc_inp || k1 < ne00) {
                const int b1 = k1 / (16 * nl);
                const short l1 = (k1 / 16) % nl;
                mul_mm_tensor_dequant<S0, block_q, nl, dequantize_func, T0, T1>::apply(bx + b1, l1, t1, lut);
                FOR_UNROLL (short w = 0; w < 4; ++w) {
                    v1[w] = S0_4(t1[w][0], t1[w][1], t1[w][2], t1[w][3]);
                }
            } else {
                FOR_UNROLL (short w = 0; w < 4; ++w) { v1[w] = S0_4(0); }
            }
        }
    }

    static inline void store(short col, threadgroup S0 * sa_row, thread const S0_4 (&v0)[4], thread const S0_4 (&v1)[4]) {
        threadgroup S0_4 * dst0 = (threadgroup S0_4 *)(sa_row + 32*col);
        threadgroup S0_4 * dst1 = (threadgroup S0_4 *)(sa_row + 32*col + 16);
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            dst0[w] = v0[w];
            dst1[w] = v1[w];
        }
    }
};

// Unpack two consecutive (scale, min) pairs for chunk c in 0..3 from 12-byte scales[] via 32-bit loads
static inline void mul_mm_id_k4_scales(device const uint8_t * scales, short chunk, thread uchar2 & sc0, thread uchar2 & sc1) {
    device const uint32_t * sp = (device const uint32_t *) scales;
    const uint32_t w0 = sp[0];
    const uint32_t w1 = sp[1];
    if (chunk < 2) {
        const short sh = 16*chunk;
        sc0 = uchar2((w0 >> sh) & 63u,       (w1 >> sh) & 63u);
        sc1 = uchar2((w0 >> (sh + 8)) & 63u, (w1 >> (sh + 8)) & 63u);
    } else {
        const uint32_t w2 = sp[2];
        const short sh = 16*(chunk - 2);
        sc0 = uchar2(((w2 >> sh) & 0xFu) | (((w0 >> (sh + 6)) & 3u) << 4),
                     ((w2 >> (sh + 4)) & 0xFu) | (((w1 >> (sh + 6)) & 3u) << 4));
        sc1 = uchar2(((w2 >> (sh + 8)) & 0xFu) | (((w0 >> (sh + 14)) & 3u) << 4),
                     ((w2 >> (sh + 12)) & 0xFu) | (((w1 >> (sh + 14)) & 3u) << 4));
    }
}

// Specialized Q4_K: single 128-bit load reads both low (0..31) and high (32..63) nibbles
template<typename S0, short nl, void (*dequantize_func)(device const block_q4_K *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
struct mul_mm_id_dequant32<S0, block_q4_K, nl, dequantize_func, T0, T1> {
    using S0_4 = vec<S0, 4>;

    static inline void load(
            device const char * row_base,
            int loop_k,
            int ne00,
            short col,
            threadgroup const S0 * lut,
            thread S0_4 (&v0)[4],
            thread S0_4 (&v1)[4]) {
        (void) ne00; (void) lut;
        device const block_q4_K * xb = ((device const block_q4_K *) row_base) + (loop_k >> 8);
        const short chunk = (loop_k >> 6) & 3;

        uchar2 sc0, sc1;
        mul_mm_id_k4_scales(xb->scales, chunk, sc0, sc1);

        const float d   = (float) xb->d;
        const float min = (float) xb->dmin;
        const float dl0 = d   * sc0[0];
        const float ml0 = min * sc0[1];
        const float dl1 = d   * sc1[0];
        const float ml1 = min * sc1[1];

        const uint4 qs4 = *(device const packed_uint4 *)(xb->qs + 32*chunk + 16*col);
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            const uint32_t q = qs4[w];
            const float4 qlo = float4(q & 0xFu, (q >> 8) & 0xFu, (q >> 16) & 0xFu, (q >> 24) & 0xFu);
            const float4 qhi = float4((q >> 4) & 0xFu, (q >> 12) & 0xFu, (q >> 20) & 0xFu, (q >> 28) & 0xFu);
            v0[w] = S0_4(fma(qlo, dl0, -ml0));
            v1[w] = S0_4(fma(qhi, dl1, -ml1));
        }
    }

    static inline void store(short col, threadgroup S0 * sa_row, thread const S0_4 (&v0)[4], thread const S0_4 (&v1)[4]) {
        threadgroup S0_4 * dst0 = (threadgroup S0_4 *)(sa_row + 16*col);
        threadgroup S0_4 * dst1 = (threadgroup S0_4 *)(sa_row + 32 + 16*col);
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            dst0[w] = v0[w];
            dst1[w] = v1[w];
        }
    }
};

// Specialized Q5_K: 128-bit loads for qs and qh, branchless 5-bit extraction for low + high halves
template<typename S0, short nl, void (*dequantize_func)(device const block_q5_K *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
struct mul_mm_id_dequant32<S0, block_q5_K, nl, dequantize_func, T0, T1> {
    using S0_4 = vec<S0, 4>;

    static inline void load(
            device const char * row_base,
            int loop_k,
            int ne00,
            short col,
            threadgroup const S0 * lut,
            thread S0_4 (&v0)[4],
            thread S0_4 (&v1)[4]) {
        (void) ne00; (void) lut;
        device const block_q5_K * xb = ((device const block_q5_K *) row_base) + (loop_k >> 8);
        const short chunk = (loop_k >> 6) & 3;

        uchar2 sc0, sc1;
        mul_mm_id_k4_scales(xb->scales, chunk, sc0, sc1);

        const float d   = (float) xb->d;
        const float min = (float) xb->dmin;
        const float dl0 = d   * sc0[0];
        const float ml0 = min * sc0[1];
        const float dl1 = d   * sc1[0];
        const float ml1 = min * sc1[1];

        const uint4 qs4 = *(device const packed_uint4 *)(xb->qs + 32*chunk + 16*col);
        const uint4 qh4 = *(device const packed_uint4 *)(xb->qh + 16*col);
        const short sh0 = 2*chunk;
        const short sh1 = sh0 + 1;

        FOR_UNROLL (short w = 0; w < 4; ++w) {
            const uint32_t qs = qs4[w];
            const uint32_t qh = qh4[w];
            const uint32_t lo = (qs & 0x0F0F0F0Fu) | (((qh >> sh0) & 0x01010101u) << 4);
            const uint32_t hi = ((qs >> 4) & 0x0F0F0F0Fu) | (((qh >> sh1) & 0x01010101u) << 4);
            const float4 qlo = float4(lo & 0xFFu, (lo >> 8) & 0xFFu, (lo >> 16) & 0xFFu, lo >> 24);
            const float4 qhi = float4(hi & 0xFFu, (hi >> 8) & 0xFFu, (hi >> 16) & 0xFFu, hi >> 24);
            v0[w] = S0_4(fma(qlo, dl0, -ml0));
            v1[w] = S0_4(fma(qhi, dl1, -ml1));
        }
    }

    static inline void store(short col, threadgroup S0 * sa_row, thread const S0_4 (&v0)[4], thread const S0_4 (&v1)[4]) {
        threadgroup S0_4 * dst0 = (threadgroup S0_4 *)(sa_row + 16*col);
        threadgroup S0_4 * dst1 = (threadgroup S0_4 *)(sa_row + 32 + 16*col);
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            dst0[w] = v0[w];
            dst1[w] = v1[w];
        }
    }
};

// Specialized IQ4_XS: single load of 16 bytes covers full 32-weight sub-block with one shared scale
template<typename S0, short nl, void (*dequantize_func)(device const block_iq4_xs *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
struct mul_mm_id_dequant32<S0, block_iq4_xs, nl, dequantize_func, T0, T1> {
    using S0_4 = vec<S0, 4>;

    static inline void load(
            device const char * row_base,
            int loop_k,
            int ne00,
            short col,
            threadgroup const S0 * lut,
            thread S0_4 (&v0)[4],
            thread S0_4 (&v1)[4]) {
        (void) ne00; (void) lut;
        device const block_iq4_xs * xb = ((device const block_iq4_xs *) row_base) + (loop_k >> 8);
        const short ib32 = ((loop_k >> 5) & 6) + col;

        const int ls = ((xb->scales_l[ib32/2] >> 4*(ib32%2)) & 0xf) | (((xb->scales_h >> 2*ib32) & 3) << 4);
        const float d = (float) xb->d * (ls - 32);

        device const uint2 * qp = (device const uint2 *)(xb->qs + 16*ib32);
        const uint4 q4 = uint4(qp[0], qp[1]);

        FOR_UNROLL (short w = 0; w < 4; ++w) {
            const uint32_t q = q4[w];
            v0[w] = S0_4(float4(
                kvalues_iq4nl_f[ q        & 0xFu],
                kvalues_iq4nl_f[(q >>  8) & 0xFu],
                kvalues_iq4nl_f[(q >> 16) & 0xFu],
                kvalues_iq4nl_f[(q >> 24) & 0xFu]) * d);
            v1[w] = S0_4(float4(
                kvalues_iq4nl_f[(q >>  4) & 0xFu],
                kvalues_iq4nl_f[(q >> 12) & 0xFu],
                kvalues_iq4nl_f[(q >> 20) & 0xFu],
                kvalues_iq4nl_f[(q >> 28) & 0xFu]) * d);
        }
    }

    static inline void store(short col, threadgroup S0 * sa_row, thread const S0_4 (&v0)[4], thread const S0_4 (&v1)[4]) {
        threadgroup S0_4 * dst0 = (threadgroup S0_4 *)(sa_row + 32*col);
        threadgroup S0_4 * dst1 = (threadgroup S0_4 *)(sa_row + 32*col + 16);
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            dst0[w] = v0[w];
            dst1[w] = v1[w];
        }
    }
};

// Specialized Q6_K: vectorized 16-bit loads for 32-weight chunk (210-byte block is 2-byte aligned)
template<typename S0, short nl, void (*dequantize_func)(device const block_q6_K *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
struct mul_mm_id_dequant32<S0, block_q6_K, nl, dequantize_func, T0, T1> {
    using S0_4 = vec<S0, 4>;

    static inline void load(
            device const char * row_base,
            int loop_k,
            int ne00,
            short col,
            threadgroup const S0 * lut,
            thread S0_4 (&v0)[4],
            thread S0_4 (&v1)[4]) {
        (void) ne00; (void) lut;
        device const block_q6_K * xb = ((device const block_q6_K *) row_base) + (loop_k >> 8);
        const short chunk  = (loop_k >> 6) & 3;
        const short h      = chunk >> 1;
        const short hi_nib = chunk & 1;
        const short qidx   = 2*hi_nib + col;

        const float d_all = (float) xb->d;
        const float d0 = d_all * xb->scales[8*h + 2*qidx + 0];
        const float d1 = d_all * xb->scales[8*h + 2*qidx + 1];
        const float m0 = d0 * 32.0f;
        const float m1 = d1 * 32.0f;

        device const uint16_t * ql = (device const uint16_t *)(xb->ql + 64*h + 32*col);
        device const uint16_t * qh = (device const uint16_t *)(xb->qh + 32*h);

        const short sh_l = 4*hi_nib;
        const short sh_h = 2*qidx;

        FOR_UNROLL (short w = 0; w < 4; ++w) {
            const uint32_t ql0 = (uint32_t) ql[2*w] | ((uint32_t) ql[2*w + 1] << 16);
            const uint32_t qh0 = (uint32_t) qh[2*w] | ((uint32_t) qh[2*w + 1] << 16);
            const uint32_t q0  = ((ql0 >> sh_l) & 0x0F0F0F0Fu) | (((qh0 >> sh_h) & 0x03030303u) << 4);
            v0[w] = S0_4(fma(float4(q0 & 0xFFu, (q0 >> 8) & 0xFFu, (q0 >> 16) & 0xFFu, q0 >> 24), d0, -m0));
        }
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            const uint32_t ql1 = (uint32_t) ql[8 + 2*w] | ((uint32_t) ql[8 + 2*w + 1] << 16);
            const uint32_t qh1 = (uint32_t) qh[8 + 2*w] | ((uint32_t) qh[8 + 2*w + 1] << 16);
            const uint32_t q1  = ((ql1 >> sh_l) & 0x0F0F0F0Fu) | (((qh1 >> sh_h) & 0x03030303u) << 4);
            v1[w] = S0_4(fma(float4(q1 & 0xFFu, (q1 >> 8) & 0xFFu, (q1 >> 16) & 0xFFu, q1 >> 24), d1, -m1));
        }
    }

    static inline void store(short col, threadgroup S0 * sa_row, thread const S0_4 (&v0)[4], thread const S0_4 (&v1)[4]) {
        threadgroup S0_4 * dst0 = (threadgroup S0_4 *)(sa_row + 32*col);
        threadgroup S0_4 * dst1 = (threadgroup S0_4 *)(sa_row + 32*col + 16);
        FOR_UNROLL (short w = 0; w < 4; ++w) {
            dst0[w] = v0[w];
            dst1[w] = v1[w];
        }
    }
};

template<typename S0, typename S1, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread typename value_type_4x4<S0>::type &), typename T0, typename T1>
kernel void kernel_mul_mm_id_tensor(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using S0_4 = vec<S0, 4>;
    using S1_4 = vec<S1, 4>;
    using T1_4 = vec<T1, 4>;

    constexpr int NR0      = 64;
    constexpr int NR1      = 32;
    constexpr int NK       = 64;
    constexpr int NK_PAD   = 72; // +8 halfs = +16 bytes to avoid 32-bank shmem conflicts (9216 B -> 3 TGs/core)
    constexpr int SA_TILE  = NR0 * NK_PAD;
    constexpr int NL0      = 2;  // 2 threads per A row -> 32 weights/thread

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);

#if defined(GGML_METAL_HAS_BF16)
    constexpr bool use_lut = is_same<block_q, block_f8_e4m3>::value && (is_same<S0, half>::value || is_same<S0, bfloat>::value);
#else
    constexpr bool use_lut = is_same<S0, half>::value && is_same<block_q, block_f8_e4m3>::value;
#endif

    threadgroup S0 * lut = (threadgroup S0 *)(shmem + SA_TILE*sizeof(S0));
    if (use_lut) {
        for (int i = tiitg; i < 256; i += N_SIMDWIDTH*4) {
            lut[i] = (S0) f8_e4m3_to_fp32(i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    const short row_a = (short)(tiitg / NL0); // 0 .. 63
    const short col_a = (short)(tiitg % NL0); // 0 .. 1
    const short lr0   = row_a < nr0 ? row_a : nr0 - 1;

    const uint64_t offset0 = (uint64_t) im * args.nb02;
    device const char * row_base = src0 + (uint64_t)(r0 + lr0)*args.nb01 + offset0;

    // 2x2 simdgroup partition of (NR1=32 token rows) x (NR0=64 output cols):
    // each simdgroup computes a 16x32 tile directly with NAX matmul2d(16, 32, 16)
    const short sg_m = sgitg >> 1; // 0 or 1 -> token rows 0..15 / 16..31
    const short sg_n = sgitg & 1;  // 0 or 1 -> output cols 0..31 / 32..63
    const short sm   = sg_m * 16;
    const short sn   = sg_n * 32;

    const bool sg_active = (sg_m == 0) || (nr1 > 16);

    // BaseNAXFrag per-lane coordinates within a 16x16 fragment
    const short qid = tiisg >> 2;
    const short fm  = (qid & 4) | ((tiisg >> 1) & 3); // 0..7 -> rows fm and fm + 8
    const short fn  = ((qid & 2) | (tiisg & 1)) * 4;  // 0, 4, 8, 12 -> 4 contiguous cols

    const short tok0 = min((short)(sm + fm),     (short)(nr1 - 1));
    const short tok1 = min((short)(sm + fm + 8), (short)(nr1 - 1));
    const int   id0  = ids_i32[idb + tok0];
    const int   id1  = ids_i32[idb + tok1];

    device const T1 * y0 = (device const T1 *)(src1
        + (uint64_t)(id0 / args.ne20) * args.nb12
        + (uint64_t)((id0 % args.ne20) % args.ne11) * args.nb11
        + (uint64_t) fn * args.nb10);
    device const T1 * y1 = (device const T1 *)(src1
        + (uint64_t)(id1 / args.ne20) * args.nb12
        + (uint64_t)((id1 % args.ne20) % args.ne11) * args.nb11
        + (uint64_t) fn * args.nb10);

    constexpr auto nax_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<nax_desc, execution_simdgroup> gemm_op;

    auto ct_a = gemm_op.template get_left_input_cooperative_tensor<S1, S0, float>();
    auto ct_b = gemm_op.template get_right_input_cooperative_tensor<S1, S0, float>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>,
        remove_addrspace_t<decltype(ct_b)>,
        float>();

    FOR_UNROLL (short i = 0; i < 16; ++i) {
        ct_c[i] = 0.0f;
    }

    using dq32 = mul_mm_id_dequant32<S0, block_q, nl, dequantize_func, T0, T1>;

    threadgroup S0 * sa_row = sa + row_a * NK_PAD;
    threadgroup const S0 * ws = sa + (sn + fm)*NK_PAD + fn;

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        S0_4 va0[4], va1[4];
        dq32::load(row_base, loop_k, args.ne00, col_a, lut, va0, va1);

        if (loop_k > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        dq32::store(col_a, sa_row, va0, va1);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            device const T1 * yc0 = y0 + loop_k;
            device const T1 * yc1 = y1 + loop_k;

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                S1_4 a0, a1;
                if (FC_mul_mm_bc_inp) {
                    FOR_UNROLL (short c = 0; c < 4; ++c) {
                        const int kp = loop_k + 16*s + fn + c;
                        a0[c] = kp < args.ne00 ? (S1) yc0[16*s + c] : (S1) 0;
                        a1[c] = kp < args.ne00 ? (S1) yc1[16*s + c] : (S1) 0;
                    }
                } else {
                    a0 = S1_4(*(device const T1_4 *)(yc0 + 16*s));
                    a1 = S1_4(*(device const T1_4 *)(yc1 + 16*s));
                }

                threadgroup const S0 * p0 = ws + 16*s;
                threadgroup const S0 * p1 = p0 + 16*NK_PAD;

                const S0_4 b00 = *(threadgroup const S0_4 *)(p0);
                const S0_4 b01 = *(threadgroup const S0_4 *)(p0 + 8*NK_PAD);
                const S0_4 b10 = *(threadgroup const S0_4 *)(p1);
                const S0_4 b11 = *(threadgroup const S0_4 *)(p1 + 8*NK_PAD);

                FOR_UNROLL (short c = 0; c < 4; ++c) {
                    ct_a[c]      = a0[c];
                    ct_a[4 + c]  = a1[c];
                    ct_b[c]      = b00[c];
                    ct_b[4 + c]  = b01[c];
                    ct_b[8 + c]  = b10[c];
                    ct_b[12 + c] = b11[c];
                }

                gemm_op.run(ct_a, ct_b, ct_c);
            }
        }
    }

    // Epilogue: scatter directly from registers to dst (zero shmem, zero barriers!)
    if (!sg_active) {
        return;
    }

    const int c0 = r0 + sn + fn;
    const int c1 = c0 + 16;
    const bool aligned_dst = (args.ne0 & 3) == 0;

    if (sm + fm < nr1) {
        const short ide0 = id0 % args.ne20;
        const int   idt0 = id0 / args.ne20;
        device float * D0 = (device float *) dst + (uint64_t) ide0*args.ne0 + (uint64_t) idt0*args.ne1*args.ne0;

        if (aligned_dst && c0 + 4 <= args.ne0) {
            *(device float4 *)(D0 + c0) = float4(ct_c[0], ct_c[1], ct_c[2], ct_c[3]);
        } else {
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                if (c0 + c < args.ne0) { D0[c0 + c] = ct_c[c]; }
            }
        }
        if (aligned_dst && c1 + 4 <= args.ne0) {
            *(device float4 *)(D0 + c1) = float4(ct_c[8], ct_c[9], ct_c[10], ct_c[11]);
        } else {
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                if (c1 + c < args.ne0) { D0[c1 + c] = ct_c[8 + c]; }
            }
        }
    }

    if (sm + fm + 8 < nr1) {
        const short ide1 = id1 % args.ne20;
        const int   idt1 = id1 / args.ne20;
        device float * D1 = (device float *) dst + (uint64_t) ide1*args.ne0 + (uint64_t) idt1*args.ne1*args.ne0;

        if (aligned_dst && c0 + 4 <= args.ne0) {
            *(device float4 *)(D1 + c0) = float4(ct_c[4], ct_c[5], ct_c[6], ct_c[7]);
        } else {
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                if (c0 + c < args.ne0) { D1[c0 + c] = ct_c[4 + c]; }
            }
        }
        if (aligned_dst && c1 + 4 <= args.ne0) {
            *(device float4 *)(D1 + c1) = float4(ct_c[12], ct_c[13], ct_c[14], ct_c[15]);
        } else {
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                if (c1 + c < args.ne0) { D1[c1 + c] = ct_c[12 + c]; }
            }
        }
    }
}

// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_tensor<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_tensor_t;

template [[host_name("kernel_mul_mm_tensor_f32_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_tensor_f16_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_f32_f32_prec_bf16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif


#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_bf16_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
template [[host_name("kernel_mul_mm_tensor_bf16_bf16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, bfloat>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_bf16")]]kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif
template [[host_name("kernel_mul_mm_tensor_q1_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q2_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, float>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, float>;
template [[host_name("kernel_mul_mm_tensor_nvfp4_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, float>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f32")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f32")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f32")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_tensor_tq2_0_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
template [[host_name("kernel_mul_mm_tensor_tq1_0_f32")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, float>;

template [[host_name("kernel_mul_mm_tensor_f32_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, float4x4,      1,     dequantize_f32,     float, half>;
template [[host_name("kernel_mul_mm_tensor_f16_f16")]]     kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, half4x4,       1,     dequantize_f16,     half,  half>;
template [[host_name("kernel_mul_mm_tensor_q1_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q1_0,    8,     dequantize_q1_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q2_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_0,    4,     dequantize_q2_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_0,    2,     dequantize_q4_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_1,    2,     dequantize_q4_1,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_0,    2,     dequantize_q5_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_1_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_1,    2,     dequantize_q5_1,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q8_0_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0,    2,     dequantize_q8_0,    float, half>;
template [[host_name("kernel_mul_mm_tensor_f8_e4m3_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_f8_e4m3, 2,     dequantize_f8_e4m3, float, half>;
template [[host_name("kernel_mul_mm_tensor_mxfp4_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_mxfp4,   2,     dequantize_mxfp4,   float, half>;
template [[host_name("kernel_mul_mm_tensor_nvfp4_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_nvfp4,   4,     dequantize_nvfp4,   float, half>;
template [[host_name("kernel_mul_mm_tensor_q2_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q3_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q4_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q5_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_q6_K_f16")]]    kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_xxs_f16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_tensor_iq3_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq2_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq1_s_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq1_m_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_tensor_iq4_nl_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_tensor_iq4_xs_f16")]]  kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_tensor_tq2_0_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;
template [[host_name("kernel_mul_mm_tensor_tq1_0_f16")]]   kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, half>;

//
// direct matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_tensor_direct<half,   float>) mul_mm_tensor_direct_f16_f32_t;
typedef decltype(kernel_mul_mm_tensor_direct<half,   half>)  mul_mm_tensor_direct_f16_f16_t;

template [[host_name("kernel_mul_mm_tensor_direct_f16_f32")]] kernel mul_mm_tensor_direct_f16_f32_t kernel_mul_mm_tensor_direct<half,   float>;
template [[host_name("kernel_mul_mm_tensor_direct_f16_f16")]] kernel mul_mm_tensor_direct_f16_f16_t kernel_mul_mm_tensor_direct<half,   half>;

#if defined(GGML_METAL_HAS_BF16)
typedef decltype(kernel_mul_mm_tensor_direct<bfloat, float>)  mul_mm_tensor_direct_bf16_f32_t;
typedef decltype(kernel_mul_mm_tensor_direct<bfloat, bfloat>) mul_mm_tensor_direct_bf16_bf16_t;

template [[host_name("kernel_mul_mm_tensor_direct_bf16_f32")]] kernel mul_mm_tensor_direct_bf16_f32_t kernel_mul_mm_tensor_direct<bfloat, float>;
template [[host_name("kernel_mul_mm_tensor_direct_bf16_bf16")]] kernel mul_mm_tensor_direct_bf16_bf16_t kernel_mul_mm_tensor_direct<bfloat, bfloat>;
#endif

// 64x64 small-N tile variants for underfilled small-M / narrow-N grids
template [[host_name("kernel_mul_mm_tensor_64x64_f32_f32")]]           kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, float4x4,   1, dequantize_f32,  float, float, 64, 64, N_MM_TENSOR_NK, 4>;
template [[host_name("kernel_mul_mm_tensor_64x64_f16_f32")]]           kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, half4x4,    1, dequantize_f16,  half,  float, 64, 64, N_MM_TENSOR_NK, 4>;
template [[host_name("kernel_mul_mm_tensor_64x64_q8_0_f32")]]          kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q8_0, 2, dequantize_q8_0, float, float, 64, 64, N_MM_TENSOR_NK, 4>;
template [[host_name("kernel_mul_mm_tensor_64x64_q4_K_f32")]]          kernel mul_mm_tensor_t kernel_mul_mm_tensor<half, half, block_q4_K, QK_NL, dequantize_q4_K, float, float, 64, 64, N_MM_TENSOR_NK, 4>;
template [[host_name("kernel_mul_mm_tensor_direct_64x64_f16_f32")]]    kernel mul_mm_tensor_direct_f16_f32_t kernel_mul_mm_tensor_direct<half, float, 64, 64, 4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_tensor_64x64_f32_f32_prec_bf16")]] kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, float4x4,   1, dequantize_f32,  float,  float, 64, 64, N_MM_TENSOR_NK, 4>;
template [[host_name("kernel_mul_mm_tensor_64x64_bf16_f32")]]          kernel mul_mm_tensor_t kernel_mul_mm_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float, 64, 64, N_MM_TENSOR_NK, 4>;
template [[host_name("kernel_mul_mm_tensor_direct_64x64_bf16_f32")]]   kernel mul_mm_tensor_direct_bf16_f32_t kernel_mul_mm_tensor_direct<bfloat, float, 64, 64, 4>;
#endif

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id_tensor<half, half, float4x4, 1, dequantize_f32, float, float>) mul_mm_id_tensor_t;

template [[host_name("kernel_mul_mm_id_tensor_f32_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, float4x4, 1, dequantize_f32, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f32")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, half4x4,  1, dequantize_f16, half,  float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_bf16_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, bfloat4x4, 1, dequantize_bf16, bfloat, float>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q1_0, 8, dequantize_q1_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_0, 4, dequantize_q2_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_0, 2, dequantize_q4_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_1, 2, dequantize_q4_1, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_0, 2, dequantize_q5_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_1, 2, dequantize_q5_1, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q8_0, 2, dequantize_q8_0, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, float>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#else
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_mxfp4, 2, dequantize_mxfp4, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_nvfp4, 4, dequantize_nvfp4, float, float>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f32")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq1_0_f32")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, float>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f32_f32_prec_bf16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, float4x4, 1, dequantize_f32, float, float>;
#endif

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f16_f32_prec_bf16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, half4x4,       1,     dequantize_f16,     half,  float>;
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q1_0,    8,     dequantize_q1_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q2_0,    4,     dequantize_q2_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_0,    2,     dequantize_q4_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_1,    2,     dequantize_q4_1,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_0,    2,     dequantize_q5_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_1,    2,     dequantize_q5_1,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q8_0,    2,     dequantize_q8_0,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q2_K,    QK_NL, dequantize_q2_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q3_K,    QK_NL, dequantize_q3_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q4_K,    QK_NL, dequantize_q4_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q5_K,    QK_NL, dequantize_q5_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f32_prec_bf16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_q6_K,    QK_NL, dequantize_q6_K,    float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f32_prec_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq4_nl,  2,     dequantize_iq4_nl,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f32_prec_bf16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, float>;
template [[host_name("kernel_mul_mm_id_tensor_tq1_0_f32_prec_bf16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, bfloat, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, float>;
#endif

template [[host_name("kernel_mul_mm_id_tensor_f32_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, float4x4,   1, dequantize_f32,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_f16_f16")]]     kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, half4x4,    1, dequantize_f16,  half,  half>;
template [[host_name("kernel_mul_mm_id_tensor_q1_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q1_0, 8, dequantize_q1_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q2_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_0, 4, dequantize_q2_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_0, 2, dequantize_q4_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_1, 2, dequantize_q4_1, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_0, 2, dequantize_q5_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_1_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_1, 2, dequantize_q5_1, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q8_0_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q8_0, 2, dequantize_q8_0, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_f8_e4m3, 2, dequantize_f8_e4m3, float, half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#else
template [[host_name("kernel_mul_mm_id_tensor_mxfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_mxfp4, 2, dequantize_mxfp4, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_nvfp4_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_nvfp4, 4, dequantize_nvfp4, float, half>;
#endif
template [[host_name("kernel_mul_mm_id_tensor_q2_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q2_K,    QK_NL, dequantize_q2_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q3_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q3_K,    QK_NL, dequantize_q3_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q4_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q4_K,    QK_NL, dequantize_q4_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q5_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q5_K,    QK_NL, dequantize_q5_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_q6_K_f16")]]    kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_q6_K,    QK_NL, dequantize_q6_K,    float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_xxs_f16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq3_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq3_s,   QK_NL, dequantize_iq3_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq2_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq2_s,   QK_NL, dequantize_iq2_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_s_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_s,   QK_NL, dequantize_iq1_s,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq1_m_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq1_m,   QK_NL, dequantize_iq1_m,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_nl_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_nl,  2,     dequantize_iq4_nl,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_iq4_xs_f16")]]  kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float, half>;
template [[host_name("kernel_mul_mm_id_tensor_tq2_0_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq2_0,   QK_NL, dequantize_tq2_0,   float, half>;
template [[host_name("kernel_mul_mm_id_tensor_tq1_0_f16")]]   kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<half, half, block_tq1_0,   QK_NL, dequantize_tq1_0,   float, half>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_tensor_f8_e4m3_bf16")]] kernel mul_mm_id_tensor_t kernel_mul_mm_id_tensor<bfloat, bfloat, block_f8_e4m3, 2, dequantize_f8_e4m3, float, bfloat>;
#endif

#endif // GGML_METAL_HAS_TENSOR
