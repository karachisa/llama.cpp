#include "common.h"

constant bool FC_topk_moe_with_norm [[function_constant(FC_TOPK_MOE + 0)]];
constant int  FC_topk_moe_n_expert  [[function_constant(FC_TOPK_MOE + 1)]];
constant int  FC_topk_moe_top_k     [[function_constant(FC_TOPK_MOE + 2)]];
constant int  FC_topk_moe_gating    [[function_constant(FC_TOPK_MOE + 3)]];
constant bool FC_topk_moe_pbias     [[function_constant(FC_TOPK_MOE + 4)]];

constant int  FC_moe_reduce_n_expert_used [[function_constant(FC_MOE_REDUCE + 0)]];

// bitonic sort implementation following the CUDA kernels as reference
typedef void (argsort_t)(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_f32_i32(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    // bitonic sort
    const int col = tpitg[0];
    const int ib  = tgpig[0] / args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    // initialize indices
    shmem_i32[col] = i00 + col;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 2; k <= ntg.x; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= args.ne00 ||
                       (shmem_i32[ixj] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                } else {
                    if (shmem_i32[ixj] >= args.ne00 ||
                       (shmem_i32[col] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int64_t i0 = ib*args.top_k;

    // copy the result to dst without the padding
    if (i0 + col < args.ne0 && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;

        dst[col] = shmem_i32[col];
    }
}

template [[host_name("kernel_argsort_f32_i32_asc")]]  kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_f32_i32_desc")]] kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_DESC>;

typedef void (argsort_merge_t)(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_merge_f32_i32(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int im  = tgpig[0] / args.ne01;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    const int start = im * (2 * args.len);

    const int len0 = MIN(args.len, MAX(0, args.ne0 - (int)(start)));
    const int len1 = MIN(args.len, MAX(0, args.ne0 - (int)(start + args.len)));

    const int total = len0 + len1;

    device const int32_t * tmp0 = tmp + start
        + i01*args.ne0
        + i02*args.ne0*args.ne01
        + i03*args.ne0*args.ne01*args.ne02;

    device const int32_t * tmp1 = tmp0 + args.len;

    dst += start
        + i01*args.top_k
        + i02*args.top_k*args.ne01
        + i03*args.top_k*args.ne01*args.ne02;

    device const float * src0_row = (device const float *)(src0
        + args.nb01*i01
        + args.nb02*i02
        + args.nb03*i03);

    if (total == 0) {
        return;
    }

    const int chunk = (total + ntg.x - 1) / ntg.x;

    const int k0 = tpitg.x * chunk;
    const int k1 = MIN(MIN(k0 + chunk, total), args.top_k);

    if (k0 >= args.top_k) {
        return;
    }

    if (k0 >= total) {
        return;
    }

    int low  = k0 > len1 ? k0 - len1 : 0;
    int high = MIN(k0, len0);

    // binary-search partition (i, j) such that i + j = k
    while (low < high) {
        const int mid = (low + high) >> 1;

        const int32_t idx0 = tmp0[mid];
        const int32_t idx1 = tmp1[k0 - mid - 1];

        const float val0 = src0_row[idx0];
        const float val1 = src0_row[idx1];

        bool take_left;
        if (order == GGML_SORT_ORDER_ASC) {
            take_left = (val0 <= val1);
        } else {
            take_left = (val0 >= val1);
        }

        if (take_left) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int i = low;
    int j = k0 - i;

    // keep the merge fronts into registers
    int32_t idx0 = 0;
    float   val0 = 0.0f;
    if (i < len0) {
        idx0 = tmp0[i];
        val0 = src0_row[idx0];
    }

    int32_t idx1 = 0;
    float   val1 = 0.0f;
    if (j < len1) {
        idx1 = tmp1[j];
        val1 = src0_row[idx1];
    }

    for (int k = k0; k < k1; ++k) {
        int32_t out_idx;

        if (i >= len0) {
            while (k < k1) {
                dst[k++] = tmp1[j++];
            }
            break;
        } else if (j >= len1) {
            while (k < k1) {
                dst[k++] = tmp0[i++];
            }
            break;
        } else {
            bool take_left;

            if (order == GGML_SORT_ORDER_ASC) {
                take_left = (val0 <= val1);
            } else {
                take_left = (val0 >= val1);
            }

            if (take_left) {
                out_idx = idx0;
                ++i;
                if (i < len0) {
                    idx0 = tmp0[i];
                    val0 = src0_row[idx0];
                }
            } else {
                out_idx = idx1;
                ++j;
                if (j < len1) {
                    idx1 = tmp1[j];
                    val1 = src0_row[idx1];
                }
            }
        }

        dst[k] = out_idx;
    }
}

template [[host_name("kernel_argsort_merge_f32_i32_asc")]]  kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_merge_f32_i32_desc")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_DESC>;

static inline uint ggml_top_k_f2ui(float x) {
    uint y = as_type<uint>(x);
    if ((y & 0x80000000u) != 0u) {
        y ^= 0xFFFFFFFFu; // negative floats: flip all bits
    } else {
        y |= 0x80000000u; // positive floats: set the sign bit
    }
    return y;
}

// 2-stage multi-TG argmax for large-vocab TOP_K(k=1), matching ggml_top_k_f2ui ordering
// and lowest-column tie-breaking identically to kernel_top_k_f32_i32's single-TG path.
kernel void kernel_top_k_f32_i32_argmax_part(
        constant ggml_metal_kargs_top_k_argmax & args,
        device const char * src0,
        device   uint32_t * tmp,
        threadgroup  uint * sh_key [[threadgroup(0)]],
        threadgroup  uint * sh_idx [[threadgroup(1)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort    nsg[[simdgroups_per_threadgroup]]) {
    const uint part    = tgpig.x;
    const uint i01     = tgpig.y;
    const uint i02     = tgpig.z % (uint) args.ne02;
    const uint i03     = tgpig.z / (uint) args.ne02;
    const uint ncols   = (uint) args.ne00;
    const uint n_parts = (uint) args.n_parts;

    const uint64_t row = (uint64_t) i01 + (uint64_t) args.ne01 * ((uint64_t) i02 + (uint64_t) args.ne02 * (uint64_t) i03);
    device const float * src0_row = (device const float *) (
        src0 + (uint64_t) i01 * args.nb01 + (uint64_t) i02 * args.nb02 + (uint64_t) i03 * args.nb03);

    const uint tid   = tpitg.x;
    const uint ntg_x = ntg.x;
    const uint lane  = tiisg;
    const uint wg    = sgitg;
    const uint nw    = nsg;

    const bool aligned      = (((uintptr_t) src0_row) & 15u) == 0u;
    const uint64_t vec_cols = aligned ? ((uint64_t) ncols >> 2u) : 0ull;
    const uint64_t stride   = (uint64_t) n_parts * (uint64_t) ntg_x;
    const uint64_t gtid     = (uint64_t) part * (uint64_t) ntg_x + (uint64_t) tid;

    uint best_key = 0u;
    uint best_idx = 0xFFFFFFFFu;
    if (aligned) {
        device const float4 * vsrc = (device const float4 *) src0_row;
        for (uint64_t vi = gtid; vi < vec_cols; vi += stride) {
            const float4 v = vsrc[vi];
            const uint base = (uint) (vi << 2u);
            const uint k0 = ggml_top_k_f2ui(v.x);
            const uint k1 = ggml_top_k_f2ui(v.y);
            const uint k2 = ggml_top_k_f2ui(v.z);
            const uint k3 = ggml_top_k_f2ui(v.w);
            uint lk = k0;
            uint li = base;
            if (k1 > lk) { lk = k1; li = base + 1u; }
            if (k2 > lk) { lk = k2; li = base + 2u; }
            if (k3 > lk) { lk = k3; li = base + 3u; }
            if (best_idx == 0xFFFFFFFFu || lk > best_key) {
                best_key = lk;
                best_idx = li;
            }
        }
    }
    for (uint64_t i = (vec_cols << 2u) + gtid; i < (uint64_t) ncols; i += stride) {
        const uint key = ggml_top_k_f2ui(src0_row[i]);
        if (best_idx == 0xFFFFFFFFu || key > best_key) {
            best_key = key;
            best_idx = (uint) i;
        }
    }

    const uint wmax = simd_max(best_key);
    const uint widx = simd_min(best_key == wmax ? best_idx : 0xFFFFFFFFu);
    if (lane == 0u) {
        sh_key[wg] = wmax;
        sh_idx[wg] = widx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint gk = 0u;
        uint gi = 0xFFFFFFFFu;
        for (uint w = 0u; w < nw; ++w) {
            const uint wk = sh_key[w];
            const uint wi = sh_idx[w];
            if (wi != 0xFFFFFFFFu && (gi == 0xFFFFFFFFu || wk > gk || (wk == gk && wi < gi))) {
                gk = wk;
                gi = wi;
            }
        }
        const uint64_t out_off = (row * (uint64_t) n_parts + (uint64_t) part) * 2ull;
        tmp[out_off + 0ull] = gk;
        tmp[out_off + 1ull] = gi;
    }
}

kernel void kernel_top_k_f32_i32_argmax_final(
        constant ggml_metal_kargs_top_k_argmax & args,
        device const uint32_t * tmp,
        device        int32_t * dst,
        threadgroup      uint * sh_key [[threadgroup(0)]],
        threadgroup      uint * sh_idx [[threadgroup(1)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort    nsg[[simdgroups_per_threadgroup]]) {
    const uint64_t row = (uint64_t) tgpig.x;
    const uint n_parts = (uint) args.n_parts;
    device const uint32_t * row_tmp = tmp + row * (uint64_t) n_parts * 2ull;

    const uint tid   = tpitg.x;
    const uint ntg_x = ntg.x;
    const uint lane  = tiisg;
    const uint wg    = sgitg;
    const uint nw    = nsg;

    uint best_key = 0u;
    uint best_idx = 0xFFFFFFFFu;
    for (uint i = tid; i < n_parts; i += ntg_x) {
        const uint pk = row_tmp[(uint64_t) i * 2ull + 0ull];
        const uint pi = row_tmp[(uint64_t) i * 2ull + 1ull];
        if (pi != 0xFFFFFFFFu && (best_idx == 0xFFFFFFFFu || pk > best_key || (pk == best_key && pi < best_idx))) {
            best_key = pk;
            best_idx = pi;
        }
    }

    const uint wmax = simd_max(best_key);
    const uint widx = simd_min(best_key == wmax ? best_idx : 0xFFFFFFFFu);
    if (lane == 0u) {
        sh_key[wg] = wmax;
        sh_idx[wg] = widx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint gk = 0u;
        uint gi = 0xFFFFFFFFu;
        for (uint w = 0u; w < nw; ++w) {
            const uint wk = sh_key[w];
            const uint wi = sh_idx[w];
            if (wi != 0xFFFFFFFFu && (gi == 0xFFFFFFFFu || wk > gk || (wk == gk && wi < gi))) {
                gk = wk;
                gi = wi;
            }
        }
        dst[row] = (int32_t) gi;
    }
}

kernel void kernel_top_k_f32_i32(
        constant   ggml_metal_kargs_top_k & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup atomic_uint * histo     [[threadgroup(0)]],
        threadgroup        uint * sh_bucket [[threadgroup(1)]],
        threadgroup        uint * sh_above  [[threadgroup(2)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    constexpr uint N_SHARDS   = OP_TOP_K_RADIX_N_SHARDS;
    constexpr uint N_BINS     = 256u;
    constexpr uint HIST_WORDS = N_SHARDS * N_BINS;

    const uint ncols = args.ne00;
    const uint top_k = args.top_k;
    const uint i01   = tgpig[0];
    const uint i02   = tgpig[1];
    const uint i03   = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    device int32_t * dst_row = dst + top_k*(i01 + args.ne01*i02 + args.ne01*args.ne02*i03);

    const uint tid   = tpitg.x;
    const uint ntg_x = ntg.x;
    const uint lane  = tid & 31u;
    const uint wg    = tid >> 5u;
    const uint nw    = ntg_x >> 5u;

    if (top_k == 0u || ncols == 0u) {
        return;
    }

    if (top_k >= ncols) {
        for (uint i = tid; i < ncols; i += ntg_x) {
            dst_row[i] = (int32_t) i;
        }
        return;
    }

    // single-pass exact argmax matching ggml_top_k_f2ui ordering and lowest-column tie-breaking
    if (top_k == 1u) {
        uint best_key = 0u;
        uint best_idx = 0xFFFFFFFFu;
        for (uint i = tid; i < ncols; i += ntg_x) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if (best_idx == 0xFFFFFFFFu || key > best_key) {
                best_key = key;
                best_idx = i;
            }
        }
        const uint wmax = simd_max(best_key);
        const uint widx = simd_min(best_key == wmax ? best_idx : 0xFFFFFFFFu);
        if (lane == 0u) {
            atomic_store_explicit(&histo[wg],       wmax, memory_order_relaxed);
            atomic_store_explicit(&histo[32u + wg], widx, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint gk = atomic_load_explicit(&histo[0],   memory_order_relaxed);
            uint gi = atomic_load_explicit(&histo[32u], memory_order_relaxed);
            for (uint w = 1u; w < nw; ++w) {
                const uint wk = atomic_load_explicit(&histo[w],       memory_order_relaxed);
                const uint wi = atomic_load_explicit(&histo[32u + w], memory_order_relaxed);
                if (wk > gk || (wk == gk && wi < gi)) {
                    gk = wk;
                    gi = wi;
                }
            }
            dst_row[0] = (int32_t) gi;
        }
        return;
    }

    // Sharded histograms reduce threadgroup atomic contention on sparse/clustered rows.
    // Extra slots [HIST_WORDS .. HIST_WORDS + 4] hold exact-value counts (+0.0, -inf, -0.0)
    // and row min/max keys during pass 0 for exact early exits without inner-loop atomics.
    threadgroup atomic_uint * my_hist = histo + ((wg & (N_SHARDS - 1u)) * N_BINS);
    threadgroup atomic_uint * extra   = histo + HIST_WORDS;

    const bool aligned    = (((uintptr_t) src0_row) & 15u) == 0u;
    const uint ncols4     = aligned ? (ncols >> 2u) : 0u;
    const uint tail_start = ncols4 << 2u;

    uint prefix   = 0u;     // fixed high bits of the threshold key
    uint key_mask = 0xFFFFFFFFu;
    uint desired  = top_k;  // count still needed from the candidate range

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < HIST_WORDS; i += ntg_x) {
            atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
        }
        if (shift == 24 && tid < 5u) {
            const uint init_val = (tid == 3u) ? 0xFFFFFFFFu : 0u; // slot 3 = row min key
            atomic_store_explicit(&extra[tid], init_val, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_mask   = (shift + 8 >= 32) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
        const uint prefix_hi = prefix & hi_mask;

        uint exact_p0 = 0u;
        uint exact_mi = 0u;
        uint exact_n0 = 0u;
        uint t_min    = 0xFFFFFFFFu;
        uint t_max    = 0u;

        if (aligned) {
            for (uint i4 = tid; i4 < ncols4; i4 += ntg_x) {
                const float4 v = ((device const float4 *) src0_row)[i4];
                const uint kk[4] = {
                    ggml_top_k_f2ui(v.x),
                    ggml_top_k_f2ui(v.y),
                    ggml_top_k_f2ui(v.z),
                    ggml_top_k_f2ui(v.w),
                };
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    const uint key = kk[j];
                    if (shift == 24) {
                        t_min = min(t_min, key);
                        t_max = max(t_max, key);
                        if (key == 0x80000000u) { ++exact_p0; continue; } // +0.0f
                        if (key == 0x007FFFFFu) { ++exact_mi; continue; } // -inf
                        if (key == 0x7FFFFFFFu) { ++exact_n0; }           // -0.0f
                    }
                    if ((key & hi_mask) == prefix_hi) {
                        atomic_fetch_add_explicit(&my_hist[(key >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
        }
        for (uint i = (aligned ? tail_start : 0u) + tid; i < ncols; i += ntg_x) {
            const uint key = ggml_top_k_f2ui(src0_row[i]);
            if (shift == 24) {
                t_min = min(t_min, key);
                t_max = max(t_max, key);
                if (key == 0x80000000u) { ++exact_p0; continue; }
                if (key == 0x007FFFFFu) { ++exact_mi; continue; }
                if (key == 0x7FFFFFFFu) { ++exact_n0; }
            }
            if ((key & hi_mask) == prefix_hi) {
                atomic_fetch_add_explicit(&my_hist[(key >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }

        if (shift == 24) {
            const uint wp0  = simd_sum(exact_p0);
            const uint wmi  = simd_sum(exact_mi);
            const uint wn0  = simd_sum(exact_n0);
            const uint wmin = simd_min(t_min);
            const uint wmax = simd_max(t_max);
            if (lane == 0u) {
                if (wp0 != 0u) {
                    atomic_fetch_add_explicit(&my_hist[0x80u], wp0, memory_order_relaxed);
                    atomic_fetch_add_explicit(&extra[0],       wp0, memory_order_relaxed);
                }
                if (wmi != 0u) {
                    atomic_fetch_add_explicit(&my_hist[0x00u], wmi, memory_order_relaxed);
                    atomic_fetch_add_explicit(&extra[1],       wmi, memory_order_relaxed);
                }
                if (wn0 != 0u) {
                    atomic_fetch_add_explicit(&extra[2], wn0, memory_order_relaxed);
                }
                atomic_fetch_min_explicit(&extra[3], wmin, memory_order_relaxed);
                atomic_fetch_max_explicit(&extra[4], wmax, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Check for an all-equal row before running the prefix scan.
        if (shift == 24) {
            const uint row_min = atomic_load_explicit(&extra[3], memory_order_relaxed);
            const uint row_max = atomic_load_explicit(&extra[4], memory_order_relaxed);
            if (row_min == row_max) {
                for (uint i = tid; i < top_k; i += ntg_x) {
                    dst_row[i] = (int32_t) i;
                }
                return;
            }
        }

        // Top-down scan across the reduced sharded histogram: each lane of the first
        // simdgroup sums 8 bins, the lane whose range reaches desired picks the bucket.
        if (tid < 32u) {
            const uint top = 255u - 8u*tid;

            uint c[8];
            uint sum = 0u;
            for (uint j = 0u; j < 8u; ++j) {
                uint v = 0u;
                FOR_UNROLL (uint s = 0u; s < N_SHARDS; ++s) {
                    v += atomic_load_explicit(&histo[s * N_BINS + (top - j)], memory_order_relaxed);
                }
                c[j] = v;
                sum += v;
            }
            uint acc = simd_prefix_exclusive_sum(sum);

            const simd_vote::vote_t hit = simd_vote::vote_t(simd_ballot(acc + sum >= desired));
            if (tid == (uint) ctz(hit)) {
                uint b = top;
                for (uint j = 0u; j < 8u; ++j) {
                    if (acc + c[j] >= desired) {
                        b = top - j;
                        break;
                    }
                    acc += c[j];
                }
                *sh_bucket = b;
                *sh_above  = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint b_sel = *sh_bucket;
        uint bcnt = 0u;
        FOR_UNROLL (uint s = 0u; s < N_SHARDS; ++s) {
            bcnt += atomic_load_explicit(&histo[s * N_BINS + b_sel], memory_order_relaxed);
        }

        prefix  |= b_sel << uint(shift);
        desired -= *sh_above;
        key_mask = hi_mask | (0xFFu << uint(shift));

        // Exact early exit when every element in the selected bucket is identical (+0.0, -inf, -0.0).
        if (shift == 24) {
            if (b_sel == 0x80u && atomic_load_explicit(&extra[0], memory_order_relaxed) == bcnt) {
                prefix   = 0x80000000u;
                key_mask = 0xFFFFFFFFu;
                break;
            }
            if (b_sel == 0x00u && atomic_load_explicit(&extra[1], memory_order_relaxed) == bcnt) {
                prefix   = 0x007FFFFFu;
                key_mask = 0xFFFFFFFFu;
                break;
            }
            if (b_sel == 0x7Fu && atomic_load_explicit(&extra[2], memory_order_relaxed) == bcnt) {
                prefix   = 0x7FFFFFFFu;
                key_mask = 0xFFFFFFFFu;
                break;
            }
        }
        // Exact early exit when the selected bucket has 1 element or fits exactly in remaining slots.
        if (shift > 0 && (bcnt == 1u || bcnt == desired)) {
            break;
        }

        if (shift > 0) {
            // ensure every thread has consumed sh_bucket/sh_above/histo before the next pass
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Ensure every SIMD group has finished reading histo[]/extra[] (including on early break)
    // before any warp overwrites histo[] with per-warp compaction totals below.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // deterministic compaction: rank the kept elements by column order, so the
    // result does not depend on the thread scheduling
    const uint threshold = prefix;

    // each warp scans a contiguous chunk of the row (aligned to float4 when possible),
    // and lanes interleave within the chunk with stride 32 to keep accesses coalesced
    const uint chunk4 = (ncols4 + nw - 1u) / nw;
    const uint wlo4   = wg * chunk4;
    const uint whi4   = MIN(wlo4 + chunk4, ncols4);
    const uint wlo    = wg * ((ncols + nw - 1u) / nw);
    const uint whi    = MIN(wlo + ((ncols + nw - 1u) / nw), ncols);

    uint ca = 0u; // elements above the threshold in this lane's substream
    uint ct = 0u; // elements tied with the threshold in this lane's substream
    if (aligned) {
        for (uint i4 = wlo4 + lane; i4 < whi4; i4 += 32u) {
            const float4 v = ((device const float4 *) src0_row)[i4];
            const uint k0 = ggml_top_k_f2ui(v.x) & key_mask;
            const uint k1 = ggml_top_k_f2ui(v.y) & key_mask;
            const uint k2 = ggml_top_k_f2ui(v.z) & key_mask;
            const uint k3 = ggml_top_k_f2ui(v.w) & key_mask;
            ca += (uint) (k0 >  threshold) + (uint) (k1 >  threshold) + (uint) (k2 >  threshold) + (uint) (k3 >  threshold);
            ct += (uint) (k0 == threshold) + (uint) (k1 == threshold) + (uint) (k2 == threshold) + (uint) (k3 == threshold);
        }
        if (wg == nw - 1u) {
            for (uint i = tail_start + lane; i < ncols; i += 32u) {
                const uint key = ggml_top_k_f2ui(src0_row[i]) & key_mask;
                ca += (key >  threshold) ? 1u : 0u;
                ct += (key == threshold) ? 1u : 0u;
            }
        }
    } else {
        for (uint i = wlo + lane; i < whi; i += 32u) {
            const uint key = ggml_top_k_f2ui(src0_row[i]) & key_mask;
            ca += (key >  threshold) ? 1u : 0u;
            ct += (key == threshold) ? 1u : 0u;
        }
    }

    // per-warp totals into the now unused histogram, so that the first warp can
    // compute the exclusive base of each warp with a scan across its lanes
    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0u) {
        atomic_store_explicit(&histo[wg],       wca, memory_order_relaxed);
        atomic_store_explicit(&histo[32u + wg], wct, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        const bool valid = tid < nw;
        const uint sa = valid ? atomic_load_explicit(&histo[tid],       memory_order_relaxed) : 0u;
        const uint st = valid ? atomic_load_explicit(&histo[32u + tid], memory_order_relaxed) : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (valid) {
            atomic_store_explicit(&histo[tid],       ea, memory_order_relaxed);
            atomic_store_explicit(&histo[32u + tid], et, memory_order_relaxed);
        }
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tid == 0u) {
            *sh_bucket = ta; // total above the threshold
            *sh_above  = tt; // total tied with the threshold
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint above_total = *sh_bucket;
    const uint tie_total   = *sh_above;
    const uint base_wa = atomic_load_explicit(&histo[wg], memory_order_relaxed);
    const uint base_wt = above_total + atomic_load_explicit(&histo[32u + wg], memory_order_relaxed);

    const uint excl_a = simd_prefix_exclusive_sum(ca);
    const uint excl_t = simd_prefix_exclusive_sum(ct);

    // Single merged compaction pass for both exact-fit and overflow-tie cases.
    // For overflow ties, each lane owns 4 consecutive columns [4*i4 .. 4*i4+3], so a single
    // cross-lane exclusive scan of per-lane tie count ranks ties in strict column order.
    const bool exact_ties = (tie_total <= top_k - above_total);
    if (aligned) {
        if (exact_ties) {
            uint na = 0u;
            uint nt = 0u;
            for (uint i4 = wlo4 + lane; i4 < whi4; i4 += 32u) {
                const float4 v = ((device const float4 *) src0_row)[i4];
                const uint4 kk = uint4(
                    ggml_top_k_f2ui(v.x),
                    ggml_top_k_f2ui(v.y),
                    ggml_top_k_f2ui(v.z),
                    ggml_top_k_f2ui(v.w)) & key_mask;
                const uint base_i = i4 << 2u;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    if (kk[j] > threshold) {
                        dst_row[base_wa + excl_a + na] = (int32_t) (base_i + (uint) j);
                        ++na;
                    } else if (kk[j] == threshold) {
                        dst_row[base_wt + excl_t + nt] = (int32_t) (base_i + (uint) j);
                        ++nt;
                    }
                }
            }
            if (wg == nw - 1u) {
                for (uint i = tail_start + lane; i < ncols; i += 32u) {
                    const uint key = ggml_top_k_f2ui(src0_row[i]) & key_mask;
                    if (key > threshold) {
                        dst_row[base_wa + excl_a + na] = (int32_t) i;
                        ++na;
                    } else if (key == threshold) {
                        dst_row[base_wt + excl_t + nt] = (int32_t) i;
                        ++nt;
                    }
                }
            }
        } else {
            const uint nstep4 = (whi4 > wlo4) ? ((whi4 - wlo4 + 31u) >> 5u) : 0u;
            const bool need_ties = (base_wt < top_k);
            uint na = 0u;
            uint tt = 0u;
            for (uint s = 0u; s < nstep4; ++s) {
                const uint   i4  = wlo4 + 32u*s + lane;
                const bool   ok4 = i4 < whi4;
                const float4 v   = ok4 ? ((device const float4 *) src0_row)[i4] : float4(0.0f);
                const uint4  kk  = uint4(
                    ggml_top_k_f2ui(v.x),
                    ggml_top_k_f2ui(v.y),
                    ggml_top_k_f2ui(v.z),
                    ggml_top_k_f2ui(v.w)) & key_mask;
                const uint base_i = i4 << 2u;
                if (ok4) {
                    FOR_UNROLL (short j = 0; j < 4; ++j) {
                        if (kk[j] > threshold) {
                            dst_row[base_wa + excl_a + na] = (int32_t) (base_i + (uint) j);
                            ++na;
                        }
                    }
                }
                if (need_ties) {
                    const bool t0 = ok4 && (kk.x == threshold);
                    const bool t1 = ok4 && (kk.y == threshold);
                    const bool t2 = ok4 && (kk.z == threshold);
                    const bool t3 = ok4 && (kk.w == threshold);
                    const uint my_tc = (uint) t0 + (uint) t1 + (uint) t2 + (uint) t3;
                    if (simd_any(my_tc != 0u)) {
                        uint pos = base_wt + tt + simd_prefix_exclusive_sum(my_tc);
                        if (t0 && pos < top_k) { dst_row[pos] = (int32_t) (base_i + 0u); }
                        if (t0) { ++pos; }
                        if (t1 && pos < top_k) { dst_row[pos] = (int32_t) (base_i + 1u); }
                        if (t1) { ++pos; }
                        if (t2 && pos < top_k) { dst_row[pos] = (int32_t) (base_i + 2u); }
                        if (t2) { ++pos; }
                        if (t3 && pos < top_k) { dst_row[pos] = (int32_t) (base_i + 3u); }
                        tt += simd_sum(my_tc);
                    }
                }
            }
            if (wg == nw - 1u) {
                for (uint i = tail_start + lane; i < ncols; i += 32u) {
                    const uint key = ggml_top_k_f2ui(src0_row[i]) & key_mask;
                    if (key > threshold) {
                        dst_row[base_wa + excl_a + na] = (int32_t) i;
                        ++na;
                    }
                }
                if (need_ties && base_wt + tt < top_k) {
                    const uint i = tail_start + lane;
                    const bool t = (i < ncols) && ((ggml_top_k_f2ui(src0_row[i]) & key_mask) == threshold);
                    const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint) t);
                    if (t && pos < top_k) {
                        dst_row[pos] = (int32_t) i;
                    }
                }
            }
        }
    } else {
        const uint wlen  = wlo < whi ? whi - wlo : 0u;
        const uint nstep = (wlen + 31u) >> 5u;
        if (exact_ties) {
            uint na = 0u;
            uint nt = 0u;
            for (uint i = wlo + lane; i < whi; i += 32u) {
                const uint key = ggml_top_k_f2ui(src0_row[i]) & key_mask;
                if (key > threshold) {
                    dst_row[base_wa + excl_a + na] = (int32_t) i;
                    ++na;
                } else if (key == threshold) {
                    dst_row[base_wt + excl_t + nt] = (int32_t) i;
                    ++nt;
                }
            }
        } else {
            const bool need_ties = (base_wt < top_k);
            uint na = 0u;
            uint tt = 0u;
            for (uint s = 0u; s < nstep; ++s) {
                const uint i   = wlo + 32u*s + lane;
                const bool ok  = i < whi;
                const uint key = ok ? (ggml_top_k_f2ui(src0_row[i]) & key_mask) : 0u;
                if (ok && key > threshold) {
                    dst_row[base_wa + excl_a + na] = (int32_t) i;
                    ++na;
                }
                if (need_ties) {
                    const bool t = ok && (key == threshold);
                    if (simd_any(t)) {
                        const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint) t);
                        if (t && pos < top_k) {
                            dst_row[pos] = (int32_t) i;
                        }
                        tt += simd_sum((uint) t);
                    }
                }
            }
        }
    }
}

// fused SOFT_MAX or sqrt(softplus) + top-k + GET_ROWS (+ optional norm/scale) for MoE routing.
// One SIMDgroup handles one token row; n_expert is limited to 1024 by the host.
kernel void kernel_topk_moe_f32(
        constant   ggml_metal_kargs_topk_moe & args,
        device const char * src0,
        device       float * weights,
        device      int32_t * ids,
        device const float * probs_bias,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int row = (int) tgpig.x;
    if (row >= args.ne01) {
        return;
    }

    const int n_expert   = FC_topk_moe_n_expert;
    const int top_k      = FC_topk_moe_top_k;
    const int lane       = (int) tiisg;
    const int n_per_lane = (n_expert + 31) / 32;

    device const float * logits_row = (device const float *) (src0 + row * args.nb01);
    device       float * weights_row = weights + row * top_k;
    device      int32_t * ids_row   = ids + row * (args.nb1_ids / sizeof(int32_t));

    float wt[32];
    float output_weights[32];
    FOR_UNROLL (int i = 0; i < 32; ++i) {
        wt[i]            = -INFINITY;
        output_weights[i] = 0.0f;
    }

    for (int i = lane; i < n_expert; i += 32) {
        const float v = logits_row[i];
        wt[i / 32] = isnan(v) ? -FLT_MAX : v;
    }

    if (FC_topk_moe_gating == 1) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const float v = wt[i];
            wt[i] = sqrt(v > 20.0f ? v : log(1.0f + exp(v)));
        }
    } else if (FC_topk_moe_gating == 2) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = 1.0f / (1.0f + exp(-wt[i]));
        }
    } else {
        // softmax over the expert logits
        float max_val = -INFINITY;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            max_val = max(max_val, wt[i]);
        }
        max_val = simd_max(max_val);

        float sum_val = 0.0f;
        if (max_val == INFINITY) {
            FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
                wt[i] = (wt[i] == INFINITY) ? 1.0f : 0.0f;
                sum_val += wt[i];
            }
        } else if (max_val == -INFINITY) {
            FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
                wt[i] = 0.0f;
            }
        } else {
            FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
                wt[i] = exp(wt[i] - max_val);
                sum_val += wt[i];
            }
        }
        sum_val = simd_sum(sum_val);

        const float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] *= inv_sum;
        }
    }

    // the ranking keys add the selection bias, the output weights stay unbiased
    float sel[32];
    if (FC_topk_moe_pbias) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int expert = lane + i * 32;
            sel[i] = expert < n_expert ? wt[i] + probs_bias[expert] : -INFINITY;
        }
    }

    float wt_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_val  = -INFINITY;
        float best_key  = -INFINITY;
        int   best_expert = -1;

        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int   expert = lane + i * 32;
            const float key    = FC_topk_moe_pbias ? sel[i] : wt[i];
            if (expert < n_expert && (key > best_key || (key == best_key && expert < best_expert))) {
                best_val    = wt[i];
                best_key    = key;
                best_expert = expert;
            }
        }

        FOR_UNROLL (int mask = 16; mask > 0; mask >>= 1) {
            const float val    = simd_shuffle_xor(best_val, mask);
            const float key    = simd_shuffle_xor(best_key, mask);
            const int   expert = simd_shuffle_xor(best_expert, mask);
            if (key > best_key || (key == best_key && expert < best_expert)) {
                best_val    = val;
                best_key    = key;
                best_expert = expert;
            }
        }

        if ((best_expert & 31) == lane) {
            wt[best_expert / 32] = -INFINITY;
            if (FC_topk_moe_pbias) {
                sel[best_expert / 32] = -INFINITY;
            }
        }

        if ((k & 31) == lane) {
            output_weights[k / 32] = best_val;
        }

        if ((best_expert & 31) == lane) {
            ids_row[k] = best_expert;
            if (FC_topk_moe_with_norm) {
                wt_sum += best_val;
            }
        }
    }

    if (FC_topk_moe_with_norm) {
        wt_sum = simd_sum(wt_sum);
        wt_sum = max(wt_sum, args.clamp) + args.bias;
        const float inv = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            output_weights[i] *= inv;
        }
    }

    FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
        const int idx = i * 32 + lane;
        if (idx < top_k) {
            weights_row[idx] = output_weights[i] * args.scale;
        }
    }
}

inline void topk_moe_cas_desc(thread float & va, thread int & ia, thread float & vb, thread int & ib) {
    if (vb > va || (vb == va && ib < ia)) {
        const float tv = va; va = vb; vb = tv;
        const int   ti = ia; ia = ib; ib = ti;
    }
}

inline void topk_moe_sort8_desc(
        thread float & v0, thread int & i0, thread float & v1, thread int & i1,
        thread float & v2, thread int & i2, thread float & v3, thread int & i3,
        thread float & v4, thread int & i4, thread float & v5, thread int & i5,
        thread float & v6, thread int & i6, thread float & v7, thread int & i7) {
    // 19-op Knuth optimal 8-element sorting network with exact smaller-ID tie-breaking
    topk_moe_cas_desc(v0, i0, v1, i1);
    topk_moe_cas_desc(v2, i2, v3, i3);
    topk_moe_cas_desc(v4, i4, v5, i5);
    topk_moe_cas_desc(v6, i6, v7, i7);
    topk_moe_cas_desc(v0, i0, v2, i2);
    topk_moe_cas_desc(v1, i1, v3, i3);
    topk_moe_cas_desc(v4, i4, v6, i6);
    topk_moe_cas_desc(v5, i5, v7, i7);
    topk_moe_cas_desc(v1, i1, v2, i2);
    topk_moe_cas_desc(v5, i5, v6, i6);
    topk_moe_cas_desc(v0, i0, v4, i4);
    topk_moe_cas_desc(v1, i1, v5, i5);
    topk_moe_cas_desc(v2, i2, v6, i6);
    topk_moe_cas_desc(v3, i3, v7, i7);
    topk_moe_cas_desc(v2, i2, v4, i4);
    topk_moe_cas_desc(v3, i3, v5, i5);
    topk_moe_cas_desc(v1, i1, v2, i2);
    topk_moe_cas_desc(v3, i3, v4, i4);
    topk_moe_cas_desc(v5, i5, v6, i6);
}

// Specialized bit-exact TOPK_MOE for n_expert=256, top_k=8, gating=SOFTMAX, with_norm=true, pbias=false.
// Supports both 1-TG multi-simdgroup dispatch (n_rows <= 4, gx=1, nsg=n_rows) and
// multi-TG single-simdgroup dispatch (n_rows >= 5, gx=n_rows, nsg=1).
kernel void kernel_topk_moe_f32_256_8(
        constant   ggml_metal_kargs_topk_moe & args,
        device const char * src0,
        device       float * weights,
        device      int32_t * ids,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort    nsg[[simdgroups_per_threadgroup]]) {
    const int row = (int) tgpig.x * (int) nsg + (int) sgitg;
    if (row >= args.ne01) {
        return;
    }

    const int lane = (int) tiisg;

    device const float   * logits_row  = (device const float *) (src0 + (uint64_t) row * args.nb01);
    device       float   * weights_row = weights + (uint64_t) row * 8;
    device       int32_t * ids_row     = ids + (uint64_t) row * (args.nb1_ids / sizeof(int32_t));

    // Full 256-expert FP32 softmax before top-8 ranking, bit-exact with kernel_topk_moe_f32
    float wt[8];
    float max_val = -INFINITY;
    FOR_UNROLL (int i = 0; i < 8; ++i) {
        const float v = logits_row[lane + i * 32];
        const float c = isnan(v) ? -FLT_MAX : v;
        wt[i] = c;
        max_val = max(max_val, c);
    }
    max_val = simd_max(max_val);

    float sum_val = 0.0f;
    if (max_val == INFINITY) {
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            const float e = (wt[i] == INFINITY) ? 1.0f : 0.0f;
            wt[i] = e;
            sum_val += e;
        }
    } else if (max_val == -INFINITY) {
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            wt[i] = 0.0f;
        }
    } else {
        FOR_UNROLL (int i = 0; i < 8; ++i) {
            const float e = exp(wt[i] - max_val);
            wt[i] = e;
            sum_val += e;
        }
    }
    sum_val = simd_sum(sum_val);

    const float inv_sum = (sum_val > 0.0f) ? (1.0f / sum_val) : 0.0f;
    FOR_UNROLL (int i = 0; i < 8; ++i) {
        wt[i] *= inv_sum;
    }

    float v0 = wt[0], v1 = wt[1], v2 = wt[2], v3 = wt[3];
    float v4 = wt[4], v5 = wt[5], v6 = wt[6], v7 = wt[7];
    int   i0 = lane +   0, i1 = lane +  32, i2 = lane +  64, i3 = lane +  96;
    int   i4 = lane + 128, i5 = lane + 160, i6 = lane + 192, i7 = lane + 224;

    topk_moe_sort8_desc(v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7);

    float out_w  = 0.0f;
    int   out_id = 0;
    float wt_sum = 0.0f;

    FOR_UNROLL (int k = 0; k < 8; ++k) {
        const float bv  = simd_max(v0);
        const int   be  = simd_min(v0 == bv ? i0 : 256);
        const bool  won = (i0 == be);

        if (won) {
            wt_sum += bv;
        }
        if (k == lane) {
            out_w  = bv;
            out_id = be;
        }
        if (won) {
            if (k < 7) { v0 = v1; i0 = i1; }
            if (k < 6) { v1 = v2; i1 = i2; }
            if (k < 5) { v2 = v3; i2 = i3; }
            if (k < 4) { v3 = v4; i3 = i4; }
            if (k < 3) { v4 = v5; i4 = i5; }
            if (k < 2) { v5 = v6; i5 = i6; }
            if (k < 1) { v6 = v7; i6 = i7; }
        }
    }

    wt_sum = simd_sum(wt_sum);
    wt_sum = max(wt_sum, args.clamp) + args.bias;
    const float inv = (wt_sum > 0.0f) ? (1.0f / wt_sum) : 0.0f;

    if (lane < 8) {
        ids_row[lane]     = out_id;
        weights_row[lane] = (out_w * inv) * args.scale;
    }
}

// fused MoE expert weighting + reduction: weighted = sum(experts[e] * weights[e]).
// The host guarantees all tensors are contiguous F32.
kernel void kernel_moe_reduce_f32(
        constant   ggml_metal_kargs_moe_reduce & args,
        device const float * experts,
        device const float * weights,
        device       float * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t token = tgpig.x;
    const int64_t col   = (int64_t) tgpig.y * ntg.x + tpitg.x;
    if (token >= args.ne02 || col >= args.ne00) {
        return;
    }

    const int n_expert_used = FC_moe_reduce_n_expert_used;

    const int64_t base = token * (int64_t) n_expert_used * args.ne00 + col;
    float sum = 0.0f;
    FOR_UNROLL (int e = 0; e < n_expert_used; ++e) {
        sum += experts[base + e * args.ne00] * weights[token * n_expert_used + e];
    }
    dst[token * args.ne00 + col] = sum;
}
