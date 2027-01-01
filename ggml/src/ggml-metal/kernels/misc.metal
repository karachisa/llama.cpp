#include "common.h"

kernel void kernel_argmax_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint  tgpig[[threadgroup_position_in_grid]],
        uint  tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint    ntg[[threads_per_threadgroup]]) {
    device const float * x_row = (device const float *) ((device const char *) src0 + tgpig * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = tpitg; i00 < args.ne00; i00 += ntg) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    device int32_t * dst_i32 = (device int32_t *) dst;

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        dst_i32[tgpig] = arg_val_reduced;

        return;
    }

    dst_i32[tgpig] = arg_val;
}

kernel void kernel_argmax_part_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * src0,
        device         char * tmp,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row  = tgpig.y;
    const int part = tgpig.x;
    const int ne00 = (int) args.ne00;
    const int npart = (int) args.npart;
    const int chunk = (ne00 + npart - 1) / npart;
    const int start = part * chunk;
    const int end   = min(start + chunk, ne00);

    device const float * x_row = (device const float *) ((device const char *) src0 + row * args.nb01);

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i00 = start + tpitg.x; i00 < end; i00 += ntg.x) {
        if (x_row[i00] > lmax || (larg < 0 && x_row[i00] == lmax)) {
            lmax = x_row[i00];
            larg = i00;
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        device float * tmp_max = (device float *) tmp;
        device int32_t * tmp_arg = (device int32_t *) tmp + npart * (int) args.ne01;

        tmp_max[row*npart + part] = max_val;
        tmp_arg[row*npart + part] = arg_val;
    }
}

kernel void kernel_argmax_final_f32(
        constant ggml_metal_kargs_argmax & args,
        device   const char * tmp,
        device         char * dst,
        threadgroup    char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint3  ntg[[threads_per_threadgroup]]) {
    const int row = tgpig.x;
    const int npart = (int) args.npart;

    device const float * tmp_max = (device const float *) tmp;
    device const int32_t * tmp_arg = (device const int32_t *) tmp + npart * (int) args.ne01;

    float   lmax = -INFINITY;
    int32_t larg = -1;

    for (int i = tpitg.x; i < npart; i += ntg.x) {
        if (tmp_arg[row*npart + i] >= 0 && (tmp_max[row*npart + i] > lmax || (larg < 0 && tmp_max[row*npart + i] == lmax))) {
            lmax = tmp_max[row*npart + i];
            larg = tmp_arg[row*npart + i];
        }
    }

    // find the argmax value in the block
    float max_val = simd_max(lmax);
    int32_t arg_val = simd_max(select(-1, larg, lmax == max_val));

    threadgroup   float * shared_maxval = (threadgroup   float *) shmem;
    threadgroup int32_t * shared_argmax = (threadgroup int32_t *) shmem + N_SIMDWIDTH;

    if (ntg.x > N_SIMDWIDTH) {
        if (sgitg == 0) {
            shared_maxval[tiisg] = -INFINITY;
            shared_argmax[tiisg] = -1;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiisg == 0) {
            shared_maxval[sgitg] = max_val;
            shared_argmax[sgitg] = arg_val;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        max_val = shared_maxval[tiisg];
        arg_val = shared_argmax[tiisg];

        float max_val_reduced   = simd_max(max_val);
        int32_t arg_val_reduced = simd_max(select(-1, arg_val, max_val == max_val_reduced));

        max_val = max_val_reduced;
        arg_val = arg_val_reduced;
    }

    if (tpitg.x == 0) {
        ((device int32_t *) dst)[row] = arg_val;
    }
}

kernel void kernel_diag_f32(
        constant ggml_metal_kargs_diag & args,
        device   const char * src0,
        device         char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;

    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *)(src0 +                i2*args.nb02 + i3*args.nb03);
    device       float * dst_ptr  = (device       float *)(dst  + i1*args.nb01 + i2*args.nb2  + i3*args.nb3);

    for (int i0 = tiitg; i0 < args.ne0; i0 += NW) {
        dst_ptr[i0] = i0 == i1 ? src0_ptr[i0] : 0.0f;
    }
}

kernel void kernel_roll_f32(
    constant ggml_metal_kargs_roll & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    device const float * src0_ptr = (device const float *) src0;
    device       float * dst_ptr  = (device       float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        // apply shifts and wrap around
        int64_t i00 = i0 - args.s0;
        int64_t i01 = i1 - args.s1;
        int64_t i02 = i2 - args.s2;
        int64_t i03 = i3 - args.s3;

        if (i00 < 0) { i00 += args.ne00; } else if (i00 >= args.ne00) { i00 -= args.ne00; }
        if (i01 < 0) { i01 += args.ne01; } else if (i01 >= args.ne01) { i01 -= args.ne01; }
        if (i02 < 0) { i02 += args.ne02; } else if (i02 >= args.ne02) { i02 -= args.ne02; }
        if (i03 < 0) { i03 += args.ne03; } else if (i03 >= args.ne03) { i03 -= args.ne03; }

        int64_t src_idx = i03*args.ne02*args.ne01*args.ne00 + i02*args.ne01*args.ne00 + i01*args.ne00 + i00;
        int64_t dst_idx = i3 *args.ne2 *args.ne1 *args.ne0  + i2 *args.ne1 *args.ne0  + i1 *args.ne0  + i0;

        dst_ptr[dst_idx] = src0_ptr[src_idx];
    }
}

constant bool FC_pad_circular [[function_constant(FC_PAD + 0)]];

// circular means on a torus, so the coordinates wrap around
static inline int32_t wrap_around(int32_t coord, int32_t size) {
    return ((coord % size) + size) % size;
}

kernel void kernel_pad_f32(
    constant ggml_metal_kargs_pad & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {
    const int32_t i3 = tgpig.z;
    const int32_t i2 = tgpig.y;
    const int32_t k0 = tgpig.x/args.ne1;
    const int32_t i1 = tgpig.x - k0*args.ne1;

    const int32_t ne00 = args.ne00;
    const int32_t ne01 = args.ne01;
    const int32_t ne02 = args.ne02;
    const int32_t ne03 = args.ne03;

    int32_t i01 = i1 - args.lp1;
    int32_t i02 = i2 - args.lp2;
    int32_t i03 = i3 - args.lp3;

    if (FC_pad_circular) {
        i01 = wrap_around(i01, ne01);
        i02 = wrap_around(i02, ne02);
        i03 = wrap_around(i03, ne03);
    }

    device float * dst_ptr = (device float *) (dst + i3*args.nb3 + i2*args.nb2 + i1*args.nb1);

    // the row lies in the padded region, so no source row backs it
    if (i01 < 0 || i01 >= ne01 ||
        i02 < 0 || i02 >= ne02 ||
        i03 < 0 || i03 >= ne03) {
        for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
            const int32_t i0 = k0*1024 + tpitg.x + l0;
            if (i0 >= args.ne0) {
                break;
            }

            dst_ptr[i0] = 0.0f;
        }

        return;
    }

    device const char * src0_row = src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01;

    for (int32_t l0 = 0; l0 < 1024; l0 += ntg.x) {
        const int32_t i0 = k0*1024 + tpitg.x + l0;
        if (i0 >= args.ne0) {
            break;
        }

        int32_t i00 = i0 - args.lp0;

        if (FC_pad_circular) {
            i00 = wrap_around(i00, ne00);
        }

        dst_ptr[i0] = i00 >= 0 && i00 < ne00 ? *((device const float *) (src0_row + i00*args.nb00)) : 0.0f;
    }
}

// TODO: this is slow - optimize
kernel void kernel_pad_reflect_1d_f32(
    constant   ggml_metal_kargs_pad_reflect_1d & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3  tgpg[[threadgroups_per_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    const int64_t i3 = tgpig.z;
    const int64_t i2 = tgpig.y;
    const int64_t i1 = tgpig.x;

    const int64_t i03 = i3;
    const int64_t i02 = i2;
    const int64_t i01 = i1;

    device const float * src0_ptr = (device const float *) (src0 + i03*args.nb03 + i02*args.nb02 + i01*args.nb01);
    device       float * dst_ptr  = (device       float *) (dst  +  i3*args.nb3  +  i2*args.nb2  +  i1*args.nb1);

    if (i1 < args.ne01 && i2 < args.ne02 && i3 < args.ne03) {
        for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
            if (i0 < args.p0) {
                dst_ptr[i0] = src0_ptr[args.p0 - i0];
            } else if (i0 < args.ne0 - args.p1) {
                dst_ptr[i0] = src0_ptr[i0 - args.p0];
            } else {
                dst_ptr[i0] = src0_ptr[(args.ne0 - args.p1 - args.p0) - (args.p1 + 1 - (args.ne0 - i0)) - 1];
            }
        }
    }
}

kernel void kernel_arange_f32(
    constant   ggml_metal_kargs_arange & args,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    device float * dst_ptr = (device float *) dst;

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_ptr[i0] = args.start + args.step * i0;
    }
}

kernel void kernel_timestep_embedding_f32(
    constant  ggml_metal_kargs_timestep_embedding & args,
    device  const char * src0,
    device        char * dst,
    uint3 tgpig[[threadgroup_position_in_grid]],
    uint3 tpitg[[thread_position_in_threadgroup]],
    uint3   ntg[[threads_per_threadgroup]]) {

    int i = tgpig.x;
    device float * embed_data = (device float *)(dst + i*args.nb1);

    int half_ = args.dim / 2;
    for (int j = tpitg.x; j < half_; j += ntg.x) {
        float timestep = ((device float *)src0)[i];
        float freq = (float)exp(-log((float)args.max_period) * j / half_);
        float arg = timestep * freq;
        embed_data[j        ] = cos(arg);
        embed_data[j + half_] = sin(arg);
    }

    if (args.dim % 2 != 0 && tpitg.x == 0) {
        embed_data[2 * half_] = 0.f;
    }
}

kernel void kernel_opt_step_adamw_f32(
        constant    ggml_metal_kargs_opt_step_adamw & args,
        device       float * x,
        device const float * g,
        device       float * g_m,
        device       float * g_v,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    const float alpha  = pars[0];
    const float beta1  = pars[1];
    const float beta2  = pars[2];
    const float eps    = pars[3];
    const float wd     = pars[4];
    const float beta1h = pars[5];
    const float beta2h = pars[6];

    const float gi = g[gid];
    const float gmi = g_m[gid] * beta1 +      gi * (1.0f - beta1);
    const float gvi = g_v[gid] * beta2 + gi * gi * (1.0f - beta2);

    g_m[gid] = gmi;
    g_v[gid] = gvi;

    const float mh =      gmi * beta1h;
    const float vh = sqrt(gvi * beta2h) + eps;

    x[gid] = x[gid] * (1.0f - alpha * wd) - alpha * mh / vh;
}

kernel void kernel_opt_step_sgd_f32(
        constant    ggml_metal_kargs_opt_step_sgd & args,
        device       float * x,
        device const float * g,
        device const float * pars,
        uint        gid[[thread_position_in_grid]]) {

    if (gid >= args.np) {
        return;
    }

    x[gid] = x[gid] * (1.0f - pars[0] * pars[1]) - pars[0] * g[gid];
}

template<typename T>
kernel void kernel_memset(
        constant ggml_metal_kargs_memset & args,
        device T * dst,
        uint tpig[[thread_position_in_grid]]) {
    dst[tpig] = args.val;
}

typedef decltype(kernel_memset<int64_t>) kernel_memset_t;

template [[host_name("kernel_memset_i64")]] kernel kernel_memset_t kernel_memset<int64_t>;

constant short FC_count_equal_nsg [[function_constant(FC_COUNT_EQUAL + 0)]];

template<typename T>
kernel void kernel_count_equal(
        constant ggml_metal_kargs_count_equal & args,
        device   const char * src0,
        device   const char * src1,
        device   atomic_int * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const short NSG = FC_count_equal_nsg;

    const int i3 = tgpig.z;
    const int i2 = tgpig.y;
    const int i1 = tgpig.x;

    if (i3 >= args.ne03 || i2 >= args.ne02 || i1 >= args.ne01) {
        return;
    }

    int sum = 0;

    device const char * base0 = src0 + i1*args.nb01 + i2*args.nb02 + i3*args.nb03;
    device const char * base1 = src1 + i1*args.nb11 + i2*args.nb12 + i3*args.nb13;

    for (int64_t i0 = tpitg.x; i0 < args.ne00; i0 += ntg.x) {
        const T v0 = *(device const T *)(base0 + i0*args.nb00);
        const T v1 = *(device const T *)(base1 + i0*args.nb10);
        sum += (v0 == v1);
    }

    sum = simd_sum(sum);

    if (tiisg == 0) {
        shmem_i32[sgitg] = sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = 0.0f;
        if (tpitg.x < NSG) {
            v = shmem_i32[tpitg.x];
        }

        float total = simd_sum(v);
        if (tpitg.x == 0) {
            atomic_fetch_add_explicit(dst, (int32_t) total, memory_order_relaxed);
        }
    }
}

typedef decltype(kernel_count_equal<int32_t>) kernel_count_equal_t;

template [[host_name("kernel_count_equal_i32")]] kernel kernel_count_equal_t kernel_count_equal<int32_t>;

template <typename T>
kernel void kernel_snake(
        constant ggml_metal_kargs_snake & args,
        device const T     * x,
        device const float * a,
        device const float * inv_b,
        device       T     * dst,
        uint         tgpig [[threadgroup_position_in_grid]],
        uint         tpitg [[thread_position_in_threadgroup]],
        uint         ntg   [[threads_per_threadgroup]]) {

    const int idx = tgpig * ntg + tpitg;
    if (idx >= args.T * args.C) {
        return;
    }

    const int   c  = idx / args.T;  // x is [T, C], a / inv_b collapse to [1, C]
    const float xi = float(x[idx]);
    const float si = sin(a[c] * xi);
    dst[idx] = T(xi + si * si * inv_b[c]);
}

template [[host_name("kernel_snake_f32")]]  kernel void kernel_snake<float>(constant ggml_metal_kargs_snake &, device const float *, device const float *, device const float *, device float *, uint, uint, uint);
template [[host_name("kernel_snake_f16")]]  kernel void kernel_snake<half>(constant ggml_metal_kargs_snake &, device const half *, device const float *, device const float *, device half *, uint, uint, uint);
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_snake_bf16")]] kernel void kernel_snake<bfloat>(constant ggml_metal_kargs_snake &, device const bfloat *, device const float *, device const float *, device bfloat *, uint, uint, uint);
#endif

template<int N, typename src_t>
kernel void kernel_fwht(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NW;

    const float scale = 1.0f / sqrt((float) N);

    const int sg_per_tg = ntg.x / NW;
    const int64_t r = tgpig.x * sg_per_tg + sgitg;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int lane = tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NW + lane])*scale;
    }
    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = val2 - val + 2*((lane & i) == 0)*val;
        }
    }

    for (int i = NW; i < N; i *= 2) {
        const int step = i / NW;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NW + lane] = reg[i];
    }
}

// Wide blocks: one row per threadgroup instead of per simdgroup, so each thread keeps
// N/NT values rather than N/32. Butterflies below the simdgroup width still shuffle;
// those up to NT go through threadgroup memory; the rest stay in registers.
// TODO: try avoiding branch https://github.com/ggml-org/llama.cpp/pull/29094#discussion_r4049563223
// TODO: try to unroll loops
template<int N, int NT, typename src_t>
kernel void kernel_fwht_tg(
        constant ggml_metal_kargs_fwht & args,
        device const src_t * src,
        device float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort3  ntg[[threads_per_threadgroup]]) {

    constexpr int NW = N_SIMDWIDTH;
    constexpr int NE = N / NT;

    threadgroup float shmem[N];

    const float scale = 1.0f / sqrt((float) N);

    const int64_t r = tgpig.x;
    if (r >= args.nrows) {
        return;
    }

    src += r * N;
    dst += r * N;

    const int tid = sgitg * NW + tiisg;

    float reg[NE];
    for (int i = 0; i < NE; i++) {
        reg[i] = float(src[i*NT + tid])*scale;
    }

    for (int i = 1; i < NW; i *= 2) {
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = simd_shuffle_xor(val, i);
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
    }

    for (int i = NW; i < NT; i *= 2) {
        for (int j = 0; j < NE; j++) {
            shmem[j*NT + tid] = reg[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < NE; j++) {
            const float val  = reg[j];
            const float val2 = shmem[j*NT + (tid ^ i)];
            reg[j] = (tid & i) == 0 ? val2 + val : val2 - val;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int i = NT; i < N; i *= 2) {
        const int step = i / NT;
        for (int j = 0; j < NE; j += (2 * step)) {
            for (int k = 0; k < step; k++) {
                const float x = reg[j + k ];
                const float y = reg[j + k + step];
                reg[j + k]        = x + y;
                reg[j + k + step] = x - y;
            }
        }
    }

    for (int i = 0; i < NE; i++) {
        dst[i*NT + tid] = reg[i];
    }
}

typedef decltype(kernel_fwht<64, float>) kernel_fwht_f32_t;
typedef decltype(kernel_fwht<64, half>)  kernel_fwht_f16_t;

template [[host_name("kernel_fwht_f32_64")]]  kernel kernel_fwht_f32_t kernel_fwht<64,  float>;
template [[host_name("kernel_fwht_f32_128")]] kernel kernel_fwht_f32_t kernel_fwht<128, float>;
template [[host_name("kernel_fwht_f32_256")]] kernel kernel_fwht_f32_t kernel_fwht<256, float>;

template [[host_name("kernel_fwht_f16_64")]]  kernel kernel_fwht_f16_t kernel_fwht<64,  half>;
template [[host_name("kernel_fwht_f16_128")]] kernel kernel_fwht_f16_t kernel_fwht<128, half>;
template [[host_name("kernel_fwht_f16_256")]] kernel kernel_fwht_f16_t kernel_fwht<256, half>;

template [[host_name("kernel_fwht_f32_512")]]  kernel kernel_fwht_f32_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_1024")]] kernel kernel_fwht_f32_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_2048")]] kernel kernel_fwht_f32_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_4096")]] kernel kernel_fwht_f32_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, float>;
template [[host_name("kernel_fwht_f32_8192")]] kernel kernel_fwht_f32_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, float>;

template [[host_name("kernel_fwht_f16_512")]]  kernel kernel_fwht_f16_t kernel_fwht_tg<512,  GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_1024")]] kernel kernel_fwht_f16_t kernel_fwht_tg<1024, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_2048")]] kernel kernel_fwht_f16_t kernel_fwht_tg<2048, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_4096")]] kernel kernel_fwht_f16_t kernel_fwht_tg<4096, GGML_METAL_FWHT_TG_NT, half>;
template [[host_name("kernel_fwht_f16_8192")]] kernel kernel_fwht_f16_t kernel_fwht_tg<8192, GGML_METAL_FWHT_TG_NT, half>;

constant int  FC_dsv4_hc_n_hc        [[function_constant(FC_DSV4_HC + 0)]];
constant bool FC_dsv4_hc_post_sigmoid [[function_constant(FC_DSV4_HC + 1)]];

kernel void kernel_dsv4_hc_comb_f32(
        constant ggml_metal_kargs_dsv4_hc_comb & args,
        device const char * mixes,
        device const char * scale,
        device const char * base,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;
    constexpr ushort comb_offset = 2*hc;

    const int it = tgpig.x*ntg.y + sgitg;
    if (it >= args.n_tokens) {
        return;
    }

    float scale_lane = 0.0f;
    if (tiisg == 0) {
        scale_lane = *(device const float *) (scale + 2*args.nb_s0);
    }
    const float scale_comb = simd_shuffle(scale_lane, 0);

    float v = 0.0f;
    if (tiisg < hc*hc) {
        v = *(device const float *) (mixes + (comb_offset + tiisg)*args.nb_m0 + it*args.nb_m1)*scale_comb
          + *(device const float *) (base   + (comb_offset + tiisg)*args.nb_b0);
    }

    // Softmax across destinations (the four contiguous lanes for each source).
    float vmax = max(v, simd_shuffle_xor(v, 1));
    vmax = max(vmax, simd_shuffle_xor(vmax, 2));
    v = exp(v - vmax);

    float sum = v + simd_shuffle_xor(v, 1);
    sum += simd_shuffle_xor(sum, 2);
    v = v/sum + args.eps;

    // Normalize columns: equal destination indices are four lanes apart.
    sum = v + simd_shuffle_xor(v, 4);
    sum += simd_shuffle_xor(sum, 8);
    v /= sum + args.eps;

    for (int i = 1; i < args.n_iter; ++i) {
        sum = v + simd_shuffle_xor(v, 1);
        sum += simd_shuffle_xor(sum, 2);
        v /= sum + args.eps;

        sum = v + simd_shuffle_xor(v, 4);
        sum += simd_shuffle_xor(sum, 8);
        v /= sum + args.eps;
    }

    if (tiisg < hc*hc) {
        const ushort idst = tiisg & 3;
        const ushort isrc = tiisg >> 2;
        *(device float *) (dst + idst*args.nb_d0 + isrc*args.nb_d1 + it*args.nb_d2) = v;
    }
}

kernel void kernel_dsv4_hc_pre_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * weights,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x + i0*args.nb_x0 + it*args.nb_x2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        const float wv = *(device const float *) (weights + ih*args.nb_w0 + it*args.nb_w1);
        result = fma(xv, wv, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_pre_gated_f32(
        constant ggml_metal_kargs_dsv4_hc_pre & args,
        device const char * x,
        device const char * gate,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    if (i0 >= args.n_embd) {
        return;
    }

    device const char * xb = x    + i0*args.nb_x0 + it*args.nb_x2;
    device const char * gb = gate + i0*args.nb_w0 + it*args.nb_w2;
    float result = 0.0f;
    FOR_UNROLL (int ih = 0; ih < FC_dsv4_hc_n_hc; ++ih) {
        const float g  = 1.0f/(1.0f + exp(-*(device const float *) (gb + ih*args.nb_w1)));
        const float xv = *(device const float *) (xb + ih*args.nb_x1);
        result = fma(xv, g, result);
    }

    *(device float *) (dst + i0*args.nb_d0 + it*args.nb_d1) = args.scale*result;
}

kernel void kernel_dsv4_hc_post_nocomb_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float post_lane = 0.0f;
    if (tiisg < hc) {
        post_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
        if (FC_dsv4_hc_post_sigmoid) {
            post_lane = args.post_scale * (1.0f / (1.0f + exp(-post_lane)));
        }
    }

    float post_reg[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(post_lane, idst);
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        const float rv = *(device const float *) (rb + idst*args.nb_r1);
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = xv*post_reg[idst] + rv;
    }
}

kernel void kernel_dsv4_hc_post_f32(
        constant ggml_metal_kargs_dsv4_hc_post & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * comb,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    constexpr ushort hc = 4;

    const int it = tgpig.y;
    const int i0 = ((int) tgpig.x*ntg.y + sgitg)*32 + tiisg;

    float coeff_lane = 0.0f;
    if (tiisg < hc) {
        coeff_lane = *(device const float *) (post + tiisg*args.nb_p0 + it*args.nb_p1);
    } else if (tiisg < hc + hc*hc) {
        const ushort idx  = tiisg - hc;
        const ushort idst = idx & 3;
        const ushort isrc = idx >> 2;
        coeff_lane = *(device const float *) (comb + idst*args.nb_c0 + isrc*args.nb_c1 + it*args.nb_c2);
    }

    float post_reg[hc];
    float comb_reg[hc][hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        post_reg[idst] = simd_shuffle(coeff_lane, idst);
    }
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            comb_reg[isrc][idst] = simd_shuffle(coeff_lane, hc + idst + hc*isrc);
        }
    }

    if (i0 >= args.n_embd) {
        return;
    }

    const float xv = *(device const float *) (x + i0*args.nb_x0 + it*args.nb_x1);
    float result[hc];
    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        result[idst] = xv*post_reg[idst];
    }

    device const char * rb = residual + i0*args.nb_r0 + it*args.nb_r2;
    FOR_UNROLL (ushort isrc = 0; isrc < hc; ++isrc) {
        const float rv = *(device const float *) (rb + isrc*args.nb_r1);
        FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
            result[idst] = fma(rv, comb_reg[isrc][idst], result[idst]);
        }
    }

    FOR_UNROLL (ushort idst = 0; idst < hc; ++idst) {
        *(device float *) (dst + i0*args.nb_d0 + idst*args.nb_d1 + it*args.nb_d2) = result[idst];
    }
}

// Dual-output fused kernel for UNARY(sigmoid) + SCALE(bias=0) + DSV4_HC_POST(nocomb) + RMS_NORM + MUL:
//   hc[i, ih, it] = x[i, it] * (post_scale * sigmoid(post[ih, it])) + residual[i, ih, it]
//   xn[i, ih, it] = rms_norm(hc[:, ih, it], eps) * w_norm[i, ih % w_ne1, it % w_ne2]
// Matches kernel_rms_norm_mul_f32_4's threadgroup reduction tree to avoid fast-math drift.
kernel void kernel_dsv4_hc_post_rms_norm_mul_f32_4(
        constant ggml_metal_kargs_dsv4_hc_post_rms_norm_mul & args,
        device const char * x,
        device const char * residual,
        device const char * post,
        device const char * w_norm,
        device       char * dst_hc,
        device       char * dst_xn,
        threadgroup float * shmem_f32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int ih = (int) tgpig.x;
    const int it = (int) tgpig.y;

    float post_w = *(device const float *) (post + (uint64_t) ih * args.nb_p0 + (uint64_t) it * args.nb_p1);
    post_w = args.post_scale * (1.0f / (1.0f + exp(-post_w)));

    const int w_i1 = ih & (args.w_ne1 - 1);
    const int w_i2 = args.w_ne2 == 1 ? 0 : (it % args.w_ne2);

    device const float4 * x4  = (device const float4 *) (x        + (uint64_t) it * args.nb_x1);
    device const float4 * r4  = (device const float4 *) (residual + (uint64_t) it * args.nb_r2  + (uint64_t) ih * args.nb_r1);
    device const float4 * w4  = (device const float4 *) (w_norm   + (uint64_t) w_i2 * args.nb_w2 + (uint64_t) w_i1 * args.nb_w1);
    device       float4 * hc4 = (device       float4 *) (dst_hc   + (uint64_t) it * args.nb_hc2 + (uint64_t) ih * args.nb_hc1);
    device       float4 * xn4 = (device       float4 *) (dst_xn   + (uint64_t) it * args.nb_xn2 + (uint64_t) ih * args.nb_xn1);

    float sumf = 0.0f;

    if (args.n_embd_4 <= (int) ntg.x) {
        float4 out_val = float4(0.0f);
        if ((int) tpitg.x < args.n_embd_4) {
            out_val = x4[tpitg.x] * post_w + r4[tpitg.x];
            hc4[tpitg.x] = out_val;
            sumf = dot(out_val, out_val);
        }
        sumf = simd_sum(sumf);

        if (ntg.x > 32) {
            if (tiisg == 0) {
                shmem_f32[sgitg] = sumf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ushort nsg = ntg.x / 32;
            sumf = tiisg < nsg ? shmem_f32[tiisg] : 0.0f;
            sumf = simd_sum(sumf);
        }

        const float mean  = sumf / (float) args.n_embd;
        const float scale = 1.0f / sqrt(mean + args.eps);

        if ((int) tpitg.x < args.n_embd_4) {
            xn4[tpitg.x] = (out_val * scale) * w4[tpitg.x];
        }
    } else {
        for (int i00 = (int) tpitg.x; i00 < args.n_embd_4; i00 += (int) ntg.x) {
            const float4 out_val = x4[i00] * post_w + r4[i00];
            hc4[i00] = out_val;
            sumf += dot(out_val, out_val);
        }
        sumf = simd_sum(sumf);

        if (ntg.x > 32) {
            if (tiisg == 0) {
                shmem_f32[sgitg] = sumf;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const ushort nsg = ntg.x / 32;
            sumf = tiisg < nsg ? shmem_f32[tiisg] : 0.0f;
            sumf = simd_sum(sumf);
        }

        const float mean  = sumf / (float) args.n_embd;
        const float scale = 1.0f / sqrt(mean + args.eps);

        for (int i00 = (int) tpitg.x; i00 < args.n_embd_4; i00 += (int) ntg.x) {
            xn4[i00] = (hc4[i00] * scale) * w4[i00];
        }
    }
}

constant bool FC_top_k_mask_has_score  [[function_constant(FC_TOP_K_MASK + 0)]];
constant bool FC_top_k_mask_has_blocks [[function_constant(FC_TOP_K_MASK + 1)]];
constant bool FC_top_k_mask_has_extra  [[function_constant(FC_TOP_K_MASK + 2)]];
constant bool FC_top_k_mask_vec        [[function_constant(FC_TOP_K_MASK + 3)]];

// the fill runs before the scatter, both are fully parallel over the whole dst and over the picks of one row
template <typename T>
kernel void kernel_top_k_mask_fill(
        constant ggml_metal_kargs_top_k_mask & args,
        device char * dst,
        uint  tid[[thread_position_in_grid]],
        uint ntot[[threads_per_grid]]) {
    using T4 = typename value_type_4<T>::type;

    const T ninf = T(-INFINITY);

    if (FC_top_k_mask_vec) {
        device T4 * dst_4 = (device T4 *) dst;
        for (int64_t i = tid; i < args.n_elems/4; i += ntot) {
            dst_4[i] = T4(ninf);
        }
    } else {
        device T * dst_t = (device T *) dst;
        for (int64_t i = tid; i < args.n_elems; i += ntot) {
            dst_t[i] = ninf;
        }
    }
}

typedef decltype(kernel_top_k_mask_fill<half>)  kernel_top_k_mask_fill_h_t;
typedef decltype(kernel_top_k_mask_fill<float>) kernel_top_k_mask_fill_f_t;

template [[host_name("kernel_top_k_mask_fill_f16")]] kernel kernel_top_k_mask_fill_h_t kernel_top_k_mask_fill<half>;
template [[host_name("kernel_top_k_mask_fill_f32")]] kernel kernel_top_k_mask_fill_f_t kernel_top_k_mask_fill<float>;

// one threadgroup per row: copy the mask cells of the live picks and of the extra cells over the fill
template <typename T>
kernel void kernel_top_k_mask(
        constant ggml_metal_kargs_top_k_mask & args,
        device const  char * mask,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        uint3   tpitg[[thread_position_in_threadgroup]],
        uint3 ntg_max[[threads_per_threadgroup]]) {
    using T4 = typename value_type_4<T>::type;

    const int i1 = tgpig.x;
    const int i2 = tgpig.y;
    const int i3 = tgpig.z;

    const int   tiitg = tpitg.x;
    const int     ntg = ntg_max.x;

    device const char * mask_row  = mask  + (i1 % args.m1)*args.nbm1 + (i2 % args.m2)*args.nbm2 + (i3 % args.m3)*args.nbm3;
    device       char * dst_row   = dst   + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;
    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;

    device const T * mask_row_t = (device const T *) mask_row;
    device       T * dst_row_t  = (device       T *) dst_row;

    for (int i = tiitg; i < args.n_top; i += ntg) {
        const int32_t p = *(device const int32_t *) (top_k_row + i*args.nbk0);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_mask_has_score && !(*(device const float *) (score + p*args.nbs0 + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) > -INFINITY)) {
            continue;
        }
        if (FC_top_k_mask_has_blocks) {
            FOR_UNROLL (int k = 0; k < args.n_blk; ++k) {
                const int32_t c = *(device const int32_t *) (blocks + k*args.nbb0 + p*args.nbb1);
                if (c >= 0 && c < args.n_kv) {
                    dst_row_t[c] = mask_row_t[c];
                }
            }
        } else if (p < args.n_kv) {
            dst_row_t[p] = mask_row_t[p];
        }
    }

    if (FC_top_k_mask_has_extra) {
        for (int i = tiitg; i < args.n_extra; i += ntg) {
            const int32_t c = *(device const int32_t *) (extra + i*args.nbe0 + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3);
            if (c >= 0 && c < args.n_kv) {
                dst_row_t[c] = mask_row_t[c];
            }
        }
    }
}

typedef decltype(kernel_top_k_mask<half>)  kernel_top_k_mask_h_t;
typedef decltype(kernel_top_k_mask<float>) kernel_top_k_mask_f_t;

template [[host_name("kernel_top_k_mask_f16")]] kernel kernel_top_k_mask_h_t kernel_top_k_mask<half>;
template [[host_name("kernel_top_k_mask_f32")]] kernel kernel_top_k_mask_f_t kernel_top_k_mask<float>;

constant bool FC_top_k_rows_has_score  [[function_constant(FC_TOP_K_ROWS + 0)]];
constant bool FC_top_k_rows_has_blocks [[function_constant(FC_TOP_K_ROWS + 1)]];
constant bool FC_top_k_rows_has_extra  [[function_constant(FC_TOP_K_ROWS + 2)]];
constant bool FC_top_k_rows_use_smem   [[function_constant(FC_TOP_K_ROWS + 3)]];

// score > -INFINITY on raw IEEE-754 bits so NaN and -inf are not live even under fast-math
static inline bool top_k_rows_is_live(float s) {
    const uint32_t u = as_type<uint32_t>(s);
    return u != 0xFF800000u && (u & 0x7FFFFFFFu) <= 0x7F800000u;
}

template <typename T>
static inline void top_k_rows_store_val(device T * dst_row, int idx, int32_t c, bool keep) {
    dst_row[idx] = keep ? T(0.0f) : T(-INFINITY);
}

template <>
inline void top_k_rows_store_val<int32_t>(device int32_t * dst_row, int idx, int32_t c, bool keep) {
    (void) keep;
    dst_row[idx] = c;
}

// Bitonic sort ascending over n_pow2 (power of 2) int32_t entries in threadgroup memory
// Slots [n_top, n_pow2) are padded with INT32_MAX, preserving duplicates, negatives, INT32_MIN, and INT32_MAX
static inline void top_k_rows_bitonic_sort(
        threadgroup int32_t * picks,
        int n_pow2,
        int tid,
        int ntg,
        ushort tiisg,
        ushort sgitg) {
    if (n_pow2 <= 1) {
        return;
    }

    const int n_sg = ntg >> 5;

    if (n_pow2 < 32) {
        if (sgitg == 0) {
            int32_t v = (tiisg < n_pow2) ? picks[tiisg] : INT_MAX;
            for (int k = 2; k <= n_pow2; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int32_t other = simd_shuffle_xor(v, j);
                    const bool is_hi = (tiisg & j) != 0;
                    const bool asc   = (tiisg & k) == 0;
                    v = (asc == is_hi) ? max(v, other) : min(v, other);
                }
            }
            if (tiisg < n_pow2) {
                picks[tiisg] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    // Phase 1: intra-simdgroup sort for k = 2..32 with zero threadgroup barriers
    for (int base = (int) sgitg * 32; base < n_pow2; base += n_sg * 32) {
        const int i = base + (int) tiisg;
        int32_t v = picks[i];
        FOR_UNROLL (int k = 2; k <= 32; k <<= 1) {
            const bool asc = (i & k) == 0;
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int32_t other = simd_shuffle_xor(v, j);
                const bool is_hi = (tiisg & j) != 0;
                v = (asc == is_hi) ? max(v, other) : min(v, other);
            }
        }
        picks[i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: inter-simdgroup merge for j >= 32, register tail for j = 16..1
    for (int k = 64; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int idx = tid; idx < (n_pow2 >> 1); idx += ntg) {
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) | lo;
                const int ixj = i | j;
                const bool asc = (i & k) == 0;
                const int32_t a = picks[i];
                const int32_t b = picks[ixj];
                if ((a > b) == asc) {
                    picks[i]   = b;
                    picks[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int base = (int) sgitg * 32; base < n_pow2; base += n_sg * 32) {
            int32_t v = picks[base + (int) tiisg];
            const bool asc = (base & k) == 0;
            FOR_UNROLL (int j = 16; j > 0; j >>= 1) {
                const int32_t other = simd_shuffle_xor(v, j);
                const bool is_hi = (tiisg & j) != 0;
                v = (asc == is_hi) ? max(v, other) : min(v, other);
            }
            picks[base + (int) tiisg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Ungrouped (n_group == 1):
// - FC_top_k_rows_use_smem == true: one threadgroup per row, cooperative bitonic sort + coalesced emit
// - FC_top_k_rows_use_smem == false: fallback for very large n_top exceeding threadgroup memory
template <typename T>
kernel void kernel_top_k_rows(
        constant ggml_metal_kargs_top_k_rows & args,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]],
        uint3  ntg_m [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int i1 = (int) tgpig.y;
    const int i2 = (int) tgpig.z % args.ne2;
    const int i3 = (int) tgpig.z / args.ne2;

    const int tid = (int) tpitg.x;
    const int ntg = (int) ntg_m.x;

    device const char * top_k_row = top_k + (uint64_t) i1 * args.nbk1 + (uint64_t) i2 * args.nbk2 + (uint64_t) i3 * args.nbk3;
    device       T    * dst_row   = (device T *) (dst + (uint64_t) i1 * args.nb1 + (uint64_t) i2 * args.nb2 + (uint64_t) i3 * args.nb3);

    threadgroup int32_t * picks = (threadgroup int32_t *) shmem;

    if (FC_top_k_rows_use_smem) {
        int n_pow2 = 1;
        while (n_pow2 < args.n_top) {
            n_pow2 <<= 1;
        }

        for (int j = tid; j < args.n_top; j += ntg) {
            picks[j] = *(device const int32_t *) (top_k_row + (uint64_t) j * args.nbk0);
        }
        for (int j = args.n_top + tid; j < n_pow2; j += ntg) {
            picks[j] = INT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        top_k_rows_bitonic_sort(picks, n_pow2, tid, ntg, tiisg, sgitg);

        const int n_top_blk = args.n_top * args.n_blk;
        device const char * score_row = score + (uint64_t) i1 * args.nbs1 + (uint64_t) i2 * args.nbs2 + (uint64_t) i3 * args.nbs3;

        for (int k = tid; k < args.n_top; k += ntg) {
            const int32_t p = picks[k];
            bool live = (p >= 0 && p < args.n_pick);
            if (live && FC_top_k_rows_has_score) {
                const float s = *(device const float *) (score_row + (uint64_t) p * args.nbs0);
                live = top_k_rows_is_live(s);
            }

            const int e0 = k * args.n_blk;
            if (!live) {
                for (int i = 0; i < args.n_blk && e0 + i < args.n_res; ++i) {
                    top_k_rows_store_val<T>(dst_row, e0 + i, -1, false);
                }
            } else if (FC_top_k_rows_has_blocks) {
                device const char * blk_col = blocks + (uint64_t) p * args.nbb1;
                for (int i = 0; i < args.n_blk && e0 + i < args.n_res; ++i) {
                    int32_t c = *(device const int32_t *) (blk_col + (uint64_t) i * args.nbb0);
                    if (c < 0 || c >= args.n_kv) {
                        c = -1;
                    }
                    top_k_rows_store_val<T>(dst_row, e0 + i, c, c >= 0);
                }
            } else {
                const int32_t c = (p >= 0 && p < args.n_kv) ? p : -1;
                for (int i = 0; i < args.n_blk && e0 + i < args.n_res; ++i) {
                    top_k_rows_store_val<T>(dst_row, e0 + i, c, c >= 0);
                }
            }
        }

        int e_pad = n_top_blk;
        if (FC_top_k_rows_has_extra) {
            device const char * extra_row = extra + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3;
            for (int i = tid; i < args.n_extra; i += ntg) {
                if (n_top_blk + i < args.n_res) {
                    int32_t c = *(device const int32_t *) (extra_row + (uint64_t) i * args.nbe0);
                    if (c < 0 || c >= args.n_kv) {
                        c = -1;
                    }
                    top_k_rows_store_val<T>(dst_row, n_top_blk + i, c, c >= 0);
                }
            }
            e_pad += args.n_extra;
        }
        for (int e = e_pad + tid; e < args.n_res; e += ntg) {
            top_k_rows_store_val<T>(dst_row, e, -1, false);
        }
        return;
    }

    for (int j = tid; j < args.n_top; j += ntg) {
        picks[j] = *(device const int32_t *) (top_k_row + (uint64_t) j * args.nbk0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int e = (int) tgpig.x * ntg + tid;
    if (e >= args.n_res) {
        return;
    }

    int32_t c = -1;
    int     d = e;
    const int n_top_blk = args.n_top * args.n_blk;
    if (e < n_top_blk) {
        const int     k = e / args.n_blk;
        const int32_t p = picks[k];

        int r = 0;
        for (int j = 0; j < args.n_top; ++j) {
            const int32_t pj = picks[j];
            r += (pj < p || (pj == p && j < k)) ? 1 : 0;
        }
        d = r * args.n_blk + (e % args.n_blk);

        bool live = (p >= 0 && p < args.n_pick);
        if (live && FC_top_k_rows_has_score) {
            const float s = *(device const float *) (score + (uint64_t) p * args.nbs0 + (uint64_t) i1 * args.nbs1 + (uint64_t) i2 * args.nbs2 + (uint64_t) i3 * args.nbs3);
            live = top_k_rows_is_live(s);
        }
        if (live) {
            c = FC_top_k_rows_has_blocks
                ? *(device const int32_t *) (blocks + (uint64_t) (e % args.n_blk) * args.nbb0 + (uint64_t) p * args.nbb1)
                : p;
        }
    } else if (FC_top_k_rows_has_extra && e < n_top_blk + args.n_extra) {
        c = *(device const int32_t *) (extra + (uint64_t) (e - n_top_blk) * args.nbe0 + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3);
    }

    if (c < 0 || c >= args.n_kv) {
        c = -1;
    }

    if (d < args.n_res) {
        top_k_rows_store_val<T>(dst_row, d, c, c >= 0);
    }
}

typedef decltype(kernel_top_k_rows<int32_t>) kernel_top_k_rows_i_t;
typedef decltype(kernel_top_k_rows<half>)    kernel_top_k_rows_h_t;
typedef decltype(kernel_top_k_rows<float>)   kernel_top_k_rows_f_t;

template [[host_name("kernel_top_k_rows_i32")]] kernel kernel_top_k_rows_i_t kernel_top_k_rows<int32_t>;
template [[host_name("kernel_top_k_rows_f16")]] kernel kernel_top_k_rows_h_t kernel_top_k_rows<half>;
template [[host_name("kernel_top_k_rows_f32")]] kernel kernel_top_k_rows_f_t kernel_top_k_rows<float>;

static inline void top_k_rows_emit_i32_block(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * blocks,
        device int32_t * dst_row,
        int e0,
        int p) {
    if (e0 >= args.n_res) {
        return;
    }
    if (FC_top_k_rows_has_blocks && args.n_blk == 4 && e0 + 4 <= args.n_res && args.nbb0 == sizeof(int32_t)) {
        device const int32_t * bp = (device const int32_t *) (blocks + (uint64_t) p * args.nbb1);
        const int32_t c0 = bp[0];
        const int32_t c1 = bp[1];
        const int32_t c2 = bp[2];
        const int32_t c3 = bp[3];
        dst_row[e0 + 0] = (c0 >= 0 && c0 < args.n_kv) ? c0 : -1;
        dst_row[e0 + 1] = (c1 >= 0 && c1 < args.n_kv) ? c1 : -1;
        dst_row[e0 + 2] = (c2 >= 0 && c2 < args.n_kv) ? c2 : -1;
        dst_row[e0 + 3] = (c3 >= 0 && c3 < args.n_kv) ? c3 : -1;
        return;
    }
    for (int i = 0; i < args.n_blk && e0 + i < args.n_res; ++i) {
        int32_t c = FC_top_k_rows_has_blocks
            ? *(device const int32_t *) (blocks + (uint64_t) i * args.nbb0 + (uint64_t) p * args.nbb1)
            : p;
        dst_row[e0 + i] = (c >= 0 && c < args.n_kv) ? c : -1;
    }
}

template <typename T>
static inline void top_k_rows_emit_mask_block(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * blocks,
        device       char * dst_base,
        int g, int e0, int p, uint32_t rows) {
    if (e0 >= args.n_res) {
        return;
    }
    if (FC_top_k_rows_has_blocks && args.n_blk == 4 && e0 + 4 <= args.n_res && args.nbb0 == sizeof(int32_t)) {
        device const int32_t * bp = (device const int32_t *) (blocks + (uint64_t) p * args.nbb1);
        const bool v0 = (bp[0] >= 0 && bp[0] < args.n_kv);
        const bool v1 = (bp[1] >= 0 && bp[1] < args.n_kv);
        const bool v2 = (bp[2] >= 0 && bp[2] < args.n_kv);
        const bool v3 = (bp[3] >= 0 && bp[3] < args.n_kv);
        const T m0 = v0 ? T(0.0f) : T(-INFINITY);
        const T m1 = v1 ? T(0.0f) : T(-INFINITY);
        const T m2 = v2 ? T(0.0f) : T(-INFINITY);
        const T m3 = v3 ? T(0.0f) : T(-INFINITY);
        const T neg = T(-INFINITY);
        for (int j = 0; j < args.n_group; ++j) {
            device T * dst_row = (device T *) (dst_base + (uint64_t) (g * args.n_group + j) * args.nb1) + e0;
            const bool row_live = ((rows >> j) & 1u) != 0u;
            dst_row[0] = row_live ? m0 : neg;
            dst_row[1] = row_live ? m1 : neg;
            dst_row[2] = row_live ? m2 : neg;
            dst_row[3] = row_live ? m3 : neg;
        }
        return;
    }
    const int n_out = min(args.n_blk, args.n_res - e0);
    for (int i0 = 0; i0 < n_out; i0 += 8) {
        const int chunk = min(8, n_out - i0);
        uint32_t valid_bits = 0u;
        FOR_UNROLL (int k = 0; k < 8; ++k) {
            if (k < chunk) {
                const int32_t c = FC_top_k_rows_has_blocks
                    ? *(device const int32_t *) (blocks + (uint64_t) (i0 + k) * args.nbb0 + (uint64_t) p * args.nbb1)
                    : p;
                if (c >= 0 && c < args.n_kv) {
                    valid_bits |= (1u << k);
                }
            }
        }
        // Row-major inner writes coalesce across consecutive block elements
        for (int j = 0; j < args.n_group; ++j) {
            device T * dst_row = (device T *) (dst_base + (uint64_t) (g * args.n_group + j) * args.nb1) + e0 + i0;
            const bool row_live = ((rows >> j) & 1u) != 0u;
            if (row_live && valid_bits != 0u) {
                for (int k = 0; k < chunk; ++k) {
                    dst_row[k] = ((valid_bits >> k) & 1u) ? T(0.0f) : T(-INFINITY);
                }
            } else {
                for (int k = 0; k < chunk; ++k) {
                    dst_row[k] = T(-INFINITY);
                }
            }
        }
    }
}

template <bool USE_SMEM, typename RowsPtr>
static inline void top_k_rows_grouped_i32_impl(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst,
        RowsPtr             rows_of,
        threadgroup  uint   sh_sg_count[2][8],
        int g, int i2, int i3,
        int tiitg, ushort tiisg, ushort sgitg) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int N_SG       = BLOCK_SIZE / N_SIMDWIDTH;

    // 1-bit-per-pick union bitset: I32 row list ignores per-query visibility bits
    const uint64_t n_words = ((uint64_t) max(args.n_pick, 0) + 31ull) >> 5;
    for (uint64_t w = (uint64_t) tiitg; w < n_words; w += BLOCK_SIZE) {
        atomic_store_explicit(&rows_of[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(USE_SMEM ? mem_flags::mem_threadgroup : mem_flags::mem_device);

    const int n_rows_in_group = min(args.n_group, args.ne1 - g * args.n_group);
    const int total_k = n_rows_in_group * args.n_top;
    for (int k = tiitg; k < total_k; k += BLOCK_SIZE) {
        const int j  = k / args.n_top;
        const int kk = k % args.n_top;
        const int i1 = g * args.n_group + j;
        const int32_t p = *(device const int32_t *) (top_k + (uint64_t) kk * args.nbk0 + (uint64_t) i1 * args.nbk1 + (uint64_t) i2 * args.nbk2 + (uint64_t) i3 * args.nbk3);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_rows_has_score) {
            const float s = *(device const float *) (score + (uint64_t) p * args.nbs0 + (uint64_t) i1 * args.nbs1 + (uint64_t) i2 * args.nbs2 + (uint64_t) i3 * args.nbs3);
            if (!top_k_rows_is_live(s)) {
                continue;
            }
        }
        atomic_fetch_or_explicit(&rows_of[p >> 5], 1u << (p & 31), memory_order_relaxed);
    }
    threadgroup_barrier(USE_SMEM ? mem_flags::mem_threadgroup : mem_flags::mem_device);

    device int32_t * dst_row = (device int32_t *) (dst + (uint64_t) g * args.nb1 + (uint64_t) i2 * args.nb2 + (uint64_t) i3 * args.nb3);

    // Compact set bits in ascending pick order, 32 picks per thread (8192 picks per iteration)
    int n_listed = 0;
    int iter = 0;
    for (uint64_t w0 = 0; w0 < n_words; w0 += BLOCK_SIZE, ++iter) {
        const uint64_t w_idx = w0 + (uint64_t) tiitg;
        uint32_t word = (w_idx < n_words) ? atomic_load_explicit(&rows_of[w_idx], memory_order_relaxed) : 0u;
        const uint local_cnt = (uint) popcount(word);

        const uint sg_prefix = simd_prefix_exclusive_sum(local_cnt);
        const uint sg_total  = simd_sum(local_cnt);
        const int parity = iter & 1;
        if (tiisg == 0) {
            sh_sg_count[parity][sgitg] = sg_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint before = 0;
        uint total  = 0;
        FOR_UNROLL (ushort s = 0; s < N_SG; ++s) {
            before += (s < sgitg) ? sh_sg_count[parity][s] : 0u;
            total  += sh_sg_count[parity][s];
        }

        if (word != 0u) {
            int out_idx = n_listed + (int) (before + sg_prefix);
            const int p_base = (int) (w_idx << 5);
            while (word != 0u) {
                const int b = (int) ctz(word);
                word &= word - 1u;
                top_k_rows_emit_i32_block(args, blocks, dst_row, out_idx * args.n_blk, p_base + b);
                ++out_idx;
            }
        }
        n_listed += (int) total;
    }

    const int e_extra = n_listed * args.n_blk;
    if (FC_top_k_rows_has_extra) {
        const int total_extra = args.n_group * args.n_extra;
        for (int k = tiitg; k < total_extra; k += BLOCK_SIZE) {
            if (e_extra + k < args.n_res) {
                const int j  = k / args.n_extra;
                const int ii = k % args.n_extra;
                const int i1 = g * args.n_group + j;
                const int32_t c = (i1 < args.ne1)
                    ? *(device const int32_t *) (extra + (uint64_t) ii * args.nbe0 + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3)
                    : -1;
                dst_row[e_extra + k] = (c >= 0 && c < args.n_kv) ? c : -1;
            }
        }
    }
    for (int e = e_extra + args.n_group * args.n_extra + tiitg; e < args.n_res; e += BLOCK_SIZE) {
        dst_row[e] = -1;
    }
}

static inline int top_k_rows_mask_shift_bits(int n_group) {
    return (n_group <= 4) ? 2 : ((n_group <= 8) ? 3 : ((n_group <= 16) ? 4 : 5));
}

template <typename T, bool USE_SMEM, typename RowsPtr>
static inline void top_k_rows_grouped_mask_impl(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst,
        RowsPtr             rows_of,
        threadgroup  uint   sh_sg_count[2][8],
        int g, int i2, int i3,
        int tiitg, ushort tiisg, ushort sgitg) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int N_SG       = BLOCK_SIZE / N_SIMDWIDTH;

    // Pack per-query visibility masks: 8 picks x 4b (n_group<=4), 4 x 8b (<=8), 2 x 16b (<=16), 1 x 32b (<=32)
    const int shift_bits = top_k_rows_mask_shift_bits(args.n_group);
    const int ppw        = 32 >> shift_bits;
    const int ppw_shift  = 5 - shift_bits;
    const int ppw_mask   = ppw - 1;
    const uint32_t entry_mask = (shift_bits == 5) ? 0xFFFFFFFFu : ((1u << (1 << shift_bits)) - 1u);
    const uint64_t n_words    = ((uint64_t) max(args.n_pick, 0) + (uint64_t) (ppw - 1)) >> ppw_shift;

    for (uint64_t w = (uint64_t) tiitg; w < n_words; w += BLOCK_SIZE) {
        atomic_store_explicit(&rows_of[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(USE_SMEM ? mem_flags::mem_threadgroup : mem_flags::mem_device);

    const int n_rows_in_group = min(args.n_group, args.ne1 - g * args.n_group);
    const int total_k = n_rows_in_group * args.n_top;
    for (int k = tiitg; k < total_k; k += BLOCK_SIZE) {
        const int j  = k / args.n_top;
        const int kk = k % args.n_top;
        const int i1 = g * args.n_group + j;
        const int32_t p = *(device const int32_t *) (top_k + (uint64_t) kk * args.nbk0 + (uint64_t) i1 * args.nbk1 + (uint64_t) i2 * args.nbk2 + (uint64_t) i3 * args.nbk3);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_rows_has_score) {
            const float s = *(device const float *) (score + (uint64_t) p * args.nbs0 + (uint64_t) i1 * args.nbs1 + (uint64_t) i2 * args.nbs2 + (uint64_t) i3 * args.nbs3);
            if (!top_k_rows_is_live(s)) {
                continue;
            }
        }
        const int bit_off = (p & ppw_mask) << shift_bits;
        atomic_fetch_or_explicit(&rows_of[p >> ppw_shift], (1u << j) << bit_off, memory_order_relaxed);
    }
    threadgroup_barrier(USE_SMEM ? mem_flags::mem_threadgroup : mem_flags::mem_device);

    device char * dst_base = dst + (uint64_t) i2 * args.nb2 + (uint64_t) i3 * args.nb3;

    // Compact marked picks in ascending pick order, one packed word per thread
    int n_listed = 0;
    int iter = 0;
    for (uint64_t w0 = 0; w0 < n_words; w0 += BLOCK_SIZE, ++iter) {
        const uint64_t w_idx = w0 + (uint64_t) tiitg;
        const uint32_t word = (w_idx < n_words) ? atomic_load_explicit(&rows_of[w_idx], memory_order_relaxed) : 0u;
        uint local_cnt = 0u;
        if (word != 0u) {
            for (int s = 0; s < ppw; ++s) {
                const uint32_t rows = (word >> (s << shift_bits)) & entry_mask;
                local_cnt += (rows != 0u) ? 1u : 0u;
            }
        }

        const uint sg_prefix = simd_prefix_exclusive_sum(local_cnt);
        const uint sg_total  = simd_sum(local_cnt);
        const int parity = iter & 1;
        if (tiisg == 0) {
            sh_sg_count[parity][sgitg] = sg_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint before = 0;
        uint total  = 0;
        FOR_UNROLL (ushort s = 0; s < N_SG; ++s) {
            before += (s < sgitg) ? sh_sg_count[parity][s] : 0u;
            total  += sh_sg_count[parity][s];
        }

        if (word != 0u) {
            int out_idx = n_listed + (int) (before + sg_prefix);
            const int p_base = (int) (w_idx << ppw_shift);
            for (int s = 0; s < ppw; ++s) {
                const uint32_t rows = (word >> (s << shift_bits)) & entry_mask;
                if (rows != 0u) {
                    top_k_rows_emit_mask_block<T>(args, blocks, dst_base, g, out_idx * args.n_blk, p_base + s, rows);
                    ++out_idx;
                }
            }
        }
        n_listed += (int) total;
    }

    // Coalesced row-major write of extra cells and trailing padding
    const int e_extra = n_listed * args.n_blk;
    for (int j = 0; j < args.n_group; ++j) {
        const int i1 = g * args.n_group + j;
        device T * dst_row = (device T *) (dst_base + (uint64_t) i1 * args.nb1);
        if (FC_top_k_rows_has_extra) {
            const int e_keep_0 = e_extra + j * args.n_extra;
            const int e_keep_1 = e_keep_0 + args.n_extra;
            for (int e = e_extra + tiitg; e < args.n_res; e += BLOCK_SIZE) {
                bool keep = false;
                if (e >= e_keep_0 && e < e_keep_1 && i1 < args.ne1) {
                    const int ii = e - e_keep_0;
                    const int32_t c = *(device const int32_t *) (extra + (uint64_t) ii * args.nbe0 + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3);
                    keep = (c >= 0 && c < args.n_kv);
                }
                dst_row[e] = keep ? T(0.0f) : T(-INFINITY);
            }
        } else {
            for (int e = e_extra + tiitg; e < args.n_res; e += BLOCK_SIZE) {
                dst_row[e] = T(-INFINITY);
            }
        }
    }
}

// Grouped (2 <= n_group <= 32): one threadgroup of 256 threads per group of n_group rows
template <typename T>
kernel void kernel_top_k_rows_grouped(
        constant ggml_metal_kargs_top_k_rows & args,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        device        char * scratch,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int g  = (int) tgpig.x;
    const int i2 = (int) tgpig.y;
    const int i3 = (int) tgpig.z;

    threadgroup uint sh_sg_count[2][8];

    const int shift_bits = top_k_rows_mask_shift_bits(args.n_group);
    const int ppw_shift  = 5 - shift_bits;
    const uint64_t n_words_mask = ((uint64_t) max(args.n_pick, 0) + (uint64_t) (32u >> shift_bits) - 1ull) >> ppw_shift;

    if (FC_top_k_rows_use_smem) {
        threadgroup atomic_uint * rows_of = (threadgroup atomic_uint *) shmem;
        top_k_rows_grouped_mask_impl<T, true>(
            args, top_k, score, blocks, extra, dst, rows_of, sh_sg_count,
            g, i2, i3, (int) tiitg, tiisg, sgitg);
    } else {
        const uint64_t ig = ((uint64_t) i3 * (uint64_t) args.ne2 + (uint64_t) i2) * (uint64_t) args.n_grp1 + (uint64_t) g;
        device atomic_uint * rows_of = (device atomic_uint *) scratch + ig * n_words_mask;
        top_k_rows_grouped_mask_impl<T, false>(
            args, top_k, score, blocks, extra, dst, rows_of, sh_sg_count,
            g, i2, i3, (int) tiitg, tiisg, sgitg);
    }
}

[[host_name("kernel_top_k_rows_grouped_i32")]]
kernel void kernel_top_k_rows_grouped_i32(
        constant ggml_metal_kargs_top_k_rows & args,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst,
        device        char * scratch,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int g  = (int) tgpig.x;
    const int i2 = (int) tgpig.y;
    const int i3 = (int) tgpig.z;

    threadgroup uint sh_sg_count[2][8];

    const uint64_t n_words_i32 = ((uint64_t) max(args.n_pick, 0) + 31ull) >> 5;

    if (FC_top_k_rows_use_smem) {
        threadgroup atomic_uint * rows_of = (threadgroup atomic_uint *) shmem;
        top_k_rows_grouped_i32_impl<true>(
            args, top_k, score, blocks, extra, dst, rows_of, sh_sg_count,
            g, i2, i3, (int) tiitg, tiisg, sgitg);
    } else {
        const uint64_t ig = ((uint64_t) i3 * (uint64_t) args.ne2 + (uint64_t) i2) * (uint64_t) args.n_grp1 + (uint64_t) g;
        device atomic_uint * rows_of = (device atomic_uint *) scratch + ig * n_words_i32;
        top_k_rows_grouped_i32_impl<false>(
            args, top_k, score, blocks, extra, dst, rows_of, sh_sg_count,
            g, i2, i3, (int) tiitg, tiisg, sgitg);
    }
}

typedef decltype(kernel_top_k_rows_grouped<half>)    kernel_top_k_rows_grouped_h_t;
typedef decltype(kernel_top_k_rows_grouped<float>)   kernel_top_k_rows_grouped_f_t;

template [[host_name("kernel_top_k_rows_grouped_f16")]] kernel kernel_top_k_rows_grouped_h_t kernel_top_k_rows_grouped<half>;
template [[host_name("kernel_top_k_rows_grouped_f32")]] kernel kernel_top_k_rows_grouped_f_t kernel_top_k_rows_grouped<float>;

// Dual-output ungrouped (n_group == 1): computes bitonic sort once and writes both I32 list and mask
template <typename T>
kernel void kernel_top_k_rows_dual(
        constant ggml_metal_kargs_top_k_rows & args,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst_i32,
        device        char * dst_mask,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        uint3  tpitg [[thread_position_in_threadgroup]],
        uint3  ntg_m [[threads_per_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int i1 = (int) tgpig.y;
    const int i2 = (int) tgpig.z % args.ne2;
    const int i3 = (int) tgpig.z / args.ne2;

    const int tid = (int) tpitg.x;
    const int ntg = (int) ntg_m.x;

    device const char    * top_k_row    = top_k + (uint64_t) i1 * args.nbk1 + (uint64_t) i2 * args.nbk2 + (uint64_t) i3 * args.nbk3;
    device       int32_t * dst_i32_row  = (device int32_t *) (dst_i32  + (uint64_t) i1 * args.nb1_i32 + (uint64_t) i2 * args.nb2_i32 + (uint64_t) i3 * args.nb3_i32);
    device       T       * dst_mask_row = (device T       *) (dst_mask + (uint64_t) i1 * args.nb1     + (uint64_t) i2 * args.nb2     + (uint64_t) i3 * args.nb3);

    threadgroup int32_t * picks = (threadgroup int32_t *) shmem;

    if (FC_top_k_rows_use_smem) {
        int n_pow2 = 1;
        while (n_pow2 < args.n_top) {
            n_pow2 <<= 1;
        }

        for (int j = tid; j < args.n_top; j += ntg) {
            picks[j] = *(device const int32_t *) (top_k_row + (uint64_t) j * args.nbk0);
        }
        for (int j = args.n_top + tid; j < n_pow2; j += ntg) {
            picks[j] = INT_MAX;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        top_k_rows_bitonic_sort(picks, n_pow2, tid, ntg, tiisg, sgitg);

        const int n_top_blk = args.n_top * args.n_blk;
        device const char * score_row = score + (uint64_t) i1 * args.nbs1 + (uint64_t) i2 * args.nbs2 + (uint64_t) i3 * args.nbs3;

        for (int k = tid; k < args.n_top; k += ntg) {
            const int32_t p = picks[k];
            bool live = (p >= 0 && p < args.n_pick);
            if (live && FC_top_k_rows_has_score) {
                const float s = *(device const float *) (score_row + (uint64_t) p * args.nbs0);
                live = top_k_rows_is_live(s);
            }

            const int e0 = k * args.n_blk;
            if (!live) {
                for (int i = 0; i < args.n_blk && e0 + i < args.n_res; ++i) {
                    dst_i32_row[e0 + i]  = -1;
                    dst_mask_row[e0 + i] = T(-INFINITY);
                }
            } else if (FC_top_k_rows_has_blocks) {
                device const char * blk_col = blocks + (uint64_t) p * args.nbb1;
                for (int i = 0; i < args.n_blk && e0 + i < args.n_res; ++i) {
                    int32_t c = *(device const int32_t *) (blk_col + (uint64_t) i * args.nbb0);
                    if (c < 0 || c >= args.n_kv) {
                        c = -1;
                    }
                    dst_i32_row[e0 + i]  = c;
                    dst_mask_row[e0 + i] = (c >= 0) ? T(0.0f) : T(-INFINITY);
                }
            } else {
                const int32_t c = (p >= 0 && p < args.n_kv) ? p : -1;
                const T mval = (c >= 0) ? T(0.0f) : T(-INFINITY);
                for (int i = 0; i < args.n_blk && e0 + i < args.n_res; ++i) {
                    dst_i32_row[e0 + i]  = c;
                    dst_mask_row[e0 + i] = mval;
                }
            }
        }

        int e_pad = n_top_blk;
        if (FC_top_k_rows_has_extra) {
            device const char * extra_row = extra + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3;
            for (int i = tid; i < args.n_extra; i += ntg) {
                if (n_top_blk + i < args.n_res) {
                    int32_t c = *(device const int32_t *) (extra_row + (uint64_t) i * args.nbe0);
                    if (c < 0 || c >= args.n_kv) {
                        c = -1;
                    }
                    dst_i32_row[n_top_blk + i]  = c;
                    dst_mask_row[n_top_blk + i] = (c >= 0) ? T(0.0f) : T(-INFINITY);
                }
            }
            e_pad += args.n_extra;
        }
        for (int e = e_pad + tid; e < args.n_res; e += ntg) {
            dst_i32_row[e]  = -1;
            dst_mask_row[e] = T(-INFINITY);
        }
        return;
    }

    for (int j = tid; j < args.n_top; j += ntg) {
        picks[j] = *(device const int32_t *) (top_k_row + (uint64_t) j * args.nbk0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int e = (int) tgpig.x * ntg + tid;
    if (e >= args.n_res) {
        return;
    }

    int32_t c = -1;
    int     d = e;
    const int n_top_blk = args.n_top * args.n_blk;
    if (e < n_top_blk) {
        const int     k = e / args.n_blk;
        const int32_t p = picks[k];

        int r = 0;
        for (int j = 0; j < args.n_top; ++j) {
            const int32_t pj = picks[j];
            r += (pj < p || (pj == p && j < k)) ? 1 : 0;
        }
        d = r * args.n_blk + (e % args.n_blk);

        bool live = (p >= 0 && p < args.n_pick);
        if (live && FC_top_k_rows_has_score) {
            const float s = *(device const float *) (score + (uint64_t) p * args.nbs0 + (uint64_t) i1 * args.nbs1 + (uint64_t) i2 * args.nbs2 + (uint64_t) i3 * args.nbs3);
            live = top_k_rows_is_live(s);
        }
        if (live) {
            c = FC_top_k_rows_has_blocks
                ? *(device const int32_t *) (blocks + (uint64_t) (e % args.n_blk) * args.nbb0 + (uint64_t) p * args.nbb1)
                : p;
        }
    } else if (FC_top_k_rows_has_extra && e < n_top_blk + args.n_extra) {
        c = *(device const int32_t *) (extra + (uint64_t) (e - n_top_blk) * args.nbe0 + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3);
    }

    if (c < 0 || c >= args.n_kv) {
        c = -1;
    }

    if (d < args.n_res) {
        dst_i32_row[d]  = c;
        dst_mask_row[d] = (c >= 0) ? T(0.0f) : T(-INFINITY);
    }
}

typedef decltype(kernel_top_k_rows_dual<half>)  kernel_top_k_rows_dual_h_t;
typedef decltype(kernel_top_k_rows_dual<float>) kernel_top_k_rows_dual_f_t;

template [[host_name("kernel_top_k_rows_dual_f16")]] kernel kernel_top_k_rows_dual_h_t kernel_top_k_rows_dual<half>;
template [[host_name("kernel_top_k_rows_dual_f32")]] kernel kernel_top_k_rows_dual_f_t kernel_top_k_rows_dual<float>;

template <typename T, bool USE_SMEM, typename RowsPtr>
static inline void top_k_rows_grouped_dual_impl(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst_i32,
        device       char * dst_mask,
        RowsPtr             rows_of,
        threadgroup  uint   sh_sg_count[2][8],
        int g, int i2, int i3,
        int tiitg, ushort tiisg, ushort sgitg) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int N_SG       = BLOCK_SIZE / N_SIMDWIDTH;

    const int shift_bits = top_k_rows_mask_shift_bits(args.n_group);
    const int ppw        = 32 >> shift_bits;
    const int ppw_shift  = 5 - shift_bits;
    const int ppw_mask   = ppw - 1;
    const uint32_t entry_mask = (shift_bits == 5) ? 0xFFFFFFFFu : ((1u << (1 << shift_bits)) - 1u);
    const uint64_t n_words    = ((uint64_t) max(args.n_pick, 0) + (uint64_t) (ppw - 1)) >> ppw_shift;

    for (uint64_t w = (uint64_t) tiitg; w < n_words; w += BLOCK_SIZE) {
        atomic_store_explicit(&rows_of[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(USE_SMEM ? mem_flags::mem_threadgroup : mem_flags::mem_device);

    const int n_rows_in_group = min(args.n_group, args.ne1 - g * args.n_group);
    const int total_k = n_rows_in_group * args.n_top;
    for (int k = tiitg; k < total_k; k += BLOCK_SIZE) {
        const int j  = k / args.n_top;
        const int kk = k % args.n_top;
        const int i1 = g * args.n_group + j;
        const int32_t p = *(device const int32_t *) (top_k + (uint64_t) kk * args.nbk0 + (uint64_t) i1 * args.nbk1 + (uint64_t) i2 * args.nbk2 + (uint64_t) i3 * args.nbk3);
        if (p < 0 || p >= args.n_pick) {
            continue;
        }
        if (FC_top_k_rows_has_score) {
            const float s = *(device const float *) (score + (uint64_t) p * args.nbs0 + (uint64_t) i1 * args.nbs1 + (uint64_t) i2 * args.nbs2 + (uint64_t) i3 * args.nbs3);
            if (!top_k_rows_is_live(s)) {
                continue;
            }
        }
        const int bit_off = (p & ppw_mask) << shift_bits;
        atomic_fetch_or_explicit(&rows_of[p >> ppw_shift], (1u << j) << bit_off, memory_order_relaxed);
    }
    threadgroup_barrier(USE_SMEM ? mem_flags::mem_threadgroup : mem_flags::mem_device);

    device int32_t * dst_i32_row  = (device int32_t *) (dst_i32  + (uint64_t) g * args.nb1_i32 + (uint64_t) i2 * args.nb2_i32 + (uint64_t) i3 * args.nb3_i32);
    device char    * dst_mask_base = dst_mask + (uint64_t) i2 * args.nb2 + (uint64_t) i3 * args.nb3;

    int n_listed = 0;
    int iter = 0;
    for (uint64_t w0 = 0; w0 < n_words; w0 += BLOCK_SIZE, ++iter) {
        const uint64_t w_idx = w0 + (uint64_t) tiitg;
        const uint32_t word = (w_idx < n_words) ? atomic_load_explicit(&rows_of[w_idx], memory_order_relaxed) : 0u;
        uint local_cnt = 0u;
        if (word != 0u) {
            for (int s = 0; s < ppw; ++s) {
                const uint32_t rows = (word >> (s << shift_bits)) & entry_mask;
                local_cnt += (rows != 0u) ? 1u : 0u;
            }
        }

        const uint sg_prefix = simd_prefix_exclusive_sum(local_cnt);
        const uint sg_total  = simd_sum(local_cnt);
        const int parity = iter & 1;
        if (tiisg == 0) {
            sh_sg_count[parity][sgitg] = sg_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint before = 0;
        uint total  = 0;
        FOR_UNROLL (ushort s = 0; s < N_SG; ++s) {
            before += (s < sgitg) ? sh_sg_count[parity][s] : 0u;
            total  += sh_sg_count[parity][s];
        }

        if (word != 0u) {
            int out_idx = n_listed + (int) (before + sg_prefix);
            const int p_base = (int) (w_idx << ppw_shift);
            for (int s = 0; s < ppw; ++s) {
                const uint32_t rows = (word >> (s << shift_bits)) & entry_mask;
                if (rows != 0u) {
                    const int e0 = out_idx * args.n_blk;
                    top_k_rows_emit_i32_block(args, blocks, dst_i32_row, e0, p_base + s);
                    top_k_rows_emit_mask_block<T>(args, blocks, dst_mask_base, g, e0, p_base + s, rows);
                    ++out_idx;
                }
            }
        }
        n_listed += (int) total;
    }

    const int e_extra = n_listed * args.n_blk;
    if (FC_top_k_rows_has_extra) {
        const int total_extra = args.n_group * args.n_extra;
        for (int k = tiitg; k < total_extra; k += BLOCK_SIZE) {
            if (e_extra + k < args.n_res) {
                const int j  = k / args.n_extra;
                const int ii = k % args.n_extra;
                const int i1 = g * args.n_group + j;
                const int32_t c = (i1 < args.ne1)
                    ? *(device const int32_t *) (extra + (uint64_t) ii * args.nbe0 + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3)
                    : -1;
                dst_i32_row[e_extra + k] = (c >= 0 && c < args.n_kv) ? c : -1;
            }
        }
    }
    for (int e = e_extra + args.n_group * args.n_extra + tiitg; e < args.n_res; e += BLOCK_SIZE) {
        dst_i32_row[e] = -1;
    }

    for (int j = 0; j < args.n_group; ++j) {
        const int i1 = g * args.n_group + j;
        device T * dst_row = (device T *) (dst_mask_base + (uint64_t) i1 * args.nb1);
        if (FC_top_k_rows_has_extra) {
            const int e_keep_0 = e_extra + j * args.n_extra;
            const int e_keep_1 = e_keep_0 + args.n_extra;
            for (int e = e_extra + tiitg; e < args.n_res; e += BLOCK_SIZE) {
                bool keep = false;
                if (e >= e_keep_0 && e < e_keep_1 && i1 < args.ne1) {
                    const int ii = e - e_keep_0;
                    const int32_t c = *(device const int32_t *) (extra + (uint64_t) ii * args.nbe0 + (uint64_t) i1 * args.nbe1 + (uint64_t) i2 * args.nbe2 + (uint64_t) i3 * args.nbe3);
                    keep = (c >= 0 && c < args.n_kv);
                }
                dst_row[e] = keep ? T(0.0f) : T(-INFINITY);
            }
        } else {
            for (int e = e_extra + tiitg; e < args.n_res; e += BLOCK_SIZE) {
                dst_row[e] = T(-INFINITY);
            }
        }
    }
}

// Dual-output grouped (2 <= n_group <= 32): single packed visibility bitmap drives both I32 list and mask
template <typename T>
kernel void kernel_top_k_rows_grouped_dual(
        constant ggml_metal_kargs_top_k_rows & args,
        device const  char * top_k,
        device const  char * score,
        device const  char * blocks,
        device const  char * extra,
        device        char * dst_i32,
        device        char * dst_mask,
        device        char * scratch,
        threadgroup   char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int g  = (int) tgpig.x;
    const int i2 = (int) tgpig.y;
    const int i3 = (int) tgpig.z;

    threadgroup uint sh_sg_count[2][8];

    const int shift_bits = top_k_rows_mask_shift_bits(args.n_group);
    const int ppw_shift  = 5 - shift_bits;
    const uint64_t n_words_mask = ((uint64_t) max(args.n_pick, 0) + (uint64_t) (32u >> shift_bits) - 1ull) >> ppw_shift;

    if (FC_top_k_rows_use_smem) {
        threadgroup atomic_uint * rows_of = (threadgroup atomic_uint *) shmem;
        top_k_rows_grouped_dual_impl<T, true>(
            args, top_k, score, blocks, extra, dst_i32, dst_mask, rows_of, sh_sg_count,
            g, i2, i3, (int) tiitg, tiisg, sgitg);
    } else {
        const uint64_t ig = ((uint64_t) i3 * (uint64_t) args.ne2 + (uint64_t) i2) * (uint64_t) args.n_grp1 + (uint64_t) g;
        device atomic_uint * rows_of = (device atomic_uint *) scratch + ig * n_words_mask;
        top_k_rows_grouped_dual_impl<T, false>(
            args, top_k, score, blocks, extra, dst_i32, dst_mask, rows_of, sh_sg_count,
            g, i2, i3, (int) tiitg, tiisg, sgitg);
    }
}

typedef decltype(kernel_top_k_rows_grouped_dual<half>)  kernel_top_k_rows_grouped_dual_h_t;
typedef decltype(kernel_top_k_rows_grouped_dual<float>) kernel_top_k_rows_grouped_dual_f_t;

template [[host_name("kernel_top_k_rows_grouped_dual_f16")]] kernel kernel_top_k_rows_grouped_dual_h_t kernel_top_k_rows_grouped_dual<half>;
template [[host_name("kernel_top_k_rows_grouped_dual_f32")]] kernel kernel_top_k_rows_grouped_dual_f_t kernel_top_k_rows_grouped_dual<float>;
