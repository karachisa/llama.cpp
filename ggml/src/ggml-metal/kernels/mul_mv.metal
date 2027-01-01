#include "common.h"
#include "dequantize.h"
// Q1_0 dot product: dot = d * (2 * Σ(yl[i] where bit=1) - sumy)
inline float block_q_n_dot_y(device const block_q1_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + il / 8;
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];

    float acc = 0.0f;

    acc += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc += select(0.0f, yl[ 1], bool(b0 & 0x02));
    acc += select(0.0f, yl[ 2], bool(b0 & 0x04));
    acc += select(0.0f, yl[ 3], bool(b0 & 0x08));
    acc += select(0.0f, yl[ 4], bool(b0 & 0x10));
    acc += select(0.0f, yl[ 5], bool(b0 & 0x20));
    acc += select(0.0f, yl[ 6], bool(b0 & 0x40));
    acc += select(0.0f, yl[ 7], bool(b0 & 0x80));

    acc += select(0.0f, yl[ 8], bool(b1 & 0x01));
    acc += select(0.0f, yl[ 9], bool(b1 & 0x02));
    acc += select(0.0f, yl[10], bool(b1 & 0x04));
    acc += select(0.0f, yl[11], bool(b1 & 0x08));
    acc += select(0.0f, yl[12], bool(b1 & 0x10));
    acc += select(0.0f, yl[13], bool(b1 & 0x20));
    acc += select(0.0f, yl[14], bool(b1 & 0x40));
    acc += select(0.0f, yl[15], bool(b1 & 0x80));

    return qb_curr->d * (2.0f * acc - sumy);
}

// Q2_0 dot: d * (sum_lo(y) + 2*sum_hi(y) - sumy) via per-bit conditional adds
inline float block_q_n_dot_y(device const block_q2_0 * qb_curr, float sumy, thread float * yl, int il) {
    device const uint8_t * qs = qb_curr->qs + (il / 4);
    const uint8_t b0 = qs[0];
    const uint8_t b1 = qs[1];
    const uint8_t b2 = qs[2];
    const uint8_t b3 = qs[3];

    // Accumulate where low bit is set (bits 0,2,4,6 of each byte)
    float acc_lo = 0.0f;
    acc_lo += select(0.0f, yl[ 0], bool(b0 & 0x01));
    acc_lo += select(0.0f, yl[ 1], bool(b0 & 0x04));
    acc_lo += select(0.0f, yl[ 2], bool(b0 & 0x10));
    acc_lo += select(0.0f, yl[ 3], bool(b0 & 0x40));
    acc_lo += select(0.0f, yl[ 4], bool(b1 & 0x01));
    acc_lo += select(0.0f, yl[ 5], bool(b1 & 0x04));
    acc_lo += select(0.0f, yl[ 6], bool(b1 & 0x10));
    acc_lo += select(0.0f, yl[ 7], bool(b1 & 0x40));
    acc_lo += select(0.0f, yl[ 8], bool(b2 & 0x01));
    acc_lo += select(0.0f, yl[ 9], bool(b2 & 0x04));
    acc_lo += select(0.0f, yl[10], bool(b2 & 0x10));
    acc_lo += select(0.0f, yl[11], bool(b2 & 0x40));
    acc_lo += select(0.0f, yl[12], bool(b3 & 0x01));
    acc_lo += select(0.0f, yl[13], bool(b3 & 0x04));
    acc_lo += select(0.0f, yl[14], bool(b3 & 0x10));
    acc_lo += select(0.0f, yl[15], bool(b3 & 0x40));

    // Accumulate where high bit is set (bits 1,3,5,7 of each byte)
    float acc_hi = 0.0f;
    acc_hi += select(0.0f, yl[ 0], bool(b0 & 0x02));
    acc_hi += select(0.0f, yl[ 1], bool(b0 & 0x08));
    acc_hi += select(0.0f, yl[ 2], bool(b0 & 0x20));
    acc_hi += select(0.0f, yl[ 3], bool(b0 & 0x80));
    acc_hi += select(0.0f, yl[ 4], bool(b1 & 0x02));
    acc_hi += select(0.0f, yl[ 5], bool(b1 & 0x08));
    acc_hi += select(0.0f, yl[ 6], bool(b1 & 0x20));
    acc_hi += select(0.0f, yl[ 7], bool(b1 & 0x80));
    acc_hi += select(0.0f, yl[ 8], bool(b2 & 0x02));
    acc_hi += select(0.0f, yl[ 9], bool(b2 & 0x08));
    acc_hi += select(0.0f, yl[10], bool(b2 & 0x20));
    acc_hi += select(0.0f, yl[11], bool(b2 & 0x80));
    acc_hi += select(0.0f, yl[12], bool(b3 & 0x02));
    acc_hi += select(0.0f, yl[13], bool(b3 & 0x08));
    acc_hi += select(0.0f, yl[14], bool(b3 & 0x20));
    acc_hi += select(0.0f, yl[15], bool(b3 & 0x80));

    return qb_curr->d * (acc_lo + 2.0f * acc_hi - sumy);
}

// function for calculate inner product between half a q4_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 1 + il/2);

    for (int i = 0; i < 8; i += 2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (sumy * -8.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q4_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q4 quants begin (0 or QK4_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q4_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs = ((device const uint16_t *) qb_curr + 2 + il/2);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * (qs[i / 2] & 0x000F);
        acc[1] += yl[i + 1] * (qs[i / 2] & 0x0F00);
        acc[2] += yl[i + 8] * (qs[i / 2] & 0x00F0);
        acc[3] += yl[i + 9] * (qs[i / 2] & 0xF000);
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

// function for calculate inner product between half a q5_0 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_0/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_0 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 3 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (sumy * -16.f + acc[0] + acc[1] + acc[2] + acc[3]);
}

// function for calculate inner product between half a q5_1 block and 16 floats (yl), sumy is SUM(yl[i])
// il indicates where the q5 quants begin (0 or QK5_1/4)
// we assume that the yl's have been multiplied with the appropriate scale factor
// that corresponds to the missing bit shifts (1, 1/16, 1/256, 1/4096)
inline float block_q_n_dot_y(device const block_q5_1 * qb_curr, float sumy, thread float * yl, int il) {
    float d = qb_curr->d;
    float m = qb_curr->m;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    device const uint16_t * qs =  ((device const uint16_t *)qb_curr + 4 + il/2);
           const uint32_t   qh = *((device const uint32_t *)qb_curr->qh);

    for (int i = 0; i < 8; i+=2) {
        acc[0] += yl[i + 0] * ((qs[i / 2] & 0x000F) | ((qh >> (i+0+il        ) << 4 ) & 0x00010));
        acc[1] += yl[i + 1] * ((qs[i / 2] & 0x0F00) | ((qh >> (i+1+il        ) << 12) & 0x01000));
        acc[2] += yl[i + 8] * ((qs[i / 2] & 0x00F0) | ((qh >> (i+0+il+QK5_0/2) << 8 ) & 0x00100));
        acc[3] += yl[i + 9] * ((qs[i / 2] & 0xF000) | ((qh >> (i+1+il+QK5_0/2) << 16) & 0x10000));
    }

    return d * (acc[0] + acc[1] + acc[2] + acc[3]) + sumy * m;
}

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];
constant short FC_mul_mv_ne12  [[function_constant(FC_MUL_MV + 2)]];
constant short FC_mul_mv_r2    [[function_constant(FC_MUL_MV + 3)]];
constant short FC_mul_mv_r3    [[function_constant(FC_MUL_MV + 4)]];
constant bool  FC_mul_mv_split        [[function_constant(FC_MUL_MV + 5)]];
constant bool  FC_mul_mv_write_scale  [[function_constant(FC_MUL_MV + 6)]];
constant bool  FC_mul_mv_single_batch [[function_constant(FC_MUL_MV + 7)]];
constant bool  FC_mul_mv_nb2          [[function_constant(FC_MUL_MV + 8)]];

static inline void helper_mv_store_scale_silu(
        device char * dst_lo,
        device char * dst_sc,
        uint64_t off_lo,
        uint64_t off_sc,
        int r0,
        int lo_off,
        int lo_ne0,
        float scale,
        float tot,
        bool write_scale) {
    const float scaled = scale * tot;
    if (write_scale) {
        *((device float *) (dst_sc + off_sc) + r0) = scaled;
    }
    if (r0 >= lo_off && r0 < lo_off + lo_ne0) {
        *((device float *) (dst_lo + off_lo) + (r0 - lo_off)) = scaled / (1.0f + exp(-scaled));
    }
}

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    if (FC_mul_mv_nsg == 1) {
        for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
            const float tot = simd_sum(sumf[row]);
            if (tiisg == 0) {
                dst_f32[r0 + row] = tot;
            }
        }
        return;
    }

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;
        sumf[row] = simd_sum(sumf[row]);
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
            const float val = tiisg < (ushort) FC_mul_mv_nsg ? shmem_f32[row][tiisg] : 0.0f;
            const float tot = simd_sum(val);

            if (tiisg == 0) {
                dst_f32[r0 + row] = tot;
            }
        }
    }
}

template<typename block_q_type, short NR0, typename args_t>
void mul_vec_q_n_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 16;

    const int nb = args.ne00/QK4_0;

    const int r0 = (tgpig.x*NSG + sgitg)*NR0;
  //const int r0 =  tgpig.x*NR0;
    const int r1 =  tgpig.y;
    const int im =  tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q_type * x = (device const block_q_type *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q_type * ax[NR0];
    FOR_UNROLL (int row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q_type *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = {0.f};

    const short ix = (tiisg/(NW/NQ));
    const short il = (tiisg%(NW/NQ))*8;

    //const int ib0 = sgitg*NQ + ix;
    const int ib0 = ix;

    float yl[16]; // src1 vector cache

    //device const float * yb = y + ix*QK4_0 + il;
    device const float * yb = y + ib0*QK4_0 + il;

    // each thread in a SIMD group deals with half a block.
    //for (int ib = ib0; ib < nb; ib += NSG*NQ) {
    for (int ib = ib0; ib < nb; ib += NQ) {
        float sumy[2] = { 0.f, 0.f };

        FOR_UNROLL (short i = 0; i < 8; i += 2) {
            sumy[0]  += yb[i +  0] + yb[i +  1];
            yl[i + 0] = yb[i +  0];
            yl[i + 1] = yb[i +  1]/256.f;

            sumy[1]  += yb[i + 16] + yb[i + 17];
            yl[i + 8] = yb[i + 16]/16.f;
            yl[i + 9] = yb[i + 17]/4096.f;
        }

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy[0] + sumy[1], yl, il);
        }

        yb += QK4_0 * 16;
        //yb += NSG*NQ*QK4_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    //helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);

    for (int row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK1_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q1_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    const short ix = (tiisg/8);
    const short il = (tiisg%8)*16;

    device const float * yb = y + ix*QK1_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/8) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK1_0 * (N_SIMDWIDTH/8);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q1_0_f32")]]
kernel void kernel_mul_mv_q1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK2_0;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_q2_0 *) ((device char *) src0 + offset0);
    }

    float yl[16];
    float sumf[nr0] = {0.f};

    // group 64: 4 sub-blocks of 16 weights per Q2_0 block
    const short ix = (tiisg/4);
    const short il = (tiisg%4)*16;

    device const float * yb = y + ix*QK2_0 + il;

    for (int ib = ix; ib < nb; ib += N_SIMDWIDTH/4) {
        float sumy = 0.f;

        FOR_UNROLL (short i = 0; i < 16; i++) {
            yl[i] = yb[i];
            sumy += yb[i];
        }

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            sumf[row] += block_q_n_dot_y(ax[row] + ib, sumy, yl, il);
        }

        yb += QK2_0 * (N_SIMDWIDTH/4);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);

        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_q2_0_f32")]]
kernel void kernel_mul_mv_q2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q4_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
     mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_mul_mv_q5_1_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

static inline float mul_mv_q8_0_load_d(device const block_q8_0 * blk) {
    if ((((ulong) blk) & 1ul) == 0) {
        return (float) blk->d;
    }
    device const uint8_t * db = (device const uint8_t *) blk;
    return (float) as_type<half>((ushort) ((ushort) db[0] | ((ushort) db[1] << 8)));
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const block_q8_0 * x = (device const block_q8_0 *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    // pointers to src0 rows
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) r*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    // each thread in a SIMD group deals with NQ quants at a time
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*mul_mv_q8_0_load_d(&ax[row][ib]);
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Each simdgroup independently owns NR0=4 rows and loops over all K blocks without threadgroup reduction or barriers
[[host_name("kernel_mul_mv_q8_0_f32_sgr")]]
kernel void kernel_mul_mv_q8_0_f32_sgr(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 4;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;

    const int nb = args.ne00/QK8_0;
    const int r0 = (tgpig.x*FC_mul_mv_nsg + sgitg)*NR0;
    if (r0 >= args.ne01) {
        return;
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0_base = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1      = r1*args.nb11 + i12*args.nb12 + i13*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        ax[row] = (device const block_q8_0 *) (src0 + offset0_base + (uint64_t) r*args.nb01);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ); // 0..7
    const short il = tiisg%(NW/NQ); // 0..3

    device const float * yb = y + ix*QK8_0 + il*NQ;

    for (int ib = ix; ib < nb; ib += NQ) {
        const float4 y0 = float4(yb[0], yb[1], yb[2], yb[3]);
        const float4 y1 = float4(yb[4], yb[5], yb[6], yb[7]);

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            const float4 q0 = float4(qs[0], qs[1], qs[2], qs[3]);
            const float4 q1 = float4(qs[4], qs[5], qs[6], qs[7]);
            sumf[row] += (dot(q0, y0) + dot(q1, y1)) * mul_mv_q8_0_load_d(&ax[row][ib]);
        }

        yb += NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im*args.ne0*args.ne1 + (uint64_t) r1*args.ne0;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

// Dual-pointer paired Q8_0 SGR kernel for T = 1 (independent simdgroups, 4 rows/sg, zero shmem/barriers):
// dispatches two adjacent Q8_0 mat-vecs sharing src1 in one grid (2 * ceil(ne01 / (4 * NSG)) x ne11 x ne12 * ne13).
[[host_name("kernel_pair_q8_0_f32_sgr")]]
kernel void kernel_pair_q8_0_f32_sgr(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 4;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;

    const short NSG       = FC_mul_mv_nsg;
    const uint  nr0_tg    = (uint) NR0 * (uint) NSG;
    const uint  n_tg_half = ((uint) args.ne01 + nr0_tg - 1u) / nr0_tg;
    const bool  is_b      = (tgpig.x >= n_tg_half);
    const uint  gx        = is_b ? (tgpig.x - n_tg_half) : tgpig.x;

    const int r0 = (int) (gx * nr0_tg) + NR0 * (int) sgitg;
    if (r0 >= args.ne01) {
        return;
    }

    device const char * src0 = is_b ? src0_b : src0_a;
    device       char * dst  = is_b ? dst_b  : dst_a;

    const int nb = args.ne00 / QK8_0;
    const int r1 = (int) tgpig.y;
    const int im = (int) tgpig.z;

    const uint i12 = (uint) im % (uint) FC_mul_mv_ne12;
    const uint i13 = (uint) im / (uint) FC_mul_mv_ne12;

    const uint64_t offset0_base = (uint64_t) (i12 / (uint) FC_mul_mv_r2) * args.nb02
                                + (uint64_t) (i13 / (uint) FC_mul_mv_r3) * args.nb03;
    const uint64_t offset1      = (uint64_t) r1 * args.nb11
                                + (uint64_t) i12 * args.nb12
                                + (uint64_t) i13 * args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + (int) row, args.ne01 - 1);
        ax[row] = (device const block_q8_0 *) (src0 + offset0_base + (uint64_t) r * args.nb01);
    }

    float sumf[NR0] = { 0.f, 0.f, 0.f, 0.f };

    const short ix = tiisg / (NW / NQ); // 0..7
    const short il = tiisg % (NW / NQ); // 0..3

    device const float * yb = y + ix * QK8_0 + il * NQ;

    for (int ib = ix; ib < nb; ib += NQ) {
        const float4 y0 = float4(yb[0], yb[1], yb[2], yb[3]);
        const float4 y1 = float4(yb[4], yb[5], yb[6], yb[7]);

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il * NQ;
            const float4 q0 = float4(qs[0], qs[1], qs[2], qs[3]);
            const float4 q1 = float4(qs[4], qs[5], qs[6], qs[7]);
            sumf[row] += (dot(q0, y0) + dot(q1, y1)) * mul_mv_q8_0_load_d(&ax[row][ib]);
        }

        yb += NQ * QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1 + (uint64_t) r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + (int) row < args.ne01) {
            dst_f32[r0 + row] = tot;
        }
    }
}

// Multi-token (R1 = 2..4) Q8_0 mat-vec for small-M large-K matrices (e.g. [8192,260], [2048,64]):
// reads each block_q8_0 once across R1 tokens while splitting K across NSG simdgroups to fill all GPU cores
template<short NR0, short R1>
kernel void kernel_mul_mv_q8_0_f32_mt(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0_base = (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1_base = i12*args.nb12 + i13*args.nb13;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        ax[row] = (device const block_q8_0 *) (src0 + offset0_base + (uint64_t) r*args.nb01);
    }

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int   ib0 = sgitg*NQ + ix;

    device const float * yb[R1];
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        const int r1 = min((int) t, args.ne11 - 1);
        yb[t] = (device const float *) (src1 + offset1_base + (uint64_t) r1*args.nb11) + ib0*QK8_0 + il*NQ;
    }

    float sumf[NR0][R1];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            sumf[row][t] = 0.0f;
        }
    }

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        float4 y0[R1], y1[R1];
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            y0[t] = float4(yb[t][0], yb[t][1], yb[t][2], yb[t][3]);
            y1[t] = float4(yb[t][4], yb[t][5], yb[t][6], yb[t][7]);
            yb[t] += NSG*NQ*QK8_0;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            const float d = (float) ax[row][ib].d;
            const float4 q0 = float4(qs[0], qs[1], qs[2], qs[3]);
            const float4 q1 = float4(qs[4], qs[5], qs[6], qs[7]);

            FOR_UNROLL (short t = 0; t < R1; ++t) {
                sumf[row][t] += (dot(q0, y0[t]) + dot(q1, y1[t])) * d;
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            const float s = simd_sum(sumf[row][t]);
            if (tiisg == 0) {
                sh[(row*R1 + t)*NW + sgitg] = s;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        device float * dst_f32 = (device float *) dst + (uint64_t) im*args.ne0*args.ne1;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < args.ne01) {
                FOR_UNROLL (short t = 0; t < R1; ++t) {
                    const float val = tiisg < (ushort) NSG ? sh[(row*R1 + t)*NW + tiisg] : 0.0f;
                    const float tot = simd_sum(val);
                    if (tiisg == 0 && t < args.ne11) {
                        dst_f32[(uint64_t) t*args.ne0 + r0 + row] = tot;
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_mt<2, 2>) kernel_mul_mv_q8_0_mt_t;
template [[host_name("kernel_mul_mv_q8_0_f32_mt2")]] kernel kernel_mul_mv_q8_0_mt_t kernel_mul_mv_q8_0_f32_mt<2, 2>;
template [[host_name("kernel_mul_mv_q8_0_f32_mt3")]] kernel kernel_mul_mv_q8_0_mt_t kernel_mul_mv_q8_0_f32_mt<2, 3>;
template [[host_name("kernel_mul_mv_q8_0_f32_mt4")]] kernel kernel_mul_mv_q8_0_mt_t kernel_mul_mv_q8_0_f32_mt<2, 4>;

static inline float4 helper_mv_load_q8_4_as_f4(device const int8_t * qs) {
    device const ushort * qp = (device const ushort *) qs;
    const char2 c0 = as_type<char2>(qp[0]);
    const char2 c1 = as_type<char2>(qp[1]);
    return float4(c0.x, c0.y, c1.x, c1.y);
}

static inline float helper_mv_log1p_f32(float x) {
    const float y = x / (2.0f + x);
    const float y2 = y * y;
    float p = 1.0f / 13.0f;
    p = p * y2 + 1.0f / 11.0f;
    p = p * y2 + 1.0f / 9.0f;
    p = p * y2 + 1.0f / 7.0f;
    p = p * y2 + 1.0f / 5.0f;
    p = p * y2 + 1.0f / 3.0f;
    p = p * y2 + 1.0f;
    const float s = 2.0f * y * p;
    const float l = precise::log(1.0f + x);
    const float r = select(l, s, (x >= -0.5f) & (x <= 1.0f));
    return select(r, x, fabs(x) < 2.5e-38f);
}

// Standalone small-M large-K Q8_0 mat-vec (CONTIG_K, NR0=1, NQ=4, compact nsg*R1*4B shmem, parallel token reduce)
template<short R1>
kernel void kernel_mul_mv_q8_0_f32_ck4_nr1(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NQ = 4;
    const int nb = args.ne00 / QK8_0;
    const int r0 = (int) tgpig.x;
    if (r0 >= args.ne01) {
        return;
    }

    const int im = (int) tgpig.z;
    const uint i12 = (uint) im % (uint) FC_mul_mv_ne12;
    const uint i13 = (uint) im / (uint) FC_mul_mv_ne12;
    const uint64_t off0 = (i12 / (uint) FC_mul_mv_r2) * args.nb02 + (i13 / (uint) FC_mul_mv_r3) * args.nb03;
    const uint64_t off1 = i12 * args.nb12 + i13 * args.nb13;

    device const block_q8_0 * ax = (device const block_q8_0 *) (src0 + off0 + (uint64_t) r0 * args.nb01);

    const short ix = tiisg >> 3;
    const short il = tiisg & 7;
    const int per_sg   = (nb + NSG - 1) / NSG;
    const int ib_start = (int) sgitg * per_sg + ix;
    const int ib_end   = min(nb, ((int) sgitg + 1) * per_sg);
    const int ib_safe  = min(ib_start, nb - 1);

    device const float4 * yb[R1];
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        const int r1 = min((int) t, args.ne11 - 1);
        yb[t] = (device const float4 *) ((device const float *) (src1 + off1 + (uint64_t) r1 * args.nb11) + (uint64_t) ib_safe * QK8_0 + il * NQ);
    }

    float sumf[R1];
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        sumf[t] = 0.0f;
    }

    for (int ib = ib_start; ib < ib_end; ib += 4) {
        device const block_q8_0 * bp = ax + ib;
        const float d = (float) bp->d;
        const float4 q0 = helper_mv_load_q8_4_as_f4(bp->qs + il * NQ);
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            const float4 y0 = yb[t][0];
            yb[t] += 4 * (QK8_0 / 4);
            sumf[t] = fma(dot(q0, y0), d, sumf[t]);
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        const float s = simd_sum(sumf[t]);
        if (tiisg == 0) {
            sh[t * NSG + sgitg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * dst_f32 = (device float *) dst + (uint64_t) im * args.ne0 * args.ne1;
    for (short t = (short) sgitg; t < R1; t += NSG) {
        const float val = tiisg < (ushort) NSG ? sh[t * NSG + tiisg] : 0.0f;
        const float tot = simd_sum(val);
        if (tiisg == 0 && (int) t < args.ne11) {
            dst_f32[(uint64_t) t * args.ne0 + r0] = tot;
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_ck4_nr1<1>) kernel_mul_mv_q8_0_ck4_nr1_t;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_nr1_t1")]] kernel kernel_mul_mv_q8_0_ck4_nr1_t kernel_mul_mv_q8_0_f32_ck4_nr1<1>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_nr1_t2")]] kernel kernel_mul_mv_q8_0_ck4_nr1_t kernel_mul_mv_q8_0_f32_ck4_nr1<2>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_nr1_t3")]] kernel kernel_mul_mv_q8_0_ck4_nr1_t kernel_mul_mv_q8_0_f32_ck4_nr1<3>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_nr1_t4")]] kernel kernel_mul_mv_q8_0_ck4_nr1_t kernel_mul_mv_q8_0_f32_ck4_nr1<4>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_nr1_t5")]] kernel kernel_mul_mv_q8_0_ck4_nr1_t kernel_mul_mv_q8_0_f32_ck4_nr1<5>;

// Fused GDN ssm_ba Q8_0 matmul -> rows [0, half) write sigmoid to dst_beta, rows [half, ne01) write softplus(x+dt)*a to dst_gate
template<short R1>
kernel void kernel_mul_mv_q8_0_f32_ck4_gdn_ba(
        constant ggml_metal_kargs_mul_mv_gdn_ba & args,
        device const char * src0,
        device const char * src1,
        device const char * src_dt,
        device const char * src_a,
        device       char * dst_beta,
        device       char * dst_gate,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NQ = 4;
    const int nb = args.mv.ne00 / QK8_0;
    const int r0 = (int) tgpig.x;
    if (r0 >= args.mv.ne01) {
        return;
    }

    const int im = (int) tgpig.z;
    const uint i12 = (uint) im % (uint) FC_mul_mv_ne12;
    const uint i13 = (uint) im / (uint) FC_mul_mv_ne12;
    const uint64_t off0 = (i12 / (uint) FC_mul_mv_r2) * args.mv.nb02 + (i13 / (uint) FC_mul_mv_r3) * args.mv.nb03;
    const uint64_t off1 = i12 * args.mv.nb12 + i13 * args.mv.nb13;

    device const block_q8_0 * ax = (device const block_q8_0 *) (src0 + off0 + (uint64_t) r0 * args.mv.nb01);

    const short ix = tiisg >> 3;
    const short il = tiisg & 7;
    const int per_sg   = (nb + NSG - 1) / NSG;
    const int ib_start = (int) sgitg * per_sg + ix;
    const int ib_end   = min(nb, ((int) sgitg + 1) * per_sg);
    const int ib_safe  = min(ib_start, nb - 1);

    device const float4 * yb[R1];
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        const int r1 = min((int) t, args.mv.ne11 - 1);
        yb[t] = (device const float4 *) ((device const float *) (src1 + off1 + (uint64_t) r1 * args.mv.nb11) + (uint64_t) ib_safe * QK8_0 + il * NQ);
    }

    float sumf[R1];
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        sumf[t] = 0.0f;
    }

    for (int ib = ib_start; ib < ib_end; ib += 4) {
        device const block_q8_0 * bp = ax + ib;
        const float d = (float) bp->d;
        const float4 q0 = helper_mv_load_q8_4_as_f4(bp->qs + il * NQ);
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            const float4 y0 = yb[t][0];
            yb[t] += 4 * (QK8_0 / 4);
            sumf[t] = fma(dot(q0, y0), d, sumf[t]);
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        const float s = simd_sum(sumf[t]);
        if (tiisg == 0) {
            sh[t * NSG + sgitg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int half_m = args.mv.ne01 >> 1;
    const bool is_alpha = (r0 >= half_m);
    const int h = is_alpha ? (r0 - half_m) : r0;
    const float dt_h = is_alpha ? ((device const float *) src_dt)[h] : 0.0f;
    const float a_h  = is_alpha ? ((device const float *) src_a)[h]  : 0.0f;

    for (short t = (short) sgitg; t < R1; t += NSG) {
        const float val = tiisg < (ushort) NSG ? sh[t * NSG + tiisg] : 0.0f;
        const float tot = simd_sum(val);
        if (tiisg == 0 && (int) t < args.mv.ne11) {
            const uint64_t flat_b = (uint64_t) im * (uint64_t) args.mv.ne11 + (uint64_t) t;
            const uint64_t d2 = flat_b % (uint64_t) args.n_st;
            const uint64_t d3 = flat_b / (uint64_t) args.n_st;
            if (!is_alpha) {
                *(device float *) (dst_beta + d3 * args.nb_b3 + d2 * args.nb_b2 + (uint64_t) h * args.nb_b1) =
                    1.0f / (1.0f + exp(-tot));
            } else {
                const float v  = tot + dt_h;
                const float sp = select(helper_mv_log1p_f32(precise::exp(v)), v, v > 20.0f);
                *(device float *) (dst_gate + d3 * args.nb_g2 + d2 * args.nb_g1 + (uint64_t) h * sizeof(float)) =
                    sp * a_h;
            }
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_ck4_gdn_ba<1>) kernel_mul_mv_q8_0_ck4_gdn_ba_t;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_gdn_ba_t1")]] kernel kernel_mul_mv_q8_0_ck4_gdn_ba_t kernel_mul_mv_q8_0_f32_ck4_gdn_ba<1>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_gdn_ba_t2")]] kernel kernel_mul_mv_q8_0_ck4_gdn_ba_t kernel_mul_mv_q8_0_f32_ck4_gdn_ba<2>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_gdn_ba_t3")]] kernel kernel_mul_mv_q8_0_ck4_gdn_ba_t kernel_mul_mv_q8_0_f32_ck4_gdn_ba<3>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_gdn_ba_t4")]] kernel kernel_mul_mv_q8_0_ck4_gdn_ba_t kernel_mul_mv_q8_0_f32_ck4_gdn_ba<4>;
template [[host_name("kernel_mul_mv_q8_0_f32_ck4_gdn_ba_t5")]] kernel kernel_mul_mv_q8_0_ck4_gdn_ba_t kernel_mul_mv_q8_0_f32_ck4_gdn_ba<5>;

// Fused Q8_0 mat-vec + SCALE + [VIEW] + SILU (pp1, multi-simdgroup K-split path)
[[host_name("kernel_mul_mv_q8_0_f32_scale_silu")]]
kernel void kernel_mul_mv_q8_0_f32_scale_silu(
        constant ggml_metal_kargs_mul_mv_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_lo,
        device       char * dst_sc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NR0 = N_R0_Q8_0;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;

    const int nb = args.mv.ne00 / QK8_0;

    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset1 = (uint64_t) r1 * args.mv.nb11 + i12 * args.mv.nb12 + i13 * args.mv.nb13;
    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.mv.ne01 - 1);
        const uint64_t offset0 = (uint64_t) r * args.mv.nb01 + (i12 / FC_mul_mv_r2) * args.mv.nb02 + (i13 / FC_mul_mv_r3) * args.mv.nb03;
        ax[row] = (device const block_q8_0 *) (src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix  = tiisg / (NW / NQ);
    const short il  = tiisg % (NW / NQ);
    const int   ib0 = sgitg * NQ + ix;

    float yl[NQ];
    device const float * yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il * NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq * mul_mv_q8_0_load_d(&ax[row][ib]);
        }

        yb += NSG * NQ * QK8_0;
    }

    const uint64_t off_lo = (uint64_t) im * args.nb_lo2 + (uint64_t) r1 * args.nb_lo1;
    const uint64_t off_sc = (uint64_t) im * args.nb_sc2 + (uint64_t) r1 * args.nb_sc1;

    if (NSG == 1) {
        for (short row = 0; row < NR0 && r0 + row < args.mv.ne01; ++row) {
            const float tot = simd_sum(sumf[row]);
            if (tiisg == 0) {
                helper_mv_store_scale_silu(
                    dst_lo, dst_sc, off_lo, off_sc,
                    r0 + row, args.lo_off, args.lo_ne0, args.scale, tot, FC_mul_mv_write_scale);
            }
        }
        return;
    }

    threadgroup float * shmem_f32[NR0];
    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW * row;
        sumf[row] = simd_sum(sumf[row]);
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        for (short row = 0; row < NR0 && r0 + row < args.mv.ne01; ++row) {
            const float val = tiisg < (ushort) NSG ? shmem_f32[row][tiisg] : 0.0f;
            const float tot = simd_sum(val);
            if (tiisg == 0) {
                helper_mv_store_scale_silu(
                    dst_lo, dst_sc, off_lo, off_sc,
                    r0 + row, args.lo_off, args.lo_ne0, args.scale, tot, FC_mul_mv_write_scale);
            }
        }
    }
}

static inline void helper_mv_ss_load_q8_8_as_f4(device const int8_t * qs, thread float4 & q0, thread float4 & q1) {
    device const ushort * qp = (device const ushort *) qs;
    const char2 c0 = as_type<char2>(qp[0]);
    const char2 c1 = as_type<char2>(qp[1]);
    const char2 c2 = as_type<char2>(qp[2]);
    const char2 c3 = as_type<char2>(qp[3]);
    q0 = float4(c0.x, c0.y, c1.x, c1.y);
    q1 = float4(c2.x, c2.y, c3.x, c3.y);
}

// Fused Q8_0 mat-vec + SCALE + [VIEW] + SILU (T = 1, 2):
// contiguous K slices per simdgroup, 1 lane per block_q8_0 (32 blocks/warp), NR0 = 1
template<short NR0, short R1>
kernel void kernel_mul_mv_q8_0_f32_nq32_ck_nr1_scale_silu(
        constant ggml_metal_kargs_mul_mv_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_lo,
        device       char * dst_sc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;

    const int nb = args.mv.ne00 / QK8_0;
    const int r0 = (int) tgpig.x * NR0;
    const int im = (int) tgpig.z;

    const uint i12 = (uint) im % (uint) FC_mul_mv_ne12;
    const uint i13 = (uint) im / (uint) FC_mul_mv_ne12;

    const uint64_t offset0_base = (i12 / (uint) FC_mul_mv_r2) * args.mv.nb02 + (i13 / (uint) FC_mul_mv_r3) * args.mv.nb03;
    const uint64_t offset1_base = i12 * args.mv.nb12 + i13 * args.mv.nb13;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + (int) row, args.mv.ne01 - 1);
        ax[row] = (device const block_q8_0 *) (src0 + offset0_base + (uint64_t) r * args.mv.nb01);
    }

    const int per_sg   = (nb + NSG - 1) / NSG;
    const int ib_start = (int) sgitg * per_sg + (int) tiisg;
    const int ib_end   = min(nb, ((int) sgitg + 1) * per_sg);

    float sumf[NR0][R1];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            sumf[row][t] = 0.0f;
        }
    }

    for (int ib = ib_start; ib < ib_end; ib += NW) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const block_q8_0 * bp = ax[row] + ib;
            const float d = (float) bp->d;

            float4 q[8];
            FOR_UNROLL (short k = 0; k < 4; ++k) {
                helper_mv_ss_load_q8_8_as_f4(bp->qs + 8 * k, q[2 * k], q[2 * k + 1]);
            }

            FOR_UNROLL (short t = 0; t < R1; ++t) {
                const int r1 = min((int) t, args.mv.ne11 - 1);
                device const float4 * yp = (device const float4 *) ((device const float *) (src1 + offset1_base + (uint64_t) r1 * args.mv.nb11) + (uint64_t) ib * QK8_0);
                float s = 0.0f;
                FOR_UNROLL (short k = 0; k < 8; ++k) {
                    s += dot(q[k], yp[k]);
                }
                sumf[row][t] += s * d;
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            const float s = simd_sum(sumf[row][t]);
            if (tiisg == 0) {
                sh[(row * R1 + t) * NW + sgitg] = s;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + (int) row < args.mv.ne01) {
                FOR_UNROLL (short t = 0; t < R1; ++t) {
                    const float val = tiisg < (ushort) NSG ? sh[(row * R1 + t) * NW + tiisg] : 0.0f;
                    const float tot = simd_sum(val);
                    if (tiisg == 0 && (int) t < args.mv.ne11) {
                        const uint64_t off_lo = (uint64_t) im * args.nb_lo2 + (uint64_t) t * args.nb_lo1;
                        const uint64_t off_sc = (uint64_t) im * args.nb_sc2 + (uint64_t) t * args.nb_sc1;
                        helper_mv_store_scale_silu(
                            dst_lo, dst_sc, off_lo, off_sc,
                            r0 + (int) row, args.lo_off, args.lo_ne0, args.scale, tot, FC_mul_mv_write_scale);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_nq32_ck_nr1_scale_silu<1, 1>) kernel_mul_mv_q8_0_nq32_ck_nr1_scale_silu_t;
template [[host_name("kernel_mul_mv_q8_0_f32_nq32_ck_nr1_t1_scale_silu")]] kernel kernel_mul_mv_q8_0_nq32_ck_nr1_scale_silu_t kernel_mul_mv_q8_0_f32_nq32_ck_nr1_scale_silu<1, 1>;
template [[host_name("kernel_mul_mv_q8_0_f32_nq32_ck_nr1_t2_scale_silu")]] kernel kernel_mul_mv_q8_0_nq32_ck_nr1_scale_silu_t kernel_mul_mv_q8_0_f32_nq32_ck_nr1_scale_silu<1, 2>;

// Fused Q8_0 mat-vec + SCALE + [VIEW] + SILU (pp1, independent simdgroups path)
[[host_name("kernel_mul_mv_q8_0_f32_sgr_scale_silu")]]
kernel void kernel_mul_mv_q8_0_f32_sgr_scale_silu(
        constant ggml_metal_kargs_mul_mv_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_lo,
        device       char * dst_sc,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 4;
    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NQ  = 8;

    const int nb = args.mv.ne00 / QK8_0;
    const int r0 = (tgpig.x * FC_mul_mv_nsg + sgitg) * NR0;
    if (r0 >= args.mv.ne01) {
        return;
    }

    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset0_base = (i12 / FC_mul_mv_r2) * args.mv.nb02 + (i13 / FC_mul_mv_r3) * args.mv.nb03;
    const uint64_t offset1      = (uint64_t) r1 * args.mv.nb11 + i12 * args.mv.nb12 + i13 * args.mv.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.mv.ne01 - 1);
        ax[row] = (device const block_q8_0 *) (src0 + offset0_base + (uint64_t) r * args.mv.nb01);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    device const float * yb = y + ix * QK8_0 + il * NQ;

    for (int ib = ix; ib < nb; ib += NQ) {
        const float4 y0 = float4(yb[0], yb[1], yb[2], yb[3]);
        const float4 y1 = float4(yb[4], yb[5], yb[6], yb[7]);

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il * NQ;
            const float4 q0 = float4(qs[0], qs[1], qs[2], qs[3]);
            const float4 q1 = float4(qs[4], qs[5], qs[6], qs[7]);
            sumf[row] += (dot(q0, y0) + dot(q1, y1)) * mul_mv_q8_0_load_d(&ax[row][ib]);
        }

        yb += NQ * QK8_0;
    }

    const uint64_t off_lo = (uint64_t) im * args.nb_lo2 + (uint64_t) r1 * args.nb_lo1;
    const uint64_t off_sc = (uint64_t) im * args.nb_sc2 + (uint64_t) r1 * args.nb_sc1;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + row < args.mv.ne01) {
            helper_mv_store_scale_silu(
                dst_lo, dst_sc, off_lo, off_sc,
                r0 + row, args.lo_off, args.lo_ne0, args.scale, tot, FC_mul_mv_write_scale);
        }
    }
}

// Fused multi-token (R1 = 2..4) Q8_0 mat-vec + SCALE + [VIEW] + SILU
template<short NR0, short R1>
kernel void kernel_mul_mv_q8_0_f32_mt_scale_silu(
        constant ggml_metal_kargs_mul_mv_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_lo,
        device       char * dst_sc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.mv.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int im = tgpig.z;

    const uint i12 = im % FC_mul_mv_ne12;
    const uint i13 = im / FC_mul_mv_ne12;

    const uint64_t offset0_base = (i12 / FC_mul_mv_r2) * args.mv.nb02 + (i13 / FC_mul_mv_r3) * args.mv.nb03;
    const uint64_t offset1_base = i12 * args.mv.nb12 + i13 * args.mv.nb13;

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.mv.ne01 - 1);
        ax[row] = (device const block_q8_0 *) (src0 + offset0_base + (uint64_t) r * args.mv.nb01);
    }

    const short ix  = tiisg / (NW / NQ);
    const short il  = tiisg % (NW / NQ);
    const int   ib0 = sgitg * NQ + ix;

    device const float * yb[R1];
    FOR_UNROLL (short t = 0; t < R1; ++t) {
        const int r1 = min((int) t, args.mv.ne11 - 1);
        yb[t] = (device const float *) (src1 + offset1_base + (uint64_t) r1 * args.mv.nb11) + ib0 * QK8_0 + il * NQ;
    }

    float sumf[NR0][R1];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            sumf[row][t] = 0.0f;
        }
    }

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        float4 y0[R1], y1[R1];
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            y0[t] = float4(yb[t][0], yb[t][1], yb[t][2], yb[t][3]);
            y1[t] = float4(yb[t][4], yb[t][5], yb[t][6], yb[t][7]);
            yb[t] += NSG * NQ * QK8_0;
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t * qs = ax[row][ib].qs + il * NQ;
            const float d = mul_mv_q8_0_load_d(&ax[row][ib]);
            const float4 q0 = float4(qs[0], qs[1], qs[2], qs[3]);
            const float4 q1 = float4(qs[4], qs[5], qs[6], qs[7]);

            FOR_UNROLL (short t = 0; t < R1; ++t) {
                sumf[row][t] += (dot(q0, y0[t]) + dot(q1, y1[t])) * d;
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            const float s = simd_sum(sumf[row][t]);
            if (tiisg == 0) {
                sh[(row * R1 + t) * NW + sgitg] = s;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row < args.mv.ne01) {
                FOR_UNROLL (short t = 0; t < R1; ++t) {
                    const float val = tiisg < (ushort) NSG ? sh[(row * R1 + t) * NW + tiisg] : 0.0f;
                    const float tot = simd_sum(val);
                    if (tiisg == 0 && t < args.mv.ne11) {
                        const uint64_t off_lo = (uint64_t) im * args.nb_lo2 + (uint64_t) t * args.nb_lo1;
                        const uint64_t off_sc = (uint64_t) im * args.nb_sc2 + (uint64_t) t * args.nb_sc1;
                        helper_mv_store_scale_silu(
                            dst_lo, dst_sc, off_lo, off_sc,
                            r0 + row, args.lo_off, args.lo_ne0, args.scale, tot, FC_mul_mv_write_scale);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_mt_scale_silu<2, 2>) kernel_mul_mv_q8_0_mt_scale_silu_t;
template [[host_name("kernel_mul_mv_q8_0_f32_mt2_scale_silu")]] kernel kernel_mul_mv_q8_0_mt_scale_silu_t kernel_mul_mv_q8_0_f32_mt_scale_silu<2, 2>;
template [[host_name("kernel_mul_mv_q8_0_f32_mt3_scale_silu")]] kernel kernel_mul_mv_q8_0_mt_scale_silu_t kernel_mul_mv_q8_0_f32_mt_scale_silu<2, 3>;
template [[host_name("kernel_mul_mv_q8_0_f32_mt4_scale_silu")]] kernel kernel_mul_mv_q8_0_mt_scale_silu_t kernel_mul_mv_q8_0_f32_mt_scale_silu<2, 4>;

// Fused Q8_0 mat-vec + [RESHAPE] + DSV4_HC_PRE(gated) for pp1 (ne11 == 1):
// each simdgroup owns the 4 HC streams (i0 + h * n_embd, h = 0..3) of one embedding index i0,
// zero shmem and zero barriers
[[host_name("kernel_mul_mv_q8_0_f32_sgr_hc_pre")]]
kernel void kernel_mul_mv_q8_0_f32_sgr_hc_pre(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * x,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int i0 = (int) (tgpig.x * FC_mul_mv_nsg + sgitg);
    if (i0 >= args.n_embd) {
        return;
    }

    const int nb = args.mv.ne00 / QK8_0;
    device const float * y = (device const float *) src1;

    device const block_q8_0 * ax[4];
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        const int r = i0 + (int) h * args.n_embd;
        ax[h] = (device const block_q8_0 *) (src0 + (uint64_t) r * args.mv.nb01);
    }

    float sumf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    device const float * yb = y + ix * QK8_0 + il * NQ;

    for (int ib = ix; ib < nb; ib += NQ) {
        const float4 y0 = float4(yb[0], yb[1], yb[2], yb[3]);
        const float4 y1 = float4(yb[4], yb[5], yb[6], yb[7]);

        FOR_UNROLL (short h = 0; h < 4; ++h) {
            device const int8_t * qs = ax[h][ib].qs + il * NQ;
            const float4 q0 = float4(qs[0], qs[1], qs[2], qs[3]);
            const float4 q1 = float4(qs[4], qs[5], qs[6], qs[7]);
            sumf[h] += (dot(q0, y0) + dot(q1, y1)) * mul_mv_q8_0_load_d(&ax[h][ib]);
        }

        yb += NQ * QK8_0;
    }

    float gate[4];
    FOR_UNROLL (short h = 0; h < 4; ++h) {
        gate[h] = simd_sum(sumf[h]);
    }

    if (tiisg == 0) {
        device const char * xb = x + (uint64_t) i0 * args.nb_x0;
        float res = 0.0f;
        FOR_UNROLL (short h = 0; h < 4; ++h) {
            const float g  = 1.0f / (1.0f + exp(-gate[h]));
            const float xv = *(device const float *) (xb + (uint64_t) h * args.nb_x1);
            res = fma(xv, g, res);
        }
        *(device float *) (dst + (uint64_t) i0 * args.nb_d0) = args.hc_scale * res;
    }
}

// 2-byte-aligned unpack of 8 int8_t weights from block_q8_0::qs + il*8
static inline void helper_mv_load_q8_8_as_f4(device const int8_t * qs, thread float4 & q0, thread float4 & q1) {
    device const ushort * qp = (device const ushort *) qs;
    const char2 c0 = as_type<char2>(qp[0]);
    const char2 c1 = as_type<char2>(qp[1]);
    const char2 c2 = as_type<char2>(qp[2]);
    const char2 c3 = as_type<char2>(qp[3]);
    q0 = float4(c0.x, c0.y, c1.x, c1.y);
    q1 = float4(c2.x, c2.y, c3.x, c3.y);
}

// Fused Q8_0 mat-vec + [RESHAPE] + DSV4_HC_PRE(gated) for K == 256 and T in {2, 3, 4}:
// fixed 4 simdgroups/TG (128 threads, 1 SG per HC stream h = 0..3), I_PER_TG = 2,
// 8 Q8_0 blocks mapped 1:1 to ix = 0..7, dynamic shmem = I_PER_TG * R1 * 4 * sizeof(float) = 32 * R1 bytes
template<short I_PER_TG, short R1, bool VEC, bool YLOOP>
kernel void kernel_mul_mv_q8_0_f32_hc_pre_splith(
        constant ggml_metal_kargs_mul_mv_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * x,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const short h = sgitg;
    const int i0_base = (int) tgpig.x * I_PER_TG;

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);

    float sumf[I_PER_TG][R1];
    FOR_UNROLL (short j = 0; j < I_PER_TG; ++j) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            sumf[j][t] = 0.0f;
        }
    }

    if constexpr (YLOOP) {
        FOR_UNROLL (short j = 0; j < I_PER_TG; ++j) {
            const int i0 = min(i0_base + (int) j, args.n_embd - 1);
            const int r = i0 + (int) h * args.n_embd;
            device const block_q8_0 * bp = (device const block_q8_0 *) (src0 + (uint64_t) r * args.mv.nb01) + ix;
            const float d = (float) bp->d;
            float4 q0, q1;
            if constexpr (VEC) {
                helper_mv_load_q8_8_as_f4(bp->qs + il * NQ, q0, q1);
            } else {
                device const int8_t * qs = bp->qs + il * NQ;
                q0 = float4(qs[0], qs[1], qs[2], qs[3]);
                q1 = float4(qs[4], qs[5], qs[6], qs[7]);
            }
            FOR_UNROLL (short t = 0; t < R1; ++t) {
                const int r1 = min((int) t, args.mv.ne11 - 1);
                device const float * yp = (device const float *) (src1 + (uint64_t) r1 * args.mv.nb11) + ix * QK8_0 + il * NQ;
                const float4 y0 = float4(yp[0], yp[1], yp[2], yp[3]);
                const float4 y1 = float4(yp[4], yp[5], yp[6], yp[7]);
                sumf[j][t] = (dot(q0, y0) + dot(q1, y1)) * d;
            }
        }
    } else {
        float4 y0[R1], y1[R1];
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            const int r1 = min((int) t, args.mv.ne11 - 1);
            device const float * yp = (device const float *) (src1 + (uint64_t) r1 * args.mv.nb11) + ix * QK8_0 + il * NQ;
            y0[t] = float4(yp[0], yp[1], yp[2], yp[3]);
            y1[t] = float4(yp[4], yp[5], yp[6], yp[7]);
        }
        FOR_UNROLL (short j = 0; j < I_PER_TG; ++j) {
            const int i0 = min(i0_base + (int) j, args.n_embd - 1);
            const int r = i0 + (int) h * args.n_embd;
            device const block_q8_0 * bp = (device const block_q8_0 *) (src0 + (uint64_t) r * args.mv.nb01) + ix;
            const float d = (float) bp->d;
            float4 q0, q1;
            if constexpr (VEC) {
                helper_mv_load_q8_8_as_f4(bp->qs + il * NQ, q0, q1);
            } else {
                device const int8_t * qs = bp->qs + il * NQ;
                q0 = float4(qs[0], qs[1], qs[2], qs[3]);
                q1 = float4(qs[4], qs[5], qs[6], qs[7]);
            }
            FOR_UNROLL (short t = 0; t < R1; ++t) {
                sumf[j][t] = (dot(q0, y0[t]) + dot(q1, y1[t])) * d;
            }
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short j = 0; j < I_PER_TG; ++j) {
        FOR_UNROLL (short t = 0; t < R1; ++t) {
            const float g = simd_sum(sumf[j][t]);
            if (tiisg == 0) {
                sh[(j * R1 + t) * 4 + h] = g;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = sgitg * 32 + tiisg; idx < I_PER_TG * R1; idx += 128) {
        const int j = idx / R1;
        const int t = idx % R1;
        const int i0 = i0_base + j;
        if (i0 < args.n_embd && t < args.mv.ne11) {
            device const char * xb = x + (uint64_t) i0 * args.nb_x0 + (uint64_t) t * args.nb_x2;
            float res = 0.0f;
            FOR_UNROLL (short hh = 0; hh < 4; ++hh) {
                const float g  = 1.0f / (1.0f + exp(-sh[idx * 4 + hh]));
                const float xv = *(device const float *) (xb + (uint64_t) hh * args.nb_x1);
                res = fma(xv, g, res);
            }
            *(device float *) (dst + (uint64_t) i0 * args.nb_d0 + (uint64_t) t * args.nb_d1) = args.hc_scale * res;
        }
    }
}

typedef decltype(kernel_mul_mv_q8_0_f32_hc_pre_splith<2, 2, false, false>) kernel_mul_mv_q8_0_hc_pre_splith_t;
template [[host_name("kernel_mul_mv_q8_0_f32_hc_pre_splith_t2")]] kernel kernel_mul_mv_q8_0_hc_pre_splith_t kernel_mul_mv_q8_0_f32_hc_pre_splith<2, 2, false, false>;
template [[host_name("kernel_mul_mv_q8_0_f32_hc_pre_splith_t3")]] kernel kernel_mul_mv_q8_0_hc_pre_splith_t kernel_mul_mv_q8_0_f32_hc_pre_splith<2, 3, false, false>;
template [[host_name("kernel_mul_mv_q8_0_f32_hc_pre_splith_t4")]] kernel kernel_mul_mv_q8_0_hc_pre_splith_t kernel_mul_mv_q8_0_f32_hc_pre_splith<2, 4, true, true>;

// mat-vec kernel processing in chunks of float4
// chpb - chunks per quantization block
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    FOR_UNROLL (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }
    }

    if (tx == 0 && i01 < args.ne01) {
        FOR_UNROLL (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            if (i11 + ir1 < args.ne11) {
                device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// mat-vec kernel processing in chunks of float4x4
template<short r1ptg, typename q_t, short chpb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &) >
void kernel_mul_mv_ext_q4x4_f32_impl(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 1;

  //const short nxpsg = (32);
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%FC_mul_mv_ne12;
    const int i13 = i1m/FC_mul_mv_ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4x4 * y4x4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4x4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4x4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4x4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;

    for (int ich = tx; 16*ich < args.ne00; ich += chpt*nxpsg) {
        float4x4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4x4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] +=
                    dot(lx[ch][0], y4x4[ir1][ch*nxpsg][0]) +
                    dot(lx[ch][1], y4x4[ir1][ch*nxpsg][1]) +
                    dot(lx[ch][2], y4x4[ir1][ch*nxpsg][2]) +
                    dot(lx[ch][3], y4x4[ir1][ch*nxpsg][3]);

            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4x4[ir1] += chpt*nxpsg;
        }
    }

    FOR_UNROLL (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }
    }

    if (tx == 0 && i01 < args.ne01) {
        FOR_UNROLL (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            if (i11 + ir1 < args.ne11) {
                device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// dispatchers needed for compile-time nxpsg
// epb - elements per quantization block
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

template<short r1ptg, typename q_t, short epb, void (*deq_t4x4)(device const q_t *, short, thread float4x4 &)>
kernel void kernel_mul_mv_ext_q4x4_f32_disp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4x4_f32_impl<r1ptg, q_t, epb/16, deq_t4x4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp  <2, block_q8_0, 32,  dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;
typedef decltype(kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>)    mul_mv_ext_q4x4_f32_t;

template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,       4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,       4,  dequantize_f32_t4>;

template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,        4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]    kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,        4,  dequantize_f16_t4>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, bfloat4,      4,  dequantize_bf16_t4>;
template [[host_name("kernel_mul_mv_ext_bf16_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, bfloat4,      4,  dequantize_bf16_t4>;
#endif

template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q1_0,   128, dequantize_q1_0_t4>;
template [[host_name("kernel_mul_mv_ext_q1_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q1_0,   128, dequantize_q1_0_t4>;

template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q2_0,    64, dequantize_q2_0_t4>;
template [[host_name("kernel_mul_mv_ext_q2_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q2_0,    64, dequantize_q2_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_0,   32, dequantize_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_0,   32, dequantize_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q4_1,   32, dequantize_q4_1_t4>;
template [[host_name("kernel_mul_mv_ext_q4_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q4_1,   32, dequantize_q4_1_t4>;

template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_0,   32, dequantize_q5_0_t4>;
template [[host_name("kernel_mul_mv_ext_q5_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_0,   32, dequantize_q5_0_t4>;

template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q5_1,   32, dequantize_q5_1_t4>;
template [[host_name("kernel_mul_mv_ext_q5_1_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q5_1,   32, dequantize_q5_1_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0,   32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]]   kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0,   32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_mxfp4,  32, dequantize_mxfp4_t4>;
template [[host_name("kernel_mul_mv_ext_mxfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_mxfp4,  32, dequantize_mxfp4_t4>;

template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_nvfp4,  64, dequantize_nvfp4_t4>;
template [[host_name("kernel_mul_mv_ext_nvfp4_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_nvfp4,  64, dequantize_nvfp4_t4>;

template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_iq4_nl, 32, dequantize_iq4_nl_t4>;
template [[host_name("kernel_mul_mv_ext_iq4_nl_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_iq4_nl, 32, dequantize_iq4_nl_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q4_K, 256, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q4_K, 256, dequantize_q4_K>;

template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q5_K, 256, dequantize_q5_K>;
template [[host_name("kernel_mul_mv_ext_q5_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q5_K, 256, dequantize_q5_K>;

template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q6_K, 256, dequantize_q6_K>;
template [[host_name("kernel_mul_mv_ext_q6_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q6_K, 256, dequantize_q6_K>;

template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q2_K, 256, dequantize_q2_K>;
template [[host_name("kernel_mul_mv_ext_q2_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q2_K, 256, dequantize_q2_K>;

template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_2")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<2, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_3")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<3, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_4")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<4, block_q3_K, 256, dequantize_q3_K>;
template [[host_name("kernel_mul_mv_ext_q3_K_f32_r1_5")]] kernel mul_mv_ext_q4x4_f32_t kernel_mul_mv_ext_q4x4_f32_disp<5, block_q3_K, 256, dequantize_q3_K>;

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

  //device const T0 * x = (device const T0 *) (src0 + offset0);
    device const T1 * y = (device const T1 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0 * ax [NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + (int) row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) r*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

template [[host_name("kernel_mul_mv_f32_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16")]]   kernel mul_mv_t_t kernel_mul_mv_t_t<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16")]] kernel mul_mv_t_t kernel_mul_mv_t_t<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16")]]  kernel mul_mv_t_t kernel_mul_mv_t_t<float,  bfloat>;
#endif

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    using T04 = typename value_type_4<T0>::type;
    using T14 = typename value_type_4<T1>::type;

    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

  //const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 = r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    // pointers to src0 rows
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + (int) row, args.ne01 - 1);
        const uint64_t offset0 = (uint64_t) r*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
      //case 1: kernel_mul_mv_t_t_4_impl<T0, T1, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 3: kernel_mul_mv_t_t_4_impl<T0, T1, 3, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
      //case 4: kernel_mul_mv_t_t_4_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half>) mul_mv_t_t_4;

template [[host_name("kernel_mul_mv_f32_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_4")]]   kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_4")]]  kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float,  bfloat>;
#endif

// Pure-SIMD float4 F32 router GEMV (general K % 4 == 0, 1 row/TG, 2x-unrolled strided-K, T = 1..8).
// Host guarantees 16-byte alignment on src0/src1 data pointers and active strides, and contiguous F32 dst.
template<short TT>
kernel void kernel_mul_mv_f32_f32_ks_sk_u2(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    const int r0      = (int) tgpig.x;
    const int r0_safe = min(r0, args.ne01 - 1);

    uint64_t offset0      = (uint64_t) r0_safe * args.nb01;
    uint64_t offset1_base = 0ull;
    if (!FC_mul_mv_single_batch) {
        const uint im  = tgpig.z;
        const uint i12 = im % (uint) FC_mul_mv_ne12;
        const uint i13 = im / (uint) FC_mul_mv_ne12;
        offset0      += (uint64_t) (i12 / (uint) FC_mul_mv_r2) * args.nb02
                      + (uint64_t) (i13 / (uint) FC_mul_mv_r3) * args.nb03;
        offset1_base  = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    }

    device const float4 * x = (device const float4 *) (src0 + offset0);
    device const float4 * y[TT];
    FOR_UNROLL (short t = 0; t < TT; ++t) {
        const int tr = min((int) t, args.ne11 - 1);
        y[t] = (device const float4 *) (src1 + offset1_base + (uint64_t) tr * args.nb11);
    }

    const int n4     = args.ne00 / 4;
    const int stride = (int) NSG * 32;

    float acc[TT];
    FOR_UNROLL (short t = 0; t < TT; ++t) {
        acc[t] = 0.0f;
    }

    int i = (int) sgitg * 32 + (int) tiisg;
    for (; i + stride < n4; i += 2 * stride) {
        const float4 xv0 = x[i];
        const float4 xv1 = x[i + stride];
        FOR_UNROLL (short t = 0; t < TT; ++t) {
            acc[t] += dot(xv0, y[t][i]) + dot(xv1, y[t][i + stride]);
        }
    }
    for (; i < n4; i += stride) {
        const float4 xv = x[i];
        FOR_UNROLL (short t = 0; t < TT; ++t) {
            acc[t] += dot(xv, y[t][i]);
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < TT; ++t) {
        const float s = simd_sum(acc[t]);
        if (tiisg == 0) {
            sh[t * NSG + sgitg] = s;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && (int) tiisg < TT) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += sh[(int) tiisg * NSG + sg];
        }
        if (r0 < args.ne01 && (int) tiisg < args.ne11) {
            device float * dst_f32 = FC_mul_mv_single_batch
                ? (device float *) dst
                : (device float *) dst + (uint64_t) tgpig.z * args.ne0 * args.ne1;
            dst_f32[(uint64_t) tiisg * args.ne0 + r0] = sum;
        }
    }
}

typedef decltype(kernel_mul_mv_f32_f32_ks_sk_u2<1>) mul_mv_f32_ks_sk_u2_t;

template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t1")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<1>;
template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t2")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<2>;
template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t3")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<3>;
template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t4")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<4>;
template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t5")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<5>;
template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t6")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<6>;
template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t7")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<7>;
template [[host_name("kernel_mul_mv_f32_f32_ks_sk_u2_t8")]] kernel mul_mv_f32_ks_sk_u2_t kernel_mul_mv_f32_f32_ks_sk_u2<8>;

// Fully-unrolled K == 2048 single-row-per-TG pure-SIMD float4 GEMV (gy = token index, zero xv[] spill).
// Host dispatches exact grid (ne01, ne11, ne12 * ne13) with nr0 = 1, nr1 = 1.
template<short NSG_C>
kernel void kernel_mul_mv_f32_f32_ks_2048_gy(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int r0 = (int) tgpig.x;
    const int tr = (int) tgpig.y;

    uint64_t offset0 = (uint64_t) r0 * args.nb01;
    uint64_t offset1 = (uint64_t) tr * args.nb11;
    if (!FC_mul_mv_single_batch) {
        const uint im  = tgpig.z;
        const uint i12 = im % (uint) FC_mul_mv_ne12;
        const uint i13 = im / (uint) FC_mul_mv_ne12;
        offset0 += (uint64_t) (i12 / (uint) FC_mul_mv_r2) * args.nb02
                 + (uint64_t) (i13 / (uint) FC_mul_mv_r3) * args.nb03;
        offset1 += (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    }

    device const float4 * x = (device const float4 *) (src0 + offset0);
    device const float4 * y = (device const float4 *) (src1 + offset1);

    constexpr int STRIDE = NSG_C * 32;
    constexpr int ITERS  = 512 / STRIDE;
    const int base = (int) sgitg * 32 + (int) tiisg;

    float a = 0.0f;
    FOR_UNROLL (int k = 0; k < ITERS; ++k) {
        a += dot(x[base + k * STRIDE], y[base + k * STRIDE]);
    }

    const float s = simd_sum(a);
    threadgroup float * sh = (threadgroup float *) shmem;
    if (tiisg == 0) {
        sh[sgitg] = s;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && tiisg == 0) {
        float sum = 0.0f;
        FOR_UNROLL (short sg = 0; sg < NSG_C; ++sg) {
            sum += sh[sg];
        }
        device float * dst_f32 = FC_mul_mv_single_batch
            ? (device float *) dst
            : (device float *) dst + (uint64_t) tgpig.z * args.ne0 * args.ne1;
        dst_f32[(uint64_t) tr * args.ne0 + r0] = sum;
    }
}

typedef decltype(kernel_mul_mv_f32_f32_ks_2048_gy<4>) mul_mv_f32_ks_2048_gy_t;
template [[host_name("kernel_mul_mv_f32_f32_ks_2048_gy_nsg4")]] kernel mul_mv_f32_ks_2048_gy_t kernel_mul_mv_f32_f32_ks_2048_gy<4>;

// Fully-unrolled K == 2048 multi-token pure-SIMD float4 GEMV (1 row/TG, single weight pass across TT tokens).
// Host dispatches exact grid (ne01, 1, ne12 * ne13) with nr0 = 1, nr1 = TT == ne11.
template<short NSG_C, short TT>
kernel void kernel_mul_mv_f32_f32_ks_2048_r1(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int r0 = (int) tgpig.x;

    uint64_t offset0      = (uint64_t) r0 * args.nb01;
    uint64_t offset1_base = 0ull;
    if (!FC_mul_mv_single_batch) {
        const uint im  = tgpig.z;
        const uint i12 = im % (uint) FC_mul_mv_ne12;
        const uint i13 = im / (uint) FC_mul_mv_ne12;
        offset0      += (uint64_t) (i12 / (uint) FC_mul_mv_r2) * args.nb02
                      + (uint64_t) (i13 / (uint) FC_mul_mv_r3) * args.nb03;
        offset1_base  = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    }

    device const float4 * x = (device const float4 *) (src0 + offset0);
    device const float4 * y[TT];
    FOR_UNROLL (short t = 0; t < TT; ++t) {
        const int tr = min((int) t, args.ne11 - 1);
        y[t] = (device const float4 *) (src1 + offset1_base + (uint64_t) tr * args.nb11);
    }

    constexpr int STRIDE = NSG_C * 32;
    constexpr int ITERS  = 512 / STRIDE;
    const int base = (int) sgitg * 32 + (int) tiisg;

    float4 xv[ITERS];
    FOR_UNROLL (int k = 0; k < ITERS; ++k) {
        xv[k] = x[base + k * STRIDE];
    }

    float acc[TT];
    FOR_UNROLL (short t = 0; t < TT; ++t) {
        acc[t] = 0.0f;
    }

    FOR_UNROLL (int k = 0; k < ITERS; ++k) {
        const int idx = base + k * STRIDE;
        FOR_UNROLL (short t = 0; t < TT; ++t) {
            acc[t] += dot(xv[k], y[t][idx]);
        }
    }

    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < TT; ++t) {
        const float s = simd_sum(acc[t]);
        if (tiisg == 0) {
            sh[t * NSG_C + sgitg] = s;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0 && (int) tiisg < TT) {
        float sum = 0.0f;
        FOR_UNROLL (short sg = 0; sg < NSG_C; ++sg) {
            sum += sh[(int) tiisg * NSG_C + sg];
        }
        if ((int) tiisg < args.ne11) {
            device float * dst_f32 = FC_mul_mv_single_batch
                ? (device float *) dst
                : (device float *) dst + (uint64_t) tgpig.z * args.ne0 * args.ne1;
            dst_f32[(uint64_t) tiisg * args.ne0 + r0] = sum;
        }
    }
}

typedef decltype(kernel_mul_mv_f32_f32_ks_2048_r1<8, 4>) mul_mv_f32_ks_2048_r1_t;
template [[host_name("kernel_mul_mv_f32_f32_ks_2048_r1_nsg8_t4")]] kernel mul_mv_f32_ks_2048_r1_t kernel_mul_mv_f32_f32_ks_2048_r1<8, 4>;
template [[host_name("kernel_mul_mv_f32_f32_ks_2048_r1_nsg4_t5")]] kernel mul_mv_f32_ks_2048_r1_t kernel_mul_mv_f32_f32_ks_2048_r1<4, 5>;

// Lightweight 1-TG-per-(token, batch) F32 scalar-row dot kernel (ne01 == 1, ne00 % 4 == 0).
// Host guarantees 16-byte float4 alignment on src0/src1 data pointers and active strides,
// contiguous F32 dst, and grid = (1, ne11, ne12 * ne13) with threads = (32, NSG_C, 1).
template<short NSG_C>
kernel void kernel_mul_mv_f32_f32_dot1(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const uint r1 = tgpig.y;

    uint64_t offset0 = 0ull;
    uint64_t offset1 = (uint64_t) r1 * args.nb11;
    if (!FC_mul_mv_single_batch) {
        const uint im  = tgpig.z;
        const uint i12 = im % (uint) FC_mul_mv_ne12;
        const uint i13 = im / (uint) FC_mul_mv_ne12;
        offset0  = (uint64_t) (i12 / (uint) FC_mul_mv_r2) * args.nb02
                 + (uint64_t) (i13 / (uint) FC_mul_mv_r3) * args.nb03;
        offset1 += (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    }

    device const float4 * w4 = (device const float4 *) (src0 + offset0);
    device const float4 * x4 = (device const float4 *) (src1 + offset1);

    const uint n4 = (uint) args.ne00 >> 2;
    constexpr uint NTG = (uint) NSG_C * 32u;
    const uint tid = (uint) sgitg * 32u + (uint) tiisg;

    float acc = 0.0f;
    uint i = tid;
    for (; i + 3u * NTG < n4; i += 4u * NTG) {
        acc += dot(w4[i],            x4[i]);
        acc += dot(w4[i + NTG],      x4[i + NTG]);
        acc += dot(w4[i + 2u * NTG], x4[i + 2u * NTG]);
        acc += dot(w4[i + 3u * NTG], x4[i + 3u * NTG]);
    }
    for (; i < n4; i += NTG) {
        acc += dot(w4[i], x4[i]);
    }

    acc = simd_sum(acc);

    threadgroup float * sh = (threadgroup float *) shmem;
    if (tiisg == 0) {
        sh[sgitg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sgitg == 0) {
        float v = (tiisg < (ushort) NSG_C) ? sh[tiisg] : 0.0f;
        v = simd_sum(v);
        if (tiisg == 0) {
            device float * out = FC_mul_mv_single_batch
                ? (device float *) dst
                : (device float *) dst + (uint64_t) tgpig.z * args.ne0 * args.ne1;
            out[(uint64_t) r1 * args.ne0] = v;
        }
    }
}

typedef decltype(kernel_mul_mv_f32_f32_dot1<4>) mul_mv_f32_dot1_t;
template [[host_name("kernel_mul_mv_f32_f32_dot1_nsg4")]] kernel mul_mv_f32_dot1_t kernel_mul_mv_f32_f32_dot1<4>;

template<short NR0, typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    threadgroup float * lut = (threadgroup float *) shmem;
    for (int i = tiisg + sgitg*NW; i < 256; i += NSG*NW) {
        lut[i] = f8_e4m3_to_fp32((uint8_t) i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    device const uint8_t * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const uint8_t *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short row = 0; row < NR0; row++) {
            device const uint8_t * xb = ax[row] + ib*NB + il*NF;
            device const T1      * yb = y       + ib*NB + il*NF;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += lut[xb[i]] * (float) yb[i];
            }

            sumf[row] += sumq;
        }
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += lut[ax[row][i]] * (float) y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem + 256*sizeof(float));
}

template<typename T1, typename args_t>
void kernel_mul_mv_f8_e4m3_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f8_e4m3_impl<2, T1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

template<typename T1>
kernel void kernel_mul_mv_f8_e4m3(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f8_e4m3_disp<T1, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_f8_e4m3<float>) mul_mv_f8_e4m3;

template [[host_name("kernel_mul_mv_f8_e4m3_f32")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<float>;
template [[host_name("kernel_mul_mv_f8_e4m3_f16")]]  kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_f8_e4m3_bf16")]] kernel mul_mv_f8_e4m3 kernel_mul_mv_f8_e4m3<bfloat>;
#endif

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int n0 = args.nr0;
    const int n1 = 32/n0;

    const int r0 = tgpig.x*n0 + tiisg%n0;
    const int r1 = tgpig.y*n1 + tiisg/n0;
    const int im = tgpig.z;

    if (tiisg >= n0*n1 || r0 >= args.ne01 || r1 >= args.ne11) {
        return;
    }

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12   )*args.nb12 + (i13   )*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ggml_metal_kargs_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

template [[host_name("kernel_mul_mv_f32_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;
template [[host_name("kernel_mul_mv_f16_f16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  half>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_bf16_f32_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, float>;
template [[host_name("kernel_mul_mv_bf16_bf16_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<bfloat, bfloat>;
template [[host_name("kernel_mul_mv_f32_bf16_short")]]  kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float,  bfloat>;
#endif

template<int nr0, typename args_t>
void kernel_mul_mv_q2_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q2_K * x = (device const block_q2_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3
    const short is = (8*ir)/16;// 0 or 1

    device const float * y4 = y + ix * QK_K + 128 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = {0.f, 0.f, 0.f, 0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+32]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+64]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+96]; sumy[3] += yl[i+24];
        }

        device const uint8_t  * sc = (device const uint8_t  *)x[ib].scales + 8*iq + is;
        device const uint16_t * qs = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        for (short row = 0; row < nr0; row++) {
            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};
            for (int i = 0; i < 8; i += 2) {
                acc1[0] += yl[i+ 0] * (qs[i/2] & 0x0003);
                acc2[0] += yl[i+ 1] * (qs[i/2] & 0x0300);
                acc1[1] += yl[i+ 8] * (qs[i/2] & 0x000c);
                acc2[1] += yl[i+ 9] * (qs[i/2] & 0x0c00);
                acc1[2] += yl[i+16] * (qs[i/2] & 0x0030);
                acc2[2] += yl[i+17] * (qs[i/2] & 0x3000);
                acc1[3] += yl[i+24] * (qs[i/2] & 0x00c0);
                acc2[3] += yl[i+25] * (qs[i/2] & 0xc000);
            }
            float dall = dh[0];
            float dmin = dh[1] * 1.f/16.f;
            sumf[row] += dall * ((acc1[0] + 1.f/256.f * acc2[0]) * (sc[0] & 0xF) * 1.f/ 1.f +
                                 (acc1[1] + 1.f/256.f * acc2[1]) * (sc[2] & 0xF) * 1.f/ 4.f +
                                 (acc1[2] + 1.f/256.f * acc2[2]) * (sc[4] & 0xF) * 1.f/16.f +
                                 (acc1[3] + 1.f/256.f * acc2[3]) * (sc[6] & 0xF) * 1.f/64.f) -
                         dmin * (sumy[0] * (sc[0] & 0xF0) + sumy[1] * (sc[2] & 0xF0) + sumy[2] * (sc[4] & 0xF0) + sumy[3] * (sc[6] & 0xF0));

            qs += args.nb01/2;
            sc += args.nb01;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_q2_K_f32")]]
kernel void kernel_mul_mv_q2_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q2_K_f32_impl<N_R0_Q2_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_q3_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q3_K * x = (device const block_q3_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float yl[32];

    //const uint16_t kmask1 = 0x3030;
    //const uint16_t kmask2 = 0x0f0f;

    const short tid = tiisg/4;
    const short ix  = tiisg%4;
    const short ip  = tid/4;          // 0 or 1
    const short il  = 2*((tid%4)/2);  // 0 or 2
    const short ir  = tid%2;
    const short l0  = 8*ir;

    // One would think that the Metal compiler would figure out that ip and il can only have
    // 4 possible states, and optimize accordingly. Well, no. It needs help, and we do it
    // with these two tales.
    //
    // Possible masks for the high bit
    const ushort4 mm[4] = {{0x0001, 0x0100, 0x0002, 0x0200},  // ip = 0, il = 0
                           {0x0004, 0x0400, 0x0008, 0x0800},  // ip = 0, il = 2
                           {0x0010, 0x1000, 0x0020, 0x2000},  // ip = 1, il = 0
                           {0x0040, 0x4000, 0x0080, 0x8000}}; // ip = 1, il = 2

    // Possible masks for the low 2 bits
    const int4 qm[2] = {{0x0003, 0x0300, 0x000c, 0x0c00}, {0x0030, 0x3000, 0x00c0, 0xc000}};

    const ushort4 hm = mm[2*ip + il/2];

    const short shift = 2*il;

    const float v1 = il == 0 ? 4.f : 64.f;
    const float v2 = 4.f * v1;

    const uint16_t s_shift1 = 4*ip;
    const uint16_t s_shift2 = s_shift1 + il;

    const short q_offset = 32*ip + l0;
    const short y_offset = 128*ip + 32*il + l0;

    device const float * y1 = yy + ix*QK_K + y_offset;

    uint32_t scales32, aux32;
    thread uint16_t * scales16 = (thread uint16_t *)&scales32;
    thread const int8_t * scales = (thread const int8_t *)&scales32;

    float sumf1[nr0] = {0.f};
    float sumf2[nr0] = {0.f};

    for (int i = ix; i < nb; i += 4) {
        for (short l = 0; l < 8; ++l) {
            yl[l+ 0] = y1[l+ 0];
            yl[l+ 8] = y1[l+16];
            yl[l+16] = y1[l+32];
            yl[l+24] = y1[l+48];
        }

        device const uint16_t * q = (device const uint16_t *)(x[i].qs + q_offset);
        device const uint16_t * h = (device const uint16_t *)(x[i].hmask + l0);
        device const uint16_t * a = (device const uint16_t *)(x[i].scales);
        device const half * dh = &x[i].d;

        for (short row = 0; row < nr0; ++row) {
            const float d_all = (float)dh[0];

            scales16[0] = a[4];
            scales16[1] = a[5];
            aux32 = ((scales32 >> s_shift2) << 4) & 0x30303030;
            scales16[0] = a[il+0];
            scales16[1] = a[il+1];
            scales32 = ((scales32 >> s_shift1) & 0x0f0f0f0f) | aux32;

            float s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2];
                s1 += yl[l+0] * (qs & qm[il/2][0]);
                s2 += yl[l+1] * (qs & qm[il/2][1]);
                s3 += ((h[l/2] & hm[0]) ? 0.f : yl[l+0]) + ((h[l/2] & hm[1]) ? 0.f : yl[l+1]);
                s4 += yl[l+16] * (qs & qm[il/2][2]);
                s5 += yl[l+17] * (qs & qm[il/2][3]);
                s6 += ((h[l/2] & hm[2]) ? 0.f : yl[l+16]) + ((h[l/2] & hm[3]) ? 0.f : yl[l+17]);
            }
            float d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            float d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[0] - 32);
            sumf2[row] += d2 * (scales[2] - 32);

            s1 = s2 = s3 = s4 = s5 = s6 = 0;
            for (short l = 0; l < 8; l += 2) {
                const int32_t qs = q[l/2+8];
                s1 += yl[l+8] * (qs & qm[il/2][0]);
                s2 += yl[l+9] * (qs & qm[il/2][1]);
                s3 += ((h[l/2+8] & hm[0]) ? 0.f : yl[l+8]) + ((h[l/2+8] & hm[1]) ? 0.f : yl[l+9]);
                s4 += yl[l+24] * (qs & qm[il/2][2]);
                s5 += yl[l+25] * (qs & qm[il/2][3]);
                s6 += ((h[l/2+8] & hm[2]) ? 0.f : yl[l+24]) + ((h[l/2+8] & hm[3]) ? 0.f : yl[l+25]);
            }
            d1 = d_all * (s1 + 1.f/256.f * s2 - s3*v1);
            d2 = d_all * (s4 + 1.f/256.f * s5 - s6*v2);
            sumf1[row] += d1 * (scales[1] - 32);
            sumf2[row] += d2 * (scales[3] - 32);

            q  += args.nb01/2;
            h  += args.nb01/2;
            a  += args.nb01/2;
            dh += args.nb01/2;
        }

        y1 += 4 * QK_K;
    }

    for (int row = 0; row < nr0; ++row) {
        const float sumf = (sumf1[row] + 0.25f * sumf2[row]) / (1 << shift);
        sumf1[row] = simd_sum(sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    if (tiisg == 0) {
        for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
            dst_f32[first_row + row] = sumf1[row];
        }
    }
}

[[host_name("kernel_mul_mv_q3_K_f32")]]
kernel void kernel_mul_mv_q3_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q3_K_f32_impl<N_R0_Q3_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, bool CHECK_BOUNDS, typename args_t>
static inline void kernel_mul_mv_q4_K_f32_body(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        int first_row,
        short row_lim,
        uint3  tgpig,
        ushort tiisg) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg/8;  // 0...3
    const short it = tiisg%8;  // 0...7
    const short iq = it/4;     // 0 or 1
    const short ir = it%4;     // 0...3

    const int nb = args.ne00/QK_K;

    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);
    device const float      * y = (device const float      *) (src1 + offset1);

    float yl[16];
    float yh[16];

    float sumf[nr0]={0.f};

    device const float * y4 = y + ix * QK_K + 64 * iq + 8 * ir;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    for (int ib = ix; ib < nb; ib += 4) {
        device const float4 * y4_f4 = (device const float4 *) y4;
        const float4 yl0 = y4_f4[ 0], yl1 = y4_f4[ 1];
        const float4 yl2 = y4_f4[ 8], yl3 = y4_f4[ 9];
        const float4 yh0 = y4_f4[32], yh1 = y4_f4[33];
        const float4 yh2 = y4_f4[40], yh3 = y4_f4[41];

        const float4 s01 = yl0 + yl1;
        const float4 s23 = yl2 + yl3;
        const float4 s45 = yh0 + yh1;
        const float4 s67 = yh2 + yh3;
        const float4 sumy = {
            s01[0] + s01[1] + s01[2] + s01[3],
            s23[0] + s23[1] + s23[2] + s23[3],
            s45[0] + s45[1] + s45[2] + s45[3],
            s67[0] + s67[1] + s67[2] + s67[3],
        };

        yl[ 0] = yl0[0]; yl[ 1] = yl0[1]; yl[ 2] = yl0[2]; yl[ 3] = yl0[3];
        yl[ 4] = yl1[0]; yl[ 5] = yl1[1]; yl[ 6] = yl1[2]; yl[ 7] = yl1[3];
        yl[ 8] = yl2[0]; yl[ 9] = yl2[1]; yl[10] = yl2[2]; yl[11] = yl2[3];
        yl[12] = yl3[0]; yl[13] = yl3[1]; yl[14] = yl3[2]; yl[15] = yl3[3];
        yh[ 0] = yh0[0]; yh[ 1] = yh0[1]; yh[ 2] = yh0[2]; yh[ 3] = yh0[3];
        yh[ 4] = yh1[0]; yh[ 5] = yh1[1]; yh[ 6] = yh1[2]; yh[ 7] = yh1[3];
        yh[ 8] = yh2[0]; yh[ 9] = yh2[1]; yh[10] = yh2[2]; yh[11] = yh2[3];
        yh[12] = yh3[0]; yh[13] = yh3[1]; yh[14] = yh3[2]; yh[15] = yh3[3];

        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;
        device const uint16_t * q1 = (device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;
        device const half     * dh = &x[ib].d;

        FOR_UNROLL (short row = 0; row < nr0; row++) {
            if (CHECK_BOUNDS && row > 0 && row >= row_lim) {
                break;
            }
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            const ushort4 q1v = *(device const ushort4 *) q1;
            const ushort4 q2v = *(device const ushort4 *) (q1 + 32);

            float4 acc1 = {0.f, 0.f, 0.f, 0.f};
            float4 acc2 = {0.f, 0.f, 0.f, 0.f};

            FOR_UNROLL (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2*i + 0] * (q1v[i] & 0x000F);
                acc1[1] += yl[2*i + 1] * (q1v[i] & 0x0F00);
                acc1[2] += yl[2*i + 8] * (q1v[i] & 0x00F0);
                acc1[3] += yl[2*i + 9] * (q1v[i] & 0xF000);
                acc2[0] += yh[2*i + 0] * (q2v[i] & 0x000F);
                acc2[1] += yh[2*i + 1] * (q2v[i] & 0x0F00);
                acc2[2] += yh[2*i + 8] * (q2v[i] & 0x00F0);
                acc2[3] += yh[2*i + 9] * (q2v[i] & 0xF000);
            }

            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01/2;
            sc += args.nb01/2;
            dh += args.nb01/2;
        }

        y4 += 4 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (int64_t)im*args.ne0*args.ne1 + (int64_t)r1*args.ne0;

    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        if (CHECK_BOUNDS && row > 0 && row >= row_lim) {
            break;
        }
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q4_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int first_row = (tgpig.x * NSG + sgitg) * nr0;

    if (first_row >= args.ne01) {
        return;
    }

    if (first_row + nr0 <= args.ne01) {
        kernel_mul_mv_q4_K_f32_body<nr0, false, args_t>(args, src0, src1, dst, first_row, nr0, tgpig, tiisg);
    } else {
        const short row_lim = (short) (args.ne01 - first_row);
        kernel_mul_mv_q4_K_f32_body<nr0, true,  args_t>(args, src0, src1, dst, first_row, row_lim, tgpig, tiisg);
    }
}

[[host_name("kernel_mul_mv_q4_K_f32")]]
kernel void kernel_mul_mv_q4_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q4_K_f32_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, short RG, bool CHECK_BOUNDS, typename args_t>
static inline void kernel_mul_mv_q5_K_f32_rg_body(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        int first_row,
        int r_base,
        short row_lim,
        uint3  tgpig,
        ushort tiisg) {
    const int nb = args.ne00/QK_K;

    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) r_base*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q5_K * x = (device const block_q5_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0]={0.f};

    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short tid = tiisg/4;
    const short ix  = (tiisg%4)%(4/RG);
    const short iq  = tid/4;
    const short ir  = tid%4;

    const short l0 = 8*ir;
    const short q_offset = 32*iq + l0;
    const short y_offset = 64*iq + l0;

    uint16_t sc16[4];
    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;

    device const float * y1 = yy + ix*QK_K + y_offset;

    for (int i = ix; i < nb; i += 4/RG) {
        device const uint8_t * q1 = x[i].qs + q_offset;
        device const uint8_t * qh = x[i].qh + l0;
        device const half * dh = &x[i].d;
        device const uint16_t * a = (device const uint16_t *)x[i].scales + iq;

        device const float4 * y1_f4 = (device const float4 *) y1;
        const float4 yl0 = y1_f4[ 0], yl1 = y1_f4[ 1];
        const float4 yl2 = y1_f4[ 8], yl3 = y1_f4[ 9];
        const float4 yh0 = y1_f4[32], yh1 = y1_f4[33];
        const float4 yh2 = y1_f4[40], yh3 = y1_f4[41];

        const float4 s01 = yl0 + yl1;
        const float4 s23 = yl2 + yl3;
        const float4 s45 = yh0 + yh1;
        const float4 s67 = yh2 + yh3;
        const float4 sumy = {
            s01[0] + s01[1] + s01[2] + s01[3],
            s23[0] + s23[1] + s23[2] + s23[3],
            s45[0] + s45[1] + s45[2] + s45[3],
            s67[0] + s67[1] + s67[2] + s67[3],
        };

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            if (CHECK_BOUNDS && row >= row_lim) {
                break;
            }
            const uint2 q1v = *(device const uint2 *) q1;
            const uint2 q2v = *(device const uint2 *) (q1 + 64);
            const uint2 qhv = *(device const uint2 *) qh;

            sc16[0] = a[0] & kmask1;
            sc16[1] = a[2] & kmask1;
            sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
            sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);

            const short sh1 = 2*iq;
            const short sh2 = sh1 + 1;
            const short sh3 = sh1 + 4;
            const short sh4 = sh2 + 4;

            const uint32_t v0a = (q1v[0] & 0x0F0F0F0Fu) | (((qhv[0] >> sh1) & 0x01010101u) << 4);
            const uint32_t v0b = (q1v[1] & 0x0F0F0F0Fu) | (((qhv[1] >> sh1) & 0x01010101u) << 4);
            const uint32_t v1a = ((q1v[0] >> 4) & 0x0F0F0F0Fu) | (((qhv[0] >> sh2) & 0x01010101u) << 4);
            const uint32_t v1b = ((q1v[1] >> 4) & 0x0F0F0F0Fu) | (((qhv[1] >> sh2) & 0x01010101u) << 4);
            const uint32_t v2a = (q2v[0] & 0x0F0F0F0Fu) | (((qhv[0] >> sh3) & 0x01010101u) << 4);
            const uint32_t v2b = (q2v[1] & 0x0F0F0F0Fu) | (((qhv[1] >> sh3) & 0x01010101u) << 4);
            const uint32_t v3a = ((q2v[0] >> 4) & 0x0F0F0F0Fu) | (((qhv[0] >> sh4) & 0x01010101u) << 4);
            const uint32_t v3b = ((q2v[1] >> 4) & 0x0F0F0F0Fu) | (((qhv[1] >> sh4) & 0x01010101u) << 4);

            const float acc0 = dot(yl0, float4(v0a & 0xFFu, (v0a >> 8) & 0xFFu, (v0a >> 16) & 0xFFu, v0a >> 24))
                             + dot(yl1, float4(v0b & 0xFFu, (v0b >> 8) & 0xFFu, (v0b >> 16) & 0xFFu, v0b >> 24));
            const float acc1 = dot(yl2, float4(v1a & 0xFFu, (v1a >> 8) & 0xFFu, (v1a >> 16) & 0xFFu, v1a >> 24))
                             + dot(yl3, float4(v1b & 0xFFu, (v1b >> 8) & 0xFFu, (v1b >> 16) & 0xFFu, v1b >> 24));
            const float acc2 = dot(yh0, float4(v2a & 0xFFu, (v2a >> 8) & 0xFFu, (v2a >> 16) & 0xFFu, v2a >> 24))
                             + dot(yh1, float4(v2b & 0xFFu, (v2b >> 8) & 0xFFu, (v2b >> 16) & 0xFFu, v2b >> 24));
            const float acc3 = dot(yh2, float4(v3a & 0xFFu, (v3a >> 8) & 0xFFu, (v3a >> 16) & 0xFFu, v3a >> 24))
                             + dot(yh3, float4(v3b & 0xFFu, (v3b >> 8) & 0xFFu, (v3b >> 16) & 0xFFu, v3b >> 24));

            sumf[row] += dh[0] * (sc8[0] * acc0 +
                                  sc8[1] * acc1 +
                                  sc8[4] * acc2 +
                                  sc8[5] * acc3) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

            q1 += args.nb01;
            qh += args.nb01;
            dh += args.nb01/2;
            a  += args.nb01/2;
        }

        y1 += (4/RG) * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    // sums over the lanes of a row group: lane bits 0-1 select the group of ix, the row group is their high bits
    constexpr ushort RGM = RG == 4 ? 3 : RG == 2 ? 2 : 0;

    for (int row = 0; row < nr0; ++row) {
        float tot = sumf[row];
        if (RG == 1) {
            tot = simd_sum(tot);
        } else {
            FOR_UNROLL (ushort m = 1; m < 32; m <<= 1) {
                if (!(m & RGM)) {
                    tot += simd_shuffle_xor(tot, m);
                }
            }
        }
        if ((tiisg & ~RGM) == 0 && first_row + row < args.ne0) {
            dst_f32[first_row + row] = tot;
        }
    }
}

template<int nr0, short RG, typename args_t>
void kernel_mul_mv_q5_K_f32_rg_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int sg_first_row = (tgpig.x * NSG + sgitg) * RG * nr0;

    if (sg_first_row >= args.ne01) {
        return;
    }

    const int first_row = sg_first_row + ((tiisg%4)/(4/RG)) * nr0;

    if (sg_first_row + RG * nr0 <= args.ne01) {
        kernel_mul_mv_q5_K_f32_rg_body<nr0, RG, false, args_t>(args, src0, src1, dst, first_row, first_row, nr0, tgpig, tiisg);
    } else {
        const short row_lim = (short) clamp(args.ne01 - first_row, 0, nr0);
        const int   r_base  = min(first_row, args.ne01 - 1);
        kernel_mul_mv_q5_K_f32_rg_body<nr0, RG, true,  args_t>(args, src0, src1, dst, first_row, r_base, row_lim, tgpig, tiisg);
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q5_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    kernel_mul_mv_q5_K_f32_rg_impl<nr0, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

[[host_name("kernel_mul_mv_q5_K_f32")]]
kernel void kernel_mul_mv_q5_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q5_K_f32_impl<N_R0_Q5_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, bool CHECK_BOUNDS, bool Y_ALIGNED_16, typename args_t>
static inline void kernel_mul_mv_q6_K_f32_loop(
        args_t args,
        device const block_q6_K * x,
        device const float      * yy,
        int nb,
        short ix,
        short y_offset,
        short q_offset_l,
        short q_offset_h,
        short is,
        short row_lim,
        thread float (&sumf)[nr0]) {
    for (int i = ix; i < nb; i += 2) {
        device const uint8_t * q1 = x[i].ql + q_offset_l;
        device const uint8_t * q2 = q1 + 32;
        device const uint8_t * qh = x[i].qh + q_offset_h;
        device const int8_t  * sc = x[i].scales + is;
        device const half    * dh = &x[i].d;

        float4 y0, y1, y2, y3;
        if (Y_ALIGNED_16) {
            device const float4 * y_f4 = (device const float4 *)(yy + i * QK_K + y_offset);
            y0 = y_f4[ 0];
            y1 = y_f4[ 8];
            y2 = y_f4[16];
            y3 = y_f4[24];
        } else {
            device const float * yf = yy + i * QK_K + y_offset;
            y0 = float4(yf[ 0], yf[ 1], yf[ 2], yf[ 3]);
            y1 = float4(yf[32], yf[33], yf[34], yf[35]);
            y2 = float4(yf[64], yf[65], yf[66], yf[67]);
            y3 = float4(yf[96], yf[97], yf[98], yf[99]);
        }

        FOR_UNROLL (short row = 0; row < nr0; ++row) {
            if (CHECK_BOUNDS && row > 0 && row >= row_lim) {
                break;
            }
            device const uint16_t * q1_16 = (device const uint16_t *) q1;
            device const uint16_t * q2_16 = (device const uint16_t *) q2;
            device const uint16_t * qh_16 = (device const uint16_t *) qh;

            const uint32_t q1u = (uint32_t) q1_16[0] | ((uint32_t) q1_16[1] << 16);
            const uint32_t q2u = (uint32_t) q2_16[0] | ((uint32_t) q2_16[1] << 16);
            const uint32_t qhu = (uint32_t) qh_16[0] | ((uint32_t) qh_16[1] << 16);

            const uint32_t v0 = (q1u & 0x0F0F0F0Fu) | ((qhu & 0x03030303u) << 4);
            const uint32_t v1 = (q2u & 0x0F0F0F0Fu) | ((qhu & 0x0C0C0C0Cu) << 2);
            const uint32_t v2 = ((q1u >> 4) & 0x0F0F0F0Fu) | (qhu & 0x30303030u);
            const uint32_t v3 = ((q2u >> 4) & 0x0F0F0F0Fu) | ((qhu & 0xC0C0C0C0u) >> 2);

            const float s0 = dot(y0, float4(v0 & 0xFFu, (v0 >> 8) & 0xFFu, (v0 >> 16) & 0xFFu, v0 >> 24) - 32.0f);
            const float s1 = dot(y1, float4(v1 & 0xFFu, (v1 >> 8) & 0xFFu, (v1 >> 16) & 0xFFu, v1 >> 24) - 32.0f);
            const float s2 = dot(y2, float4(v2 & 0xFFu, (v2 >> 8) & 0xFFu, (v2 >> 16) & 0xFFu, v2 >> 24) - 32.0f);
            const float s3 = dot(y3, float4(v3 & 0xFFu, (v3 >> 8) & 0xFFu, (v3 >> 16) & 0xFFu, v3 >> 24) - 32.0f);

            sumf[row] += dh[0] * (s0 * sc[0] + s1 * sc[2] + s2 * sc[4] + s3 * sc[6]);

            q1 += args.nb01;
            q2 += args.nb01;
            qh += args.nb01;
            sc += args.nb01;
            dh += args.nb01/2;
        }
    }
}

template<int nr0, bool CHECK_BOUNDS, typename args_t>
static inline void kernel_mul_mv_q6_K_f32_body(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        int first_row,
        short row_lim,
        uint3  tgpig,
        ushort tiisg) {
    const int nb = args.ne00/QK_K;

    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = (uint64_t) first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q6_K * x = (device const block_q6_K *) (src0 + offset0);
    device const float     * yy = (device const float      *) (src1 + offset1);

    float sumf[nr0] = { 0.f };

    const short tid = tiisg/2;
    const short ix  = tiisg%2;
    const short ip  = tid/8;         // 0 or 1
    const short il  = tid%8;
    const short l0  = 4*il;
    const short is  = 8*ip + l0/16;

    const short y_offset   = 128*ip + l0;
    const short q_offset_l =  64*ip + l0;
    const short q_offset_h =  32*ip + l0;

    if ((((ulong) yy) & 15ul) == 0) {
        kernel_mul_mv_q6_K_f32_loop<nr0, CHECK_BOUNDS, true, args_t>(
                args, x, yy, nb, ix, y_offset, q_offset_l, q_offset_h, is, row_lim, sumf);
    } else {
        kernel_mul_mv_q6_K_f32_loop<nr0, CHECK_BOUNDS, false, args_t>(
                args, x, yy, nb, ix, y_offset, q_offset_l, q_offset_h, is, row_lim, sumf);
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    FOR_UNROLL (short row = 0; row < nr0; ++row) {
        if (CHECK_BOUNDS && row > 0 && row >= row_lim) {
            break;
        }
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<int nr0, typename args_t>
void kernel_mul_mv_q6_K_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int first_row = (tgpig.x * NSG + sgitg) * nr0;

    if (first_row >= args.ne01) {
        return;
    }

    if (first_row + nr0 <= args.ne01) {
        kernel_mul_mv_q6_K_f32_body<nr0, false, args_t>(args, src0, src1, dst, first_row, nr0, tgpig, tiisg);
    } else {
        const short row_lim = (short) (args.ne01 - first_row);
        kernel_mul_mv_q6_K_f32_body<nr0, true,  args_t>(args, src0, src1, dst, first_row, row_lim, tgpig, tiisg);
    }
}

[[host_name("kernel_mul_mv_q6_K_f32")]]
kernel void kernel_mul_mv_q6_K_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

// ======================= "True" 2-bit

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xxs * x = (device const block_iq2_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xxs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            device const uint8_t * aux8 = (device const uint8_t *)q2;
            const uint32_t aux32 = q2[2] | (q2[3] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float sum = 0;
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + aux8[l]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 8; ++j) {
                    sum += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * sum;

            dh += args.nb01/2;
            q2 += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xxs_f32_impl<N_R0_IQ2_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xxs_f32")]]
kernel void kernel_mul_mv_iq2_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_iq2_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_xs * x = (device const block_iq2_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint64_t * svalues = (threadgroup uint64_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 512);
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2xs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_xs * xr = x + ibl;
        device const uint16_t * q2 = xr->qs + 4 * ib;
        device const uint8_t  * sc = xr->scales + ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint8_t ls1 = sc[0] & 0xf;
            const uint8_t ls2 = sc[0] >>  4;
            const float d1 = db * (0.5f + ls1);
            const float d2 = db * (0.5f + ls2);

            float sum1 = 0, sum2 = 0;
            for (short l = 0; l < 2; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum1 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            for (short l = 2; l < 4; ++l) {
                const threadgroup uint8_t * grid = (const threadgroup uint8_t *)(svalues + (q2[l] & 511));
                const uint8_t signs = ssigns[(q2[l] >> 9)];
                for (short j = 0; j < 8; ++j) {
                    sum2 += yl[8*l + j] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
            }
            sumf[row] += d1 * sum1 + d2 * sum2;

            dh += args.nb01/2;
            q2 += args.nb01/2;
            sc += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_xs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_xs_f32_impl<N_R0_IQ2_XS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_xs_f32")]]
kernel void kernel_mul_mv_iq2_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_xs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// FC_mul_mv_split: for nb32 < 32 (nb32 divides 32), 32/nb32 threads share each chunk and each takes a slice of the rows
template<int nr0, typename args_t>
void kernel_mul_mv_iq3_xxs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_xxs * x = (device const block_iq3_xxs *) (src0 + offset0);
    device const float         * y = (device const float         *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *)(shmem);
    threadgroup uint8_t  * ssigns  = (threadgroup uint8_t  *)(svalues + 256);
    {
        int nval = 4;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3xxs_grid[pos + i];
        nval = 2;
        pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) ssigns[pos+i] = ksigns_iq2xs[pos+i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_xxs * xr = x + ibl;
        device const uint8_t  * q3 = xr->qs + 8 * ib;
        device const uint16_t * gas = (device const uint16_t *)(xr->qs + QK_K/4) + 2 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const uint32_t aux32 = gas[0] | (gas[1] << 16);
            const float d = db * (0.5f + (aux32 >> 28));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + q3[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + q3[2*l+1]);
                const uint8_t signs = ssigns[(aux32 >> 7*l) & 127];
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * (signs & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * (signs & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh  += args.nb01/2;
            q3  += args.nb01;
            gas += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.5f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_xxs_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_xxs_f32_impl<N_R0_IQ3_XXS, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_xxs_f32")]]
kernel void kernel_mul_mv_iq3_xxs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_xxs_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq3_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq3_s * x = (device const block_iq3_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    threadgroup uint32_t * svalues = (threadgroup uint32_t *) shmem;
    {
        int nval = 8;
        int pos  = (32*sgitg + tiisg)*nval;
        for (int i = 0; i < nval; ++i) svalues[pos + i] = iq3s_grid[pos + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq3_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 8 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + (ib/2);
        device const uint8_t * signs = xr->signs + 4 * ib;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d = db * (1 + 2*((sc[0] >> 4*(ib%2)) & 0xf));

            float2 sum = {0};
            for (short l = 0; l < 4; ++l) {
                const threadgroup uint32_t * table1 = qh[0] & kmask_iq2xs[2*l+0] ? svalues + 256 : svalues;
                const threadgroup uint32_t * table2 = qh[0] & kmask_iq2xs[2*l+1] ? svalues + 256 : svalues;
                const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(table1 + qs[2*l+0]);
                const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(table2 + qs[2*l+1]);
                for (short j = 0; j < 4; ++j) {
                    sum[0] += yl[8*l + j + 0] * grid1[j] * select(1, -1, signs[l] & kmask_iq2xs[j+0]);
                    sum[1] += yl[8*l + j + 4] * grid2[j] * select(1, -1, signs[l] & kmask_iq2xs[j+4]);
                }
            }
            sumf[row] += d * (sum[0] + sum[1]);

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq3_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq3_s_f32_impl<N_R0_IQ3_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq3_s_f32")]]
kernel void kernel_mul_mv_iq3_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq3_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq2_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq2_s * x = (device const block_iq2_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    //threadgroup uint64_t * svalues = (threadgroup uint64_t *) shmem;
    //{
    //    int nval = 32;
    //    int pos  = (32*sgitg + tiisg)*nval;
    //    for (int i = 0; i < nval; ++i) svalues[pos + i] = iq2s_grid[pos + i];
    //    threadgroup_barrier(mem_flags::mem_threadgroup);
    //}

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq2_s * xr = x + ibl;
        device const uint8_t * qs = xr->qs + 4 * ib;
        device const uint8_t * qh = xr->qh + ib;
        device const uint8_t * sc = xr->scales + ib;
        device const uint8_t * signs = qs + QK_K/8;
        device const half * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            const float db = dh[0];
            const float d1 = db * (0.5f + (sc[0] & 0xf));
            const float d2 = db * (0.5f + (sc[0] >>  4));

            float2 sum = {0};
            for (short l = 0; l < 2; ++l) {
                //const threadgroup uint8_t * grid1 = (const threadgroup uint8_t *)(svalues + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                //const threadgroup uint8_t * grid2 = (const threadgroup uint8_t *)(svalues + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                constant uint8_t * grid1 = (constant uint8_t *)(iq2s_grid + (qs[l+0] | ((qh[0] << (8-2*l)) & 0x300)));
                constant uint8_t * grid2 = (constant uint8_t *)(iq2s_grid + (qs[l+2] | ((qh[0] << (4-2*l)) & 0x300)));
                for (short j = 0; j < 8; ++j) {
                    sum[0] += yl[8*l + j +  0] * grid1[j] * select(1, -1, signs[l+0] & kmask_iq2xs[j]);
                    sum[1] += yl[8*l + j + 16] * grid2[j] * select(1, -1, signs[l+2] & kmask_iq2xs[j]);
                }
            }
            sumf[row] += d1 * sum[0] + d2 * sum[1];

            dh    += args.nb01/2;
            qs    += args.nb01;
            qh    += args.nb01;
            sc    += args.nb01;
            signs += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all * 0.25f;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq2_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq2_s_f32_impl<N_R0_IQ2_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq2_s_f32")]]
kernel void kernel_mul_mv_iq2_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq2_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_s_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_s * x = (device const block_iq1_s *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = row0; row < row1; row++) {
            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_s_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_s_f32_impl<N_R0_IQ1_S, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_s_f32")]]
kernel void kernel_mul_mv_iq1_s_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_s_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_iq1_m_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const int nb32 = nb * (QK_K / 32);

    const short ntx  = FC_mul_mv_split ? nb32 : 32;
    const short nrep = 32 / ntx;

    const short ix   = tiisg % ntx;
    const short irep = tiisg / ntx;

    const short row0 = (nr0 * irep      ) / nrep;
    const short row1 = (nr0 * (irep + 1)) / nrep;

    const uint64_t offset0 = (first_row + row0)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =                r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq1_m * x = (device const block_iq1_m *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    float yl[32];
    float sumf[nr0]={0.f};

    device const float * y4 = y + 32 * ix;

    iq1m_scale_t scale;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float4 sumy = {0.f};
        for (short i = 0; i < 8; ++i) {
            yl[i+ 0] = y4[i+ 0]; sumy[0] += yl[i+ 0];
            yl[i+ 8] = y4[i+ 8]; sumy[1] += yl[i+ 8];
            yl[i+16] = y4[i+16]; sumy[2] += yl[i+16];
            yl[i+24] = y4[i+24]; sumy[3] += yl[i+24];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const block_iq1_m * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint8_t  * qh = xr->qh + 2 * ib;
        device const uint16_t * sc = (device const uint16_t *)xr->scales;

        for (short row = row0; row < row1; row++) {
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

            constant uint8_t * grid1 = (constant uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant uint8_t * grid2 = (constant uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 4) & 0x700)));
            constant uint8_t * grid3 = (constant uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[1] << 8) & 0x700)));
            constant uint8_t * grid4 = (constant uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[1] << 4) & 0x700)));

            float2 sum = {0.f};
            for (short j = 0; j < 4; ++j) {
                sum[0] += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                        + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4);
                sum[1] += yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                        + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            const float delta1 = sumy[0] * (qh[0] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[1] * (qh[0] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);
            const float delta2 = sumy[2] * (qh[1] & 0x08 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA) + sumy[3] * (qh[1] & 0x80 ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA);

            sumf[row] += (float)scale.f16 * ((sum[0] + delta1) * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 7) + 1) +
                                             (sum[1] + delta2) * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 7) + 1));

            sc += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

template<typename args_t>
void kernel_mul_mv_iq1_m_f32_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    if (FC_mul_mv_split) {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M_SPLIT, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_iq1_m_f32_impl<N_R0_IQ1_M, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
    }
}

[[host_name("kernel_mul_mv_iq1_m_f32")]]
kernel void kernel_mul_mv_iq1_m_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq1_m_f32_disp<constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_nl_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_nl * x = (device const block_iq4_nl *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK4_NL;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK4_NL + it*8;

    uint32_t aux32[2];
    thread const uint8_t * q8 = (thread const uint8_t *)aux32;

    float4 qf1, qf2;

    // [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; row++) {
            device const block_iq4_nl & xb = x[row*ns01 + ib];
            device const uint16_t * q4 = (device const uint16_t *)(xb.qs + 8*it);

            float4 acc1 = {0.f}, acc2 = {0.f};

            aux32[0] = q4[0] | (q4[1] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[0] * qf1;
            acc2 += yl[1] * qf2;

            aux32[0] = q4[2] | (q4[3] << 16);
            aux32[1] = (aux32[0] >> 4) & 0x0f0f0f0f;
            aux32[0] &= 0x0f0f0f0f;
            qf1 = {shmem_f32[q8[0]], shmem_f32[q8[1]], shmem_f32[q8[2]], shmem_f32[q8[3]]};
            qf2 = {shmem_f32[q8[4]], shmem_f32[q8[5]], shmem_f32[q8[6]], shmem_f32[q8[7]]};
            acc1 += yl[2] * qf1;
            acc2 += yl[3] * qf2;

            acc1 += acc2;

            sumf[row] += (float)xb.d * (acc1[0] + acc1[1] + acc1[2] + acc1[3]);
        }

        yb += 16 * QK4_NL;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_nl_f32")]]
kernel void kernel_mul_mv_iq4_nl_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_nl_f32_impl<N_R0_IQ4_NL, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int NR0, typename args_t>
void kernel_mul_mv_iq4_xs_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;
    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);
    device const float        * y = (device const float        *) (src1 + offset1);

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;  // 0 or 1
    const short it = tiisg%16;  // 0...15
    const short ib = it/2;
    const short il = it%2;

    if (sgitg == 0) {
        shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix * QK_K + ib * 32 + il * 8;

    // [TAG_MUL_MV_WEIRD]
    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * y4 = (device const float4 *)yb;
        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        for (short row = 0; row < NR0; ++row) {
            if (first_row + row >= args.ne0) {
                break;
            }
            device const block_iq4_xs & xb = x[row*ns01 + ibl];
            const uint2 q4 = *(device const uint2 *)(xb.qs + 16*ib + 8*il);

            const uint32_t q0 = q4.x;
            const uint32_t q1 = q4.y;
            const float4 qf0 = {shmem_f32[ q0        & 0xFu], shmem_f32[(q0 >>  8) & 0xFu], shmem_f32[(q0 >> 16) & 0xFu], shmem_f32[(q0 >> 24) & 0xFu]};
            const float4 qf1 = {shmem_f32[(q0 >>  4) & 0xFu], shmem_f32[(q0 >> 12) & 0xFu], shmem_f32[(q0 >> 20) & 0xFu], shmem_f32[(q0 >> 28) & 0xFu]};
            const float4 qf2 = {shmem_f32[ q1        & 0xFu], shmem_f32[(q1 >>  8) & 0xFu], shmem_f32[(q1 >> 16) & 0xFu], shmem_f32[(q1 >> 24) & 0xFu]};
            const float4 qf3 = {shmem_f32[(q1 >>  4) & 0xFu], shmem_f32[(q1 >> 12) & 0xFu], shmem_f32[(q1 >> 20) & 0xFu], shmem_f32[(q1 >> 28) & 0xFu]};

            const float acc = dot(yl[0], qf0) + dot(yl[1], qf1) + dot(yl[2], qf2) + dot(yl[3], qf3);
            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            sumf[row] += (float)xb.d * ls * acc;
        }

        yb += 2 * QK_K;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_iq4_xs_f32")]]
kernel void kernel_mul_mv_iq4_xs_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_iq4_xs_f32_impl<N_R0_IQ4_XS, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// decode the E2M1 value in the low nibble of n, scaled by 2^-14, without a lookup table: the 3 magnitude bits
// land in the fp16 exponent/mantissa (e=0 gives the 0.5 subnormal). same decode as MLX's fp4_e2m1
static inline half e2m1_dq1(uint32_t n) {
    const half c = as_type<half>(ushort((n & 7) << 9));
    return (n & 8) ? -c : c;
}

// low / high nibbles of the 4 bytes of w, in byte order, scaled by 2^-14
static inline float4 e2m1_lo4(uint32_t w) {
    return float4(e2m1_dq1(w), e2m1_dq1(w >> 8), e2m1_dq1(w >> 16), e2m1_dq1(w >> 24));
}

static inline float4 e2m1_hi4(uint32_t w) {
    return float4(e2m1_dq1(w >> 4), e2m1_dq1(w >> 12), e2m1_dq1(w >> 20), e2m1_dq1(w >> 28));
}

template<int NR0, typename args_t>
void kernel_mul_mv_mxfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_mxfp4 * x = (device const block_mxfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_MXFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[4];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_MXFP4 + it*8;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[4];
        yl[2] = y4[1];
        yl[3] = y4[5];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_mxfp4 & xb = x[row*ns01 + ib];
            device const uint8_t     * q2 = (device const uint8_t *)(xb.qs + 8*it);

            // blocks are 17 bytes, so the 8 quant bytes are only byte aligned: read the aligned words that cover them
            // and funnel-shift. the third word is read only when needed so no word past the block end is touched
            device const uint32_t * pw = (device const uint32_t *)((ulong) q2 & ~3ul);
            const uint sh = ((uint)(ulong) q2 & 3u)*8;
            const uint32_t a = pw[0];
            const uint32_t b = pw[1];
            const uint32_t c = pw[sh ? 2 : 1];
            const uint32_t w0 = (a >> sh) | ((b << 1) << (31 - sh));
            const uint32_t w1 = (b >> sh) | ((c << 1) << (31 - sh));

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            acc1 = (acc1 + acc3) + (acc2 + acc4);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += (e8m0_to_fp32(xb.e)*16384.0f) * ((acc1[0] + acc1[1]) + (acc1[2] + acc1[3]));
        }

        yb += 16 * QK_MXFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_mxfp4_f32")]]
kernel void kernel_mul_mv_mxfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// NVFP4: a 64-weight block holds four 16-weight sub-blocks, each scaled by its own UE4M3 value.
// a thread handles the two sub-blocks of one half of the block, so 16 blocks per loop iteration
template<int NR0, typename args_t>
void kernel_mul_mv_nvfp4_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * NR0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_nvfp4 * x = (device const block_nvfp4 *) (src0 + offset0);
    device const float       * y = (device const float       *) (src1 + offset1);

    const int nb   = args.ne00/QK_NVFP4;
    const int ns01 = args.nb01/args.nb00; // this can be larger than nb for permuted src0 tensors

    const short ix = tiisg/2;  // 0...15
    const short it = tiisg%2;  // 0 or 1

    float4 yl[8];
    float sumf[NR0]={0.f};

    device const float * yb = y + ix*QK_NVFP4 + it*32;

    // note: just the check `ib < nb` is enough, but adding the redundant `&& ib < ns01` check makes the kernel a bit faster
    //       no idea why that is - needs some deeper investigation [TAG_MUL_MV_WEIRD]
    for (int ib = ix; ib < nb && ib < ns01; ib += 16) {
        device const float4 * y4 = (device const float4 *) yb;

        yl[0] = y4[0];
        yl[1] = y4[2];
        yl[2] = y4[1];
        yl[3] = y4[3];
        yl[4] = y4[4];
        yl[5] = y4[6];
        yl[6] = y4[5];
        yl[7] = y4[7];

        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const block_nvfp4 & xb = x[row*ns01 + ib];

            // a block is 36 bytes, so its 16 quant bytes are 4-byte aligned and read as four words
            device const uint32_t * pw = (device const uint32_t *)(xb.qs + 16*it);

            const uint32_t w0 = pw[0];
            const uint32_t w1 = pw[1];
            const uint32_t w2 = pw[2];
            const uint32_t w3 = pw[3];

            float4 acc1 = yl[0]*e2m1_lo4(w0);
            float4 acc2 = yl[1]*e2m1_hi4(w0);
            float4 acc3 = yl[2]*e2m1_lo4(w1);
            float4 acc4 = yl[3]*e2m1_hi4(w1);

            float4 acc5 = yl[4]*e2m1_lo4(w2);
            float4 acc6 = yl[5]*e2m1_hi4(w2);
            float4 acc7 = yl[6]*e2m1_lo4(w3);
            float4 acc8 = yl[7]*e2m1_hi4(w3);

            acc1 = (acc1 + acc3) + (acc2 + acc4);
            acc5 = (acc5 + acc7) + (acc6 + acc8);

            // 16384 undoes the 2^-14 of the decode
            sumf[row] += ue4m3_to_fp32(xb.d[2*it + 0])*16384.0f*((acc1[0] + acc1[1]) + (acc1[2] + acc1[3])) +
                         ue4m3_to_fp32(xb.d[2*it + 1])*16384.0f*((acc5[0] + acc5[1]) + (acc5[2] + acc5[3]));
        }

        yb += 16 * QK_NVFP4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

[[host_name("kernel_mul_mv_nvfp4_f32")]]
kernel void kernel_mul_mv_nvfp4_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq2_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq2_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq2_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    // 8 threads per block, NBLOCK blocks per pass, 2 halves per block per pass
    constexpr short NBLOCK = 4;

    constexpr short NB = N_SIMDWIDTH/NBLOCK; // threads per block

    const short blk = tiisg / NB;    // 0..NBLOCK-1, block handled by this thread
    const short htg = tiisg % NB;    // 0..NB-1, thread within block (0..7)

    // byte and y base offsets within the block (32 elements per thread, 4 per byte)
    device const float4 * yb4 = (device const float4 *)(y + 4*htg + blk*QK_K);

    // hoisted per-byte coefficients (from y) and total y-sum, shared across rows
    // ref: https://github.com/ggml-org/llama.cpp/pull/26980
    float4 coef[4];

    for (int ib = blk; ib < nb; ib += NBLOCK) {
        FOR_UNROLL (short h0 = 0; h0 < 2; ++h0) {
            const float4 y0 = yb4[ 0 + 32*h0];
            const float4 y1 = yb4[ 8 + 32*h0];
            const float4 y2 = yb4[16 + 32*h0];
            const float4 y3 = yb4[24 + 32*h0];

            float sumy = 0.f;
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                coef[j] = float4(
                        y0[j],
                        y1[j] - 4.0f*y0[j],
                        y2[j] - 4.0f*y1[j],
                        y3[j] - 4.0f*y2[j]);

                sumy += (y0[j] + y1[j]) + (y2[j] + y3[j]);
            }

            FOR_UNROLL (short row = 0; row < nr0; ++row) {
                device const block_tq2_0 & xb = ax[row][ib];
                device const uchar * qs = xb.qs + 4*htg + 32*h0;

                float sum = -sumy;
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    // express the 2-bit field shifts (v>>2, v>>4, v>>6) as float floor ops
                    const float v = (float)qs[j];

                    const float f0 = v;
                    const float f1 = floor(v*0.25f);    // v>>2
                    const float f2 = floor(v*0.0625);   // v>>4
                    const float f3 = floor(v*0.015625); // v>>6

                    sum += coef[j][0]*f0 + coef[j][1]*f1 + coef[j][2]*f2 + coef[j][3]*f3;
                }

                sumf[row] += xb.d * sum;
            }
        }

        yb4 += QK_K * NBLOCK / 4;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq2_0_f32")]]
kernel void kernel_mul_mv_tq2_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq2_0_f32_impl<N_R0_TQ2_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

static inline float tq1_0_trit(uint8_t b, int n) {
    const int p = (n == 0) ? 1 : (n == 1) ? 3 : (n == 2) ? 9 : (n == 3) ? 27 : 81;
    const uint8_t q = (uint8_t) ((int) b * p);
    return (float) ((((int) q * 3) >> 8) - 1);
}

template<int nr0, typename args_t>
void kernel_mul_mv_tq1_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    const int nb = args.ne00/QK_K;

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const int first_row = (r0 * NSG + sgitg) * nr0;

    const uint i12 = im%FC_mul_mv_ne12;
    const uint i13 = im/FC_mul_mv_ne12;

    const uint64_t offset1 =        r1*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_tq1_0 * ax[nr0];
    for (int row = 0; row < nr0; ++row) {
        const uint64_t offset0 = (first_row + row)*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;
        ax[row] = (device const block_tq1_0 *) ((device char *) src0 + offset0);
    }

    float sumf[nr0] = {0.f};

    const int lane = tiisg & 31;
    const bool lo = lane < 16;

    for (int ib = 0; ib < nb; ++ib) {
        device const float * yb = y + ib*QK_K;
        // Elements 0..159: 5 groups of 32, lane = j.
        const float y0 = yb[  0 + lane];
        const float y1 = yb[ 32 + lane];
        const float y2 = yb[ 64 + lane];
        const float y3 = yb[ 96 + lane];
        const float y4 = yb[128 + lane];
        // Elements 160..239 (5 groups of 16) and 240..255 (4 groups of 4): lanes 0..15.
        float y5 = 0.f, y6 = 0.f, y7 = 0.f, y8 = 0.f, y9 = 0.f, y10 = 0.f;
        if (lo) {
            y5 = yb[160 + lane];
            y6 = yb[176 + lane];
            y7 = yb[192 + lane];
            y8 = yb[208 + lane];
            y9 = yb[224 + lane];
            y10 = yb[240 + lane];
        }

        for (int row = 0; row < nr0; ++row) {
            device const block_tq1_0 & xb = ax[row][ib];
            device const uint8_t * qs = xb.qs;

            const uint8_t b1 = qs[lane];
            float s = tq1_0_trit(b1, 0)*y0 + tq1_0_trit(b1, 1)*y1 + tq1_0_trit(b1, 2)*y2
                    + tq1_0_trit(b1, 3)*y3 + tq1_0_trit(b1, 4)*y4;

            if (lo) {
                const uint8_t b2 = qs[32 + lane];
                s += tq1_0_trit(b2, 0)*y5 + tq1_0_trit(b2, 1)*y6 + tq1_0_trit(b2, 2)*y7
                   + tq1_0_trit(b2, 3)*y8 + tq1_0_trit(b2, 4)*y9;
                const uint8_t b3 = xb.qh[lane & 3];
                s += tq1_0_trit(b3, lane >> 2) * y10;
            }

            sumf[row] += (float) xb.d * s;
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    for (int row = 0; row < nr0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < args.ne01) {
            dst_f32[first_row + row] = tot;
        }
    }
}

[[host_name("kernel_mul_mv_tq1_0_f32")]]
kernel void kernel_mul_mv_tq1_0_f32(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    kernel_mul_mv_tq1_0_f32_impl<N_R0_TQ1_0, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}

//
// matrix-vector multiplication
//

typedef void (kernel_mul_mv_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg);

typedef void (kernel_mul_mv2_disp_t)(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg);

template<kernel_mul_mv_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, tgpig, tiisg);
}

template<kernel_mul_mv2_disp_t disp_fn>
void mmv_fn(
        ggml_metal_kargs_mul_mv args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    disp_fn(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(mmv_fn<kernel_mul_mv_t_t_disp<half, half, ggml_metal_kargs_mul_mv>>) mul_mv_disp_fn_t;

template<mul_mv_disp_fn_t disp_fn>
kernel void kernel_mul_mv_id(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int iid1 = tgpig.z/args.nei0;
    const int idx  = tgpig.z%args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    const int64_t i11 = idx % args.ne11;
    const int64_t i12 = iid1;

    const int64_t i1 = idx;
    const int64_t i2 = i12;

    device char * dst_cur = dst + (i1*args.ne0 + i2*args.ne1*args.ne0)*sizeof(float);

    if (i02 == -1) {
        if (tgpig.x == 0 && tgpig.y == 0) {
            device float * dst_f32 = (device float *) dst_cur;
            const ushort nth = ntg.x*ntg.y*ntg.z;
            for (int i0 = tiitg; i0 < args.ne0; i0 += nth) {
                dst_f32[i0] = 0.0f;
            }
        }
        return;
    }

    device const char * src0_cur = src0s + i02*args.nb02;
    device const char * src1_cur = src1  + i11*args.nb11 + i12*args.nb12;

    ggml_metal_kargs_mul_mv args0 = {
        /*.ne00 =*/ args.ne00,
        /*.ne01 =*/ args.ne01,
        /*.ne02 =*/ 1, // args.ne02,
        /*.nb00 =*/ args.nb00,
        /*.nb01 =*/ args.nb01,
        /*.nb02 =*/ args.nb02,
        /*.nb03 =*/ args.nb02, // args.ne02 == 1
        /*.ne10 =*/ args.ne10,
        /*.ne11 =*/ 1, // args.ne11,
        /*.ne12 =*/ 1, // args.ne12,
        /*.nb10 =*/ args.nb10,
        /*.nb11 =*/ args.nb11,
        /*.nb12 =*/ args.nb12,
        /*.nb13 =*/ args.nb12, // ne12 == 1
        /*.ne0  =*/ args.ne0,
        /*.ne1  =*/ 1, // args.ne1,
        /*.nr0  =*/ args.nr0,
        /*.r2   =*/ 1,
        /*.r3   =*/ 1,
    };

    disp_fn(
        args0,
        /* src0 */ src0_cur,
        /* src1 */ src1_cur,
        /* dst  */ dst_cur,
        shmem,
        tgpig,
        tiitg,
        tiisg,
        sgitg);
}

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>) kernel_mul_mv_id_t;

typedef decltype(kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>) kernel_mul_mv_id_4_t;

template [[host_name("kernel_mul_mv_id_f32_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32")]]     kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_disp<bfloat, float>>>;
#endif
template [[host_name("kernel_mul_mv_id_f32_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<float, float>>>;
template [[host_name("kernel_mul_mv_id_f16_f32_4")]]   kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<half,  float>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_bf16_f32_4")]]  kernel kernel_mul_mv_id_4_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_t_t_4_disp<bfloat, float>>>;
#endif

template [[host_name("kernel_mul_mv_id_f8_e4m3_f32")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<float>>>;
template [[host_name("kernel_mul_mv_id_f8_e4m3_f16")]]  kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<half>>>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mv_id_f8_e4m3_bf16")]] kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_f8_e4m3_disp<bfloat>>>;
#endif

template [[host_name("kernel_mul_mv_id_q8_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0>>>;

template [[host_name("kernel_mul_mv_id_q1_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q1_0_f32_impl<N_R0_Q1_0>>>;
template [[host_name("kernel_mul_mv_id_q2_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_0_f32_impl<N_R0_Q2_0>>>;
template [[host_name("kernel_mul_mv_id_q4_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_0, N_R0_Q4_0>>>;
template [[host_name("kernel_mul_mv_id_q4_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q4_1, N_R0_Q4_1>>>;
template [[host_name("kernel_mul_mv_id_q5_0_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_0, N_R0_Q5_0>>>;
template [[host_name("kernel_mul_mv_id_q5_1_f32")]]    kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<mul_vec_q_n_f32_impl<block_q5_1, N_R0_Q5_1>>>;

template [[host_name("kernel_mul_mv_id_mxfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_mxfp4_f32_impl<N_R0_MXFP4>>>;
template [[host_name("kernel_mul_mv_id_nvfp4_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_nvfp4_f32_impl<N_R0_NVFP4>>>;

// Zero-barrier, zero-spill paired (MAX_K=2) grouped MUL_MAT_ID for IQ4_XS.
// IQ4_XS holds only 16 y-floats per lane, so pairing two entries sharing an expert keeps
// both y vectors in registers (32 floats) with zero spills and cuts expert DRAM reads up to 2x.

static inline device const float * mul_mv_id_y_ptr(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src1,
        int e,
        uint64_t y_base_off) {
    const int i12 = e / args.nei0;
    const int i11 = (e % args.nei0) % args.ne11;
    return (device const float *)(src1 + (uint64_t) i11*args.nb11 + (uint64_t) i12*args.nb12 + y_base_off);
}

static inline device float * mul_mv_id_dst_ptr(
        constant ggml_metal_kargs_mul_mv_id & args,
        device char * dst,
        int e) {
    const int i1 = e % args.nei0;
    const int i2 = e / args.nei0;
    return (device float *) dst + (uint64_t) i1*args.ne0 + (uint64_t) i2*args.ne1*args.ne0;
}

template<int NR0>
static inline void kernel_mul_mv_iq4_xs_f32_pair_impl(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        int e0, int e1,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    threadgroup float * shmem_f32 = (threadgroup float *) shmem;

    const int first_row = (tgpig.x * NSG + sgitg) * NR0;
    device const block_iq4_xs * x0 = (device const block_iq4_xs *) src0;

    const int nb   = args.ne00/QK_K;
    const int ns01 = args.nb01/args.nb00;

    const short ix = tiisg/16;
    const short it = tiisg%16;
    const short ib = it/2;
    const short il = it%2;

    if (sgitg == 0) {
        shmem_f32[tiisg] = kvalues_iq4nl_f[tiisg%16];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t y_base_off = (uint64_t)(ix*QK_K + ib*32 + il*8) * sizeof(float);
    device const float * ya = mul_mv_id_y_ptr(args, src1, e0, y_base_off);
    device const float * yb = mul_mv_id_y_ptr(args, src1, e1, y_base_off);

    float sum0[NR0] = {0.f};
    float sum1[NR0] = {0.f};

    for (int ibl = ix; ibl < nb && ibl < ns01; ibl += 2) {
        device const float4 * ya4 = (device const float4 *) ya;
        device const float4 * yb4 = (device const float4 *) yb;

        const float4 ya0 = ya4[0], ya1 = ya4[4], ya2 = ya4[1], ya3 = ya4[5];
        const float4 yb0 = yb4[0], yb1 = yb4[4], yb2 = yb4[1], yb3 = yb4[5];

        for (short row = 0; row < NR0; ++row) {
            const int r = min(first_row + (int) row, args.ne01 - 1);
            device const block_iq4_xs & xb = x0[(uint64_t) r*ns01 + ibl];
            const uint2 q4 = *(device const uint2 *)(xb.qs + 16*ib + 8*il);

            const uint32_t q0 = q4.x;
            const uint32_t q1 = q4.y;
            const float4 qf0 = {shmem_f32[ q0        & 0xFu], shmem_f32[(q0 >>  8) & 0xFu], shmem_f32[(q0 >> 16) & 0xFu], shmem_f32[(q0 >> 24) & 0xFu]};
            const float4 qf1 = {shmem_f32[(q0 >>  4) & 0xFu], shmem_f32[(q0 >> 12) & 0xFu], shmem_f32[(q0 >> 20) & 0xFu], shmem_f32[(q0 >> 28) & 0xFu]};
            const float4 qf2 = {shmem_f32[ q1        & 0xFu], shmem_f32[(q1 >>  8) & 0xFu], shmem_f32[(q1 >> 16) & 0xFu], shmem_f32[(q1 >> 24) & 0xFu]};
            const float4 qf3 = {shmem_f32[(q1 >>  4) & 0xFu], shmem_f32[(q1 >> 12) & 0xFu], shmem_f32[(q1 >> 20) & 0xFu], shmem_f32[(q1 >> 28) & 0xFu]};

            const int ls = (((xb.scales_l[ib/2] >> 4*(ib%2)) & 0xf) | (((xb.scales_h >> 2*ib) & 3) << 4)) - 32;
            const float dl = (float) xb.d * ls;

            sum0[row] += dl * (dot(ya0, qf0) + dot(ya1, qf1) + dot(ya2, qf2) + dot(ya3, qf3));
            sum1[row] += dl * (dot(yb0, qf0) + dot(yb1, qf1) + dot(yb2, qf2) + dot(yb3, qf3));
        }

        ya += 2 * QK_K;
        yb += 2 * QK_K;
    }

    device float * d0 = mul_mv_id_dst_ptr(args, dst, e0);
    device float * d1 = mul_mv_id_dst_ptr(args, dst, e1);
    for (int row = 0; row < NR0 && first_row + row < args.ne0; ++row) {
        const float s0 = simd_sum(sum0[row]);
        const float s1 = simd_sum(sum1[row]);
        if (tiisg == 0) {
            d0[first_row + row] = s0;
            d1[first_row + row] = s1;
        }
    }
}

struct mul_mv_id_grp_iq4_xs {
    static inline void single(ggml_metal_kargs_mul_mv a0, device const char * s0, device const char * s1, device char * d, threadgroup char * sh, uint3 tg, ushort ti, ushort sg) {
        kernel_mul_mv_iq4_xs_f32_impl<N_R0_ID_IQ4_XS>(a0, s0, s1, d, sh, tg, ti, sg);
    }
    static inline void pair(constant ggml_metal_kargs_mul_mv_id & args, device const char * s0, device const char * s1, device char * d, threadgroup char * sh, int e0, int e1, uint3 tg, ushort ti, ushort sg) {
        kernel_mul_mv_iq4_xs_f32_pair_impl<N_R0_ID_IQ4_XS>(args, s0, s1, d, sh, e0, e1, tg, ti, sg);
    }
};

template<typename GrpOp>
kernel void kernel_mul_mv_id_grp(
        constant ggml_metal_kargs_mul_mv_id & args,
        device const char * src0s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort3 ntg [[threads_per_threadgroup]]) {
    const int p    = (int) tgpig.z;
    const int N    = args.nei0 * args.nei1;
    const int iid1 = p / args.nei0;
    const int idx  = p % args.nei0;

    tgpig.z = 0;

    const int32_t i02 = ((device const int32_t *) (ids + iid1*args.nbi1))[idx];

    if (i02 == -1) {
        device float * dst_f32 = (device float *)(dst + ((uint64_t) idx*args.ne0 + (uint64_t) iid1*args.ne1*args.ne0)*sizeof(float));
        const int row_begin = (int) tgpig.x * args.nr0 * (int) FC_mul_mv_nsg;
        const int row_end   = min(row_begin + args.nr0 * (int) FC_mul_mv_nsg, args.ne0);
        const ushort nth = ntg.x*ntg.y*ntg.z;
        for (int i0 = row_begin + tiitg; i0 < row_end; i0 += nth) {
            dst_f32[i0] = 0.0f;
        }
        return;
    }

    int e1 = -1;
    int rank_before = 0;

    for (int base = 0; base < N; base += 32) {
        const int q = base + tiisg;
        bool match = false;
        if (q < N) {
            const int qt = q / args.nei0;
            const int qu = q % args.nei0;
            match = (((device const int32_t *) (ids + qt*args.nbi1))[qu] == i02);
        }
        uint32_t mask = (uint32_t)(simd_vote::vote_t) simd_ballot(match);
        if (mask == 0) {
            continue;
        }
        if (base < p) {
            const uint32_t before_mask = (p - base >= 32) ? mask : (mask & ((1u << (p - base)) - 1u));
            rank_before += popcount(before_mask);
            if (base + 32 >= p && (rank_before & 1) != 0) {
                return;
            }
        }
        if (base + 32 > p) {
            if ((rank_before & 1) != 0) {
                return;
            }
            uint32_t after_mask = (base > p) ? mask : ((p - base < 31) ? (mask & (~0u << (p - base + 1))) : 0u);
            if (after_mask != 0) {
                e1 = base + ctz(after_mask);
                break;
            }
        }
    }

    device const char * src0_cur = src0s + (uint64_t) i02*args.nb02;

    if (e1 >= 0) {
        GrpOp::pair(args, src0_cur, src1, dst, shmem, p, e1, tgpig, tiisg, sgitg);
    } else {
        const int64_t i11 = idx % args.ne11;
        const int64_t i12 = iid1;
        device char * dst_cur = dst + ((uint64_t) idx*args.ne0 + (uint64_t) i12*args.ne1*args.ne0)*sizeof(float);
        device const char * src1_cur = src1 + (uint64_t) i11*args.nb11 + (uint64_t) i12*args.nb12;

        ggml_metal_kargs_mul_mv args0 = {
            /*.ne00 =*/ args.ne00,
            /*.ne01 =*/ args.ne01,
            /*.ne02 =*/ 1,
            /*.nb00 =*/ args.nb00,
            /*.nb01 =*/ args.nb01,
            /*.nb02 =*/ args.nb02,
            /*.nb03 =*/ args.nb02,
            /*.ne10 =*/ args.ne10,
            /*.ne11 =*/ 1,
            /*.ne12 =*/ 1,
            /*.nb10 =*/ args.nb10,
            /*.nb11 =*/ args.nb11,
            /*.nb12 =*/ args.nb12,
            /*.nb13 =*/ args.nb12,
            /*.ne0  =*/ args.ne0,
            /*.ne1  =*/ 1,
            /*.nr0  =*/ args.nr0,
            /*.r2   =*/ 1,
            /*.r3   =*/ 1,
        };

        GrpOp::single(args0, src0_cur, src1_cur, dst_cur, shmem, tgpig, tiisg, sgitg);
    }
}

typedef decltype(kernel_mul_mv_id_grp<mul_mv_id_grp_iq4_xs>) kernel_mul_mv_id_grp_t;

template [[host_name("kernel_mul_mv_id_q2_K_f32")]]        kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q2_K_f32_impl   <N_R0_Q2_K>>>;
template [[host_name("kernel_mul_mv_id_q3_K_f32")]]        kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q3_K_f32_impl   <N_R0_Q3_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32")]]        kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q4_K_f32_r4")]]     kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q4_K_f32_impl   <N_R0_ID_Q4_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32")]]        kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_impl   <N_R0_ID_Q5_K>>>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_rg2")]]    kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q5_K_f32_rg_impl<N_R0_ID_Q5_K, 2>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32")]]        kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_q6_K_f32_r4")]]     kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_q6_K_f32_impl   <N_R0_ID_Q6_K>>>;
template [[host_name("kernel_mul_mv_id_iq1_s_f32")]]       kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq1_m_f32")]]       kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq1_m_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xxs_f32")]]     kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_xs_f32")]]      kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_xs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_xxs_f32")]]     kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_xxs_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq3_s_f32")]]       kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq3_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq2_s_f32")]]       kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq2_s_f32_disp<ggml_metal_kargs_mul_mv>>>;
template [[host_name("kernel_mul_mv_id_iq4_nl_f32")]]      kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_nl_f32_impl <N_R0_IQ4_NL>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32")]]      kernel kernel_mul_mv_id_t     kernel_mul_mv_id<mmv_fn<kernel_mul_mv_iq4_xs_f32_impl <N_R0_ID_IQ4_XS>>>;
template [[host_name("kernel_mul_mv_id_iq4_xs_f32_grp")]]  kernel kernel_mul_mv_id_grp_t kernel_mul_mv_id_grp<mul_mv_id_grp_iq4_xs>;
template [[host_name("kernel_mul_mv_id_tq2_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq2_0_f32_impl  <N_R0_TQ2_0>>>;
template [[host_name("kernel_mul_mv_id_tq1_0_f32")]]   kernel kernel_mul_mv_id_t kernel_mul_mv_id<mmv_fn<kernel_mul_mv_tq1_0_f32_impl  <N_R0_TQ1_0>>>;

// Fused MoE gate_exps + up_exps + SWIGLU (Q4_K, Q5_K, IQ4_XS, ne21 <= 8)

static inline float mul_mv_id_gu_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float mul_mv_id_gu_q4_K_dot_f4(
        device const block_q4_K * b,
        short iq,
        short ir,
        float4 yl0, float4 yl1, float4 yl2, float4 yl3,
        float4 yh0, float4 yh1, float4 yh2, float4 yh3,
        float4 sumy) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    device const uint16_t * sc = (device const uint16_t *) b->scales + iq;
    device const uint16_t * q1 = (device const uint16_t *) b->qs + 16 * iq + 4 * ir;
    device const half     * dh = &b->d;

    uint16_t sc16[4];
    sc16[0] = sc[0] & kmask1;
    sc16[1] = sc[2] & kmask1;
    sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
    sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    const ushort4 q1v = *(device const ushort4 *) q1;
    const ushort4 q2v = *(device const ushort4 *) (q1 + 32);

    const float4 q1_0 = float4(q1v[0] & 0x000F, q1v[1] & 0x000F, q1v[2] & 0x000F, q1v[3] & 0x000F);
    const float4 q1_1 = float4(q1v[0] & 0x0F00, q1v[1] & 0x0F00, q1v[2] & 0x0F00, q1v[3] & 0x0F00);
    const float4 q1_2 = float4(q1v[0] & 0x00F0, q1v[1] & 0x00F0, q1v[2] & 0x00F0, q1v[3] & 0x00F0);
    const float4 q1_3 = float4(q1v[0] & 0xF000, q1v[1] & 0xF000, q1v[2] & 0xF000, q1v[3] & 0xF000);
    const float4 q2_0 = float4(q2v[0] & 0x000F, q2v[1] & 0x000F, q2v[2] & 0x000F, q2v[3] & 0x000F);
    const float4 q2_1 = float4(q2v[0] & 0x0F00, q2v[1] & 0x0F00, q2v[2] & 0x0F00, q2v[3] & 0x0F00);
    const float4 q2_2 = float4(q2v[0] & 0x00F0, q2v[1] & 0x00F0, q2v[2] & 0x00F0, q2v[3] & 0x00F0);
    const float4 q2_3 = float4(q2v[0] & 0xF000, q2v[1] & 0xF000, q2v[2] & 0xF000, q2v[3] & 0xF000);

    const float4 yl_e = float4(yl0[0], yl0[2], yl1[0], yl1[2]);
    const float4 yl_o = float4(yl0[1], yl0[3], yl1[1], yl1[3]);
    const float4 ym_e = float4(yl2[0], yl2[2], yl3[0], yl3[2]);
    const float4 ym_o = float4(yl2[1], yl2[3], yl3[1], yl3[3]);
    const float4 yh_e = float4(yh0[0], yh0[2], yh1[0], yh1[2]);
    const float4 yh_o = float4(yh0[1], yh0[3], yh1[1], yh1[3]);
    const float4 yn_e = float4(yh2[0], yh2[2], yh3[0], yh3[2]);
    const float4 yn_o = float4(yh2[1], yh2[3], yh3[1], yh3[3]);

    return (float) dh[0] * (
        (dot(yl_e, q1_0) + (1.f / 256.f) * dot(yl_o, q1_1)) * sc8[0] +
        (dot(ym_e, q1_2) + (1.f / 256.f) * dot(ym_o, q1_3)) * sc8[1] * (1.f / 16.f) +
        (dot(yh_e, q2_0) + (1.f / 256.f) * dot(yh_o, q2_1)) * sc8[4] +
        (dot(yn_e, q2_2) + (1.f / 256.f) * dot(yn_o, q2_3)) * sc8[5] * (1.f / 16.f)) -
        (float) dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
}

static inline float mul_mv_id_gu_q4_K_dot_sc(
        device const block_q4_K * b,
        short iq,
        short ir,
        float4 yl0, float4 yl1, float4 yl2, float4 yl3,
        float4 yh0, float4 yh1, float4 yh2, float4 yh3,
        float4 sumy) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    device const uint16_t * sc = (device const uint16_t *) b->scales + iq;
    device const uint16_t * q1 = (device const uint16_t *) b->qs + 16 * iq + 4 * ir;

    uint16_t sc16[4];
    sc16[0] = sc[0] & kmask1;
    sc16[1] = sc[2] & kmask1;
    sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
    sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);
    thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

    const ushort4 q1v = *(device const ushort4 *) q1;
    const ushort4 q2v = *(device const ushort4 *) (q1 + 32);

    float a0 = yl0[0]*(q1v[0]&0x000F) + yl0[2]*(q1v[1]&0x000F) + yl1[0]*(q1v[2]&0x000F) + yl1[2]*(q1v[3]&0x000F);
    float a1 = yl0[1]*(q1v[0]&0x0F00) + yl0[3]*(q1v[1]&0x0F00) + yl1[1]*(q1v[2]&0x0F00) + yl1[3]*(q1v[3]&0x0F00);
    float a2 = yl2[0]*(q1v[0]&0x00F0) + yl2[2]*(q1v[1]&0x00F0) + yl3[0]*(q1v[2]&0x00F0) + yl3[2]*(q1v[3]&0x00F0);
    float a3 = yl2[1]*(q1v[0]&0xF000) + yl2[3]*(q1v[1]&0xF000) + yl3[1]*(q1v[2]&0xF000) + yl3[3]*(q1v[3]&0xF000);
    float b0 = yh0[0]*(q2v[0]&0x000F) + yh0[2]*(q2v[1]&0x000F) + yh1[0]*(q2v[2]&0x000F) + yh1[2]*(q2v[3]&0x000F);
    float b1 = yh0[1]*(q2v[0]&0x0F00) + yh0[3]*(q2v[1]&0x0F00) + yh1[1]*(q2v[2]&0x0F00) + yh1[3]*(q2v[3]&0x0F00);
    float b2 = yh2[0]*(q2v[0]&0x00F0) + yh2[2]*(q2v[1]&0x00F0) + yh3[0]*(q2v[2]&0x00F0) + yh3[2]*(q2v[3]&0x00F0);
    float b3 = yh2[1]*(q2v[0]&0xF000) + yh2[3]*(q2v[1]&0xF000) + yh3[1]*(q2v[2]&0xF000) + yh3[3]*(q2v[3]&0xF000);

    return (float) b->d * ((a0 + (1.f / 256.f) * a1) * sc8[0] +
                           (a2 + (1.f / 256.f) * a3) * sc8[1] * (1.f / 16.f) +
                           (b0 + (1.f / 256.f) * b1) * sc8[4] +
                           (b2 + (1.f / 256.f) * b3) * sc8[5] * (1.f / 16.f)) -
           (float) b->dmin * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
}

[[host_name("kernel_mul_mv_id_q4_K_f32_gu_r1_f4")]]
kernel void kernel_mul_mv_id_q4_K_f32_gu_r1_f4(
        constant ggml_metal_kargs_mul_mv_id_gu & args,
        device const char * gate_s,
        device const char * up_s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int p    = (int) tgpig.z;
    const int iid1 = p / args.nei0;
    const int idx  = p % args.nei0;
    const int32_t i02 = ((device const int32_t *) (ids + (uint64_t) iid1 * args.nbi1))[idx];
    const int first_row = (int) (tgpig.x * (uint32_t) FC_mul_mv_nsg + sgitg);
    if (first_row >= args.ne01) {
        return;
    }

    device float * d = (device float *) dst + ((uint64_t) idx + (uint64_t) iid1 * args.ne1) * args.ne0;
    if (i02 < 0 || i02 >= args.ne02) {
        if (tiisg == 0 && first_row < args.ne0) {
            d[first_row] = 0.0f;
        }
        return;
    }

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int   nb = args.ne00 / QK_K;

    device const block_q4_K * xg = (device const block_q4_K *) (gate_s + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01);
    device const block_q4_K * xu = (device const block_q4_K *) (up_s   + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01);
    device const float      * y4 = (device const float      *) (src1   + (uint64_t) iid1 * args.nb12) + ix * QK_K + 64 * iq + 8 * ir;

    float sumg = 0.0f;
    float sumu = 0.0f;

    for (int ib = ix; ib < nb; ib += 4) {
        device const float4 * y4_f4 = (device const float4 *) y4;
        const float4 yl0 = y4_f4[ 0], yl1 = y4_f4[ 1];
        const float4 yl2 = y4_f4[ 8], yl3 = y4_f4[ 9];
        const float4 yh0 = y4_f4[32], yh1 = y4_f4[33];
        const float4 yh2 = y4_f4[40], yh3 = y4_f4[41];
        const float4 s01 = yl0 + yl1, s23 = yl2 + yl3, s45 = yh0 + yh1, s67 = yh2 + yh3;
        const float4 sumy = {
            s01[0] + s01[1] + s01[2] + s01[3],
            s23[0] + s23[1] + s23[2] + s23[3],
            s45[0] + s45[1] + s45[2] + s45[3],
            s67[0] + s67[1] + s67[2] + s67[3],
        };

        sumg += mul_mv_id_gu_q4_K_dot_f4(&xg[ib], iq, ir, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy);
        sumu += mul_mv_id_gu_q4_K_dot_f4(&xu[ib], iq, ir, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy);
        y4 += 4 * QK_K;
    }

    const float g = simd_sum(sumg);
    const float u = simd_sum(sumu);
    if (tiisg == 0 && first_row < args.ne0) {
        d[first_row] = mul_mv_id_gu_silu(g) * u;
    }
}

[[host_name("kernel_mul_mv_id_q4_K_f32_gu_seq_r2")]]
kernel void kernel_mul_mv_id_q4_K_f32_gu_seq_r2(
        constant ggml_metal_kargs_mul_mv_id_gu & args,
        device const char * gate_s,
        device const char * up_s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    const int p    = (int) tgpig.z;
    const int iid1 = p / args.nei0;
    const int idx  = p % args.nei0;
    const int32_t i02 = ((device const int32_t *) (ids + (uint64_t) iid1 * args.nbi1))[idx];
    const int first_row = (int) (tgpig.x * (uint32_t) FC_mul_mv_nsg + sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    device float * d = (device float *) dst + ((uint64_t) idx + (uint64_t) iid1 * args.ne1) * args.ne0;
    if (i02 < 0 || i02 >= args.ne02) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (tiisg == 0 && first_row + row < args.ne0) {
                d[first_row + row] = 0.0f;
            }
        }
        return;
    }

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;
    const int   nb = args.ne00 / QK_K;

    device const char  * xg_base = gate_s + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01;
    device const char  * xu_base = up_s   + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01;
    device const float * y_base  = (device const float *) (src1 + (uint64_t) iid1 * args.nb12) + ix * QK_K + 64 * iq + 8 * ir;

    for (short row = 0; row < NR0; ++row) {
        if (row > 0 && first_row + row >= args.ne01) {
            break;
        }
        float sg = 0.0f;
        float su = 0.0f;
        device const float      * y4 = y_base;
        device const block_q4_K * rg = (device const block_q4_K *) (xg_base + (uint64_t) row * args.nb01);
        device const block_q4_K * ru = (device const block_q4_K *) (xu_base + (uint64_t) row * args.nb01);

        for (int ib = ix; ib < nb; ib += 4) {
            device const float4 * y4_f4 = (device const float4 *) y4;
            const float4 yl0 = y4_f4[ 0], yl1 = y4_f4[ 1];
            const float4 yl2 = y4_f4[ 8], yl3 = y4_f4[ 9];
            const float4 yh0 = y4_f4[32], yh1 = y4_f4[33];
            const float4 yh2 = y4_f4[40], yh3 = y4_f4[41];
            const float4 s01 = yl0 + yl1, s23 = yl2 + yl3, s45 = yh0 + yh1, s67 = yh2 + yh3;
            const float4 sumy = {
                s01[0] + s01[1] + s01[2] + s01[3],
                s23[0] + s23[1] + s23[2] + s23[3],
                s45[0] + s45[1] + s45[2] + s45[3],
                s67[0] + s67[1] + s67[2] + s67[3],
            };

            sg += mul_mv_id_gu_q4_K_dot_sc(&rg[ib], iq, ir, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy);
            su += mul_mv_id_gu_q4_K_dot_sc(&ru[ib], iq, ir, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy);
            y4 += 4 * QK_K;
        }

        const float g = simd_sum(sg);
        const float u = simd_sum(su);
        if (tiisg == 0 && first_row + row < args.ne0) {
            d[first_row + row] = mul_mv_id_gu_silu(g) * u;
        }
    }
}

template<int NR0>
static inline void mul_mv_id_gu_q5_K_proj(
        device const block_q5_K * xb,
        int i,
        int first_row,
        int ne01,
        uint64_t nb01,
        short iq,
        short q_off,
        short l0,
        short sh1, short sh2, short sh3, short sh4,
        float4 yl0, float4 yl1, float4 yl2, float4 yl3,
        float4 yh0, float4 yh1, float4 yh2, float4 yh3,
        float4 sumy,
        thread float * sf) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    device const uint8_t  * q1 = xb[i].qs + q_off;
    device const uint8_t  * qh = xb[i].qh + l0;
    device const half     * dh = &xb[i].d;
    device const uint16_t * a  = (device const uint16_t *) xb[i].scales + iq;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (NR0 > 1 && row > 0 && first_row + row >= ne01) {
            break;
        }
        const uint2 q1v = *(device const uint2 *) q1;
        const uint2 q2v = *(device const uint2 *) (q1 + 64);
        const uint2 qhv = *(device const uint2 *) qh;

        uint16_t sc16[4];
        sc16[0] = a[0] & kmask1;
        sc16[1] = a[2] & kmask1;
        sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
        sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
        thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

        const uint32_t v0a = (q1v[0] & 0x0F0F0F0Fu) | (((qhv[0] >> sh1) & 0x01010101u) << 4);
        const uint32_t v0b = (q1v[1] & 0x0F0F0F0Fu) | (((qhv[1] >> sh1) & 0x01010101u) << 4);
        const uint32_t v1a = ((q1v[0] >> 4) & 0x0F0F0F0Fu) | (((qhv[0] >> sh2) & 0x01010101u) << 4);
        const uint32_t v1b = ((q1v[1] >> 4) & 0x0F0F0F0Fu) | (((qhv[1] >> sh2) & 0x01010101u) << 4);
        const uint32_t v2a = (q2v[0] & 0x0F0F0F0Fu) | (((qhv[0] >> sh3) & 0x01010101u) << 4);
        const uint32_t v2b = (q2v[1] & 0x0F0F0F0Fu) | (((qhv[1] >> sh3) & 0x01010101u) << 4);
        const uint32_t v3a = ((q2v[0] >> 4) & 0x0F0F0F0Fu) | (((qhv[0] >> sh4) & 0x01010101u) << 4);
        const uint32_t v3b = ((q2v[1] >> 4) & 0x0F0F0F0Fu) | (((qhv[1] >> sh4) & 0x01010101u) << 4);

        const float a0 = dot(yl0, float4(v0a & 0xFFu, (v0a >> 8) & 0xFFu, (v0a >> 16) & 0xFFu, v0a >> 24)) +
                         dot(yl1, float4(v0b & 0xFFu, (v0b >> 8) & 0xFFu, (v0b >> 16) & 0xFFu, v0b >> 24));
        const float a1 = dot(yl2, float4(v1a & 0xFFu, (v1a >> 8) & 0xFFu, (v1a >> 16) & 0xFFu, v1a >> 24)) +
                         dot(yl3, float4(v1b & 0xFFu, (v1b >> 8) & 0xFFu, (v1b >> 16) & 0xFFu, v1b >> 24));
        const float a2 = dot(yh0, float4(v2a & 0xFFu, (v2a >> 8) & 0xFFu, (v2a >> 16) & 0xFFu, v2a >> 24)) +
                         dot(yh1, float4(v2b & 0xFFu, (v2b >> 8) & 0xFFu, (v2b >> 16) & 0xFFu, v2b >> 24));
        const float a3 = dot(yh2, float4(v3a & 0xFFu, (v3a >> 8) & 0xFFu, (v3a >> 16) & 0xFFu, v3a >> 24)) +
                         dot(yh3, float4(v3b & 0xFFu, (v3b >> 8) & 0xFFu, (v3b >> 16) & 0xFFu, v3b >> 24));

        sf[row] += (float) dh[0] * (sc8[0] * a0 + sc8[1] * a1 + sc8[4] * a2 + sc8[5] * a3) -
                   (float) dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);

        q1 += nb01;
        qh += nb01;
        dh += nb01 / 2;
        a  += nb01 / 2;
    }
}

template<int NR0>
kernel void kernel_mul_mv_id_q5_K_f32_gu(
        constant ggml_metal_kargs_mul_mv_id_gu & args,
        device const char * gate_s,
        device const char * up_s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int p    = (int) tgpig.z;
    const int iid1 = p / args.nei0;
    const int idx  = p % args.nei0;
    const int32_t i02 = ((device const int32_t *) (ids + (uint64_t) iid1 * args.nbi1))[idx];
    const int first_row = (int) (tgpig.x * (uint32_t) FC_mul_mv_nsg + sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    device float * d = (device float *) dst + ((uint64_t) idx + (uint64_t) iid1 * args.ne1) * args.ne0;
    if (i02 < 0 || i02 >= args.ne02) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (tiisg == 0 && first_row + row < args.ne0) {
                d[first_row + row] = 0.0f;
            }
        }
        return;
    }

    const int   nb    = args.ne00 / QK_K;
    const short tid   = tiisg / 4;
    const short ix    = tiisg % 4;
    const short iq    = tid / 4;
    const short ir    = tid % 4;
    const short l0    = 8 * ir;
    const short q_off = 32 * iq + l0;
    const short y_off = 64 * iq + l0;
    const short sh1   = 2 * iq;
    const short sh2   = sh1 + 1;
    const short sh3   = sh1 + 4;
    const short sh4   = sh2 + 4;

    device const block_q5_K * xg = (device const block_q5_K *) (gate_s + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01);
    device const block_q5_K * xu = (device const block_q5_K *) (up_s   + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01);
    device const float      * y1 = (device const float      *) (src1   + (uint64_t) iid1 * args.nb12) + ix * QK_K + y_off;

    float sumg[NR0] = { 0.0f };
    float sumu[NR0] = { 0.0f };

    for (int i = ix; i < nb; i += 4) {
        device const float4 * y4 = (device const float4 *) y1;
        const float4 yl0 = y4[ 0], yl1 = y4[ 1];
        const float4 yl2 = y4[ 8], yl3 = y4[ 9];
        const float4 yh0 = y4[32], yh1 = y4[33];
        const float4 yh2 = y4[40], yh3 = y4[41];
        const float4 s01 = yl0 + yl1, s23 = yl2 + yl3, s45 = yh0 + yh1, s67 = yh2 + yh3;
        const float4 sumy = {
            s01[0] + s01[1] + s01[2] + s01[3],
            s23[0] + s23[1] + s23[2] + s23[3],
            s45[0] + s45[1] + s45[2] + s45[3],
            s67[0] + s67[1] + s67[2] + s67[3],
        };

        mul_mv_id_gu_q5_K_proj<NR0>(xg, i, first_row, args.ne01, args.nb01, iq, q_off, l0, sh1, sh2, sh3, sh4, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, sumg);
        mul_mv_id_gu_q5_K_proj<NR0>(xu, i, first_row, args.ne01, args.nb01, iq, q_off, l0, sh1, sh2, sh3, sh4, yl0, yl1, yl2, yl3, yh0, yh1, yh2, yh3, sumy, sumu);
        y1 += 4 * QK_K;
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0 && first_row + row < args.ne0) {
            d[first_row + row] = mul_mv_id_gu_silu(g) * u;
        }
    }
}

typedef decltype(kernel_mul_mv_id_q5_K_f32_gu<1>) kernel_mul_mv_id_q5_K_f32_gu_t;
template [[host_name("kernel_mul_mv_id_q5_K_f32_gu_r1")]] kernel kernel_mul_mv_id_q5_K_f32_gu_t kernel_mul_mv_id_q5_K_f32_gu<1>;
template [[host_name("kernel_mul_mv_id_q5_K_f32_gu_r2")]] kernel kernel_mul_mv_id_q5_K_f32_gu_t kernel_mul_mv_id_q5_K_f32_gu<2>;

template<int NR0>
static inline void mul_mv_id_gu_iq4_xs_proj(
        device const block_iq4_xs * xs,
        threadgroup const float * sh,
        int first_row,
        int ne01,
        int ns01,
        int ibl,
        short ib,
        short il,
        float4 y0, float4 y1, float4 y2, float4 y3,
        thread float * sf) {
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (NR0 > 1 && row > 0 && first_row + row >= ne01) {
            break;
        }
        const int r = first_row + (int) row;
        device const block_iq4_xs & xb = xs[(uint64_t) r * ns01 + ibl];
        const uint2 q4 = *(device const uint2 *) (xb.qs + 16 * ib + 8 * il);
        const uint32_t q0 = q4.x;
        const uint32_t q1 = q4.y;
        const float4 qf0 = { sh[q0 & 0xFu],        sh[(q0 >>  8) & 0xFu], sh[(q0 >> 16) & 0xFu], sh[(q0 >> 24) & 0xFu] };
        const float4 qf1 = { sh[(q0 >> 4) & 0xFu], sh[(q0 >> 12) & 0xFu], sh[(q0 >> 20) & 0xFu], sh[(q0 >> 28) & 0xFu] };
        const float4 qf2 = { sh[q1 & 0xFu],        sh[(q1 >>  8) & 0xFu], sh[(q1 >> 16) & 0xFu], sh[(q1 >> 24) & 0xFu] };
        const float4 qf3 = { sh[(q1 >> 4) & 0xFu], sh[(q1 >> 12) & 0xFu], sh[(q1 >> 20) & 0xFu], sh[(q1 >> 28) & 0xFu] };
        const int ls = (((xb.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((xb.scales_h >> (2 * ib)) & 3) << 4)) - 32;
        sf[row] += (float) xb.d * ls * (dot(y0, qf0) + dot(y1, qf1) + dot(y2, qf2) + dot(y3, qf3));
    }
}

[[host_name("kernel_mul_mv_id_iq4_xs_f32_gu_r2_sh")]]
kernel void kernel_mul_mv_id_iq4_xs_f32_gu_r2_sh(
        constant ggml_metal_kargs_mul_mv_id_gu & args,
        device const char * gate_s,
        device const char * up_s,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    const int p    = (int) tgpig.z;
    const int iid1 = p / args.nei0;
    const int idx  = p % args.nei0;
    const int32_t i02 = ((device const int32_t *) (ids + (uint64_t) iid1 * args.nbi1))[idx];
    const int first_row = (int) (tgpig.x * (uint32_t) FC_mul_mv_nsg + sgitg) * NR0;

    device float * d = (device float *) dst + ((uint64_t) idx + (uint64_t) iid1 * args.ne1) * args.ne0;
    if (i02 < 0 || i02 >= args.ne02) {
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (tiisg == 0 && first_row + row < args.ne0) {
                d[first_row + row] = 0.0f;
            }
        }
        return;
    }

    // Populate the 128 B IQ4NL LUT and synchronize before any simdgroup early return.
    threadgroup float * sh = (threadgroup float *) shmem;
    if (sgitg == 0) {
        sh[tiisg] = kvalues_iq4nl_f[tiisg % 16];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (first_row >= args.ne01) {
        return;
    }

    device const block_iq4_xs * xg = (device const block_iq4_xs *) (gate_s + (uint64_t) i02 * args.nb02);
    device const block_iq4_xs * xu = (device const block_iq4_xs *) (up_s   + (uint64_t) i02 * args.nb02);
    const int   nb   = args.ne00 / QK_K;
    const int   ns01 = (int) (args.nb01 / sizeof(block_iq4_xs));
    const short ix   = tiisg / 16;
    const short it   = tiisg % 16;
    const short ib   = it / 2;
    const short il   = it % 2;
    device const float * yb = (device const float *) (src1 + (uint64_t) iid1 * args.nb12) + ix * QK_K + ib * 32 + il * 8;

    float sumg[NR0] = { 0.0f };
    float sumu[NR0] = { 0.0f };

    for (int ibl = ix; ibl < nb; ibl += 2) {
        device const float4 * y4 = (device const float4 *) yb;
        const float4 y0 = y4[0], y1 = y4[4], y2 = y4[1], y3 = y4[5];
        mul_mv_id_gu_iq4_xs_proj<NR0>(xg, sh, first_row, args.ne01, ns01, ibl, ib, il, y0, y1, y2, y3, sumg);
        mul_mv_id_gu_iq4_xs_proj<NR0>(xu, sh, first_row, args.ne01, ns01, ibl, ib, il, y0, y1, y2, y3, sumu);
        yb += 2 * QK_K;
    }

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float g = simd_sum(sumg[row]);
        const float u = simd_sum(sumu[row]);
        if (tiisg == 0 && first_row + row < args.ne0) {
            d[first_row + row] = mul_mv_id_gu_silu(g) * u;
        }
    }
}

// Fused MoE down projection + weighted 8-expert reduction (MUL_MAT_ID + MUL + 7xADD).
// Each threadgroup processes a fixed output-row slice for one token (tgpig.z) across e = 0..7
// in lockstep, accumulating fma(w[e], dot_e) in FP32 directly into dst[ne01, T].

template<int NR0, bool CHECK_BOUNDS>
static inline void kernel_mul_mv_id_moe_dn_q6_K_block(
        device const block_q6_K * x,
        device const float      * yy,
        uint64_t                  nb01,
        short                     ql_off,
        short                     qh_off,
        short                     is,
        short                     row_lim,
        thread float              (&sum_e)[NR0]) {
    device const uint8_t * q1 = x->ql + ql_off;
    device const uint8_t * q2 = q1 + 32;
    device const uint8_t * qh = x->qh + qh_off;
    device const int8_t  * sc = x->scales + is;
    device const half    * dh = &x->d;

    device const float4 * yf = (device const float4 *) yy;
    const float4 y0 = yf[ 0];
    const float4 y1 = yf[ 8];
    const float4 y2 = yf[16];
    const float4 y3 = yf[24];

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (CHECK_BOUNDS && row > 0 && row >= row_lim) {
            break;
        }
        device const uint16_t * a1 = (device const uint16_t *) q1;
        device const uint16_t * a2 = (device const uint16_t *) q2;
        device const uint16_t * ah = (device const uint16_t *) qh;

        const uint32_t q1u = (uint32_t) a1[0] | ((uint32_t) a1[1] << 16);
        const uint32_t q2u = (uint32_t) a2[0] | ((uint32_t) a2[1] << 16);
        const uint32_t qhu = (uint32_t) ah[0] | ((uint32_t) ah[1] << 16);

        const uint32_t v0 = (q1u & 0x0F0F0F0Fu) | ((qhu & 0x03030303u) << 4);
        const uint32_t v1 = (q2u & 0x0F0F0F0Fu) | ((qhu & 0x0C0C0C0Cu) << 2);
        const uint32_t v2 = ((q1u >> 4) & 0x0F0F0F0Fu) | (qhu & 0x30303030u);
        const uint32_t v3 = ((q2u >> 4) & 0x0F0F0F0Fu) | ((qhu & 0xC0C0C0C0u) >> 2);

        const float s0 = dot(y0, float4(v0 & 0xFFu, (v0 >> 8) & 0xFFu, (v0 >> 16) & 0xFFu, v0 >> 24) - 32.0f);
        const float s1 = dot(y1, float4(v1 & 0xFFu, (v1 >> 8) & 0xFFu, (v1 >> 16) & 0xFFu, v1 >> 24) - 32.0f);
        const float s2 = dot(y2, float4(v2 & 0xFFu, (v2 >> 8) & 0xFFu, (v2 >> 16) & 0xFFu, v2 >> 24) - 32.0f);
        const float s3 = dot(y3, float4(v3 & 0xFFu, (v3 >> 8) & 0xFFu, (v3 >> 16) & 0xFFu, v3 >> 24) - 32.0f);

        sum_e[row] = fma((float) dh[0], s0 * sc[0] + s1 * sc[2] + s2 * sc[4] + s3 * sc[6], sum_e[row]);

        q1 += nb01;
        q2 += nb01;
        qh += nb01;
        sc += nb01;
        dh += nb01 / 2;
    }
}

template<int NR0, bool CHECK_BOUNDS>
static inline void kernel_mul_mv_id_moe_dn_q6_K_body(
        constant ggml_metal_kargs_mul_mv_id_moe_dn & args,
        device const char * src0s,
        device const char * src1,
        device const char * weights,
        device       char * dst,
        device const char * ids,
        int first_row,
        short row_lim,
        int tok,
        ushort tiisg) {
    const int   nb     = args.ne00 / QK_K;
    const short tid    = tiisg / 2;
    const short ix     = tiisg % 2;
    const short ip     = tid / 8;
    const short il     = tid % 8;
    const short l0     = 4 * il;
    const short is     = 8 * ip + l0 / 16;
    const short y_off  = 128 * ip + l0;
    const short ql_off =  64 * ip + l0;
    const short qh_off =  32 * ip + l0;

    device const int32_t * tok_ids = (device const int32_t *) (ids     + (uint64_t) tok * args.nbi1);
    device const float   * tok_w   = (device const float   *) (weights + (uint64_t) tok * args.nbw2);
    device const char    * tok_y   = src1 + (uint64_t) tok * args.nb12;

    float tot[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        tot[row] = 0.0f;
    }

    for (int e = 0; e < 8; ++e) {
        const int32_t i02 = tok_ids[e];
        if (i02 < 0 || i02 >= args.ne02) {
            continue;
        }
        const float we = tok_w[e];
        device const block_q6_K * x  = (device const block_q6_K *) (src0s + (uint64_t) i02 * args.nb02 + (uint64_t) first_row * args.nb01);
        device const float      * yy = (device const float      *) (tok_y + (uint64_t) e * args.nb11);

        float sum_e[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sum_e[row] = 0.0f;
        }

        if (FC_mul_mv_nb2) {
            kernel_mul_mv_id_moe_dn_q6_K_block<NR0, CHECK_BOUNDS>(
                    x + ix, yy + ix * QK_K + y_off, args.nb01, ql_off, qh_off, is, row_lim, sum_e);
        } else {
            for (int i = ix; i < nb; i += 2) {
                kernel_mul_mv_id_moe_dn_q6_K_block<NR0, CHECK_BOUNDS>(
                        x + i, yy + i * QK_K + y_off, args.nb01, ql_off, qh_off, is, row_lim, sum_e);
            }
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (CHECK_BOUNDS && row > 0 && row >= row_lim) {
                break;
            }
            const float sum_expert = simd_sum(sum_e[row]);
            tot[row] = fma(we, sum_expert, tot[row]);
        }
    }

    device float * dst_row = (device float *) (dst + (uint64_t) tok * args.nb_d1);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (CHECK_BOUNDS && row > 0 && row >= row_lim) {
            break;
        }
        if (tiisg == 0 && first_row + row < args.ne0) {
            dst_row[first_row + row] = tot[row];
        }
    }
}

template<int NR0>
kernel void kernel_mul_mv_id_moe_dn_q6_K_f32(
        constant ggml_metal_kargs_mul_mv_id_moe_dn & args,
        device const char * src0s,
        device const char * src1,
        device const char * weights,
        device       char * dst,
        device const char * ids,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int tok = (int) tgpig.z;
    const int first_row = ((int) tgpig.x * (int) FC_mul_mv_nsg + (int) sgitg) * NR0;
    if (first_row >= args.ne01) {
        return;
    }

    if (first_row + NR0 <= args.ne01) {
        kernel_mul_mv_id_moe_dn_q6_K_body<NR0, false>(args, src0s, src1, weights, dst, ids, first_row, NR0, tok, tiisg);
    } else {
        const short row_lim = (short) (args.ne01 - first_row);
        kernel_mul_mv_id_moe_dn_q6_K_body<NR0, true>(args, src0s, src1, weights, dst, ids, first_row, row_lim, tok, tiisg);
    }
}

template<int NR0, bool CHECK_BOUNDS>
static inline void kernel_mul_mv_id_moe_dn_q5_K_rg2_block(
        device const block_q5_K * x,
        device const float      * yy,
        uint64_t                  nb01,
        short                     iq,
        short                     l0,
        short                     q_off,
        short                     row_lim,
        thread float              (&sum_e)[NR0]) {
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short sh1 = 2 * iq;
    const short sh2 = sh1 + 1;
    const short sh3 = sh1 + 4;
    const short sh4 = sh2 + 4;

    device const float4 * y4 = (device const float4 *) yy;
    const float4 yl0 = y4[ 0], yl1 = y4[ 1];
    const float4 yl2 = y4[ 8], yl3 = y4[ 9];
    const float4 yh0 = y4[32], yh1 = y4[33];
    const float4 yh2 = y4[40], yh3 = y4[41];

    const float4 s01 = yl0 + yl1;
    const float4 s23 = yl2 + yl3;
    const float4 s45 = yh0 + yh1;
    const float4 s67 = yh2 + yh3;
    const float4 sumy = {
        s01[0] + s01[1] + s01[2] + s01[3],
        s23[0] + s23[1] + s23[2] + s23[3],
        s45[0] + s45[1] + s45[2] + s45[3],
        s67[0] + s67[1] + s67[2] + s67[3],
    };

    device const uint8_t  * q1 = x->qs + q_off;
    device const uint8_t  * qh = x->qh + l0;
    device const half     * dh = &x->d;
    device const uint16_t * a  = (device const uint16_t *) x->scales + iq;

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (CHECK_BOUNDS && row >= row_lim) {
            break;
        }
        const uint2 q1v = *(device const uint2 *) q1;
        const uint2 q2v = *(device const uint2 *) (q1 + 64);
        const uint2 qhv = *(device const uint2 *) qh;

        uint16_t sc16[4];
        sc16[0] = a[0] & kmask1;
        sc16[1] = a[2] & kmask1;
        sc16[2] = ((a[4] >> 0) & kmask2) | ((a[0] & kmask3) >> 2);
        sc16[3] = ((a[4] >> 4) & kmask2) | ((a[2] & kmask3) >> 2);
        thread const uint8_t * sc8 = (thread const uint8_t *) sc16;

        const uint32_t v0a = (q1v[0] & 0x0F0F0F0Fu) | (((qhv[0] >> sh1) & 0x01010101u) << 4);
        const uint32_t v0b = (q1v[1] & 0x0F0F0F0Fu) | (((qhv[1] >> sh1) & 0x01010101u) << 4);
        const uint32_t v1a = ((q1v[0] >> 4) & 0x0F0F0F0Fu) | (((qhv[0] >> sh2) & 0x01010101u) << 4);
        const uint32_t v1b = ((q1v[1] >> 4) & 0x0F0F0F0Fu) | (((qhv[1] >> sh2) & 0x01010101u) << 4);
        const uint32_t v2a = (q2v[0] & 0x0F0F0F0Fu) | (((qhv[0] >> sh3) & 0x01010101u) << 4);
        const uint32_t v2b = (q2v[1] & 0x0F0F0F0Fu) | (((qhv[1] >> sh3) & 0x01010101u) << 4);
        const uint32_t v3a = ((q2v[0] >> 4) & 0x0F0F0F0Fu) | (((qhv[0] >> sh4) & 0x01010101u) << 4);
        const uint32_t v3b = ((q2v[1] >> 4) & 0x0F0F0F0Fu) | (((qhv[1] >> sh4) & 0x01010101u) << 4);

        const float a0 = dot(yl0, float4(v0a & 0xFFu, (v0a >> 8) & 0xFFu, (v0a >> 16) & 0xFFu, v0a >> 24))
                       + dot(yl1, float4(v0b & 0xFFu, (v0b >> 8) & 0xFFu, (v0b >> 16) & 0xFFu, v0b >> 24));
        const float a1 = dot(yl2, float4(v1a & 0xFFu, (v1a >> 8) & 0xFFu, (v1a >> 16) & 0xFFu, v1a >> 24))
                       + dot(yl3, float4(v1b & 0xFFu, (v1b >> 8) & 0xFFu, (v1b >> 16) & 0xFFu, v1b >> 24));
        const float a2 = dot(yh0, float4(v2a & 0xFFu, (v2a >> 8) & 0xFFu, (v2a >> 16) & 0xFFu, v2a >> 24))
                       + dot(yh1, float4(v2b & 0xFFu, (v2b >> 8) & 0xFFu, (v2b >> 16) & 0xFFu, v2b >> 24));
        const float a3 = dot(yh2, float4(v3a & 0xFFu, (v3a >> 8) & 0xFFu, (v3a >> 16) & 0xFFu, v3a >> 24))
                       + dot(yh3, float4(v3b & 0xFFu, (v3b >> 8) & 0xFFu, (v3b >> 16) & 0xFFu, v3b >> 24));

        const float sf = (float) dh[0] * (sc8[0] * a0 + sc8[1] * a1 + sc8[4] * a2 + sc8[5] * a3)
                       - (float) dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
        sum_e[row] += sf;

        q1 += nb01;
        qh += nb01;
        dh += nb01 / 2;
        a  += nb01 / 2;
    }
}

template<int NR0, bool CHECK_BOUNDS>
static inline void kernel_mul_mv_id_moe_dn_q5_K_rg2_body(
        constant ggml_metal_kargs_mul_mv_id_moe_dn & args,
        device const char * src0s,
        device const char * src1,
        device const char * weights,
        device       char * dst,
        device const char * ids,
        int first_row,
        int r_base,
        short row_lim,
        int tok,
        ushort tiisg) {
    const int   nb    = args.ne00 / QK_K;
    const short tid   = tiisg / 4;
    const short ix    = (tiisg % 4) % 2;
    const short iq    = tid / 4;
    const short ir    = tid % 4;
    const short l0    = 8 * ir;
    const short q_off = 32 * iq + l0;
    const short y_off = 64 * iq + l0;

    device const int32_t * tok_ids = (device const int32_t *) (ids     + (uint64_t) tok * args.nbi1);
    device const float   * tok_w   = (device const float   *) (weights + (uint64_t) tok * args.nbw2);
    device const char    * tok_y   = src1 + (uint64_t) tok * args.nb12;

    float tot[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        tot[row] = 0.0f;
    }

    for (int e = 0; e < 8; ++e) {
        const int32_t i02 = tok_ids[e];
        if (i02 < 0 || i02 >= args.ne02) {
            continue;
        }
        const float we = tok_w[e];
        device const block_q5_K * x  = (device const block_q5_K *) (src0s + (uint64_t) i02 * args.nb02 + (uint64_t) r_base * args.nb01);
        device const float      * yy = (device const float      *) (tok_y + (uint64_t) e * args.nb11);

        float sum_e[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sum_e[row] = 0.0f;
        }

        if (FC_mul_mv_nb2) {
            kernel_mul_mv_id_moe_dn_q5_K_rg2_block<NR0, CHECK_BOUNDS>(
                    x + ix, yy + ix * QK_K + y_off, args.nb01, iq, l0, q_off, row_lim, sum_e);
        } else {
            for (int i = ix; i < nb; i += 2) {
                kernel_mul_mv_id_moe_dn_q5_K_rg2_block<NR0, CHECK_BOUNDS>(
                        x + i, yy + i * QK_K + y_off, args.nb01, iq, l0, q_off, row_lim, sum_e);
            }
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            float t = sum_e[row];
            FOR_UNROLL (ushort m = 1; m < 32; m <<= 1) {
                if (!(m & 2)) {
                    t += simd_shuffle_xor(t, m);
                }
            }
            tot[row] = fma(we, t, tot[row]);
        }
    }

    device float * dst_row = (device float *) (dst + (uint64_t) tok * args.nb_d1);
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if ((tiisg & ~2) == 0 && first_row + row < args.ne0) {
            dst_row[first_row + row] = tot[row];
        }
    }
}

template<int NR0>
kernel void kernel_mul_mv_id_moe_dn_q5_K_f32_rg2(
        constant ggml_metal_kargs_mul_mv_id_moe_dn & args,
        device const char * src0s,
        device const char * src1,
        device const char * weights,
        device       char * dst,
        device const char * ids,
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int tok = (int) tgpig.z;
    const int sg_first_row = ((int) tgpig.x * (int) FC_mul_mv_nsg + (int) sgitg) * 2 * NR0;
    if (sg_first_row >= args.ne01) {
        return;
    }

    const int first_row = sg_first_row + ((int) ((tiisg % 4) / 2)) * NR0;
    if (sg_first_row + 2 * NR0 <= args.ne01) {
        kernel_mul_mv_id_moe_dn_q5_K_rg2_body<NR0, false>(args, src0s, src1, weights, dst, ids, first_row, first_row, NR0, tok, tiisg);
    } else {
        const short row_lim = (short) clamp(args.ne01 - first_row, 0, NR0);
        const int   r_base  = min(first_row, args.ne01 - 1);
        kernel_mul_mv_id_moe_dn_q5_K_rg2_body<NR0, true>(args, src0s, src1, weights, dst, ids, first_row, r_base, row_lim, tok, tiisg);
    }
}

typedef decltype(kernel_mul_mv_id_moe_dn_q6_K_f32<1>) kernel_mul_mv_id_moe_dn_q6_K_t;
template [[host_name("kernel_mul_mv_id_moe_dn_q6_K_f32_r1")]]     kernel kernel_mul_mv_id_moe_dn_q6_K_t kernel_mul_mv_id_moe_dn_q6_K_f32<1>;
template [[host_name("kernel_mul_mv_id_moe_dn_q6_K_f32_r2")]]     kernel kernel_mul_mv_id_moe_dn_q6_K_t kernel_mul_mv_id_moe_dn_q6_K_f32<2>;

typedef decltype(kernel_mul_mv_id_moe_dn_q5_K_f32_rg2<1>) kernel_mul_mv_id_moe_dn_q5_K_t;
template [[host_name("kernel_mul_mv_id_moe_dn_q5_K_f32_rg2_r1")]] kernel kernel_mul_mv_id_moe_dn_q5_K_t kernel_mul_mv_id_moe_dn_q5_K_f32_rg2<1>;
template [[host_name("kernel_mul_mv_id_moe_dn_q5_K_f32_rg2_r2")]] kernel kernel_mul_mv_id_moe_dn_q5_K_t kernel_mul_mv_id_moe_dn_q5_K_f32_rg2<2>;
