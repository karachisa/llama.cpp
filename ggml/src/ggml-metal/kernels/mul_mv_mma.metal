#include "common.h"
#include "dequantize.h"

constant short FC_mul_mv_mma_nsg  [[function_constant(FC_MUL_MV_MMA + 0)]];
constant short FC_mul_mv_mma_ne12 [[function_constant(FC_MUL_MV_MMA + 1)]];
constant short FC_mul_mv_mma_r2   [[function_constant(FC_MUL_MV_MMA + 2)]];
constant short FC_mul_mv_mma_r3   [[function_constant(FC_MUL_MV_MMA + 3)]];
constant int   FC_mul_mv_mma_ne00 [[function_constant(FC_MUL_MV_MMA + 4)]];
constant bool  FC_mul_mv_mma_add         [[function_constant(FC_MUL_MV_MMA + 5)]];
constant bool  FC_mul_mv_mma_write_scale  [[function_constant(FC_MUL_MV_MMA + 6)]];
constant bool  FC_mul_mv_mma_single_batch [[function_constant(FC_MUL_MV_MMA + 7)]];

// a lane of a few-row MMA tile: A fragment row fm, B fragment columns fn and fn + 1
struct mul_mv_mma_tile {
    short    fm;
    short    fn;
    int      i01;
    int      i11;
    int      i1m;
    uint64_t offset0;
    uint64_t offset1;
};

// the A fragment row and the first B fragment column that lane l holds in an 8x8 simdgroup matrix
inline short mul_mv_mma_lane_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short mul_mv_mma_lane_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

template<short NT, short RT>
inline mul_mv_mma_tile mul_mv_mma_tile_init(constant ggml_metal_kargs_mul_mv_ext & args, uint3 tgpig, ushort tiisg) {
    mul_mv_mma_tile tile;
    tile.fm  = mul_mv_mma_lane_fm(tiisg);
    tile.fn  = mul_mv_mma_lane_fn(tiisg);
    tile.i01 = tgpig.x*(8*NT);
    tile.i11 = tgpig.y*(8*RT);
    tile.i1m = tgpig.z;

    const int i12 = tile.i1m%FC_mul_mv_mma_ne12;
    const int i13 = tile.i1m/FC_mul_mv_mma_ne12;

    tile.offset0 = (i12/FC_mul_mv_mma_r2)*args.nb02 + (i13/FC_mul_mv_mma_r3)*args.nb03;
    tile.offset1 = i12*args.nb12 + i13*args.nb13;

    return tile;
}

// the src0 row of A fragment row fm in 8-row tile t, clamped to the last row
inline device const char * mul_mv_mma_src0_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src0, short t) {
    const int r = min(tile.i01 + 8*t + tile.fm, args.ne01 - 1);
    return src0 + tile.offset0 + (uint64_t) r*args.nb01;
}

// the src1 row of B fragment column fn + e in 8-row tile rt, clamped to the last row
inline device const float * mul_mv_mma_src1_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src1, short rt, short e) {
    const int r = min(tile.i11 + 8*rt + tile.fn + e, args.ne11 - 1);
    return (device const float *) (src1 + tile.offset1 + (uint64_t) r*args.nb11);
}

constexpr constant static ushort mma_f16_1024_bits = 0x6400;
constexpr constant static half   mma_f16_1024      = 1024.0h;

// the halves 1024 + q for integers q < 1024: exact normal values, unlike the subnormal q*2^-24 that Metal may flush to zero
inline half2 mul_mv_mma_1024_plus(ushort2 q) {
    return as_type<half2>(q | mma_f16_1024_bits);
}

// adds up the K slices of the NSG simdgroups for an 8*NT x 8*RT output tile and writes it, plus the residual in src2 if FC_mul_mv_mma_add
template<short NT, short RT>
inline void mul_mv_mma_store(
        thread float (&acc)[RT][NT][2],
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src2,
        device char * dst,
        threadgroup char * shmem,
        thread const mul_mv_mma_tile & tile, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    device       float * dst_f32 = (device       float *) dst  + (uint64_t) tile.i1m*args.ne0*args.ne1;
    device const float * res_f32 = (device const float *) src2 + (uint64_t) tile.i1m*args.ne0*args.ne1;

    if (NSG == 1) {
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const int r0 = tile.i01 + 8*t + tile.fm;
                if (r0 < args.ne01) {
                    const int r10 = tile.i11 + 8*rt + tile.fn;
                    if (r10 < args.ne11) {
                        const uint64_t i = (uint64_t) r10*args.ne0 + r0;
                        dst_f32[i] = FC_mul_mv_mma_add ? acc[rt][t][0] + res_f32[i] : acc[rt][t][0];
                    }
                    const int r11 = r10 + 1;
                    if (r11 < args.ne11) {
                        const uint64_t i = (uint64_t) r11*args.ne0 + r0;
                        dst_f32[i] = FC_mul_mv_mma_add ? acc[rt][t][1] + res_f32[i] : acc[rt][t][1];
                    }
                }
            }
        }
        return;
    }

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = acc[rt][t][0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = acc[rt][t][1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx/(NT*64);
        const short t  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short e  = idx % 2;

        const int r0 = tile.i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int r1 = tile.i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;

        if (r0 < args.ne01 && r1 < args.ne11) {
            const uint64_t i = (uint64_t) r1*args.ne0 + r0;
            dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
        }
    }
}

// the per-type parts of kernel_mul_mv_mma_blk for 32-weight blocks. a src1 block splits into halves b0 and b1,
// and MMA step s uses half b1 when b1_step(s) and the .y value of a pair when y_step(s)
// q4_0: A lane (m, j) holds qs ushorts j and j + 1 (j even); a high nibble stays in place as 16*q, so b1 is divided by 16.
// B lane k = fm holds src1 values 2*k, 2*k + 1 (b0, low nibbles) and 2*k + 16, 2*k + 17 (b1, high nibbles) of a block
struct mul_mv_mma_q4_0 {
    typedef block_q4_0 block;
    typedef ushort2    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK4_0, b1 = QK4_0/4 };

    static short a_off(short fn) { return 1 + fn; }
    static short b_off(short fm) { return 2*fm; }

    static quants load(device const ushort * qs) { return ushort2(qs[0], qs[1]); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) {
        constexpr float hi_scale = 1.0f/16;
        return v*hi_scale;
    }

    static bool b1_step(short s) { return s % 2 != 0; }
    static bool y_step (short s) { return s >= 2; }

    static half2 frag(quants q, short s) {
        constexpr ushort lo_mask = 0x000F;
        constexpr ushort hi_mask = 0x00F0;
        constexpr half   lo_zero = 8.0h;
        constexpr half   hi_zero = 16*lo_zero;

        const ushort2 qq = s < 2 ? q : q >> 8;
        return s % 2 == 0 ? mul_mv_mma_1024_plus(qq & lo_mask) - (mma_f16_1024 + lo_zero) : mul_mv_mma_1024_plus(qq & hi_mask) - (mma_f16_1024 + hi_zero);
    }
};

// q8_0: A lane (m, j) holds qs bytes 4*j .. 4*j + 7 (j even); flipping the sign bit of a quant byte gives the unsigned q + 128.
// B lane k = fm holds src1 values b, b + 1 (b0) and b + 4, b + 5 (b1) of a block, b = 8*(k/2) + 2*(k%2)
struct mul_mv_mma_q8_0 {
    typedef block_q8_0 block;
    typedef ushort4    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK8_0, b1 = 2 };

    static short a_off(short fn) { return 1 + 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(qs[0], qs[1], qs[2], qs[3]); }
    static quants prep(quants q) {
        constexpr ushort sign_bits = 0x8080;
        return q ^ ushort4(sign_bits);
    }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s) {
        constexpr ushort byte_mask = 0x00FF;
        constexpr half   q_bias    = mma_f16_1024 + 128.0h;

        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return mul_mv_mma_1024_plus(qq & byte_mask) - q_bias;
    }
};

template<typename Q, short NT>
inline void load_mma_blk_a(device const ushort * const x[NT], int off, short fn, thread typename Q::quants * q, thread float * d) {
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + off;
        q[t] = Q::load(qs);
        d[t] = as_type<half>(*(qs - Q::a_off(fn)));
    }
}

template<typename Q, short RT>
inline void load_mma_blk_b(device const float2 * const y[RT][2], int ib, thread float2 (*b0)[2], thread float2 (*b1)[2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[rt][e] = y[rt][e][ib*(Q::qk/2)];
            b1[rt][e] = y[rt][e][ib*(Q::qk/2) + Q::b1];
        }
    }
}

// few-row mat-mat (2..16 src1 rows) on 8x8 simdgroup matrices for 32-weight block types: a threadgroup reads each weight once
// for 8*NT src0 rows x 8*RT src1 rows, and its NSG simdgroups split K
template<short NT, short RT, typename Q>
kernel void kernel_mul_mv_mma_blk(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00/Q::qk;

    // a block is d, then the quants
    constexpr short us_blk = sizeof(typename Q::block)/2;

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min((int) sgitg, nb - 1);
    load_mma_blk_a<Q, NT>(x, ib0*us_blk, tile.fn, q, d);
    load_mma_blk_b<Q, RT>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        load_mma_blk_a<Q, NT>(x, ibn*us_blk, tile.fn, q, d);
        load_mma_blk_b<Q, RT>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}


// f8_e4m3: 32 weights per block, no scale. a lane (m, j) holds bytes 4*j .. 4*j + 7
// (j even); each byte is looked up in a 256-entry half table staged in threadgroup memory.
struct mul_mv_mma_f8_e4m3 {
    typedef block_f8_e4m3 block;
    typedef ushort4       quants;

    enum { qk = 32, b1 = 2 };

    static short a_off(short fn) { return 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(qs[0], qs[1], qs[2], qs[3]); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s, threadgroup const half * lut) {
        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return half2(lut[qq.x & 0xFF], lut[qq.y & 0xFF]);
    }
};

template<short NT, short RT>
kernel void kernel_mul_mv_mma_f8(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_f8_e4m3;

    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    threadgroup half * lut = (threadgroup half *)(shmem + NSG*NT*RT*64*sizeof(float));
    for (int i = sgitg*32 + tiisg; i < 256; i += NSG*32) {
        lut[i] = (half) f8_e4m3_to_fp32(i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00/Q::qk;
    constexpr short us_blk = sizeof(block_f8_e4m3)/2;

    Q::quants q[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min((int) sgitg, nb - 1);
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + ib0*us_blk;
        q[t] = Q::load(qs);
    }
    load_mma_blk_b<Q, RT>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        Q::quants qc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const ushort * qs = x[t] + ibn*us_blk;
            q[t] = Q::load(qs);
        }
        load_mma_blk_b<Q, RT>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s, lut);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] += mp[rt][t].thread_elements()[0];
                acc[rt][t][1] += mp[rt][t].thread_elements()[1];
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_f8<4, 1>) mul_mv_mma_f8_t;

template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt1_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<1, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt2_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<2, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt4_rt1")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<4, 1>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt1_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<1, 2>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt2_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<2, 2>;
template [[host_name("kernel_mul_mv_mma_f8_e4m3_f32_nt4_rt2")]] kernel mul_mv_mma_f8_t kernel_mul_mv_mma_f8<4, 2>;

typedef decltype(kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>) mul_mv_mma_t;

template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 2, mul_mv_mma_q4_0>;

template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q8_0>;

// 2x-unrolled strided-K MMA for Q8_0 (NT = 1, RT = 1, NSG = 16):
// issues ib and ib + NSG in lockstep to improve DRAM/L1 overlap on wide-M shapes
// and avoids a redundant final prefetch when nb == NSG.
[[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt1_u2")]]
kernel void kernel_mul_mv_mma_q8_0_f32_nt1_rt1_u2(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;

    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<1, 1>(args, tgpig, tiisg);

    device const ushort * x = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, 0) + Q::a_off(tile.fn);

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        y[e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, 0, e) + Q::b_off(tile.fm));
    }

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    float acc[2] = { 0.0f, 0.0f };

    int ib = (int) sgitg;
    for (; ib + NSG < nb; ib += 2 * NSG) {
        const int ib1 = ib + NSG;

        device const ushort * qs0 = x + ib  * us_blk;
        device const ushort * qs1 = x + ib1 * us_blk;
        const typename Q::quants q0 = Q::prep(Q::load(qs0));
        const float d0 = as_type<half>(*(qs0 - Q::a_off(tile.fn)));
        const typename Q::quants q1 = Q::prep(Q::load(qs1));
        const float d1 = as_type<half>(*(qs1 - Q::a_off(tile.fn)));

        const float2 b0_00 = y[0][ib  * (Q::qk / 2)];
        const float2 b0_01 = y[1][ib  * (Q::qk / 2)];
        const float2 b1_00 = y[0][ib  * (Q::qk / 2) + Q::b1];
        const float2 b1_01 = y[1][ib  * (Q::qk / 2) + Q::b1];
        const float2 b0_10 = y[0][ib1 * (Q::qk / 2)];
        const float2 b0_11 = y[1][ib1 * (Q::qk / 2)];
        const float2 b1_10 = y[0][ib1 * (Q::qk / 2) + Q::b1];
        const float2 b1_11 = y[1][ib1 * (Q::qk / 2) + Q::b1];

        {
            simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                const float2 v0 = Q::b1_step(s) ? b1_00 : b0_00;
                const float2 v1 = Q::b1_step(s) ? b1_01 : b0_01;
                mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                const half2 h = Q::frag(q0, s);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
            acc[0] = fma(d0, mp.thread_elements()[0], acc[0]);
            acc[1] = fma(d0, mp.thread_elements()[1], acc[1]);
        }

        {
            simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                const float2 v0 = Q::b1_step(s) ? b1_10 : b0_10;
                const float2 v1 = Q::b1_step(s) ? b1_11 : b0_11;
                mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                const half2 h = Q::frag(q1, s);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
            acc[0] = fma(d1, mp.thread_elements()[0], acc[0]);
            acc[1] = fma(d1, mp.thread_elements()[1], acc[1]);
        }
    }

    if (ib < nb) {
        const float2 b00 = y[0][ib * (Q::qk / 2)];
        const float2 b01 = y[1][ib * (Q::qk / 2)];
        const float2 b10 = y[0][ib * (Q::qk / 2) + Q::b1];
        const float2 b11 = y[1][ib * (Q::qk / 2) + Q::b1];

        device const ushort * qs = x + ib * us_blk;
        const typename Q::quants qc = Q::prep(Q::load(qs));
        const float dc = as_type<half>(*(qs - Q::a_off(tile.fn)));

        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(s) ? b10 : b00;
            const float2 v1 = Q::b1_step(s) ? b11 : b01;
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            const half2 h = Q::frag(qc, s);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;

            simdgroup_multiply_accumulate(mp, ma, mb, mp);
        }
        acc[0] = fma(dc, mp.thread_elements()[0], acc[0]);
        acc[1] = fma(dc, mp.thread_elements()[1], acc[1]);
    }

    constexpr short ROW_SLOTS = 64;
    threadgroup float * red = (threadgroup float *) shmem;
    const short slot0 = tile.fm * 8 + tile.fn;
    red[sgitg * ROW_SLOTS + slot0 + 0] = acc[0];
    red[sgitg * ROW_SLOTS + slot0 + 1] = acc[1];

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device       float * dst_f32 = (device       float *) dst  + (uint64_t) tile.i1m * args.ne0 * args.ne1;
    device const float * res_f32 = (device const float *) src2 + (uint64_t) tile.i1m * args.ne0 * args.ne1;

    for (short idx = sgitg * 32 + tiisg; idx < ROW_SLOTS; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg * ROW_SLOTS + idx];
        }

        const int r0 = tile.i01 + (idx >> 3);
        const int r1 = tile.i11 + (idx & 7);

        if (r0 < args.ne01 && r1 < args.ne11) {
            const uint64_t i = (uint64_t) r1 * args.ne0 + r0;
            dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
        }
    }
}

// Dual-pointer paired Q8_0 MMA kernel (NT = 2, RT = 1, NSG = 16, 2x-unrolled strided-K):
// dispatches two adjacent Q8_0 matmuls sharing src1 in a single grid
// (2 * ceil(ne01 / 16) x ceil(ne11 / 8) x ne12 * ne13) with zero OOB reads on odd ne01.
[[host_name("kernel_pair_mma_q8_0_f32_nt2_rt1_u2")]]
kernel void kernel_pair_mma_q8_0_f32_nt2_rt1_u2(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;

    const short NSG       = FC_mul_mv_mma_nsg;
    const uint  n_tg_half = ((uint) args.ne01 + 15u) / 16u;
    const bool  is_b      = (tgpig.x >= n_tg_half);
    const uint  gx        = is_b ? (tgpig.x - n_tg_half) : tgpig.x;

    device const char * src0 = is_b ? src0_b : src0_a;
    device       char * dst  = is_b ? dst_b  : dst_a;

    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);
    const int i01  = (int) (gx * 16u);
    const int i11  = (int) (tgpig.y * 8u);
    const int i1m  = (int) tgpig.z;
    const int i12  = i1m % FC_mul_mv_mma_ne12;
    const int i13  = i1m / FC_mul_mv_mma_ne12;

    const uint64_t off0 = (uint64_t) (i12 / FC_mul_mv_mma_r2) * args.nb02
                        + (uint64_t) (i13 / FC_mul_mv_mma_r3) * args.nb03;
    const uint64_t off1 = (uint64_t) i12 * args.nb12
                        + (uint64_t) i13 * args.nb13;

    device const ushort * x[2];
    FOR_UNROLL (short t = 0; t < 2; ++t) {
        const int r0c = min(i01 + 8 * (int) t + (int) fm, args.ne01 - 1);
        x[t] = (device const ushort *) (src0 + off0 + (uint64_t) r0c * args.nb01) + Q::a_off(fn);
    }

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int r = min(i11 + (int) fn + (int) e, args.ne11 - 1);
        y[e] = (device const float2 *) ((device const float *) (src1 + off1 + (uint64_t) r * args.nb11) + Q::b_off(fm));
    }

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    float acc[2][2] = { { 0.0f, 0.0f }, { 0.0f, 0.0f } };

    int ib = (int) sgitg;
    for (; ib + NSG < nb; ib += 2 * NSG) {
        const int ib1 = ib + NSG;

        const float2 b0_00 = y[0][ib  * (Q::qk / 2)];
        const float2 b0_01 = y[1][ib  * (Q::qk / 2)];
        const float2 b1_00 = y[0][ib  * (Q::qk / 2) + Q::b1];
        const float2 b1_01 = y[1][ib  * (Q::qk / 2) + Q::b1];
        const float2 b0_10 = y[0][ib1 * (Q::qk / 2)];
        const float2 b0_11 = y[1][ib1 * (Q::qk / 2)];
        const float2 b1_10 = y[0][ib1 * (Q::qk / 2) + Q::b1];
        const float2 b1_11 = y[1][ib1 * (Q::qk / 2) + Q::b1];

        FOR_UNROLL (short t = 0; t < 2; ++t) {
            device const ushort * qs0 = x[t] + ib  * us_blk;
            device const ushort * qs1 = x[t] + ib1 * us_blk;
            const typename Q::quants q0 = Q::prep(Q::load(qs0));
            const float d0 = as_type<half>(*(qs0 - Q::a_off(fn)));
            const typename Q::quants q1 = Q::prep(Q::load(qs1));
            const float d1 = as_type<half>(*(qs1 - Q::a_off(fn)));

            {
                simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_float8x8 mb;
                    const float2 v0 = Q::b1_step(s) ? b1_00 : b0_00;
                    const float2 v1 = Q::b1_step(s) ? b1_01 : b0_01;
                    mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                    mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                    const half2 h = Q::frag(q0, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;

                    simdgroup_multiply_accumulate(mp, ma, mb, mp);
                }
                acc[t][0] = fma(d0, mp.thread_elements()[0], acc[t][0]);
                acc[t][1] = fma(d0, mp.thread_elements()[1], acc[t][1]);
            }

            {
                simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_float8x8 mb;
                    const float2 v0 = Q::b1_step(s) ? b1_10 : b0_10;
                    const float2 v1 = Q::b1_step(s) ? b1_11 : b0_11;
                    mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                    mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                    const half2 h = Q::frag(q1, s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;

                    simdgroup_multiply_accumulate(mp, ma, mb, mp);
                }
                acc[t][0] = fma(d1, mp.thread_elements()[0], acc[t][0]);
                acc[t][1] = fma(d1, mp.thread_elements()[1], acc[t][1]);
            }
        }
    }

    if (ib < nb) {
        const float2 b0_00 = y[0][ib * (Q::qk / 2)];
        const float2 b0_01 = y[1][ib * (Q::qk / 2)];
        const float2 b1_00 = y[0][ib * (Q::qk / 2) + Q::b1];
        const float2 b1_01 = y[1][ib * (Q::qk / 2) + Q::b1];

        FOR_UNROLL (short t = 0; t < 2; ++t) {
            device const ushort * qs0 = x[t] + ib * us_blk;
            const typename Q::quants q0 = Q::prep(Q::load(qs0));
            const float d0 = as_type<half>(*(qs0 - Q::a_off(fn)));

            simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                const float2 v0 = Q::b1_step(s) ? b1_00 : b0_00;
                const float2 v1 = Q::b1_step(s) ? b1_01 : b0_01;
                mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                const half2 h = Q::frag(q0, s);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
            acc[t][0] = fma(d0, mp.thread_elements()[0], acc[t][0]);
            acc[t][1] = fma(d0, mp.thread_elements()[1], acc[t][1]);
        }
    }

    threadgroup float * red = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < 2; ++t) {
        red[(sgitg * 2 + t) * 64 + 2 * tiisg + 0] = acc[t][0];
        red[(sgitg * 2 + t) * 64 + 2 * tiisg + 1] = acc[t][1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float * dst_f32 = (device float *) dst + (uint64_t) i1m * args.ne0 * args.ne1;
    for (short idx = (short) sgitg * 32 + (short) tiisg; idx < 128; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg * 128 + idx];
        }
        const short t = idx / 64;
        const short l = (idx % 64) / 2;
        const short e = idx % 2;
        const int r0 = i01 + 8 * (int) t + (int) mul_mv_mma_lane_fm((ushort) l);
        const int r1 = i11 + (int) mul_mv_mma_lane_fn((ushort) l) + (int) e;
        if (r0 < args.ne01 && r1 < args.ne11) {
            dst_f32[(uint64_t) r1 * args.ne0 + r0] = sum;
        }
    }
}

static inline float mul_mv_mma_log1p_f32(float x) {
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

// 2x-unrolled strided-K MMA for fused GDN ssm_ba (T = 6..8, NT = 1, RT = 1, NSG = 16).
// Rows [0, half) write sigmoid to dst_beta; rows [half, ne01) write softplus(x+dt)*a to dst_gate.
[[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_u2_gdn_ba")]]
kernel void kernel_mul_mv_mma_q8_0_f32_nt1_u2_gdn_ba(
        constant ggml_metal_kargs_mul_mv_mma_gdn_ba & args,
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
    using Q = mul_mv_mma_q8_0;

    const short NSG = FC_mul_mv_mma_nsg;
    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<1, 1>(args.mv, tgpig, tiisg);

    device const ushort * x = (device const ushort *) mul_mv_mma_src0_row(tile, args.mv, src0, 0) + Q::a_off(tile.fn);

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        y[e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args.mv, src1, 0, e) + Q::b_off(tile.fm));
    }

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    float acc[2] = { 0.0f, 0.0f };

    int ib = (int) sgitg;
    for (; ib + NSG < nb; ib += 2 * NSG) {
        const int ib1 = ib + NSG;

        device const ushort * qs0 = x + ib  * us_blk;
        device const ushort * qs1 = x + ib1 * us_blk;
        const typename Q::quants q0 = Q::prep(Q::load(qs0));
        const float d0 = as_type<half>(*(qs0 - Q::a_off(tile.fn)));
        const typename Q::quants q1 = Q::prep(Q::load(qs1));
        const float d1 = as_type<half>(*(qs1 - Q::a_off(tile.fn)));

        const float2 b0_00 = y[0][ib  * (Q::qk / 2)];
        const float2 b0_01 = y[1][ib  * (Q::qk / 2)];
        const float2 b1_00 = y[0][ib  * (Q::qk / 2) + Q::b1];
        const float2 b1_01 = y[1][ib  * (Q::qk / 2) + Q::b1];
        const float2 b0_10 = y[0][ib1 * (Q::qk / 2)];
        const float2 b0_11 = y[1][ib1 * (Q::qk / 2)];
        const float2 b1_10 = y[0][ib1 * (Q::qk / 2) + Q::b1];
        const float2 b1_11 = y[1][ib1 * (Q::qk / 2) + Q::b1];

        {
            simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                const float2 v0 = Q::b1_step(s) ? b1_00 : b0_00;
                const float2 v1 = Q::b1_step(s) ? b1_01 : b0_01;
                mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                const half2 h = Q::frag(q0, s);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
            acc[0] = fma(d0, mp.thread_elements()[0], acc[0]);
            acc[1] = fma(d0, mp.thread_elements()[1], acc[1]);
        }

        {
            simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                const float2 v0 = Q::b1_step(s) ? b1_10 : b0_10;
                const float2 v1 = Q::b1_step(s) ? b1_11 : b0_11;
                mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                const half2 h = Q::frag(q1, s);
                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp, ma, mb, mp);
            }
            acc[0] = fma(d1, mp.thread_elements()[0], acc[0]);
            acc[1] = fma(d1, mp.thread_elements()[1], acc[1]);
        }
    }

    if (ib < nb) {
        const float2 b00 = y[0][ib * (Q::qk / 2)];
        const float2 b01 = y[1][ib * (Q::qk / 2)];
        const float2 b10 = y[0][ib * (Q::qk / 2) + Q::b1];
        const float2 b11 = y[1][ib * (Q::qk / 2) + Q::b1];

        device const ushort * qs = x + ib * us_blk;
        const typename Q::quants qc = Q::prep(Q::load(qs));
        const float dc = as_type<half>(*(qs - Q::a_off(tile.fn)));

        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(s) ? b10 : b00;
            const float2 v1 = Q::b1_step(s) ? b11 : b01;
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            const half2 h = Q::frag(qc, s);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;

            simdgroup_multiply_accumulate(mp, ma, mb, mp);
        }
        acc[0] = fma(dc, mp.thread_elements()[0], acc[0]);
        acc[1] = fma(dc, mp.thread_elements()[1], acc[1]);
    }

    constexpr short ROW_SLOTS = 64;
    threadgroup float * red = (threadgroup float *) shmem;
    const short slot0 = tile.fm * 8 + tile.fn;
    red[sgitg * ROW_SLOTS + slot0 + 0] = acc[0];
    red[sgitg * ROW_SLOTS + slot0 + 1] = acc[1];

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int half_m = args.mv.ne01 >> 1;
    for (short idx = sgitg * 32 + tiisg; idx < ROW_SLOTS; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg * ROW_SLOTS + idx];
        }

        const int r0 = tile.i01 + (idx >> 3);
        const int r1 = tile.i11 + (idx & 7);

        if (r0 < args.mv.ne01 && r1 < args.mv.ne11) {
            const uint64_t flat_b = (uint64_t) tile.i1m * (uint64_t) args.mv.ne11 + (uint64_t) r1;
            const uint64_t d2 = flat_b % (uint64_t) args.n_st;
            const uint64_t d3 = flat_b / (uint64_t) args.n_st;
            if (r0 < half_m) {
                *(device float *) (dst_beta + d3 * args.nb_b3 + d2 * args.nb_b2 + (uint64_t) r0 * args.nb_b1) =
                    1.0f / (1.0f + exp(-sum));
            } else {
                const int h = r0 - half_m;
                const float v  = sum + ((device const float *) src_dt)[h];
                const float sp = select(mul_mv_mma_log1p_f32(precise::exp(v)), v, v > 20.0f);
                *(device float *) (dst_gate + d3 * args.nb_g2 + d2 * args.nb_g1 + (uint64_t) h * sizeof(float)) =
                    sp * ((device const float *) src_a)[h];
            }
        }
    }
}

// 2D Strided-K x Row-Split MMA for Q8_0 (RT = 1):
// NSG simdgroups form RS = NSG / KS row groups of 8 * NT rows, each splitting K across KS strided SGs.
// For NT = 2, KS = 8, NSG = 32 (4 row groups -> 64 rows/TG, 16 KiB shmem), 4096x2048 launches 32 balanced TGs.
template<short NT, short KS>
kernel void kernel_mul_mv_mma_q8_0_f32_2d(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;

    const short NSG = FC_mul_mv_mma_nsg;
    const short RS  = NSG / KS;
    const short rsg = sgitg / KS;
    const short ksg = sgitg % KS;

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   i01 = ((int) tgpig.x * RS + (int) rsg) * (8 * NT);
    const int   i11 = (int) tgpig.y * 8;
    const int   i1m = (int) tgpig.z;

    const int i12 = i1m % FC_mul_mv_mma_ne12;
    const int i13 = i1m / FC_mul_mv_mma_ne12;
    const uint64_t offset0 = (i12 / FC_mul_mv_mma_r2) * args.nb02 + (i13 / FC_mul_mv_mma_r3) * args.nb03;
    const uint64_t offset1 = i12 * args.nb12 + i13 * args.nb13;

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = min(i01 + 8 * t + fm, args.ne01 - 1);
        x[t] = (device const ushort *) (src0 + offset0 + (uint64_t) r * args.nb01) + Q::a_off(fn);
    }

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int r1 = min(i11 + fn + e, args.ne11 - 1);
        y[e] = (device const float2 *) ((device const float *) (src1 + offset1 + (uint64_t) r1 * args.nb11) + Q::b_off(fm));
    }

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    float acc[NT][2] = {};

    if (i01 < args.ne01) {
        for (int ib = ksg; ib < nb; ib += KS) {
            const float2 b00 = y[0][ib * (Q::qk / 2)];
            const float2 b01 = y[1][ib * (Q::qk / 2)];
            const float2 b10 = y[0][ib * (Q::qk / 2) + Q::b1];
            const float2 b11 = y[1][ib * (Q::qk / 2) + Q::b1];

            typename Q::quants qc[NT];
            float dc[NT];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                device const ushort * qs = x[t] + ib * us_blk;
                qc[t] = Q::prep(Q::load(qs));
                dc[t] = as_type<half>(*(qs - Q::a_off(fn)));
            }

            simdgroup_float8x8 mp[NT];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }

            FOR_UNROLL (short s = 0; s < 4; ++s) {
                simdgroup_float8x8 mb;
                const float2 v0 = Q::b1_step(s) ? b10 : b00;
                const float2 v1 = Q::b1_step(s) ? b11 : b01;
                mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    const half2 h = Q::frag(qc[t], s);
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = h.x;
                    ma.thread_elements()[1] = h.y;

                    simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
                }
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                acc[t][0] = fma(dc[t], mp[t].thread_elements()[0], acc[t][0]);
                acc[t][1] = fma(dc[t], mp[t].thread_elements()[1], acc[t][1]);
            }
        }
    }

    constexpr short TILE_SLOTS = NT * 64;
    threadgroup float * red = (threadgroup float *) shmem;
    const int grp_base = (int) rsg * KS * TILE_SLOTS;
    const short slot0 = fm * 8 + fn;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        red[grp_base + ((int) ksg * NT + t) * 64 + slot0 + 0] = acc[t][0];
        red[grp_base + ((int) ksg * NT + t) * 64 + slot0 + 1] = acc[t][1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i01 < args.ne01) {
        device       float * dst_f32 = (device       float *) dst  + (uint64_t) i1m * args.ne0 * args.ne1;
        device const float * res_f32 = (device const float *) src2 + (uint64_t) i1m * args.ne0 * args.ne1;

        for (int idx = (int) ksg * 32 + (int) tiisg; idx < TILE_SLOTS; idx += (int) KS * 32) {
            float sum = 0.0f;
            FOR_UNROLL (short k = 0; k < KS; ++k) {
                sum += red[grp_base + (int) k * TILE_SLOTS + idx];
            }

            const int r0 = i01 + (idx >> 3);
            const int r1 = i11 + (idx & 7);

            if (r0 < args.ne01 && r1 < args.ne11) {
                const uint64_t i = (uint64_t) r1 * args.ne0 + r0;
                dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
            }
        }
    }
}

template [[host_name("kernel_mul_mv_mma_q8_0_f32_2d_nt2_ks8_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q8_0_f32_2d<2, 8>;

static inline void helper_mma_store_scale_silu(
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

template<short NT>
inline void mul_mv_mma_store_scale_silu(
        thread float (&acc)[1][NT][2],
        constant ggml_metal_kargs_mul_mv_mma_scale_silu & args,
        device char * dst_lo,
        device char * dst_sc,
        threadgroup char * shmem,
        thread const mul_mv_mma_tile & tile, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    if (NSG == 1) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const int r0 = tile.i01 + 8 * t + tile.fm;
            if (r0 < args.mv.ne01) {
                const int r10 = tile.i11 + tile.fn;
                if (r10 < args.mv.ne11) {
                    const uint64_t off_lo = (uint64_t) tile.i1m * args.nb_lo2 + (uint64_t) r10 * args.nb_lo1;
                    const uint64_t off_sc = (uint64_t) tile.i1m * args.nb_sc2 + (uint64_t) r10 * args.nb_sc1;
                    helper_mma_store_scale_silu(
                        dst_lo, dst_sc, off_lo, off_sc,
                        r0, args.lo_off, args.lo_ne0, args.scale, acc[0][t][0], FC_mul_mv_mma_write_scale);
                }
                const int r11 = r10 + 1;
                if (r11 < args.mv.ne11) {
                    const uint64_t off_lo = (uint64_t) tile.i1m * args.nb_lo2 + (uint64_t) r11 * args.nb_lo1;
                    const uint64_t off_sc = (uint64_t) tile.i1m * args.nb_sc2 + (uint64_t) r11 * args.nb_sc1;
                    helper_mma_store_scale_silu(
                        dst_lo, dst_sc, off_lo, off_sc,
                        r0, args.lo_off, args.lo_ne0, args.scale, acc[0][t][1], FC_mul_mv_mma_write_scale);
                }
            }
        }
        return;
    }

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        red[(sgitg * NT + t) * 64 + 2 * tiisg + 0] = acc[0][t][0];
        red[(sgitg * NT + t) * 64 + 2 * tiisg + 1] = acc[0][t][1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg * 32 + tiisg; idx < NT * 64; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg * (NT * 64) + idx];
        }

        const short t = idx / 64;
        const short l = (idx % 64) / 2;
        const short e = idx % 2;

        const int r0 = tile.i01 + 8 * t + mul_mv_mma_lane_fm(l);
        const int r1 = tile.i11 + mul_mv_mma_lane_fn(l) + e;

        if (r0 < args.mv.ne01 && r1 < args.mv.ne11) {
            const uint64_t off_lo = (uint64_t) tile.i1m * args.nb_lo2 + (uint64_t) r1 * args.nb_lo1;
            const uint64_t off_sc = (uint64_t) tile.i1m * args.nb_sc2 + (uint64_t) r1 * args.nb_sc1;
            helper_mma_store_scale_silu(
                dst_lo, dst_sc, off_lo, off_sc,
                r0, args.lo_off, args.lo_ne0, args.scale, sum, FC_mul_mv_mma_write_scale);
        }
    }
}

// Fused few-row MMA (RT = 1, ne11 <= 8) for Q8_0 + SCALE + [VIEW] + SILU
template<short NT>
kernel void kernel_mul_mv_mma_q8_0_f32_scale_silu(
        constant ggml_metal_kargs_mul_mv_mma_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_lo,
        device       char * dst_sc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;

    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, 1>(args.mv, tgpig, tiisg);

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args.mv, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[1][2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        y[0][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args.mv, src1, 0, e) + Q::b_off(tile.fm));
    }

    float acc[1][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[1][2];
    float2 b1[1][2];

    const int ib0 = min((int) sgitg, nb - 1);
    load_mma_blk_a<Q, NT>(x, ib0 * us_blk, tile.fn, q, d);
    load_mma_blk_b<Q, 1>(y, ib0, b0, b1);

    for (int ib = sgitg; ib < nb; ib += NSG) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[1][2];
        float2 b1c[1][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0c[0][e] = b0[0][e];
            b1c[0][e] = Q::prep_b1(b1[0][e]);
        }

        const int ibn = min(ib + NSG, nb - 1);
        load_mma_blk_a<Q, NT>(x, ibn * us_blk, tile.fn, q, d);
        load_mma_blk_b<Q, 1>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(s) ? b1c[0][0] : b0c[0][0];
            const float2 v1 = Q::b1_step(s) ? b1c[0][1] : b0c[0][1];
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[0][t][0] = fma(dc[t], mp[t].thread_elements()[0], acc[0][t][0]);
            acc[0][t][1] = fma(dc[t], mp[t].thread_elements()[1], acc[0][t][1]);
        }
    }

    mul_mv_mma_store_scale_silu<NT>(acc, args, dst_lo, dst_sc, shmem, tile, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_q8_0_f32_scale_silu<1>) mul_mv_mma_scale_silu_t;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_scale_silu_nt1_rt1")]] kernel mul_mv_mma_scale_silu_t kernel_mul_mv_mma_q8_0_f32_scale_silu<1>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_scale_silu_nt2_rt1")]] kernel mul_mv_mma_scale_silu_t kernel_mul_mv_mma_q8_0_f32_scale_silu<2>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_scale_silu_nt4_rt1")]] kernel mul_mv_mma_scale_silu_t kernel_mul_mv_mma_q8_0_f32_scale_silu<4>;

// Fused few-row MMA (NT = 1, RT = 1, ne11 in 4..8) for Q8_0 + SCALE + [VIEW] + SILU:
// contiguous K slices per simdgroup (nsg = 32, 8 KiB shmem) with full tgpig.z batch support
// and compile-time batch-offset elimination when FC_mul_mv_mma_single_batch is true.
[[host_name("kernel_mul_mv_mma_q8_0_f32_scale_silu_ck_nt1_rt1")]]
kernel void kernel_mul_mv_mma_q8_0_f32_scale_silu_ck_nt1_rt1(
        constant ggml_metal_kargs_mul_mv_mma_scale_silu & args,
        device const char * src0,
        device const char * src1,
        device       char * dst_lo,
        device       char * dst_sc,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;

    const short NSG = FC_mul_mv_mma_nsg;
    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   i01 = (int) tgpig.x * 8;
    const int   i11 = (int) tgpig.y * 8;

    const int i1m = FC_mul_mv_mma_single_batch ? 0 : (int) tgpig.z;
    uint64_t offset0 = 0;
    uint64_t offset1 = 0;
    if (!FC_mul_mv_mma_single_batch) {
        const int i12 = i1m % FC_mul_mv_mma_ne12;
        const int i13 = i1m / FC_mul_mv_mma_ne12;
        offset0 = (i12 / FC_mul_mv_mma_r2) * args.mv.nb02 + (i13 / FC_mul_mv_mma_r3) * args.mv.nb03;
        offset1 = i12 * args.mv.nb12 + i13 * args.mv.nb13;
    }

    const int r0_in = min(i01 + fm, args.mv.ne01 - 1);
    device const ushort * x = (device const ushort *) (src0 + offset0 + (uint64_t) r0_in * args.mv.nb01) + Q::a_off(fn);

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int r1_in = min(i11 + fn + e, args.mv.ne11 - 1);
        y[e] = (device const float2 *) ((device const float *) (src1 + offset1 + (uint64_t) r1_in * args.mv.nb11) + Q::b_off(fm));
    }

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    const int per_sg   = (nb + NSG - 1) / NSG;
    const int ib_start = (int) sgitg * per_sg;
    const int ib_end   = min(nb, ((int) sgitg + 1) * per_sg);

    float acc[2] = { 0.0f, 0.0f };

    for (int ib = ib_start; ib < ib_end; ++ib) {
        float2 b0[2], b1[2];
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ib * (Q::qk / 2)];
            b1[e] = y[e][ib * (Q::qk / 2) + Q::b1];
        }

        device const ushort * qs = x + ib * us_blk;
        const typename Q::quants qc = Q::prep(Q::load(qs));
        const float dc = as_type<half>(*(qs - Q::a_off(fn)));

        simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(s) ? b1[0] : b0[0];
            const float2 v1 = Q::b1_step(s) ? b1[1] : b0[1];
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            const half2 h = Q::frag(qc, s);
            simdgroup_half8x8 ma;
            ma.thread_elements()[0] = h.x;
            ma.thread_elements()[1] = h.y;

            simdgroup_multiply_accumulate(mp, ma, mb, mp);
        }

        acc[0] = fma(dc, mp.thread_elements()[0], acc[0]);
        acc[1] = fma(dc, mp.thread_elements()[1], acc[1]);
    }

    constexpr short ROW_SLOTS = 64;
    threadgroup float * red = (threadgroup float *) shmem;
    const short slot = fm * 8 + fn;
    red[sgitg * ROW_SLOTS + slot + 0] = acc[0];
    red[sgitg * ROW_SLOTS + slot + 1] = acc[1];

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg * 32 + tiisg; idx < ROW_SLOTS; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg * ROW_SLOTS + idx];
        }

        const int r0 = i01 + (idx >> 3);
        const int r1 = i11 + (idx & 7);

        if (r0 < args.mv.ne01 && r1 < args.mv.ne11) {
            const uint64_t off_lo = (FC_mul_mv_mma_single_batch ? 0 : (uint64_t) i1m * args.nb_lo2) + (uint64_t) r1 * args.nb_lo1;
            const uint64_t off_sc = (FC_mul_mv_mma_single_batch ? 0 : (uint64_t) i1m * args.nb_sc2) + (uint64_t) r1 * args.nb_sc1;
            helper_mma_store_scale_silu(
                dst_lo, dst_sc, off_lo, off_sc,
                r0, args.lo_off, args.lo_ne0, args.scale, sum, FC_mul_mv_mma_write_scale);
        }
    }
}

// Fused few-row MMA (NSG = 1, NT = 4, RT = 1, ne11 <= 8) for Q8_0 + [RESHAPE] + DSV4_HC_PRE(gated):
// tile t in 0..3 maps 1-to-1 onto HC stream h = t for the 8 embedding indices tgpig.x * 8 + fm,
// zero shmem, zero barriers, zero cross-lane shuffles
[[host_name("kernel_mul_mv_mma_q8_0_f32_hc_pre_nt4_rt1")]]
kernel void kernel_mul_mv_mma_q8_0_f32_hc_pre_nt4_rt1(
        constant ggml_metal_kargs_mul_mv_mma_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * x,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    using Q = mul_mv_mma_q8_0;

    constexpr short NT = 4;

    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const int   i11 = (int) tgpig.y * 8;

    const int i_embd         = (int) tgpig.x * 8 + fm;
    const int i_embd_clamped = min(i_embd, args.n_embd - 1);

    device const ushort * x_w[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const int r = i_embd_clamped + (int) t * args.n_embd;
        x_w[t] = (device const ushort *) (src0 + (uint64_t) r * args.mv.nb01) + Q::a_off(fn);
    }

    device const float2 * y[1][2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int r1 = min(i11 + fn + (int) e, args.mv.ne11 - 1);
        y[0][e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.mv.nb11) + Q::b_off(fm));
    }

    float acc[1][NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[1][2];
    float2 b1[1][2];

    load_mma_blk_a<Q, NT>(x_w, 0, fn, q, d);
    load_mma_blk_b<Q, 1>(y, 0, b0, b1);

    for (int ib = 0; ib < nb; ++ib) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[1][2];
        float2 b1c[1][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0c[0][e] = b0[0][e];
            b1c[0][e] = Q::prep_b1(b1[0][e]);
        }

        const int ibn = min(ib + 1, nb - 1);
        load_mma_blk_a<Q, NT>(x_w, ibn * us_blk, fn, q, d);
        load_mma_blk_b<Q, 1>(y, ibn, b0, b1);

        simdgroup_float8x8 mp[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(s) ? b1c[0][0] : b0c[0][0];
            const float2 v1 = Q::b1_step(s) ? b1c[0][1] : b0c[0][1];
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[0][t][0] = fma(dc[t], mp[t].thread_elements()[0], acc[0][t][0]);
            acc[0][t][1] = fma(dc[t], mp[t].thread_elements()[1], acc[0][t][1]);
        }
    }

    if (i_embd < args.n_embd) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int r1 = i11 + fn + (int) e;
            if (r1 < args.mv.ne11) {
                device const char * xb = x + (uint64_t) i_embd * args.nb_x0 + (uint64_t) r1 * args.nb_x2;
                float res = 0.0f;
                FOR_UNROLL (short h = 0; h < 4; ++h) {
                    const float g  = 1.0f / (1.0f + exp(-acc[0][h][e]));
                    const float xv = *(device const float *) (xb + (uint64_t) h * args.nb_x1);
                    res = fma(xv, g, res);
                }
                *(device float *) (dst + (uint64_t) i_embd * args.nb_d0 + (uint64_t) r1 * args.nb_d1) = args.hc_scale * res;
            }
        }
    }
}

// Fused few-row MMA (H-split 2 x K-split 4 = 8 SGs/TG, NT = 2, ne11 in [5, 8]) for Q8_0 + [RESHAPE] + DSV4_HC_PRE(gated):
// each TG covers 8 embedding indices x all 4 HC streams x up to 8 tokens with 4 KiB shmem reduction.
// Requires FC_mul_mv_mma_ne00 >= 128 and divisible by 32.
[[host_name("kernel_mul_mv_mma_q8_0_f32_hc_pre_hk_nt2_k4")]]
kernel void kernel_mul_mv_mma_q8_0_f32_hc_pre_hk_nt2_k4(
        constant ggml_metal_kargs_mul_mv_mma_hc_pre & args,
        device const char * src0,
        device const char * src1,
        device const char * x,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    using Q = mul_mv_mma_q8_0;

    constexpr short NT    = 2;
    constexpr short K_NSG = 4;
    constexpr short H_NSG = 4 / NT;

    const short fm             = mul_mv_mma_lane_fm(tiisg);
    const short fn             = mul_mv_mma_lane_fn(tiisg);
    const int   i11            = (int) tgpig.y * 8;
    const int   i_embd         = (int) tgpig.x * 8 + fm;
    const int   i_embd_clamped = min(i_embd, args.n_embd - 1);

    const short h_grp  = sgitg / K_NSG;
    const short k_grp  = sgitg % K_NSG;
    const short h_base = h_grp * NT;

    device const ushort * x_w[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        const uint64_t r = (uint64_t) i_embd_clamped + (uint64_t) (h_base + t) * (uint64_t) args.n_embd;
        x_w[t] = (device const ushort *) (src0 + (uint64_t) r * args.mv.nb01) + Q::a_off(fn);
    }

    device const float2 * y[2];
    FOR_UNROLL (short e = 0; e < 2; ++e) {
        const int r1 = min(i11 + fn + (int) e, args.mv.ne11 - 1);
        y[e] = (device const float2 *) ((device const float *) (src1 + (uint64_t) r1 * args.mv.nb11) + Q::b_off(fm));
    }

    float acc[NT][2] = {};

    const int nb = FC_mul_mv_mma_ne00 / Q::qk;
    constexpr short us_blk = sizeof(typename Q::block) / 2;

    for (int ib = k_grp; ib < nb; ib += K_NSG) {
        float2 b0[2];
        float2 b1[2];
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b0[e] = y[e][ib * (Q::qk / 2)];
            b1[e] = Q::prep_b1(y[e][ib * (Q::qk / 2) + Q::b1]);
        }

        typename Q::quants qc[NT];
        float dc[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            device const ushort * qs = x_w[t] + ib * us_blk;
            qc[t] = Q::prep(Q::load(qs));
            dc[t] = as_type<half>(*(qs - Q::a_off(fn)));
        }

        simdgroup_float8x8 mp[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mp[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb;
            const float2 v0 = Q::b1_step(s) ? b1[0] : b0[0];
            const float2 v1 = Q::b1_step(s) ? b1[1] : b0[1];
            mb.thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
            mb.thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                simdgroup_multiply_accumulate(mp[t], ma, mb, mp[t]);
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[t][0] = fma(dc[t], mp[t].thread_elements()[0], acc[t][0]);
            acc[t][1] = fma(dc[t], mp[t].thread_elements()[1], acc[t][1]);
        }
    }

    threadgroup float * red = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        red[((h_base + t) * K_NSG + k_grp) * 64 + 2 * tiisg + 0] = acc[t][0];
        red[((h_base + t) * K_NSG + k_grp) * 64 + 2 * tiisg + 1] = acc[t][1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr short TOTAL_SG = H_NSG * K_NSG;
    for (short idx = sgitg * 32 + tiisg; idx < 64; idx += TOTAL_SG * 32) {
        const short l  = idx / 2;
        const short e  = idx % 2;
        const int   ie = (int) tgpig.x * 8 + mul_mv_mma_lane_fm(l);
        const int   r1 = i11 + mul_mv_mma_lane_fn(l) + (int) e;
        if (ie < args.n_embd && r1 < args.mv.ne11) {
            device const char * xb = x + (uint64_t) ie * args.nb_x0 + (uint64_t) r1 * args.nb_x2;
            float res = 0.0f;
            FOR_UNROLL (short h = 0; h < 4; ++h) {
                float sum = 0.0f;
                FOR_UNROLL (short kg = 0; kg < K_NSG; ++kg) {
                    sum += red[(h * K_NSG + kg) * 64 + idx];
                }
                const float g  = 1.0f / (1.0f + exp(-sum));
                const float xv = *(device const float *) (xb + (uint64_t) h * args.nb_x1);
                res = fma(xv, g, res);
            }
            *(device float *) (dst + (uint64_t) ie * args.nb_d0 + (uint64_t) r1 * args.nb_d1) = args.hc_scale * res;
        }
    }
}

// q5_K scale and min of sub-block j from the 12 packed bytes, held as 3 words
inline float2 mul_mv_mma_q5_K_scale_min(thread const uint * w, short j) {
    if (j < 4) {
        return float2((w[0] >> 8*j) & 63, (w[1] >> 8*j) & 63);
    }
    const short k = 8*(j - 4);
    return float2(((w[2] >> k) & 0xF) | (((w[0] >> (k + 6)) & 3) << 4), ((w[2] >> (k + 4)) & 0xF) | (((w[1] >> (k + 6)) & 3) << 4));
}

// the A fragments of one qs/qh word: lo holds the 5-bit quants q of the low-nibble sub-block of a pair, hi holds 16*q of the high-nibble sub-block.
// step e0 takes bytes 0 and 2 of the word, step e1 takes bytes 1 and 3; hs holds the qh bits of the pair.
inline void mul_mv_mma_q5_K_frags(uint q, uint hs, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);
    const ushort2 hw = as_type<ushort2>(hs);

    lo[0] = mul_mv_mma_1024_plus((qw        & 0x000F) | ((hw << 4) & 0x0010)) - mma_f16_1024;
    lo[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x000F) | ((hw >> 4) & 0x0010)) - mma_f16_1024;
    hi[0] = mul_mv_mma_1024_plus((qw        & 0x00F0) | ((hw << 7) & 0x0100)) - mma_f16_1024;
    hi[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x00F0) | ((hw >> 1) & 0x0100)) - mma_f16_1024;
}

struct mul_mv_mma_q5_K_a {
    uint2 q;
    uint2 h;
    uint  sc[3];
    uint  dm;
};

template<short NT>
inline void load_q5_K_mma_a(device const block_q5_K * const x[NT], int ip, short fn, thread mul_mv_mma_q5_K_a * a) {
    constexpr short pairs = QK_K/64;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q5_K * xb = x[t] + ip/pairs;
        device const uint * sp = (device const uint *) xb->scales;

        a[t].q     = *((device const uint2 *) (xb->qs + 32*(ip%pairs)) + fn/2);
        a[t].h     = *((device const uint2 *) xb->qh + fn/2);
        a[t].sc[0] = sp[0];
        a[t].sc[1] = sp[1];
        a[t].sc[2] = sp[2];
        a[t].dm    = *((device const uint *) xb);
    }
}

// xs[rt][e][h]: src1 values of sub-block h of the pair, for the steps (b, b + 1) and (b + 4, b + 5)
template<short RT>
inline void load_q5_K_mma_b(device const float2 * const y[RT][2], int ip, thread float2 (*xs)[2][2][2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                xs[rt][e][h][0] = y[rt][e][ip*32 + h*16 + 0];
                xs[rt][e][h][1] = y[rt][e][ip*32 + h*16 + 2];
            }
        }
    }
}

// few-row mat-mat for q5_K over pairs of 32-weight sub-blocks, laid out like mul_mv_mma_q4_0: A lane (m, j) holds qs and qh bytes 4*j .. 4*j + 7 of a pair (j even).
// the 1/16 of the in-place high nibbles and the sub-block scales go into the accumulation; the mins are removed with the src1 sums.
template<short NT, short RT>
kernel void kernel_mul_mv_mma_q5_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    constexpr float hi_scale = 1.0f/16;
    constexpr short pairs    = QK_K/64;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q5_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q5_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane k = fm holds src1 values b, b + 1, b + 4, b + 5 of each sub-block, b = 8*(k/2) + 2*(k%2)
    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int np = FC_mul_mv_mma_ne00/64;

    mul_mv_mma_q5_K_a an[NT];
    float2 xn[RT][2][2][2];

    const int ip0 = min((int) sgitg, np - 1);
    load_q5_K_mma_a<NT>(x, ip0, tile.fn, an);
    load_q5_K_mma_b<RT>(y, ip0, xn);

    for (int ip = sgitg; ip < np; ip += NSG) {
        const short p = ip%pairs;

        mul_mv_mma_q5_K_a ac[NT];
        float2 xs[RT][2][2][2];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            ac[t] = an[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = xn[rt][e][h][0];
                    xs[rt][e][h][1] = xn[rt][e][h][1];
                }
            }
        }

        const int ipn = min(ip + NSG, np - 1);
        load_q5_K_mma_a<NT>(x, ipn, tile.fn, an);
        load_q5_K_mma_b<RT>(y, ipn, xn);

        float c[RT][2][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 0);
            const float2 sm1 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 1);

            half2 a[2][2][2];
            mul_mv_mma_q5_K_frags(ac[t].q.x, ac[t].h.x >> 2*p, a[0][0], a[1][0]);
            mul_mv_mma_q5_K_frags(ac[t].q.y, ac[t].h.y >> 2*p, a[0][1], a[1][1]);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }

                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                    ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                        mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = hh == 0 ? sm0 : sm1;
                const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : hi_scale);
                const float  dmn = dm.y*smh.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 2>;

// exact half2(q - 32) for 6-bit unsigned quants q in [0, 63]
inline half2 mul_mv_mma_q6_K_qm32(ushort2 q) {
    constexpr half q_bias = mma_f16_1024 + 32.0h;
    return mul_mv_mma_1024_plus(q) - q_bias;
}

inline void mul_mv_mma_q6_K_load_half(
        device const block_q6_K * x,
        int ih,
        short fn2,
        thread ushort * ql_a,
        thread ushort * ql_b,
        thread ushort * qh_v,
        thread ushort * scu,
        thread float & d_all) {
    const int ib = ih >> 1;
    const int p  = ih & 1;

    device const block_q6_K * xb = x + ib;
    device const ushort * pa = (device const ushort *) (xb->ql + 64 * p) + fn2;
    device const ushort * pb = pa + 16;
    device const ushort * ph = (device const ushort *) (xb->qh + 32 * p) + fn2;
    device const ushort * ps = (device const ushort *) (xb->scales + 8 * p);

    ql_a[0] = pa[0]; ql_a[1] = pa[4]; ql_a[2] = pa[8];  ql_a[3] = pa[12];
    ql_b[0] = pb[0]; ql_b[1] = pb[4]; ql_b[2] = pb[8];  ql_b[3] = pb[12];
    qh_v[0] = ph[0]; qh_v[1] = ph[4]; qh_v[2] = ph[8];  qh_v[3] = ph[12];
    scu[0]  = ps[0]; scu[1]  = ps[1]; scu[2]  = ps[2];  scu[3]  = ps[3];
    d_all   = (float) xb->d;
}

inline float2 mul_mv_mma_q6_K_pair(
        ushort ql0, ushort ql1,
        ushort hv0, ushort hv1,
        short shl, short shh, ushort hm,
        thread const simdgroup_float8x8 & mb0,
        thread const simdgroup_float8x8 & mb1) {
    const ushort u0 = (ushort) (((ql0 >> shl) & 0x0F0Fu) | (((uint) (hv0 & hm) << 4) >> shh));
    const ushort u1 = (ushort) (((ql1 >> shl) & 0x0F0Fu) | (((uint) (hv1 & hm) << 4) >> shh));

    const half2 a0 = mul_mv_mma_q6_K_qm32(ushort2((ushort) (u0 & 0xFFu), (ushort) (u0 >> 8)));
    const half2 a1 = mul_mv_mma_q6_K_qm32(ushort2((ushort) (u1 & 0xFFu), (ushort) (u1 >> 8)));

    simdgroup_half8x8 ma0, ma1;
    ma0.thread_elements()[0] = a0.x;
    ma0.thread_elements()[1] = a0.y;
    ma1.thread_elements()[0] = a1.x;
    ma1.thread_elements()[1] = a1.y;

    simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_multiply_accumulate(mp, ma0, mb0, mp);
    simdgroup_multiply_accumulate(mp, ma1, mb1, mp);

    return float2(mp.thread_elements()[0], mp.thread_elements()[1]);
}

// Specialized K_step=128 few-row MMA for Q6_K (RT = 1, NT in {1, 2}):
// reads each byte of ql/qh once per row via 2B-aligned ushort loads, unpacks exact
// half2(q - 32) A fragments against FP32 B/accumulators, and factors d once per 128-weight half-block.
template<short NT>
kernel void kernel_mul_mv_mma_q6_K_f32_k128(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    const short fm  = mul_mv_mma_lane_fm(tiisg);
    const short fn  = mul_mv_mma_lane_fn(tiisg);
    const short fn2 = fn / 2;
    const int   i01 = (int) tgpig.x * (8 * NT);

    uint64_t offset0 = 0;
    uint64_t offset1 = 0;
    if (!FC_mul_mv_mma_single_batch) {
        const int i1m = (int) tgpig.z;
        const int i12 = i1m % FC_mul_mv_mma_ne12;
        const int i13 = i1m / FC_mul_mv_mma_ne12;
        offset0 = (uint64_t) (i12 / FC_mul_mv_mma_r2) * args.nb02 + (uint64_t) (i13 / FC_mul_mv_mma_r3) * args.nb03;
        offset1 = (uint64_t) i12 * args.nb12 + (uint64_t) i13 * args.nb13;
    }

    device const block_q6_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q6_K *) (src0 + offset0 + (uint64_t) min(i01 + 8 * t + fm, args.ne01 - 1) * args.nb01);
    }

    device const float * y0 = (device const float *) (src1 + offset1 + (uint64_t) min((int) fn,     args.ne11 - 1) * args.nb11) + fm;
    device const float * y1 = (device const float *) (src1 + offset1 + (uint64_t) min((int) fn + 1, args.ne11 - 1) * args.nb11) + fm;

    float acc[NT][2];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        acc[t][0] = 0.0f;
        acc[t][1] = 0.0f;
    }

    const int n_half = args.ne00 / 128;

    for (int ih = sgitg; ih < n_half; ih += NSG) {
        ushort c_qla[NT][4], c_qlb[NT][4], c_qh[NT][4], c_scu[NT][4];
        float  c_d[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mul_mv_mma_q6_K_load_half(x[t], ih, fn2, c_qla[t], c_qlb[t], c_qh[t], c_scu[t], c_d[t]);
        }

        simdgroup_float8x8 mb[8][2];
        device const float * yp0 = y0 + ih * 128;
        device const float * yp1 = y1 + ih * 128;
        FOR_UNROLL (short u = 0; u < 8; ++u) {
            mb[u][0].thread_elements()[0] = yp0[u * 16 + 0];
            mb[u][0].thread_elements()[1] = yp1[u * 16 + 0];
            mb[u][1].thread_elements()[0] = yp0[u * 16 + 8];
            mb[u][1].thread_elements()[1] = yp1[u * 16 + 8];
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const ushort la0 = c_qla[t][0], la1 = c_qla[t][1], la2 = c_qla[t][2], la3 = c_qla[t][3];
            const ushort lb0 = c_qlb[t][0], lb1 = c_qlb[t][1], lb2 = c_qlb[t][2], lb3 = c_qlb[t][3];
            const ushort h0  = c_qh[t][0],  h1  = c_qh[t][1],  h2  = c_qh[t][2],  h3  = c_qh[t][3];
            const ushort s01 = c_scu[t][0], s23 = c_scu[t][1], s45 = c_scu[t][2], s67 = c_scu[t][3];

            const float scf[8] = {
                (float) (int8_t) (s01 & 0xFFu), (float) (int8_t) (s01 >> 8),
                (float) (int8_t) (s23 & 0xFFu), (float) (int8_t) (s23 >> 8),
                (float) (int8_t) (s45 & 0xFFu), (float) (int8_t) (s45 >> 8),
                (float) (int8_t) (s67 & 0xFFu), (float) (int8_t) (s67 >> 8),
            };

            const float2 p0 = mul_mv_mma_q6_K_pair(la0, la1, h0, h1, 0, 0, 0x0303u, mb[0][0], mb[0][1]);
            const float2 p1 = mul_mv_mma_q6_K_pair(la2, la3, h2, h3, 0, 0, 0x0303u, mb[1][0], mb[1][1]);
            const float2 p2 = mul_mv_mma_q6_K_pair(lb0, lb1, h0, h1, 0, 2, 0x0C0Cu, mb[2][0], mb[2][1]);
            const float2 p3 = mul_mv_mma_q6_K_pair(lb2, lb3, h2, h3, 0, 2, 0x0C0Cu, mb[3][0], mb[3][1]);
            const float2 p4 = mul_mv_mma_q6_K_pair(la0, la1, h0, h1, 4, 4, 0x3030u, mb[4][0], mb[4][1]);
            const float2 p5 = mul_mv_mma_q6_K_pair(la2, la3, h2, h3, 4, 4, 0x3030u, mb[5][0], mb[5][1]);
            const float2 p6 = mul_mv_mma_q6_K_pair(lb0, lb1, h0, h1, 4, 6, 0xC0C0u, mb[6][0], mb[6][1]);
            const float2 p7 = mul_mv_mma_q6_K_pair(lb2, lb3, h2, h3, 4, 6, 0xC0C0u, mb[7][0], mb[7][1]);

            const float2 sum_s = p0 * scf[0] + p1 * scf[1] + p2 * scf[2] + p3 * scf[3]
                               + p4 * scf[4] + p5 * scf[5] + p6 * scf[6] + p7 * scf[7];
            acc[t][0] = fma(c_d[t], sum_s.x, acc[t][0]);
            acc[t][1] = fma(c_d[t], sum_s.y, acc[t][1]);
        }
    }

    const uint64_t batch_off = FC_mul_mv_mma_single_batch ? 0 : (uint64_t) tgpig.z * args.ne0 * args.ne1;
    device       float * dst_f32 = (device       float *) dst  + batch_off;
    device const float * res_f32 = (device const float *) src2 + batch_off;

    if (NSG == 1) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const int r0 = i01 + 8 * t + fm;
            if (r0 < args.ne01) {
                if (fn < args.ne11) {
                    const uint64_t i = (uint64_t) fn * args.ne0 + r0;
                    dst_f32[i] = FC_mul_mv_mma_add ? acc[t][0] + res_f32[i] : acc[t][0];
                }
                if (fn + 1 < args.ne11) {
                    const uint64_t i = (uint64_t) (fn + 1) * args.ne0 + r0;
                    dst_f32[i] = FC_mul_mv_mma_add ? acc[t][1] + res_f32[i] : acc[t][1];
                }
            }
        }
        return;
    }

    threadgroup float * red = (threadgroup float *) shmem;
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        red[(sgitg * NT + t) * 64 + 2 * tiisg + 0] = acc[t][0];
        red[(sgitg * NT + t) * 64 + 2 * tiisg + 1] = acc[t][1];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = sgitg * 32 + tiisg; idx < NT * 64; idx += NSG * 32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg * (NT * 64) + idx];
        }
        const short t = idx / 64;
        const short l = (idx % 64) / 2;
        const short e = idx % 2;
        const int r0 = i01 + 8 * t + mul_mv_mma_lane_fm(l);
        const int r1 = mul_mv_mma_lane_fn(l) + e;
        if (r0 < args.ne01 && r1 < args.ne11) {
            const uint64_t i = (uint64_t) r1 * args.ne0 + r0;
            dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
        }
    }
}

template [[host_name("kernel_mul_mv_mma_q6_K_f32_k128_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32_k128<1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_k128_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32_k128<2>;

// few-row mat-mat for any type with a 16-weight dequantizer: a lane dequantizes 16 consecutive weights of a 64-weight chunk once for all src1 rows.
// MMA step s at MMA-k index j reads chunk weight 16*(j/2) + 8*(j%2) + s.
template<short NT, short RT, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_mul_mv_mma_gen(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane j = fm reads chunk values 16*(fm/2) + 8*(fm%2) .. +7
    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float4 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + 4*(tile.fm/2) + 2*(tile.fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int nch = args.ne00/64;

    for (int g = sgitg; g < nch; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = y[rt][0][16*g + 0];
            const float4 a1 = y[rt][0][16*g + 1];
            const float4 b0 = y[rt][1][16*g + 0];
            const float4 b1 = y[rt][1][16*g + 1];
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + tile.fn/2;

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            dequantize_func(x[t] + ci/nl, ci%nl, w);

            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

#define MUL_MV_MMA_GEN(tname, bq, nl, deq) \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, bq, nl, deq>;

// q8_0 with 9..16 src1 rows: the per-block scaling above is slower than dequantizing to f32
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, block_q8_0, 2, dequantize_q8_0>;

MUL_MV_MMA_GEN("f32",  float4x4,   1,     dequantize_f32)
MUL_MV_MMA_GEN("f16",  half4x4,    1,     dequantize_f16)
MUL_MV_MMA_GEN("q4_1", block_q4_1, 2,     dequantize_q4_1)
MUL_MV_MMA_GEN("q5_0", block_q5_0, 2,     dequantize_q5_0)
MUL_MV_MMA_GEN("q5_1", block_q5_1, 2,     dequantize_q5_1)
MUL_MV_MMA_GEN("q4_K", block_q4_K, QK_NL, dequantize_q4_K)
MUL_MV_MMA_GEN("q6_K", block_q6_K, QK_NL, dequantize_q6_K)

#if defined(GGML_METAL_HAS_BF16)
MUL_MV_MMA_GEN("bf16",    bfloat4x4,     1,     dequantize_bf16)
#endif
MUL_MV_MMA_GEN("q1_0",    block_q1_0,    8,     dequantize_q1_0)
MUL_MV_MMA_GEN("q2_0",    block_q2_0,    4,     dequantize_q2_0)
MUL_MV_MMA_GEN("mxfp4",   block_mxfp4,   2,     dequantize_mxfp4)
MUL_MV_MMA_GEN("nvfp4",   block_nvfp4,   4,     dequantize_nvfp4)
MUL_MV_MMA_GEN("q2_K",    block_q2_K,    QK_NL, dequantize_q2_K)
MUL_MV_MMA_GEN("q3_K",    block_q3_K,    QK_NL, dequantize_q3_K)
MUL_MV_MMA_GEN("iq2_xxs", block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
MUL_MV_MMA_GEN("iq2_xs",  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
MUL_MV_MMA_GEN("iq2_s",   block_iq2_s,   QK_NL, dequantize_iq2_s)
MUL_MV_MMA_GEN("iq3_xxs", block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
MUL_MV_MMA_GEN("iq3_s",   block_iq3_s,   QK_NL, dequantize_iq3_s)
MUL_MV_MMA_GEN("iq1_s",   block_iq1_s,   QK_NL, dequantize_iq1_s)
MUL_MV_MMA_GEN("iq1_m",   block_iq1_m,   QK_NL, dequantize_iq1_m)
MUL_MV_MMA_GEN("iq4_nl",  block_iq4_nl,  2,     dequantize_iq4_nl)
MUL_MV_MMA_GEN("iq4_xs",  block_iq4_xs,  QK_NL, dequantize_iq4_xs)
MUL_MV_MMA_GEN("tq2_0",   block_tq2_0,   QK_NL, dequantize_tq2_0)

#undef MUL_MV_MMA_GEN
