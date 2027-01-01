#include "ggml-metal-fusion.h"

#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer (in STRUCTURAL mode, only checks the backend buffer)
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_fusion_mode mode) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    if (ba != bb) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same backend buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }

    const ggml_tensor * ra = a;
    while (ra->view_src) {
        ra = ra->view_src;
    }
    const ggml_tensor * rb = b;
    while (rb->view_src) {
        rb = rb->view_src;
    }

    ggml_backend_buffer_t ba = ra->buffer;
    ggml_backend_buffer_t bb = rb->buffer;

    if (!ba || !bb) {
        return ra == rb;
    }
    if (ba != bb) {
        return false;
    }
    if (!a->data || !b->data) {
        return true;
    }

    // Compare actual virtual address spans directly within the shared backend buffer so
    // tensors spanning or landing in different overlapping MTLBuffer sub-windows cannot
    // falsely appear disjoint.
    const size_t sa = a->view_src
        ? ggml_nbytes(a)
        : (ba->buft ? ggml_backend_buft_get_alloc_size(ba->buft, a) : ggml_nbytes(a));
    const size_t sb = b->view_src
        ? ggml_nbytes(b)
        : (bb->buft ? ggml_backend_buft_get_alloc_size(bb->buft, b) : ggml_nbytes(b));

    if (sa == 0 || sb == 0) {
        return false;
    }

    const uintptr_t pa = (uintptr_t) a->data;
    const uintptr_t pb = (uintptr_t) b->data;

    return pa <= pb
        ? pb - pa < sa
        : pa - pb < sb;
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width and be contiguous rows; the fused nodes stay F32 or, for RMS_NORM, BF16 with an F32
// mul weight and an F32 or BF16 add operand
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);

    GGML_ASSERT(fusion->ops.size() >= 2);

    // the fused kernel stores only the last node; each elided intermediate must be consumed
    // exactly once, else a second use (e.g. mul(a, a)) reads a buffer that is never written
    const int n_ops = (int) fusion->ops.size();
    for (int j = 0; j < n_ops - 1; j++) {
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32 || ggml_get_op_params_f32(scale, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < n_ops; j++) {
        // MUL/ADD are commutative, the previous node can be either operand
        const ggml_tensor * src = nodes[j]->src[0] == nodes[j - 1] ? nodes[j]->src[1] : nodes[j]->src[0];

        // the weight/bias must have the same row width as the norm input
        if (src->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(src)) {
            return false;
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = nodes[0]->type;
        if (type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) {
            return false;
        }

        if (nodes[j]->op == GGML_OP_MUL) {
            if (src->type != GGML_TYPE_F32) {
                return false;
            }
        } else if (src->type != GGML_TYPE_F32 && src->type != type) {
            return false;
        }

        if (nodes[j]->type != type) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_qk_norm_disabled() {
    static const bool disabled =
        std::getenv("GGML_METAL_FUSION_QK_NORM_DISABLE") != nullptr &&
        std::atoi(std::getenv("GGML_METAL_FUSION_QK_NORM_DISABLE")) != 0;
    return disabled;
}

// Paired RMS_NORM + SCALE (Q and K) with identical eps/scale, ne00 <= 128 (0 ULP), ne02 > 1 (T >= 2).
// Dual-output fusion with unsafe=true (outs={1}); zero ->data or overlap checks in STRUCTURAL mode.
static bool ggml_metal_fusion_check_norm_scale_pair(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_fusion_qk_norm_disabled()) {
        return false;
    }

    const ggml_tensor * n0 = nodes[0];
    const ggml_tensor * s0 = nodes[1];
    const ggml_tensor * n1 = nodes[2];
    const ggml_tensor * s1 = nodes[3];

    if (n0->op != GGML_OP_RMS_NORM || n0->src[0] == nullptr || n0->src[1] != nullptr ||
        s0->op != GGML_OP_SCALE    || s0->src[0] != n0      || s0->src[1] != nullptr ||
        n1->op != GGML_OP_RMS_NORM || n1->src[0] == nullptr || n1->src[1] != nullptr ||
        s1->op != GGML_OP_SCALE    || s1->src[0] != n1      || s1->src[1] != nullptr) {
        return false;
    }

    if (n0->view_src != nullptr || s0->view_src != nullptr ||
        n1->view_src != nullptr || s1->view_src != nullptr) {
        return false;
    }

    const int raw_idxs[4] = {
        node_idxs[idx + 0],
        node_idxs[idx + 1],
        node_idxs[idx + 2],
        node_idxs[idx + 3],
    };
    const int outputs[2] = { raw_idxs[1], raw_idxs[3] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 4, fusion->ops.data(), outputs, 2)) {
        return false;
    }
    if (ggml_node_get_use_count(gf, raw_idxs[0]) != 1 ||
        ggml_node_get_use_count(gf, raw_idxs[2]) != 1) {
        return false;
    }

    const ggml_tensor * src_q = n0->src[0];
    const ggml_tensor * src_k = n1->src[0];

    auto views_any = [&](const ggml_tensor * t) {
        for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
            if (cur == n0 || cur == s0 || cur == n1 || cur == s1) {
                return true;
            }
        }
        return false;
    };
    if (views_any(src_q) || views_any(src_k)) {
        return false;
    }

    if (src_q->type != GGML_TYPE_F32 || n0->type != GGML_TYPE_F32 || s0->type != GGML_TYPE_F32 ||
        src_k->type != GGML_TYPE_F32 || n1->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) {
        return false;
    }

    float eps0 = 0.0f, eps1 = 0.0f;
    float sc0  = 0.0f, sc1  = 0.0f;
    float b0   = 0.0f, b1   = 0.0f;
    memcpy(&eps0, n0->op_params, sizeof(float));
    memcpy(&eps1, n1->op_params, sizeof(float));
    sc0 = ggml_get_op_params_f32(s0, 0);
    sc1 = ggml_get_op_params_f32(s1, 0);
    b0  = ggml_get_op_params_f32(s0, 1);
    b1  = ggml_get_op_params_f32(s1, 1);
    uint32_t b0_bits = 0, b1_bits = 0;
    memcpy(&b0_bits, &b0, sizeof(float));
    memcpy(&b1_bits, &b1, sizeof(float));
    if (b0_bits != 0 || b1_bits != 0 ||
        memcmp(&eps0, &eps1, sizeof(float)) != 0 ||
        memcmp(&sc0,  &sc1,  sizeof(float)) != 0) {
        return false;
    }

    const int64_t ne00      = src_q->ne[0];
    const int64_t n_heads_q = src_q->ne[1];
    const int64_t n_heads_k = src_k->ne[1];
    const int64_t ne02      = src_q->ne[2];
    const int64_t ne03      = src_q->ne[3];

    // ne00 <= 128 guarantees nth=32 single-simdgroup reduction matching kernel_rms_norm_mul_f32_4_use_scale (0 ULP).
    // ne02 > 1 avoids +3 us launch/argument overhead regression at T=1.
    if (ne00 <= 0 || (ne00 % 4) != 0 || ne00 > 128 || ne02 <= 1 || ne02 > INT32_MAX || ne03 <= 0 || ne03 > INT32_MAX) {
        return false;
    }
    if (n_heads_q <= 0 || n_heads_k <= 0 || n_heads_q + n_heads_k > INT32_MAX) {
        return false;
    }
    if (src_k->ne[0] != ne00 || src_k->ne[2] != ne02 || src_k->ne[3] != ne03) {
        return false;
    }
    if (!ggml_are_same_shape(src_q, n0) || !ggml_are_same_shape(n0, s0) ||
        !ggml_are_same_shape(src_k, n1) || !ggml_are_same_shape(n1, s1)) {
        return false;
    }

    if (!ggml_is_contiguous_rows(src_q) || !ggml_is_contiguous_rows(src_k) ||
        !ggml_is_contiguous_rows(s0)    || !ggml_is_contiguous_rows(s1)) {
        return false;
    }
    auto aligned16_strides = [](const ggml_tensor * t) {
        return (t->ne[1] <= 1 || (t->nb[1] % 16) == 0) &&
               (t->ne[2] <= 1 || (t->nb[2] % 16) == 0) &&
               (t->ne[3] <= 1 || (t->nb[3] % 16) == 0);
    };
    if (!aligned16_strides(src_q) || !aligned16_strides(src_k) ||
        !aligned16_strides(s0)    || !aligned16_strides(s1)) {
        return false;
    }

    // Non-overlapping destination slices across heads, tokens, and batches.
    const size_t row_bytes = (size_t) ne00 * sizeof(float);
    auto non_overlap_dst = [&](const ggml_tensor * t) {
        return (t->ne[1] <= 1 || t->nb[1] >= row_bytes) &&
               (t->ne[2] <= 1 || t->nb[2] >= (size_t) t->ne[1] * t->nb[1]) &&
               (t->ne[3] <= 1 || t->nb[3] >= (size_t) t->ne[2] * t->nb[2]);
    };
    if (!non_overlap_dst(s0) || !non_overlap_dst(s1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (!src_q->data || !src_k->data || !s0->data || !s1->data) {
        return false;
    }
    if ((((uintptr_t) src_q->data) % 16) != 0 ||
        (((uintptr_t) src_k->data) % 16) != 0 ||
        (((uintptr_t) s0->data)    % 16) != 0 ||
        (((uintptr_t) s1->data)    % 16) != 0) {
        return false;
    }

    if (ggml_metal_fusion_overlap(s0, s1) ||
        ggml_metal_fusion_overlap(s0, src_k) ||
        ggml_metal_fusion_overlap(s1, src_q)) {
        return false;
    }
    auto exact_inplace = [](const ggml_tensor * dst, const ggml_tensor * src) {
        return dst->data == src->data &&
               (dst->ne[1] <= 1 || dst->nb[1] == src->nb[1]) &&
               (dst->ne[2] <= 1 || dst->nb[2] == src->nb[2]) &&
               (dst->ne[3] <= 1 || dst->nb[3] == src->nb[3]);
    };
    if (ggml_metal_fusion_overlap(s0, src_q) && !exact_inplace(s0, src_q)) {
        return false;
    }
    if (ggml_metal_fusion_overlap(s1, src_k) && !exact_inplace(s1, src_k)) {
        return false;
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout and buffer
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1], mode)) {
            return false;
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    const int n_ops = (int) fusion->ops.size();

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    const int outputs[2] = { raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(experts) || !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_moe_gu_disabled() {
    static const bool disabled =
        std::getenv("GGML_METAL_FUSION_MOE_GU_DISABLE") != nullptr &&
        std::atoi(std::getenv("GGML_METAL_FUSION_MOE_GU_DISABLE")) != 0;
    return disabled;
}

// MUL_MAT_ID(up/gate) + MUL_MAT_ID(gate/up) + GLU(SWIGLU) for Q4_K, Q5_K, IQ4_XS (ne21 <= 8).
// Supports both DFS orders ({up, gate, GLU} and {gate, up, GLU}) using glu->src[0] as gate
// and glu->src[1] as up. Strict STRUCTURAL vs FULL purity for fcache.
static bool ggml_metal_fusion_check_moe_gate_up_swiglu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_fusion_moe_gu_disabled()) {
        return false;
    }

    const ggml_tensor * mm0 = nodes[0];
    const ggml_tensor * mm1 = nodes[1];
    const ggml_tensor * glu = nodes[2];

    if (mm0->op != GGML_OP_MUL_MAT_ID || mm1->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU) {
        return false;
    }

    if (mm0->view_src != nullptr || mm1->view_src != nullptr || glu->view_src != nullptr) {
        return false;
    }

    if ((mm0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (mm1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }

    if ((mm0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (mm1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (glu->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }

    const int raw_idxs[3] = {
        node_idxs[idx + 0],
        node_idxs[idx + 1],
        node_idxs[idx + 2],
    };
    const int outputs[1] = { raw_idxs[2] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 3, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    // Reject LoRA ADD or any extra consumer on gate or up matmul outputs.
    if (ggml_node_get_use_count(gf, raw_idxs[0]) != 1 ||
        ggml_node_get_use_count(gf, raw_idxs[1]) != 1) {
        return false;
    }

    if (glu->src[0] == nullptr || glu->src[1] == nullptr) {
        return false;
    }
    if (!((glu->src[0] == mm0 && glu->src[1] == mm1) ||
          (glu->src[0] == mm1 && glu->src[1] == mm0))) {
        return false;
    }

    if (ggml_get_op_params_i32(glu, 0) != GGML_GLU_OP_SWIGLU ||
        ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }

    if (ggml_get_src_scale(mm0, 0) != nullptr || ggml_get_src_scale(mm0, 1) != nullptr ||
        ggml_get_src_scale(mm1, 0) != nullptr || ggml_get_src_scale(mm1, 1) != nullptr) {
        return false;
    }
    if (ggml_get_op_params_i32(mm0, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        ggml_get_op_params_i32(mm1, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    // Explicit gate vs up binding from GLU inputs (never rely on DFS order).
    const ggml_tensor * mm_gate = glu->src[0];
    const ggml_tensor * mm_up   = glu->src[1];

    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * src1   = mm_gate->src[1];
    const ggml_tensor * ids    = mm_gate->src[2];

    if (!w_gate || !w_up || !src1 || !ids) {
        return false;
    }
    if (mm_up->src[1] != src1 || mm_up->src[2] != ids) {
        return false;
    }

    auto views_any = [&](const ggml_tensor * t) {
        for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
            if (cur == mm0 || cur == mm1 || cur == glu) {
                return true;
            }
        }
        return false;
    };
    if (views_any(w_gate) || views_any(w_up) || views_any(src1) || views_any(ids)) {
        return false;
    }

    const ggml_type t0 = w_gate->type;
    if (w_up->type != t0) {
        return false;
    }
    if (t0 != GGML_TYPE_Q4_K && t0 != GGML_TYPE_Q5_K && t0 != GGML_TYPE_IQ4_XS) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        mm_gate->type != GGML_TYPE_F32 || mm_up->type != GGML_TYPE_F32 ||
        glu->type != GGML_TYPE_F32) {
        return false;
    }

    if (ggml_is_transposed(w_gate) || ggml_is_transposed(w_up) || ggml_is_transposed(src1)) {
        return false;
    }

    const size_t ts0 = ggml_type_size(t0);
    if (w_gate->nb[0] != ts0 || w_up->nb[0] != ts0 ||
        src1->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    const int64_t ne00 = w_gate->ne[0];
    const int64_t ne01 = w_gate->ne[1];
    const int64_t ne02 = w_gate->ne[2];
    if (w_up->ne[0] != ne00 || w_up->ne[1] != ne01 || w_up->ne[2] != ne02 ||
        w_gate->ne[3] != 1 || w_up->ne[3] != 1) {
        return false;
    }
    const int64_t blck = ggml_blck_size(t0);
    if (ne00 < blck || ne00 > INT32_MAX || (ne00 % blck) != 0) {
        return false;
    }
    if (ne01 <= 0 || ne01 > INT32_MAX - 8 || ne02 <= 0 || ne02 > INT32_MAX) {
        return false;
    }

    if (w_gate->nb[1] != w_up->nb[1] || w_gate->nb[2] != w_up->nb[2]) {
        return false;
    }
    if (w_gate->nb[1] < ggml_row_size(t0, ne00) || (w_gate->nb[1] % ts0) != 0) {
        return false;
    }
    if (ne02 > 1 && w_gate->nb[2] < (uint64_t) ne01 * w_gate->nb[1]) {
        return false;
    }

    const int64_t ne20 = ids->ne[0];
    const int64_t ne21 = ids->ne[1];
    // Allow ne21 == 0 in STRUCTURAL mode so empty graphs pack identically to non-empty ones.
    if (ne20 <= 0 || ne20 > INT32_MAX || ne21 < 0 || ne21 > 8 ||
        ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    if (ne21 > 1 && (ids->nb[1] < (uint64_t) ne20 * sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0)) {
        return false;
    }

    if (src1->ne[0] != ne00 || src1->ne[1] != 1 || src1->ne[2] != ne21 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src1) || (ne21 > 1 && (src1->nb[2] % 16) != 0)) {
        return false;
    }

    if (mm_gate->ne[0] != ne01 || mm_gate->ne[1] != ne20 || mm_gate->ne[2] != ne21 || mm_gate->ne[3] != 1 ||
        !ggml_are_same_shape(mm_gate, mm_up) || !ggml_are_same_shape(mm_gate, glu)) {
        return false;
    }
    if (!ggml_is_contiguous(mm_gate) || !ggml_is_contiguous(mm_up) || !ggml_is_contiguous(glu)) {
        return false;
    }

    // STRUCTURAL mode ends here: zero ->data or overlap checks.
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (ne21 < 1) {
        return false;
    }
    if (!w_gate->data || !w_up->data || !src1->data || !ids->data || !glu->data) {
        return false;
    }

    // Alignment guards match actual vector loads (ushort4/uint2 = 8B, float4 = 16B, int32/float = 4B).
    if ((((uintptr_t) w_gate->data) % 8) != 0 || (((uintptr_t) w_up->data) % 8) != 0 ||
        (w_gate->nb[1] % 8) != 0 || (w_gate->nb[2] % 8) != 0) {
        return false;
    }
    if ((((uintptr_t) src1->data) % 16) != 0 || (ne21 > 1 && (src1->nb[2] % 16) != 0)) {
        return false;
    }
    if ((((uintptr_t) ids->data) % sizeof(int32_t)) != 0 ||
        (ne21 > 1 && (ids->nb[1] % sizeof(int32_t)) != 0)) {
        return false;
    }
    if ((((uintptr_t) glu->data) % sizeof(float)) != 0) {
        return false;
    }

    // Virtual-span alias guards: dst must not overlap any external input.
    if (ggml_metal_fusion_overlap(glu, w_gate) ||
        ggml_metal_fusion_overlap(glu, w_up)   ||
        ggml_metal_fusion_overlap(glu, src1)   ||
        ggml_metal_fusion_overlap(glu, ids)) {
        return false;
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_fusion_moe_dn_disabled() {
    static const bool disabled =
        std::getenv("GGML_METAL_FUSION_MOE_DN_DISABLE") != nullptr &&
        std::atoi(std::getenv("GGML_METAL_FUSION_MOE_DN_DISABLE")) != 0;
    return disabled;
}

static int ggml_metal_fusion_find_node(const ggml_cgraph * gf, const ggml_tensor * t, int lo, int hi);

// MUL_MAT_ID(down, Q6_K/Q5_K) + MUL(weights) + 8 expert VIEWs + 7x ADD (n_expert_used == 8, T <= 8).
// Strict STRUCTURAL vs FULL purity: zero ->data or overlap checks in STRUCTURAL mode.
static bool ggml_metal_fusion_check_moe_down_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    if (ggml_metal_fusion_moe_dn_disabled()) {
        return false;
    }

    constexpr int n_expert_used = 8;

    const ggml_tensor * down = nodes[0];
    const ggml_tensor * mul  = nodes[1];
    const ggml_tensor * dst  = nodes[8];

    if (down->op != GGML_OP_MUL_MAT_ID || mul->op != GGML_OP_MUL) {
        return false;
    }
    if (down->view_src != nullptr || mul->view_src != nullptr || dst->view_src != nullptr) {
        return false;
    }
    if ((down->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }

    const int raw_down = node_idxs[idx + 0];
    const int raw_mul  = node_idxs[idx + 1];

    // Reject LoRA ADD or any extra consumer on down.
    if (ggml_node_get_use_count(gf, raw_down) != 1) {
        return false;
    }

    if (ggml_get_src_scale(down, 0) != nullptr || ggml_get_src_scale(down, 1) != nullptr) {
        return false;
    }

    const ggml_tensor * w_down = down->src[0];
    const ggml_tensor * src1   = down->src[1];
    const ggml_tensor * ids    = down->src[2];
    if (!w_down || !src1 || !ids) {
        return false;
    }

    if (mul->src[0] != down && mul->src[1] != down) {
        return false;
    }
    if (mul->src[0] == mul->src[1]) {
        return false;
    }
    const ggml_tensor * weights = (mul->src[0] == down) ? mul->src[1] : mul->src[0];
    if (!weights) {
        return false;
    }

    if ((w_down->type != GGML_TYPE_Q6_K && w_down->type != GGML_TYPE_Q5_K) ||
        src1->type    != GGML_TYPE_F32 ||
        ids->type     != GGML_TYPE_I32 ||
        down->type    != GGML_TYPE_F32 ||
        weights->type != GGML_TYPE_F32 ||
        mul->type     != GGML_TYPE_F32 ||
        dst->type     != GGML_TYPE_F32) {
        return false;
    }

    if (ggml_is_transposed(w_down) || ggml_is_transposed(src1)) {
        return false;
    }
    if (w_down->nb[0] != ggml_type_size(w_down->type) ||
        src1->nb[0]   != sizeof(float) ||
        ids->nb[0]    != sizeof(int32_t)) {
        return false;
    }

    const int64_t blck     = ggml_blck_size(w_down->type);
    const int64_t ne00     = w_down->ne[0];
    const int64_t ne01     = w_down->ne[1];
    const int64_t ne02     = w_down->ne[2];
    const int64_t n_tokens = ids->ne[1];

    if (blck <= 0 || ne00 < blck || (ne00 % blck) != 0 || ne00 > INT32_MAX ||
        ne01 <= 0 || ne01 > INT32_MAX - 16 ||
        ne02 <= 0 || ne02 > INT32_MAX ||
        w_down->ne[3] != 1) {
        return false;
    }
    if (ids->ne[0] != n_expert_used || ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    // Allow n_tokens == 0 in STRUCTURAL for shape-independent graph packing; FULL requires [1, 8].
    if (n_tokens < 0 || n_tokens > 8) {
        return false;
    }
    if (src1->ne[0] != ne00 || (src1->ne[1] != 1 && src1->ne[1] != n_expert_used) ||
        src1->ne[2] != n_tokens || src1->ne[3] != 1) {
        return false;
    }
    if (down->ne[0] != ne01 || down->ne[1] != n_expert_used ||
        down->ne[2] != n_tokens || down->ne[3] != 1 ||
        !ggml_is_contiguous(down)) {
        return false;
    }
    if (weights->ne[0] != 1 || weights->ne[1] != n_expert_used ||
        weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        !ggml_is_contiguous(weights)) {
        return false;
    }
    if (!ggml_are_same_shape(mul, down) || !ggml_is_contiguous(mul)) {
        return false;
    }

    const ggml_tensor * adds[n_expert_used - 1];
    const ggml_tensor * views[n_expert_used];

    for (int j = 0; j < n_expert_used - 1; ++j) {
        adds[j] = nodes[2 + j];
        if (adds[j]->op != GGML_OP_ADD || adds[j]->type != GGML_TYPE_F32 ||
            adds[j]->view_src != nullptr) {
            return false;
        }
        if (j < n_expert_used - 2 && (adds[j]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (adds[j]->ne[0] != ne01 || adds[j]->ne[1] != n_tokens ||
            adds[j]->ne[2] != 1 || adds[j]->ne[3] != 1 ||
            !ggml_is_contiguous(adds[j])) {
            return false;
        }
        if (j == 0) {
            views[0] = adds[0]->src[0];
            views[1] = adds[0]->src[1];
        } else {
            if (adds[j]->src[0] != adds[j - 1]) {
                return false;
            }
            views[j + 1] = adds[j]->src[1];
        }
    }

    for (int e = 0; e < n_expert_used; ++e) {
        const ggml_tensor * v = views[e];
        if (!v || v->op != GGML_OP_VIEW || v->type != GGML_TYPE_F32 ||
            v->view_src != mul || v->src[0] != mul ||
            (v->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            v->view_offs != (size_t) e * mul->nb[1] ||
            v->ne[0] != ne01 || v->ne[1] != n_tokens || v->ne[2] != 1 || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    // Collect all 17 subgraph nodes (down, mul, 8 views, 7 adds) and validate via ggml_can_fuse_subgraph_ext.
    constexpr int n_raw = 2 + n_expert_used + (n_expert_used - 1);
    int raw_idxs[n_raw];
    int raw_count = 0;

    raw_idxs[raw_count++] = raw_down;
    raw_idxs[raw_count++] = raw_mul;
    for (int j = 0; j < n_expert_used - 1; ++j) {
        raw_idxs[raw_count++] = node_idxs[idx + 2 + j];
    }
    for (int e = 0; e < n_expert_used; ++e) {
        const int hi = (e == 0) ? node_idxs[idx + 2] : node_idxs[idx + 1 + e];
        const int vi = ggml_metal_fusion_find_node(gf, views[e], raw_mul + 1, hi);
        if (vi < 0) {
            return false;
        }
        raw_idxs[raw_count++] = vi;
    }

    std::sort(raw_idxs, raw_idxs + n_raw);
    for (int j = 1; j < n_raw; ++j) {
        if (raw_idxs[j] == raw_idxs[j - 1]) {
            return false;
        }
    }

    ggml_op raw_ops[n_raw];
    for (int j = 0; j < n_raw; ++j) {
        raw_ops[j] = gf->nodes[raw_idxs[j]]->op;
    }

    const int outputs[1] = { node_idxs[idx + 8] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, raw_ops, outputs, 1)) {
        return false;
    }

    auto views_any_internal = [&](const ggml_tensor * t) {
        for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
            if (cur == down || cur == mul) {
                return true;
            }
            for (int j = 0; j < n_expert_used - 1; ++j) {
                if (cur == adds[j]) {
                    return true;
                }
            }
            for (int e = 0; e < n_expert_used; ++e) {
                if (cur == views[e]) {
                    return true;
                }
            }
        }
        return false;
    };
    if (views_any_internal(w_down) || views_any_internal(src1) ||
        views_any_internal(ids)    || views_any_internal(weights)) {
        return false;
    }

    // STRUCTURAL phase ends here: zero ->data or overlap checks.
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (n_tokens < 1 || n_tokens > 8) {
        return false;
    }
    if (!w_down->data || !src1->data || !ids->data || !weights->data || !dst->data) {
        return false;
    }

    // Explicit alignment checks: w_down (2B for Q6_K uint16/half, 8B for Q5_K uint2),
    // src1 16B for float4, ids/weights/dst 4B, plus active strides.
    const size_t w_align = (w_down->type == GGML_TYPE_Q5_K) ? 8 : 2;
    if ((((uintptr_t) w_down->data) % w_align) != 0 ||
        (ne01 > 1 && (w_down->nb[1] % w_align) != 0) ||
        (ne02 > 1 && (w_down->nb[2] % w_align) != 0)) {
        return false;
    }
    if ((((uintptr_t) src1->data) % 16) != 0 ||
        (src1->ne[1] > 1 && (src1->nb[1] % 16) != 0) ||
        (n_tokens    > 1 && (src1->nb[2] % 16) != 0)) {
        return false;
    }
    if ((((uintptr_t) ids->data)     % sizeof(int32_t)) != 0 ||
        (n_tokens > 1 && (ids->nb[1] % sizeof(int32_t)) != 0) ||
        (((uintptr_t) weights->data) % sizeof(float))   != 0 ||
        (n_tokens > 1 && (weights->nb[2] % sizeof(float)) != 0) ||
        (((uintptr_t) dst->data)     % sizeof(float))   != 0 ||
        (n_tokens > 1 && (dst->nb[1] % sizeof(float))   != 0)) {
        return false;
    }

    // Explicit virtual-span overlap guards: dst vs all external inputs.
    if (ggml_metal_fusion_overlap(dst, w_down) ||
        ggml_metal_fusion_overlap(dst, src1)   ||
        ggml_metal_fusion_overlap(dst, ids)    ||
        ggml_metal_fusion_overlap(dst, weights)) {
        return false;
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA store, which the sum may overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !ggml_metal_op_mul_mat_may_use_mma(mm)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    if (res == nullptr || !ggml_metal_op_mul_mat_use_mma(mm)) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

static int ggml_metal_fusion_find_node(const ggml_cgraph * gf, const ggml_tensor * t, int lo, int hi);

static bool ggml_metal_mul_mat_q8_0_use_mt(const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];

    return src0->type == GGML_TYPE_Q8_0 && src1->type == GGML_TYPE_F32 &&
        !ggml_is_transposed(src0) && !ggml_is_transposed(src1) &&
        src0->ne[1] < 320 && src0->ne[0] >= 2048 && src0->ne[0] % 256 == 0 &&
        src1->ne[1] >= 2 && src1->ne[1] <= 4;
}

// MUL_MAT(Q8_0, F32) + SCALE(bias == 0) + [VIEW] + UNARY(SILU), ne11 <= 8
static bool ggml_metal_fusion_check_mul_mat_scale_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * mm   = nodes[0];
    const ggml_tensor * sc   = nodes[1];
    const ggml_tensor * silu = nodes[2];

    if (mm->op != GGML_OP_MUL_MAT || sc->op != GGML_OP_SCALE || silu->op != GGML_OP_UNARY) {
        return false;
    }

    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[1] != nullptr) {
        return false;
    }

    if (sc->src[0] != mm || sc->src[1] != nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }

    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (!src0 || !src1) {
        return false;
    }

    if (mm->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32) {
        return false;
    }

    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    if (ggml_is_transposed(src0) || ggml_is_transposed(src1)) {
        return false;
    }

    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float)) {
        return false;
    }

    if (src0->ne[0] <= 0 || src0->ne[0] % ggml_blck_size(src0->type) != 0 || src0->ne[1] <= 0) {
        return false;
    }

    if (mm->view_src != nullptr || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        mm->ne[3] != 1 || src0->ne[2] <= 0 || src0->ne[3] != 1 || src1->ne[3] != 1 ||
        !ggml_is_contiguous(mm)) {
        return false;
    }

    if (src1->ne[2] <= 0 || src1->ne[2] % src0->ne[2] != 0 ||
        src1->ne[2] > INT16_MAX || (src1->ne[2] / src0->ne[2]) > INT16_MAX) {
        return false;
    }

    if (sc->type != GGML_TYPE_F32 || !ggml_are_same_shape(sc, mm) || !ggml_is_contiguous_rows(sc)) {
        return false;
    }

    if (sc->view_src != nullptr && !(sc->view_src == mm && sc->view_offs == 0)) {
        return false;
    }

    const int raw_mm   = node_idxs[idx + 0];
    const int raw_sc   = node_idxs[idx + 1];
    const int raw_silu = node_idxs[idx + 2];

    const ggml_tensor * lo_in = silu->src[0];
    if (!lo_in) {
        return false;
    }

    int     raw_idxs[4];
    ggml_op raw_ops[4];
    int     raw_count = 0;

    raw_idxs[raw_count] = raw_mm;
    raw_ops [raw_count] = GGML_OP_MUL_MAT;
    raw_count++;

    raw_idxs[raw_count] = raw_sc;
    raw_ops [raw_count] = GGML_OP_SCALE;
    raw_count++;

    if (lo_in != sc) {
        if (lo_in->op != GGML_OP_VIEW || lo_in->src[0] != sc || lo_in->type != GGML_TYPE_F32 ||
            (lo_in->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        if (lo_in->view_src != sc && !(sc->view_src == mm && lo_in->view_src == mm)) {
            return false;
        }
        if (lo_in->nb[0] != sizeof(float) ||
            (sc->ne[1] > 1 && lo_in->nb[1] != sc->nb[1]) ||
            (sc->ne[2] > 1 && lo_in->nb[2] != sc->nb[2])) {
            return false;
        }
        if (lo_in->ne[1] != sc->ne[1] || lo_in->ne[2] != sc->ne[2] || lo_in->ne[3] != sc->ne[3]) {
            return false;
        }
        if (lo_in->view_offs % sizeof(float) != 0) {
            return false;
        }
        const int64_t lo_off = (int64_t) (lo_in->view_offs / sizeof(float));
        const int64_t lo_ne0 = lo_in->ne[0];
        if (lo_off < 0 || lo_ne0 <= 0 || lo_off + lo_ne0 > sc->ne[0]) {
            return false;
        }
        const int lo_view_idx = ggml_metal_fusion_find_node(gf, lo_in, raw_sc + 1, raw_silu);
        if (lo_view_idx < 0) {
            return false;
        }
        raw_idxs[raw_count] = lo_view_idx;
        raw_ops [raw_count] = GGML_OP_VIEW;
        raw_count++;
    }

    raw_idxs[raw_count] = raw_silu;
    raw_ops [raw_count] = GGML_OP_UNARY;
    raw_count++;

    if (silu->type != GGML_TYPE_F32 || silu->view_src != nullptr ||
        !ggml_are_same_shape(silu, lo_in) || !ggml_is_contiguous_rows(silu)) {
        return false;
    }

    const int outputs[2] = { raw_sc, raw_silu };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, raw_ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const int64_t ne11 = src1->ne[1];
    if (ne11 < 1 || ne11 > 8) {
        return false;
    }

    if (!src0->data || !src1->data || !silu->data) {
        return false;
    }

    const bool write_scale =
        (sc->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_node_get_use_count(gf, raw_sc) > 1;
    if (write_scale && !sc->data) {
        return false;
    }

    if (ne11 >= 2 && !ggml_metal_mul_mat_q8_0_use_mt(mm)) {
        if (!ggml_metal_op_mul_mat_use_mma(mm) || ggml_metal_mul_mv_mma_rt(mm) != 1) {
            return false;
        }
        if ((((uintptr_t) src1->data) % 16) != 0 ||
            (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 || (src1->nb[3] % 16) != 0) {
            return false;
        }
    }

    if (ggml_metal_fusion_overlap(silu, src0) || ggml_metal_fusion_overlap(silu, src1)) {
        return false;
    }
    if (write_scale) {
        if (ggml_metal_fusion_overlap(sc, src0) || ggml_metal_fusion_overlap(sc, src1) ||
            ggml_metal_fusion_overlap(sc, silu)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_gdn_ba_disabled() {
    static const bool disabled =
        std::getenv("GGML_METAL_FUSION_GDN_BA_DISABLE") != nullptr &&
        std::atoi(std::getenv("GGML_METAL_FUSION_GDN_BA_DISABLE")) != 0;
    return disabled;
}

// MUL_MAT(Q8_0, F32) -> half-row views -> {ADD(alpha, dt) + UNARY(softplus) + MUL(a), UNARY(sigmoid)(beta)}
// Supports both DFS orders: gate-first (outs={3}) and beta-first (outs={1}).
// Dual-output fusion with unsafe=true; zero ->data or overlap checks in STRUCTURAL mode.
static bool ggml_metal_fusion_check_mul_mat_gdn_ba(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_fusion_gdn_ba_disabled()) {
        return false;
    }

    const ggml_tensor * mm = nodes[0];
    if (mm->op != GGML_OP_MUL_MAT || mm->view_src != nullptr || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const bool gate_first = (fusion->ops[1] == GGML_OP_ADD);
    const ggml_tensor * add = gate_first ? nodes[1] : nodes[2];
    const ggml_tensor * sp  = gate_first ? nodes[2] : nodes[3];
    const ggml_tensor * mul = gate_first ? nodes[3] : nodes[4];
    const ggml_tensor * sig = gate_first ? nodes[4] : nodes[1];

    const int raw_mm  = node_idxs[idx + 0];
    const int raw_add = node_idxs[idx + (gate_first ? 1 : 2)];
    const int raw_sp  = node_idxs[idx + (gate_first ? 2 : 3)];
    const int raw_mul = node_idxs[idx + (gate_first ? 3 : 4)];
    const int raw_sig = node_idxs[idx + (gate_first ? 4 : 1)];

    // Reject LoRA ADD on ba or any extra consumer beyond the two half-row views.
    if (ggml_node_get_use_count(gf, raw_mm) != 2) {
        return false;
    }

    if (add->op != GGML_OP_ADD || sp->op != GGML_OP_UNARY || mul->op != GGML_OP_MUL || sig->op != GGML_OP_UNARY) {
        return false;
    }
    if (ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add || sp->src[1] != nullptr) {
        return false;
    }
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[1] != nullptr) {
        return false;
    }
    if ((mul->src[0] == sp) == (mul->src[1] == sp)) {
        return false;
    }
    if (add->view_src != nullptr || sp->view_src != nullptr ||
        mul->view_src != nullptr || sig->view_src != nullptr) {
        return false;
    }

    const ggml_tensor * beta_view = sig->src[0];
    if (!beta_view || beta_view->op != GGML_OP_VIEW ||
        beta_view->src[0] != mm || beta_view->view_src != mm ||
        (beta_view->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const bool add_s0_is_alpha = add->src[0] && add->src[0]->op == GGML_OP_VIEW && add->src[0]->view_src == mm;
    const bool add_s1_is_alpha = add->src[1] && add->src[1]->op == GGML_OP_VIEW && add->src[1]->view_src == mm;
    if (add_s0_is_alpha == add_s1_is_alpha) {
        return false;
    }

    const ggml_tensor * alpha_view = add_s0_is_alpha ? add->src[0] : add->src[1];
    const ggml_tensor * dt         = add_s0_is_alpha ? add->src[1] : add->src[0];
    const ggml_tensor * a          = (mul->src[0] == sp) ? mul->src[1] : mul->src[0];
    const ggml_tensor * src0       = mm->src[0];
    const ggml_tensor * src1       = mm->src[1];
    if (!alpha_view || !dt || !a || !src0 || !src1) {
        return false;
    }
    if (alpha_view == beta_view || alpha_view->src[0] != mm || (alpha_view->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int beta_view_idx  = ggml_metal_fusion_find_node(gf, beta_view,  raw_mm + 1, raw_sig);
    const int alpha_view_idx = ggml_metal_fusion_find_node(gf, alpha_view, raw_mm + 1, raw_add);
    if (beta_view_idx < 0 || alpha_view_idx < 0 || beta_view_idx == alpha_view_idx) {
        return false;
    }

    int raw_idxs[7] = { raw_mm, beta_view_idx, alpha_view_idx, raw_add, raw_sp, raw_mul, raw_sig };
    std::sort(raw_idxs, raw_idxs + 7);
    for (int j = 1; j < 7; ++j) {
        if (raw_idxs[j] == raw_idxs[j - 1]) {
            return false;
        }
    }
    ggml_op raw_ops[7];
    for (int j = 0; j < 7; ++j) {
        raw_ops[j] = gf->nodes[raw_idxs[j]]->op;
    }
    const int outputs[2] = { raw_mul, raw_sig };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 7, raw_ops, outputs, 2)) {
        return false;
    }

    auto views_any = [&](const ggml_tensor * t) {
        for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
            if (cur == mm || cur == beta_view || cur == alpha_view ||
                cur == add || cur == sp || cur == mul || cur == sig) {
                return true;
            }
        }
        return false;
    };
    if (views_any(src0) || views_any(src1) || views_any(dt) || views_any(a)) {
        return false;
    }

    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        beta_view->type != GGML_TYPE_F32 || alpha_view->type != GGML_TYPE_F32 ||
        add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
        dt->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32) {
        return false;
    }

    if (ggml_is_transposed(src0) || ggml_is_transposed(src1)) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) || src1->nb[0] != sizeof(float)) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    if (ne00 <= 0 || ne00 > INT32_MAX || (ne00 % 256) != 0) {
        return false;
    }
    if (ne01 <= 0 || ne01 > 128 || (ne01 % 2) != 0) {
        return false;
    }
    if (ne11 < 0 || ne11 > 8) {
        return false;
    }
    if (src0->ne[2] <= 0 || src0->ne[3] <= 0 || ne12 <= 0 || ne13 <= 0 ||
        (ne12 % src0->ne[2]) != 0 || (ne13 % src0->ne[3]) != 0 ||
        ne12 > INT16_MAX || ne13 > INT16_MAX ||
        (ne12 / src0->ne[2]) > INT16_MAX || (ne13 / src0->ne[3]) > INT16_MAX) {
        return false;
    }
    if (mm->ne[0] != ne01 || mm->ne[1] != ne11 || mm->ne[2] != ne12 || mm->ne[3] != ne13 ||
        !ggml_is_contiguous(mm)) {
        return false;
    }

    const int64_t half_m = ne01 / 2;
    const int64_t n_st   = alpha_view->ne[1];
    const int64_t n_seqs = alpha_view->ne[2];
    if (n_st <= 0 || n_st > INT32_MAX || n_seqs <= 0 || alpha_view->ne[3] != 1) {
        return false;
    }
    if (beta_view->view_offs != 0 ||
        beta_view->ne[0] != 1 || beta_view->ne[1] != half_m ||
        beta_view->ne[2] != n_st || beta_view->ne[3] != n_seqs ||
        beta_view->nb[0] != sizeof(float) || beta_view->nb[1] != sizeof(float)) {
        return false;
    }
    if (alpha_view->view_offs != (size_t) half_m * sizeof(float) ||
        alpha_view->ne[0] != half_m || alpha_view->nb[0] != sizeof(float)) {
        return false;
    }

    // Verify exact mapping between ba [ne01, ne11, ne12, ne13] and (beta_view, alpha_view).
    const int64_t total_tok = ne11 * ne12 * ne13;
    if (n_st * n_seqs != total_tok) {
        return false;
    }
    bool view_layout_ok = false;
    if (ne12 == 1 && ne13 == 1) {
        view_layout_ok =
            (n_st   <= 1 || (alpha_view->nb[1] == mm->nb[1] && beta_view->nb[2] == mm->nb[1])) &&
            (n_seqs <= 1 || (alpha_view->nb[2] == mm->nb[1] * (size_t) n_st && beta_view->nb[3] == mm->nb[1] * (size_t) n_st));
    } else if (ne13 == 1 && ne12 > 1) {
        view_layout_ok =
            n_st == ne11 && n_seqs == ne12 &&
            (ne11 <= 1 || (alpha_view->nb[1] == mm->nb[1] && beta_view->nb[2] == mm->nb[1])) &&
            alpha_view->nb[2] == mm->nb[2] && beta_view->nb[3] == mm->nb[2];
    } else if (ne12 == 1 && ne13 > 1) {
        view_layout_ok =
            n_st == ne11 && n_seqs == ne13 &&
            (ne11 <= 1 || (alpha_view->nb[1] == mm->nb[1] && beta_view->nb[2] == mm->nb[1])) &&
            alpha_view->nb[2] == mm->nb[3] && beta_view->nb[3] == mm->nb[3];
    } else if (ne11 == 1 && ne12 > 1 && ne13 > 1) {
        view_layout_ok =
            n_st == ne12 && n_seqs == ne13 &&
            alpha_view->nb[1] == mm->nb[2] && beta_view->nb[2] == mm->nb[2] &&
            alpha_view->nb[2] == mm->nb[3] && beta_view->nb[3] == mm->nb[3];
    }
    if (!view_layout_ok) {
        return false;
    }

    if (!ggml_are_same_shape(alpha_view, add) || !ggml_are_same_shape(alpha_view, sp) ||
        !ggml_are_same_shape(alpha_view, mul) || !ggml_are_same_shape(beta_view, sig)) {
        return false;
    }
    if (!ggml_is_contiguous_rows(add) || !ggml_is_contiguous_rows(sp) ||
        !ggml_is_contiguous_rows(mul) || !ggml_is_contiguous_rows(sig)) {
        return false;
    }
    if (dt->ne[0] != half_m || ggml_nrows(dt) != 1 || !ggml_is_contiguous(dt) ||
        a->ne[0]  != half_m || ggml_nrows(a)  != 1 || !ggml_is_contiguous(a)) {
        return false;
    }

    // Ensure destination slices do not overlap across heads, tokens, or sequences.
    const size_t gate_row_bytes = (size_t) half_m * sizeof(float);
    if (mul->nb[0] != sizeof(float) ||
        (n_st   > 1 && mul->nb[1] < gate_row_bytes) ||
        (n_seqs > 1 && mul->nb[2] < (size_t) n_st * mul->nb[1])) {
        return false;
    }
    if (sig->nb[0] != sizeof(float) ||
        (half_m > 1 && sig->nb[1] < sizeof(float)) ||
        (n_st   > 1 && sig->nb[2] < (size_t) half_m * sig->nb[1]) ||
        (n_seqs > 1 && sig->nb[3] < (size_t) n_st * sig->nb[2])) {
        return false;
    }

    // STRUCTURAL phase ends here: zero ->data or overlap checks.
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (ne11 <= 0) {
        return false;
    }
    if (!src0->data || !src1->data || !dt->data || !a->data || !mul->data || !sig->data) {
        return false;
    }

    // Explicit alignment checks: src0 2B, src1 16B for float4, dt/a/dst_gate/dst_beta 4B + active strides.
    if ((((uintptr_t) src0->data) % 2) != 0 ||
        (ne01 > 1 && (src0->nb[1] % 2) != 0) ||
        (src0->ne[2] > 1 && (src0->nb[2] % 2) != 0) ||
        (src0->ne[3] > 1 && (src0->nb[3] % 2) != 0)) {
        return false;
    }
    if ((((uintptr_t) src1->data) % 16) != 0 ||
        (ne11 > 1 && (src1->nb[1] % 16) != 0) ||
        (ne12 > 1 && (src1->nb[2] % 16) != 0) ||
        (ne13 > 1 && (src1->nb[3] % 16) != 0)) {
        return false;
    }
    if ((((uintptr_t) dt->data)  % sizeof(float)) != 0 ||
        (((uintptr_t) a->data)   % sizeof(float)) != 0 ||
        (((uintptr_t) mul->data) % sizeof(float)) != 0 ||
        (((uintptr_t) sig->data) % sizeof(float)) != 0) {
        return false;
    }
    if ((n_st   > 1 && (mul->nb[1] % sizeof(float)) != 0) ||
        (n_seqs > 1 && (mul->nb[2] % sizeof(float)) != 0) ||
        (half_m > 1 && (sig->nb[1] % sizeof(float)) != 0) ||
        (n_st   > 1 && (sig->nb[2] % sizeof(float)) != 0) ||
        (n_seqs > 1 && (sig->nb[3] % sizeof(float)) != 0)) {
        return false;
    }

    // Explicit dual-output alias guards: dst_gate vs dst_beta and both outputs vs all external inputs.
    if (ggml_metal_fusion_overlap(mul, sig)) {
        return false;
    }
    if (ggml_metal_fusion_overlap(mul, src0) || ggml_metal_fusion_overlap(mul, src1) ||
        ggml_metal_fusion_overlap(mul, dt)   || ggml_metal_fusion_overlap(mul, a)    ||
        ggml_metal_fusion_overlap(sig, src0) || ggml_metal_fusion_overlap(sig, src1) ||
        ggml_metal_fusion_overlap(sig, dt)   || ggml_metal_fusion_overlap(sig, a)) {
        return false;
    }

    return true;
}

// MUL_MAT(Q8_0, F32) + [RESHAPE] + DSV4_HC_PRE(gated), ne11 <= 8
static bool ggml_metal_fusion_check_mul_mat_dsv4_hc_pre(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * pre = nodes[1];

    if (mm->op != GGML_OP_MUL_MAT || pre->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }

    // MUST be gated DSV4_HC_PRE
    if (ggml_get_op_params_i32(pre, 1) == 0) {
        return false;
    }

    const ggml_tensor * src0    = mm->src[0];
    const ggml_tensor * src1    = mm->src[1];
    const ggml_tensor * x       = pre->src[0];
    const ggml_tensor * gate_in = pre->src[1];
    if (!src0 || !src1 || !x || !gate_in) {
        return false;
    }

    // x must not be or view the elided gate / mul_mat output
    for (const ggml_tensor * vx = x; vx != nullptr; vx = vx->view_src) {
        if (vx == gate_in || vx == mm) {
            return false;
        }
    }

    if (mm->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || pre->type != GGML_TYPE_F32) {
        return false;
    }

    if (ggml_get_src_scale(mm, 0) != nullptr || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    if (ggml_is_transposed(src0) || ggml_is_transposed(src1)) {
        return false;
    }

    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float)) {
        return false;
    }

    if (src0->ne[0] <= 0 || src0->ne[0] % ggml_blck_size(src0->type) != 0 || src0->ne[1] <= 0) {
        return false;
    }

    if (mm->view_src != nullptr || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        mm->ne[2] != 1 || mm->ne[3] != 1 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        !ggml_is_contiguous(mm)) {
        return false;
    }

    const int64_t n_embd = x->ne[0];
    if (n_embd <= 0 || x->ne[1] != 4 || x->ne[3] != 1) {
        return false;
    }

    if (mm->ne[0] != n_embd * 4 || mm->ne[1] != x->ne[2]) {
        return false;
    }

    if (pre->ne[0] != n_embd || pre->ne[1] != x->ne[2] || pre->ne[2] != 1 || pre->ne[3] != 1) {
        return false;
    }

    const int raw_mm  = node_idxs[idx + 0];
    const int raw_pre = node_idxs[idx + 1];

    int     raw_idxs[3];
    ggml_op raw_ops[3];
    int     raw_count = 0;

    raw_idxs[raw_count] = raw_mm;
    raw_ops [raw_count] = GGML_OP_MUL_MAT;
    raw_count++;

    if (gate_in == mm ||
        gate_in->op != GGML_OP_RESHAPE || gate_in->src[0] != mm ||
        gate_in->view_src != mm || gate_in->view_offs != 0 ||
        gate_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_in) ||
        (gate_in->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (gate_in->ne[0] != n_embd || gate_in->ne[1] != 4 ||
        gate_in->ne[2] != x->ne[2] || gate_in->ne[3] != 1) {
        return false;
    }
    const int gate_idx = ggml_metal_fusion_find_node(gf, gate_in, raw_mm + 1, raw_pre);
    if (gate_idx < 0) {
        return false;
    }
    raw_idxs[raw_count] = gate_idx;
    raw_ops [raw_count] = GGML_OP_RESHAPE;
    raw_count++;

    raw_idxs[raw_count] = raw_pre;
    raw_ops [raw_count] = GGML_OP_DSV4_HC_PRE;
    raw_count++;

    const int outputs[1] = { raw_pre };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, raw_ops, outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const int64_t ne11 = src1->ne[1];
    if (ne11 < 1 || ne11 > 8) {
        return false;
    }

    if (!src0->data || !src1->data || !x->data || !pre->data) {
        return false;
    }

    if (ne11 == 1) {
        const int64_t nb = src0->ne[0] / ggml_blck_size(src0->type);
        if (!(nb <= 16 || mm->ne[0] >= 512)) {
            return false;
        }
    } else {
        if (!ggml_metal_op_mul_mat_use_mma(mm) || !ggml_metal_mul_mat_mma_is_nsg1_nt4_rt1(mm)) {
            return false;
        }
        if (src0->ne[0] % 32 != 0) {
            return false;
        }
        if ((((uintptr_t) src1->data) % 16) != 0 ||
            (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 || (src1->nb[3] % 16) != 0) {
            return false;
        }
    }

    if (ggml_metal_fusion_overlap(pre, src0) || ggml_metal_fusion_overlap(pre, src1) ||
        ggml_metal_fusion_overlap(pre, x) ||
        ggml_metal_fusion_overlap(x, mm) || ggml_metal_fusion_overlap(x, gate_in)) {
        return false;
    }

    return true;
}

// UNARY(sigmoid) + SCALE(no bias) + DSV4_HC_POST(nocomb)
static bool ggml_metal_fusion_check_dsv4_hc_post_sigmoid(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * u  = nodes[0];
    const ggml_tensor * sc = nodes[1];
    const ggml_tensor * hc = nodes[2];

    if (u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    if (sc->op != GGML_OP_SCALE || sc->src[0] != u || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }
    if (hc->op != GGML_OP_DSV4_HC_POST || hc->src[2] != sc || hc->src[3] != nullptr) {
        return false;
    }
    if (u->src[0]->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
        hc->src[0]->type != GGML_TYPE_F32 || hc->src[1]->type != GGML_TYPE_F32 || hc->type != GGML_TYPE_F32) {
        return false;
    }
    if (hc->src[1]->ne[1] != 4) {
        return false;
    }
    if ((u->flags & GGML_TENSOR_FLAG_OUTPUT) || (sc->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (u->view_src != nullptr || sc->view_src != nullptr) {
        return false;
    }
    if ((u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (sc->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (hc->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1 ||
        ggml_node_get_use_count(gf, node_idxs[idx + 1]) != 1) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (!u->src[0]->data || !hc->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(hc, u->src[0])) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_hc_post_norm_disabled() {
    static const bool disabled =
        std::getenv("GGML_METAL_FUSION_HC_POST_NORM_DISABLE") != nullptr &&
        std::atoi(std::getenv("GGML_METAL_FUSION_HC_POST_NORM_DISABLE")) != 0;
    return disabled;
}

// UNARY(sigmoid) + SCALE(bias=0) + DSV4_HC_POST(nocomb) + RMS_NORM + MUL
// Dual-output fusion (outs = {2}): writes both hc (residual') and mul (xn).
static bool ggml_metal_fusion_check_dsv4_hc_post_rms_norm_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    if (ggml_metal_fusion_hc_post_norm_disabled()) {
        return false;
    }

    const ggml_tensor * u   = nodes[0];
    const ggml_tensor * sc  = nodes[1];
    const ggml_tensor * hc  = nodes[2];
    const ggml_tensor * rms = nodes[3];
    const ggml_tensor * mul = nodes[4];

    if (u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID ||
        u->src[0] == nullptr || u->src[1] != nullptr) {
        return false;
    }
    if (sc->op != GGML_OP_SCALE || sc->src[0] != u || sc->src[1] != nullptr ||
        ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return false;
    }
    if (hc->op != GGML_OP_DSV4_HC_POST || hc->src[0] == nullptr || hc->src[1] == nullptr ||
        hc->src[2] != sc || hc->src[3] != nullptr) {
        return false;
    }
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != hc || rms->src[1] != nullptr) {
        return false;
    }
    if (mul->op != GGML_OP_MUL || (mul->src[0] == rms) == (mul->src[1] == rms)) {
        return false;
    }

    const ggml_tensor * raw_post = u->src[0];
    const ggml_tensor * x        = hc->src[0];
    const ggml_tensor * residual = hc->src[1];
    const ggml_tensor * w_norm   = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
    if (!w_norm) {
        return false;
    }

    // Elided intermediates must not be in-place views (e.g. rms_norm_inplace on hc would
    // otherwise overwrite hc in the unfused graph) and must have exact single use.
    if (u->view_src != nullptr || sc->view_src != nullptr || rms->view_src != nullptr) {
        return false;
    }

    const int raw_idxs[5] = {
        node_idxs[idx + 0],
        node_idxs[idx + 1],
        node_idxs[idx + 2],
        node_idxs[idx + 3],
        node_idxs[idx + 4],
    };
    const int outputs[2] = { raw_idxs[2], raw_idxs[4] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 5, fusion->ops.data(), outputs, 2)) {
        return false;
    }
    if (ggml_node_get_use_count(gf, raw_idxs[0]) != 1 ||
        ggml_node_get_use_count(gf, raw_idxs[1]) != 1 ||
        ggml_node_get_use_count(gf, raw_idxs[3]) != 1) {
        return false;
    }

    // Reject external inputs that view elided intermediates, or w_norm viewing hc.
    auto views_any = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b,
                        const ggml_tensor * c, const ggml_tensor * d) {
        for (const ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
            if (cur == a || cur == b || cur == c || cur == d) {
                return true;
            }
        }
        return false;
    };
    if (views_any(raw_post, u, sc, rms, nullptr) ||
        views_any(x,        u, sc, rms, nullptr) ||
        views_any(residual, u, sc, rms, nullptr) ||
        views_any(w_norm,   u, sc, rms, hc)) {
        return false;
    }

    if (raw_post->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || hc->type != GGML_TYPE_F32 ||
        rms->type != GGML_TYPE_F32 || w_norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    if (n_embd <= 0 || (n_embd % 4) != 0 || n_embd > INT32_MAX ||
        n_tokens < 0 || n_tokens > INT32_MAX ||
        x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (residual->ne[0] != n_embd || residual->ne[1] != 4 ||
        residual->ne[2] != n_tokens || residual->ne[3] != 1) {
        return false;
    }
    if (raw_post->ne[0] != 4 || raw_post->ne[1] != n_tokens ||
        raw_post->ne[2] != 1 || raw_post->ne[3] != 1) {
        return false;
    }
    if (u->ne[0] != 4 || u->ne[1] != n_tokens || u->ne[2] != 1 || u->ne[3] != 1 ||
        sc->ne[0] != 4 || sc->ne[1] != n_tokens || sc->ne[2] != 1 || sc->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(hc, residual) || !ggml_are_same_shape(rms, hc) || !ggml_are_same_shape(mul, hc)) {
        return false;
    }
    if (w_norm->ne[0] != n_embd || w_norm->ne[1] <= 0 || w_norm->ne[2] <= 0 || w_norm->ne[3] != 1 ||
        w_norm->ne[1] > INT32_MAX || w_norm->ne[2] > INT32_MAX ||
        (4 % w_norm->ne[1]) != 0 || !ggml_can_repeat(w_norm, rms)) {
        return false;
    }

    // Contiguous F32 rows and 16B-aligned float4 strides (4B-aligned scalar stride for raw_post).
    if (!ggml_is_contiguous_rows(raw_post) || !ggml_is_contiguous_rows(x) ||
        !ggml_is_contiguous_rows(residual) || !ggml_is_contiguous_rows(w_norm) ||
        !ggml_is_contiguous_rows(hc)       || !ggml_is_contiguous_rows(mul)) {
        return false;
    }
    if ((raw_post->nb[1] % sizeof(float)) != 0 ||
        (x->nb[1]        % 16) != 0 ||
        (residual->nb[1] % 16) != 0 || (residual->nb[2] % 16) != 0 ||
        (w_norm->nb[1]   % 16) != 0 || (w_norm->nb[2]   % 16) != 0 ||
        (hc->nb[1]       % 16) != 0 || (hc->nb[2]       % 16) != 0 ||
        (mul->nb[1]      % 16) != 0 || (mul->nb[2]      % 16) != 0) {
        return false;
    }

    // Destination slices must be non-overlapping across (ih, it) threadgroups.
    const size_t row_bytes = (size_t) n_embd * sizeof(float);
    if (hc->nb[1] < row_bytes || (n_tokens > 1 && hc->nb[2] < 4 * hc->nb[1]) ||
        mul->nb[1] < row_bytes || (n_tokens > 1 && mul->nb[2] < 4 * mul->nb[1])) {
        return false;
    }

    // STRUCTURAL mode ends here: strictly address-independent and valid at n_tokens == 0.
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    if (n_tokens <= 0) {
        return false;
    }
    if (!raw_post->data || !x->data || !residual->data || !w_norm->data || !hc->data || !mul->data) {
        return false;
    }
    if ((((uintptr_t) raw_post->data) % sizeof(float)) != 0 ||
        (((uintptr_t) x->data)        % 16) != 0 ||
        (((uintptr_t) residual->data) % 16) != 0 ||
        (((uintptr_t) w_norm->data)   % 16) != 0 ||
        (((uintptr_t) hc->data)       % 16) != 0 ||
        (((uintptr_t) mul->data)      % 16) != 0) {
        return false;
    }

    // Critical dual-output alias guard: ggml_metal_fusion_check_memory_ranges skips checking
    // nodes[4] (mul) vs nodes[2] (hc) because is_intermediate treats nodes[2] as intermediate
    // even though it is in outs. Explicitly reject hc vs mul, both outputs vs {x, raw_post, w_norm},
    // mul vs residual, and partial overlap of hc vs residual (exact in-place hc == residual is safe
    // because each thread reads residual[i] and writes hc[i] with zero cross-thread reads).
    if (ggml_metal_fusion_overlap(hc, mul)) {
        return false;
    }
    if (ggml_metal_fusion_overlap(hc,  x)        ||
        ggml_metal_fusion_overlap(hc,  raw_post) ||
        ggml_metal_fusion_overlap(hc,  w_norm)   ||
        ggml_metal_fusion_overlap(mul, x)        ||
        ggml_metal_fusion_overlap(mul, raw_post) ||
        ggml_metal_fusion_overlap(mul, w_norm)   ||
        ggml_metal_fusion_overlap(mul, residual)) {
        return false;
    }
    if (ggml_metal_fusion_overlap(hc, residual)) {
        const bool exact_inplace =
            hc->data  == residual->data  &&
            hc->nb[0] == residual->nb[0] &&
            hc->nb[1] == residual->nb[1] &&
            hc->nb[2] == residual->nb[2];
        if (!exact_inplace) {
            return false;
        }
    }

    return true;
}

// UNARY(sigmoid) + MUL -> x * sigmoid(g)
static bool ggml_metal_fusion_check_sigmoid_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * u = nodes[0];
    const ggml_tensor * m = nodes[1];

    if (u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    if (m->op != GGML_OP_MUL || (m->src[0] == u) == (m->src[1] == u)) {
        return false;
    }
    if (u->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    if (u->view_src != nullptr) {
        return false;
    }
    if ((u->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        (m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if (ggml_node_get_use_count(gf, node_idxs[idx + 0]) != 1) {
        return false;
    }

    const ggml_tensor * x = (m->src[0] == u) ? m->src[1] : m->src[0];
    const ggml_tensor * g = u->src[0];

    if (x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(g) || !ggml_is_contiguous_rows(m)) {
        return false;
    }
    if (!ggml_are_same_shape(x, m) || !ggml_can_repeat(g, x)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !g->data || !m->data) {
            return false;
        }
        const bool same_inplace_g = (m->data == g->data && ggml_are_same_shape(m, g) && ggml_is_contiguous(m) && ggml_is_contiguous(g));
        if (!same_inplace_g && ggml_metal_fusion_overlap(m, g)) {
            return false;
        }
        const bool same_inplace_x = (m->data == x->data && ggml_are_same_shape(m, x) && ggml_is_contiguous(m) && ggml_is_contiguous(x));
        if (!same_inplace_x && ggml_metal_fusion_overlap(m, x)) {
            return false;
        }
    }

    return true;
}

// UNARY(sigmoid)(row-scalar gate) + MUL + ADD -> a + x * sigmoid(g)
static bool ggml_metal_fusion_check_sigmoid_mul_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * u   = nodes[0];
    const ggml_tensor * m   = nodes[1];
    const ggml_tensor * add = nodes[2];

    if (u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }
    if (m->op != GGML_OP_MUL || (m->src[0] == u) == (m->src[1] == u)) {
        return false;
    }
    if (add->op != GGML_OP_ADD || (add->src[0] == m) == (add->src[1] == m)) {
        return false;
    }
    for (int j = 0; j < 2; ++j) {
        if ((nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || nodes[j]->view_src != nullptr) {
            return false;
        }
        if ((nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }
    if ((add->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }

    const ggml_tensor * x = (m->src[0] == u) ? m->src[1] : m->src[0];
    const ggml_tensor * g = u->src[0];
    const ggml_tensor * a = (add->src[0] == m) ? add->src[1] : add->src[0];

    if (x->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(a) || !ggml_is_contiguous(add) || !ggml_is_contiguous_rows(g)) {
        return false;
    }
    if (g->ne[0] != 1 || x->ne[0] % 4 != 0) {
        return false;
    }
    if (!ggml_are_same_shape(x, a) || !ggml_are_same_shape(x, add) || !ggml_can_repeat(g, x)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !g->data || !a->data || !add->data) {
            return false;
        }
        if ((((uintptr_t) x->data) % 16 != 0) || (((uintptr_t) a->data) % 16 != 0) || (((uintptr_t) add->data) % 16 != 0)) {
            return false;
        }
        if (ggml_metal_fusion_overlap(add, g)) {
            return false;
        }
        if (add->data != x->data && ggml_metal_fusion_overlap(add, x)) {
            return false;
        }
        if (add->data != a->data && ggml_metal_fusion_overlap(add, a)) {
            return false;
        }
    }

    return true;
}

// ADD(x, b[ne0]) + UNARY(softplus) + MUL(..., a[ne0])
static bool ggml_metal_fusion_check_add_softplus_mul(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * add = nodes[0];
    const ggml_tensor * u   = nodes[1];
    const ggml_tensor * m   = nodes[2];

    if (add->op != GGML_OP_ADD || u->op != GGML_OP_UNARY || ggml_get_unary_op(u) != GGML_UNARY_OP_SOFTPLUS || m->op != GGML_OP_MUL) {
        return false;
    }
    if (u->src[0] != add || (m->src[0] == u) == (m->src[1] == u)) {
        return false;
    }
    for (int j = 0; j < 2; ++j) {
        if ((nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || nodes[j]->view_src != nullptr) {
            return false;
        }
        if ((nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }
    if ((m->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }

    const ggml_tensor * x = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * a = (m->src[0] == u) ? m->src[1] : m->src[0];

    if (x->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous(b) || !ggml_is_contiguous(a) || !ggml_is_contiguous_rows(m)) {
        return false;
    }
    if (!ggml_are_same_shape(x, m)) {
        return false;
    }
    // b and a must be 1D vectors matching ne0
    if (b->ne[0] != x->ne[0] || ggml_nrows(b) != 1 || a->ne[0] != x->ne[0] || ggml_nrows(a) != 1) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !b->data || !a->data || !m->data) {
            return false;
        }
        if (ggml_metal_fusion_overlap(m, b) || ggml_metal_fusion_overlap(m, a)) {
            return false;
        }
        const bool same_inplace_x = (m->data == x->data && ggml_is_contiguous(m) && ggml_is_contiguous(x));
        if (!same_inplace_x && ggml_metal_fusion_overlap(m, x)) {
            return false;
        }
    }

    return true;
}

// RMS_NORM + MUL(weight) + UNARY(sigmoid|silu)(gate) + MUL -> rms_norm(x) * w * act(gate)
static bool ggml_metal_fusion_check_norm_mul_gated(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * nrm = nodes[0];
    const ggml_tensor * m0  = nodes[1];
    const ggml_tensor * u   = nodes[2];
    const ggml_tensor * m1  = nodes[3];

    if (nrm->op != GGML_OP_RMS_NORM || m0->op != GGML_OP_MUL || u->op != GGML_OP_UNARY || m1->op != GGML_OP_MUL) {
        return false;
    }

    const ggml_unary_op uop = ggml_get_unary_op(u);
    if (uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SILU) {
        return false;
    }

    if ((m0->src[0] == nrm) == (m0->src[1] == nrm)) {
        return false;
    }
    if (!((m1->src[0] == m0 && m1->src[1] == u) || (m1->src[0] == u && m1->src[1] == m0))) {
        return false;
    }

    // intermediate nodes must be single-use, non-output, non-inplace views, and compute
    for (int j = 0; j < 3; ++j) {
        if ((nodes[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || nodes[j]->view_src != nullptr) {
            return false;
        }
        if ((nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        if (ggml_node_get_use_count(gf, node_idxs[idx + j]) != 1) {
            return false;
        }
    }
    if ((m1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }

    const ggml_tensor * x = nrm->src[0];
    const ggml_tensor * w = (m0->src[0] == nrm) ? m0->src[1] : m0->src[0];
    const ggml_tensor * g = u->src[0];

    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || m1->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous_rows(x) || !ggml_is_contiguous_rows(w) || !ggml_is_contiguous_rows(g) || !ggml_is_contiguous_rows(m1)) {
        return false;
    }
    if (w->ne[0] != x->ne[0] || g->ne[0] != x->ne[0] || !ggml_are_same_shape(x, m1) ||
        !ggml_can_repeat(w, x) || !ggml_can_repeat(g, x)) {
        return false;
    }

    // vector float4 kernel requires 16-byte aligned row/slice strides when ne00 % 4 == 0
    if (x->ne[0] % 4 == 0) {
        if ((w->nb[1] % 16 != 0) || (w->nb[2] % 16 != 0) || (w->nb[3] % 16 != 0) ||
            (g->nb[1] % 16 != 0) || (g->nb[2] % 16 != 0) || (g->nb[3] % 16 != 0)) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!x->data || !w->data || !g->data || !m1->data) {
            return false;
        }
        if (x->ne[0] % 4 == 0) {
            if ((((uintptr_t) x->data) % 16 != 0) || (((uintptr_t) w->data) % 16 != 0) ||
                (((uintptr_t) g->data) % 16 != 0) || (((uintptr_t) m1->data) % 16 != 0)) {
                return false;
            }
        }
        if (m1->data != x->data && ggml_metal_fusion_overlap(m1, x)) {
            return false;
        }
        if (ggml_metal_fusion_overlap(m1, w)) {
            return false;
        }
        if (m1->data != g->data && ggml_metal_fusion_overlap(m1, g)) {
            return false;
        }
    }

    return true;
}

// CPY x 4: store GDN pending k, v, g, beta inputs into the recurrent pending caches
static bool ggml_metal_fusion_check_gdn_store(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    auto non_overlapping_dst_strides = [](const ggml_tensor * t) {
        if (t->nb[0] != sizeof(float)) {
            return false;
        }
        size_t span = sizeof(float);
        for (int d = 0; d < 4; ++d) {
            if (t->ne[d] > 1) {
                if (t->nb[d] < span) {
                    return false;
                }
                span += (size_t) (t->ne[d] - 1) * t->nb[d];
            }
        }
        return true;
    };

    for (int j = 0; j < 4; ++j) {
        const ggml_tensor * cpy = nodes[j];
        if (cpy->op != GGML_OP_CPY ||
            (cpy->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (cpy->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            cpy->src[1] == nullptr ||
            cpy->src[1] == cpy ||
            cpy->type != GGML_TYPE_F32) {
            return false;
        }
        const ggml_tensor * src = cpy->src[0];
        const ggml_tensor * dst = cpy->src[1];
        if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src->nb[0] != sizeof(float) || !non_overlapping_dst_strides(dst) ||
            !ggml_are_same_shape(src, dst)) {
            return false;
        }
        // reject chained copies where a later src[0] depends on an earlier CPY node
        for (int i = 0; i < j; ++i) {
            if (src == nodes[i]) {
                return false;
            }
            for (const ggml_tensor * vs = src->view_src; vs; vs = vs->view_src) {
                if (vs == nodes[i]) {
                    return false;
                }
            }
        }
    }

    const ggml_tensor * k_dst = nodes[0]->src[1];
    const ggml_tensor * v_dst = nodes[1]->src[1];
    const ggml_tensor * g_dst = nodes[2]->src[1];
    const ggml_tensor * b_dst = nodes[3]->src[1];

    const int64_t S_k    = k_dst->ne[0];
    const int64_t H_k    = k_dst->ne[1];
    const int64_t n_st   = k_dst->ne[2];
    const int64_t n_seqs = k_dst->ne[3];
    const int64_t S_v    = v_dst->ne[0];
    const int64_t H_v    = v_dst->ne[1];
    const int64_t g0     = g_dst->ne[0];

    if (S_k < 1 || S_v < 1 || H_k < 1 || H_v < H_k || n_st < 1 || n_seqs < 1 ||
        v_dst->ne[2] != n_st || v_dst->ne[3] != n_seqs ||
        g_dst->ne[1] != H_v  || g_dst->ne[2] != n_st || g_dst->ne[3] != n_seqs ||
        b_dst->ne[0] != 1    || b_dst->ne[1] != H_v  || b_dst->ne[2] != n_st || b_dst->ne[3] != n_seqs ||
        (g0 != 1 && g0 != S_v)) {
        return false;
    }

    auto view_base = [](const ggml_tensor * t, size_t * offs_out) {
        size_t offs = 0;
        while (t->view_src) {
            offs += t->view_offs;
            t = t->view_src;
        }
        *offs_out = offs;
        return t;
    };

    size_t offs_k = 0, offs_v = 0, offs_g = 0, offs_b = 0;
    const ggml_tensor * base_k = view_base(k_dst, &offs_k);
    const ggml_tensor * base_v = view_base(v_dst, &offs_v);
    const ggml_tensor * base_g = view_base(g_dst, &offs_g);
    const ggml_tensor * base_b = view_base(b_dst, &offs_b);

    // k, v, and gb must target disjoint pending caches; g and b may share spgb at non-overlapping slot ranges
    if (base_k == base_v || base_k == base_g || base_k == base_b ||
        base_v == base_g || base_v == base_b) {
        return false;
    }

    if (base_g == base_b) {
        if (g_dst->nb[1] != b_dst->nb[1] || g_dst->nb[2] != b_dst->nb[2] || g_dst->nb[3] != b_dst->nb[3] ||
            g_dst->nb[1] < (size_t) g0 * sizeof(float) ||
            g_dst->nb[2] < (size_t) H_v * g_dst->nb[1] ||
            g_dst->nb[3] < (size_t) n_st * g_dst->nb[2]) {
            return false;
        }
        const size_t diff = offs_g < offs_b ? offs_b - offs_g : offs_g - offs_b;
        const size_t need = (size_t) n_st * g_dst->nb[2];
        if (n_seqs == 1) {
            if (diff < need) {
                return false;
            }
        } else {
            const size_t mod = diff % g_dst->nb[3];
            if (mod < need || g_dst->nb[3] - mod < need) {
                return false;
            }
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        for (int j = 0; j < 4; ++j) {
            if (!nodes[j]->src[0]->data || !nodes[j]->src[1]->data) {
                return false;
            }
        }
        // ensure no source aliases any destination and no distinct destinations alias in memory
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                if (ggml_metal_fusion_overlap(nodes[i]->src[0], nodes[j]->src[1])) {
                    return false;
                }
            }
        }
        const ggml_tensor * dsts[4] = { k_dst, v_dst, g_dst, b_dst };
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                if (i == 2 && j == 3 && base_g == base_b) {
                    continue;
                }
                if (ggml_metal_fusion_overlap(dsts[i], dsts[j])) {
                    return false;
                }
            }
        }
    }

    return true;
}

static int ggml_metal_fusion_find_node(const ggml_cgraph * gf, const ggml_tensor * t, int lo, int hi) {
    for (int i = std::max(lo, 0); i < std::min(hi, gf->n_nodes); ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

// Conv history update + convolution + SiLU fusion (supports SSM_CONV and PLE CONV_2D_DW, with/without replay)
static bool ggml_metal_fusion_check_conv_state(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_metal_fusion_id fid = fusion->id;
    const bool is_replay = fid == GGML_METAL_FUSION_SSM_CONV_REPLAY || fid == GGML_METAL_FUSION_PLE_CONV_REPLAY;
    const bool is_ple    = fid == GGML_METAL_FUSION_PLE_CONV_REPLAY || fid == GGML_METAL_FUSION_PLE_CONV_CACHE;

    const ggml_tensor * win   = is_replay ? nodes[0] : nullptr;
    const ggml_tensor * cat   = is_replay ? nodes[1] : nodes[0];
    const ggml_tensor * cpy   = is_replay ? nodes[2] : nodes[1];
    const ggml_tensor * cont1 = is_replay ? nodes[3] : nullptr;
    const ggml_tensor * conv  = is_replay ? nodes[4] : nodes[2];
    const ggml_tensor * cont2 = is_ple ? (is_replay ? nodes[5] : nodes[3]) : nullptr;
    const ggml_tensor * silu  = nodes[fusion->ops.size() - 1];

    if (ggml_get_op_params_i32(cat, 0) != (is_replay ? 1 : 0)) {
        return false;
    }
    if (is_replay && cat->src[0] != win) {
        return false;
    }

    const ggml_tensor * tail     = cpy->src[0];
    const ggml_tensor * hist_dst = cpy->src[1];
    if (!tail || !hist_dst || hist_dst == cpy) {
        return false;
    }
    if (tail != cat && (tail->op != GGML_OP_VIEW || tail->view_src != cat)) {
        return false;
    }

    const ggml_tensor * tr1 = is_replay ? cont1->src[0] : nullptr;
    if (is_replay && (!tr1 || tr1->op != GGML_OP_TRANSPOSE || tr1->src[0] != cat)) {
        return false;
    }
    const ggml_tensor * padded = is_replay ? cont1 : cat;

    const ggml_tensor * img = is_ple ? conv->src[1] : nullptr;
    const ggml_tensor * knl = is_ple ? conv->src[0] : conv->src[1];
    if (is_ple) {
        if (img != padded && (!img || img->op != GGML_OP_RESHAPE || img->src[0] != padded)) {
            return false;
        }
        if (!knl || (knl->op != GGML_OP_NONE && knl->op != GGML_OP_RESHAPE)) {
            return false;
        }
    } else if (conv->src[0] != padded) {
        return false;
    }

    const ggml_tensor * tr2 = is_ple ? cont2->src[0] : nullptr;
    const ggml_tensor * y3  = (is_ple && tr2) ? tr2->src[0] : nullptr;
    if (is_ple) {
        if (!tr2 || tr2->op != GGML_OP_TRANSPOSE || !y3) {
            return false;
        }
        if (y3 != conv && (y3->op != GGML_OP_RESHAPE || y3->src[0] != conv)) {
            return false;
        }
        if (silu->src[0] != cont2) {
            return false;
        }
    } else if (silu->src[0] != conv) {
        return false;
    }

    if (silu->op != GGML_OP_UNARY || silu->src[1] != nullptr || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return false;
    }

    // verify internal nodes and intermediate views have no external consumers
    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + (int) fusion->ops.size() - 1];
    if (raw_end - raw_start + 1 > GGML_METAL_FUSION_MAX) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    int raw_count = 0;
    auto push_raw = [&](int ridx) {
        if (ridx < 0 || raw_count >= GGML_METAL_FUSION_MAX) {
            return false;
        }
        raw_idxs[raw_count++] = ridx;
        return true;
    };

    for (size_t j = 0; j < fusion->ops.size(); ++j) {
        if (!push_raw(node_idxs[idx + (int) j])) {
            return false;
        }
    }
    if (tail != cat && !push_raw(ggml_metal_fusion_find_node(gf, tail, raw_start + 1, raw_end))) {
        return false;
    }
    if (is_replay && !push_raw(ggml_metal_fusion_find_node(gf, tr1, raw_start + 1, raw_end))) {
        return false;
    }
    if (is_ple && img != padded && !push_raw(ggml_metal_fusion_find_node(gf, img, raw_start + 1, raw_end))) {
        return false;
    }
    if (is_ple && y3 != conv && !push_raw(ggml_metal_fusion_find_node(gf, y3, raw_start + 1, raw_end))) {
        return false;
    }
    if (is_ple && !push_raw(ggml_metal_fusion_find_node(gf, tr2, raw_start + 1, raw_end))) {
        return false;
    }

    std::sort(raw_idxs, raw_idxs + raw_count);
    for (int j = 1; j < raw_count; ++j) {
        if (raw_idxs[j] == raw_idxs[j - 1]) {
            return false;
        }
    }

    ggml_op raw_ops[GGML_METAL_FUSION_MAX];
    for (int j = 0; j < raw_count; ++j) {
        raw_ops[j] = gf->nodes[raw_idxs[j]]->op;
    }

    const int outs[2] = { node_idxs[idx + (is_replay ? 2 : 1)], raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, raw_ops, outs, 2)) {
        return false;
    }

    // external views entering the subgraph (xt for !is_replay, knl reshape for PLE) must be single-use
    const ggml_tensor * xt = is_replay ? nullptr : cat->src[1];
    if (!is_replay) {
        if (!xt || xt->op != GGML_OP_TRANSPOSE || (xt->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
        const int xt_idx = ggml_metal_fusion_find_node(gf, xt, std::max(0, raw_start - 64), raw_start);
        if (xt_idx < 0 || ggml_node_get_use_count(gf, xt_idx) != 1) {
            return false;
        }
    }
    if (is_ple && knl->op == GGML_OP_RESHAPE) {
        if (knl->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        const int knl_idx = ggml_metal_fusion_find_node(gf, knl, raw_start + 1, raw_end);
        if (knl_idx < 0 || ggml_node_get_use_count(gf, knl_idx) != 1) {
            return false;
        }
    }

    const ggml_tensor * hist = is_replay ? win->src[0] : cat->src[0];
    const ggml_tensor * cols = is_replay ? win->src[1] : nullptr;
    const ggml_tensor * x    = is_replay ? cat->src[1] : xt->src[0];

    // type checks (knl in PLE can be F16 or F32)
    for (const ggml_tensor * t : { hist, x, cat, tail, hist_dst, conv, silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return false;
        }
    }
    if (is_replay) {
        if (win->type != GGML_TYPE_F32 || win->nb[0] != sizeof(float) ||
            cols->type != GGML_TYPE_I32 || cols->nb[0] != sizeof(int32_t) ||
            cont1->type != GGML_TYPE_F32 || cont1->nb[0] != sizeof(float)) {
            return false;
        }
    }
    if (is_ple) {
        if (cont2->type != GGML_TYPE_F32 || cont2->nb[0] != sizeof(float)) {
            return false;
        }
        if (knl->type != GGML_TYPE_F16 && knl->type != GGML_TYPE_F32) {
            return false;
        }
        if (!ggml_is_contiguous(knl)) {
            return false;
        }
    } else {
        if (knl->type != GGML_TYPE_F32 || knl->nb[0] != sizeof(float)) {
            return false;
        }
    }

    const int64_t C      = is_replay ? cat->ne[0] : cat->ne[1];
    const int64_t n_conv = is_replay ? win->ne[1] : hist->ne[0];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    const int64_t kw  = knl->ne[0];
    int64_t       dil = 1;
    if (is_ple) {
        const int32_t * params = (const int32_t *) conv->op_params;
        if (params[0] != 1 || params[1] != 1 || params[2] != 0 || params[3] != 0 || params[4] < 1 || params[5] != 1) {
            return false;
        }
        dil = params[4];
        if (img->ne[0] != n_conv + n_t || img->ne[1] != 1 || img->ne[2] != C || img->ne[3] != S ||
            knl->ne[1] != 1 || knl->ne[2] != 1 || knl->ne[3] != C ||
            conv->ne[0] != n_t || conv->ne[1] != 1 || conv->ne[2] != C || conv->ne[3] != S ||
            y3->ne[0] != n_t || y3->ne[1] != C || y3->ne[2] != S || y3->ne[3] != 1 ||
            tr2->ne[0] != C || tr2->ne[1] != n_t || tr2->ne[2] != S || tr2->ne[3] != 1 ||
            !ggml_are_same_shape(cont2, tr2)) {
            return false;
        }
    } else {
        if (knl->ne[1] != C || knl->ne[2] != 1 || knl->ne[3] != 1) {
            return false;
        }
    }

    if (C < 1 || n_conv < 1 || n_conv > 16 || kw < 2 || kw > 8 || n_conv != (kw - 1) * dil ||
        n_t < 1 || S < 1 || cat->ne[3] != 1) {
        return false;
    }
    if (x->ne[0] != C || x->ne[2] != S || x->ne[3] != 1) {
        return false;
    }
    if (silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S || silu->ne[3] != 1 ||
        silu->nb[1] < (size_t) C * sizeof(float) ||
        (S > 1 && silu->nb[2] < (size_t) n_t * silu->nb[1])) {
        return false;
    }

    if (is_replay) {
        if (hist->ne[0] != C || hist->ne[1] < n_conv || hist->ne[2] != S || hist->ne[3] != 1 ||
            hist->nb[1] < (size_t) C * sizeof(float) ||
            (S > 1 && hist->nb[2] < (size_t) hist->ne[1] * hist->nb[1]) ||
            cols->ne[0] != n_conv || cols->ne[1] != S || cols->ne[2] != 1 || cols->ne[3] != 1 ||
            n_dst < 1 || n_dst > n_conv + n_t || n_dst > hist->ne[1] ||
            tail->ne[0] != C || tail->ne[2] != S || tail->ne[3] != 1 ||
            tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
            tail->view_offs != (size_t) (n_conv + n_t - n_dst) * cat->nb[1] ||
            !ggml_are_same_shape(tail, hist_dst) ||
            hist_dst->nb[1] < (size_t) C * sizeof(float) ||
            (S > 1 && hist_dst->nb[2] < (size_t) n_dst * hist_dst->nb[1])) {
            return false;
        }
    } else {
        if (hist->ne[1] != C || hist->ne[2] != S || hist->ne[3] != 1 ||
            hist->nb[1] < (size_t) n_conv * sizeof(float) ||
            (S > 1 && hist->nb[2] < (size_t) C * hist->nb[1]) ||
            tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->ne[3] != 1 ||
            tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
            tail->view_offs != (size_t) n_t * sizeof(float) ||
            hist_dst->ne[0] != n_conv * C || hist_dst->ne[1] != S || hist_dst->ne[2] != 1 || hist_dst->ne[3] != 1 ||
            (S > 1 && hist_dst->nb[1] < (size_t) n_conv * C * sizeof(float))) {
            return false;
        }
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!hist->data || !x->data || !knl->data || !hist_dst->data || !silu->data || (is_replay && !cols->data)) {
            return false;
        }
        // outputs must not alias any external input or each other (except proven-safe hist == hist_dst)
        if (ggml_metal_fusion_overlap(hist_dst, x) ||
            ggml_metal_fusion_overlap(hist_dst, knl) ||
            ggml_metal_fusion_overlap(hist_dst, silu) ||
            (is_replay && ggml_metal_fusion_overlap(hist_dst, cols)) ||
            ggml_metal_fusion_overlap(silu, hist) ||
            ggml_metal_fusion_overlap(silu, x) ||
            ggml_metal_fusion_overlap(silu, knl) ||
            (is_replay && ggml_metal_fusion_overlap(silu, cols))) {
            return false;
        }
        if (ggml_metal_fusion_overlap(hist, hist_dst)) {
            if (is_replay) {
                if (hist->data != hist_dst->data || hist->nb[1] != hist_dst->nb[1] ||
                    (S > 1 && hist->nb[2] != hist_dst->nb[2])) {
                    return false;
                }
            } else {
                if (hist->data != hist_dst->data || hist->nb[1] != (size_t) n_conv * sizeof(float) ||
                    (S > 1 && hist->nb[2] != hist_dst->nb[1])) {
                    return false;
                }
            }
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_fill_concat_set_rows(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * fill   = nodes[0];
    const ggml_tensor * concat = nodes[1];
    const ggml_tensor * set    = nodes[2];

    if (fill->op != GGML_OP_FILL || fill->view_src != nullptr || fill->type != GGML_TYPE_F32) {
        return false;
    }
    if ((fill->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }

    // Require exact +0.0f bit pattern (rejects -0.0f, non-zero constants, NaN)
    uint32_t fill_bits = 0;
    memcpy(&fill_bits, fill->op_params, sizeof(fill_bits));
    if (fill_bits != 0) {
        return false;
    }

    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 0) {
        return false;
    }
    if ((concat->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }

    const ggml_tensor * k_raw = concat->src[0];
    if (!k_raw || k_raw == fill || concat->src[1] != fill) {
        return false;
    }
    if (k_raw->type != GGML_TYPE_F32 || concat->type != GGML_TYPE_F32) {
        return false;
    }
    if (fill->ne[1] != k_raw->ne[1] || fill->ne[2] != k_raw->ne[2] || fill->ne[3] != k_raw->ne[3]) {
        return false;
    }
    if (concat->ne[2] != 1 || concat->ne[3] != 1) {
        return false;
    }

    const int64_t ne_raw = k_raw->ne[0];
    const int64_t ne_pad = fill->ne[0];
    const int64_t ne_tot = concat->ne[0];
    const int64_t n_rows = k_raw->ne[1];
    const int64_t ne02   = k_raw->ne[2];
    const int64_t ne03   = k_raw->ne[3];
    if (ne_raw <= 0 || ne_raw > INT32_MAX ||
        ne_pad <= 0 || ne_pad > INT32_MAX ||
        ne_tot <= 0 || ne_tot > INT32_MAX ||
        ne_pad != ne_tot - ne_raw) {
        return false;
    }
    if (n_rows <= 0 || n_rows > INT32_MAX ||
        ne02   <= 0 || ne02   > INT32_MAX ||
        ne03   <= 0 || ne03   > INT32_MAX) {
        return false;
    }
    if (!ggml_is_contiguous_rows(k_raw) || !ggml_is_contiguous(concat)) {
        return false;
    }

    if (set->op != GGML_OP_SET_ROWS) {
        return false;
    }
    const ggml_tensor * set_src0  = set->src[0];
    const ggml_tensor * row_idxs  = set->src[1];
    const ggml_tensor * dst_cache = set->src[2];
    if (!set_src0 || !row_idxs || !dst_cache) {
        return false;
    }

    // Supported destination cache types
    if (set->type != GGML_TYPE_Q8_0 && set->type != GGML_TYPE_F16 &&
        set->type != GGML_TYPE_F32  && set->type != GGML_TYPE_BF16) {
        return false;
    }
    if (dst_cache->type != set->type || set_src0->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t blck = ggml_blck_size(set->type);
    if (blck <= 0 || ne_raw % blck != 0 || ne_pad % blck != 0 || ne_tot % blck != 0) {
        return false;
    }
    const int64_t nk_raw = ne_raw / blck;
    const int64_t nk_tot = ne_tot / blck;
    if (nk_raw <= 0 || nk_raw > INT32_MAX || nk_tot <= 0 || nk_tot > INT32_MAX) {
        return false;
    }

    // Preserve row index type without narrowing; reject multi-dim index broadcast
    if (row_idxs->type != GGML_TYPE_I32 && row_idxs->type != GGML_TYPE_I64) {
        return false;
    }
    if (set_src0->ne[0] != ne_tot || set_src0->ne[1] != concat->ne[1] ||
        set_src0->ne[2] != 1 || set_src0->ne[3] != 1) {
        return false;
    }
    if (row_idxs->ne[0] != set_src0->ne[1] || row_idxs->ne[1] != 1 ||
        row_idxs->ne[2] != 1 || row_idxs->ne[3] != 1) {
        return false;
    }
    if (set->ne[0] != ne_tot || set->ne[2] != 1 || set->ne[3] != 1 ||
        dst_cache->ne[0] != ne_tot || dst_cache->ne[1] != set->ne[1] ||
        dst_cache->ne[2] != 1 || dst_cache->ne[3] != 1) {
        return false;
    }
    if (set->nb[0] != ggml_type_size(set->type) || !ggml_is_contiguous(set_src0)) {
        return false;
    }
    const ggml_tensor * dst_root = dst_cache->view_src ? dst_cache->view_src : dst_cache;
    if (set->view_src != dst_root) {
        return false;
    }

    // Walk src[0] chain from set back to concat, capturing all intermediate RESHAPE/VIEW nodes
    const int raw_fill   = node_idxs[idx];
    const int raw_concat = node_idxs[idx + 1];
    const int raw_set    = node_idxs[idx + 2];

    int raw_idxs[GGML_METAL_FUSION_MAX];
    int raw_count = 0;
    auto push_raw = [&](int ridx) {
        if (ridx < 0 || raw_count >= GGML_METAL_FUSION_MAX) {
            return false;
        }
        raw_idxs[raw_count++] = ridx;
        return true;
    };

    if (!push_raw(raw_fill) || !push_raw(raw_concat) || !push_raw(raw_set)) {
        return false;
    }

    const int64_t expected_nelems = ggml_nelements(concat);
    const ggml_tensor * concat_root = concat->view_src ? concat->view_src : concat;
    const ggml_tensor * cur = set_src0;
    while (cur && cur != concat) {
        if (cur->op != GGML_OP_RESHAPE && cur->op != GGML_OP_VIEW) {
            return false;
        }
        if (cur->type != GGML_TYPE_F32 || cur->view_offs != 0) {
            return false;
        }
        if ((cur->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (!ggml_is_contiguous(cur) || ggml_nelements(cur) != expected_nelems) {
            return false;
        }
        if (!cur->src[0] || cur->view_src != concat_root) {
            return false;
        }
        const int cur_idx = ggml_metal_fusion_find_node(gf, cur, raw_concat + 1, raw_set);
        if (cur_idx < 0 || !push_raw(cur_idx)) {
            return false;
        }
        cur = cur->src[0];
    }
    if (cur != concat) {
        return false;
    }

    std::sort(raw_idxs, raw_idxs + raw_count);
    for (int j = 1; j < raw_count; ++j) {
        if (raw_idxs[j] == raw_idxs[j - 1]) {
            return false;
        }
    }

    ggml_op raw_ops[GGML_METAL_FUSION_MAX];
    for (int j = 0; j < raw_count; ++j) {
        raw_ops[j] = gf->nodes[raw_idxs[j]]->op;
    }

    const int outs[1] = { raw_set };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, raw_ops, outs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!k_raw->data || !row_idxs->data || !dst_cache->data || !set->data) {
            return false;
        }
        const size_t idx_elem_sz = ggml_type_size(row_idxs->type);
        if (((uintptr_t) row_idxs->data % idx_elem_sz) != 0 || (row_idxs->nb[0] % idx_elem_sz) != 0) {
            return false;
        }
        if (((uintptr_t) k_raw->data % 4) != 0 || (k_raw->nb[1] % 4) != 0) {
            return false;
        }
        const size_t dst_align = (set->type == GGML_TYPE_F32) ? 4 : 2;
        if (((uintptr_t) set->data % dst_align) != 0 || (set->nb[1] % dst_align) != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(set, k_raw) ||
            ggml_metal_fusion_overlap(set, row_idxs) ||
            ggml_metal_fusion_overlap(dst_cache, k_raw) ||
            ggml_metal_fusion_overlap(dst_cache, row_idxs)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_kpool_mean(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * gr    = nodes[0];
    const ggml_tensor * cont  = nodes[1];
    const ggml_tensor * add1  = nodes[2];
    const ggml_tensor * add2  = nodes[3];
    const ggml_tensor * add3  = nodes[4];
    const ggml_tensor * scale = nodes[5];

    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 ||
        (gr->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }

    const ggml_tensor * src   = gr->src[0];
    const ggml_tensor * idx_t = gr->src[1];
    if (!src || !idx_t) {
        return false;
    }
    if (src->type != GGML_TYPE_Q8_0 && src->type != GGML_TYPE_F16 && src->type != GGML_TYPE_F32) {
        return false;
    }
    if (idx_t->type != GGML_TYPE_I32 || !ggml_is_contiguous(idx_t) ||
        idx_t->ne[1] != 1 || idx_t->ne[2] != 1 || idx_t->ne[3] != 1) {
        return false;
    }
    if (src->ne[2] != 1 || src->ne[3] != 1 || src->nb[0] != ggml_type_size(src->type)) {
        return false;
    }

    const int64_t D = gr->ne[0];
    if (D <= 0 || D > INT32_MAX || gr->ne[2] != 1 || gr->ne[3] != 1 || !ggml_is_contiguous(gr)) {
        return false;
    }
    if (src->type == GGML_TYPE_Q8_0 && (D % 32 != 0)) {
        return false;
    }
    if (gr->ne[1] <= 0 || gr->ne[1] % 4 != 0 || idx_t->ne[0] != gr->ne[1]) {
        return false;
    }
    const int64_t N = gr->ne[1] / 4;
    if (N <= 0 || N > INT32_MAX / 4) {
        return false;
    }

    auto is_contig_dn = [&](const ggml_tensor * t) {
        return t->ne[0] == D && t->ne[1] == N && t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
    };

    if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 ||
        (cont->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !is_contig_dn(cont)) {
        return false;
    }
    if (add1->op != GGML_OP_ADD || add1->src[0] != cont || add1->type != GGML_TYPE_F32 ||
        (add1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !is_contig_dn(add1)) {
        return false;
    }
    if (add2->op != GGML_OP_ADD || add2->src[0] != add1 || add2->type != GGML_TYPE_F32 ||
        (add2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !is_contig_dn(add2)) {
        return false;
    }
    if (add3->op != GGML_OP_ADD || add3->src[0] != add2 || add3->type != GGML_TYPE_F32 ||
        (add3->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || !is_contig_dn(add3)) {
        return false;
    }

    const ggml_tensor * v[4] = { cont->src[0], add1->src[1], add2->src[1], add3->src[1] };
    if (!v[0] || v[0]->op != GGML_OP_VIEW) {
        return false;
    }

    const ggml_tensor * gr_root = gr->view_src ? gr->view_src : gr;
    const ggml_tensor * rows    = v[0]->src[0];
    if (!rows || rows->op != GGML_OP_RESHAPE || rows->src[0] != gr ||
        rows->view_src != gr_root || rows->view_offs != 0 ||
        rows->type != GGML_TYPE_F32 || (rows->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (rows->ne[0] != D || rows->ne[1] != 4 || rows->ne[2] != N || rows->ne[3] != 1 ||
        !ggml_is_contiguous(rows)) {
        return false;
    }

    // Strictly validate all 4 VIEW slices
    for (int i = 0; i < 4; ++i) {
        if (!v[i] || v[i]->op != GGML_OP_VIEW || v[i]->src[0] != rows ||
            v[i]->view_src != gr_root || v[i]->type != GGML_TYPE_F32 ||
            (v[i]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return false;
        }
        if (v[i]->ne[0] != D || v[i]->ne[1] != N || v[i]->ne[2] != 1 || v[i]->ne[3] != 1) {
            return false;
        }
        if (v[i]->nb[0] != sizeof(float) ||
            v[i]->nb[1] != (size_t) (4ull * (uint64_t) D * sizeof(float)) ||
            v[i]->view_offs != (size_t) ((uint64_t) i * (uint64_t) D * sizeof(float))) {
            return false;
        }
    }

    // Strictly validate SCALE(0.25f, bias=+0.0f exact bit pattern)
    if (scale->op != GGML_OP_SCALE || scale->src[0] != add3 || scale->src[1] != nullptr ||
        scale->type != GGML_TYPE_F32) {
        return false;
    }
    const float sc   = ggml_get_op_params_f32(scale, 0);
    const float bias = ggml_get_op_params_f32(scale, 1);
    uint32_t bias_bits = 0;
    memcpy(&bias_bits, &bias, sizeof(bias_bits));
    if (sc != 0.25f || bias_bits != 0) {
        return false;
    }
    if (scale->ne[0] != D || scale->ne[1] != N || scale->ne[2] != 1 || scale->ne[3] != 1 ||
        !ggml_is_contiguous(scale)) {
        return false;
    }

    const int raw_gr    = node_idxs[idx];
    const int raw_cont  = node_idxs[idx + 1];
    const int raw_add1  = node_idxs[idx + 2];
    const int raw_add2  = node_idxs[idx + 3];
    const int raw_add3  = node_idxs[idx + 4];
    const int raw_scale = node_idxs[idx + 5];

    int raw_idxs[GGML_METAL_FUSION_MAX];
    int raw_count = 0;
    auto push_raw = [&](int ridx) {
        if (ridx < 0 || raw_count >= GGML_METAL_FUSION_MAX) {
            return false;
        }
        raw_idxs[raw_count++] = ridx;
        return true;
    };

    if (!push_raw(raw_gr)   || !push_raw(raw_cont) || !push_raw(raw_add1) ||
        !push_raw(raw_add2) || !push_raw(raw_add3) || !push_raw(raw_scale)) {
        return false;
    }
    if (!push_raw(ggml_metal_fusion_find_node(gf, rows, raw_gr + 1, raw_cont))) {
        return false;
    }
    const int v_hi[4] = { raw_cont, raw_add1, raw_add2, raw_add3 };
    for (int i = 0; i < 4; ++i) {
        if (!push_raw(ggml_metal_fusion_find_node(gf, v[i], raw_gr + 1, v_hi[i]))) {
            return false;
        }
    }

    std::sort(raw_idxs, raw_idxs + raw_count);
    for (int j = 1; j < raw_count; ++j) {
        if (raw_idxs[j] == raw_idxs[j - 1]) {
            return false;
        }
    }

    ggml_op raw_ops[GGML_METAL_FUSION_MAX];
    for (int j = 0; j < raw_count; ++j) {
        raw_ops[j] = gf->nodes[raw_idxs[j]]->op;
    }

    if (scale->view_src != nullptr) {
        return false;
    }

    const int outs[1] = { raw_scale };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, raw_ops, outs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!src->data || !idx_t->data || !scale->data) {
            return false;
        }
        if (((uintptr_t) scale->data % 16) != 0 || (scale->nb[1] % 16) != 0) {
            return false;
        }
        if (((uintptr_t) idx_t->data % 4) != 0 || (idx_t->nb[0] % 4) != 0) {
            return false;
        }
        const size_t src_align = (src->type == GGML_TYPE_F32) ? 4 : 2;
        if (((uintptr_t) src->data % src_align) != 0 || (src->nb[1] % src_align) != 0) {
            return false;
        }
        if (ggml_metal_fusion_overlap(scale, src) ||
            ggml_metal_fusion_overlap(scale, idx_t)) {
            return false;
        }
    }

    return true;
}

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_scale_pair = {
    GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_moe_gate_up_swiglu = {
    GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU
};
static const std::vector<ggml_op> ops_moe_down_reduce_8 = {
    GGML_OP_MUL_MAT_ID,
    GGML_OP_MUL,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };
static const std::vector<ggml_op> ops_mul_mat_scale_silu = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_mul_mat_gdn_ba_gate_first = {
    GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_mul_mat_gdn_ba_beta_first = {
    GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_mul_mat_dsv4_hc_pre = { GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_dsv4_hc_post_sigmoid = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };
static const std::vector<ggml_op> ops_dsv4_hc_post_rms_norm_mul = {
    GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL
};
static const std::vector<ggml_op> ops_sigmoid_mul = { GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_sigmoid_mul_add = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_softplus_mul = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_gated = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_gdn_store = {
    GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_CPY
};
static const std::vector<ggml_op> ops_ssm_conv_replay = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_ssm_conv_cache = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_ple_conv_replay = {
    GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONT, GGML_OP_CONV_2D_DW, GGML_OP_CONT, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_ple_conv_cache = {
    GGML_OP_CONCAT, GGML_OP_CPY, GGML_OP_CONV_2D_DW, GGML_OP_CONT, GGML_OP_UNARY
};
static const std::vector<ggml_op> ops_fill_concat_set_rows = {
    GGML_OP_FILL, GGML_OP_CONCAT, GGML_OP_SET_ROWS
};
static const std::vector<ggml_op> ops_kpool_mean = {
    GGML_OP_GET_ROWS, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_SCALE
};

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE_PAIR, ops_rms_norm_scale_pair, {1}, true, ggml_metal_fusion_check_norm_scale_pair },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_GATE_UP_SWIGLU, ops_moe_gate_up_swiglu, {}, true, ggml_metal_fusion_check_moe_gate_up_swiglu },
    { GGML_METAL_FUSION_MOE_DOWN_REDUCE, ops_moe_down_reduce_8, {}, true, ggml_metal_fusion_check_moe_down_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },
    { GGML_METAL_FUSION_MUL_MAT_SCALE_SILU, ops_mul_mat_scale_silu, {1}, true, ggml_metal_fusion_check_mul_mat_scale_silu },
    { GGML_METAL_FUSION_MUL_MAT_GDN_BA, ops_mul_mat_gdn_ba_gate_first, {3}, true, ggml_metal_fusion_check_mul_mat_gdn_ba },
    { GGML_METAL_FUSION_MUL_MAT_GDN_BA, ops_mul_mat_gdn_ba_beta_first, {1}, true, ggml_metal_fusion_check_mul_mat_gdn_ba },
    { GGML_METAL_FUSION_MUL_MAT_DSV4_HC_PRE, ops_mul_mat_dsv4_hc_pre, {}, true, ggml_metal_fusion_check_mul_mat_dsv4_hc_pre },

    { GGML_METAL_FUSION_DSV4_HC_POST_SIGMOID, ops_dsv4_hc_post_sigmoid, {}, true, ggml_metal_fusion_check_dsv4_hc_post_sigmoid },
    { GGML_METAL_FUSION_DSV4_HC_POST_RMS_NORM_MUL, ops_dsv4_hc_post_rms_norm_mul, {2}, true, ggml_metal_fusion_check_dsv4_hc_post_rms_norm_mul },
    { GGML_METAL_FUSION_SIGMOID_MUL,          ops_sigmoid_mul,          {}, true, ggml_metal_fusion_check_sigmoid_mul },
    { GGML_METAL_FUSION_SIGMOID_MUL_ADD,      ops_sigmoid_mul_add,      {}, true, ggml_metal_fusion_check_sigmoid_mul_add },
    { GGML_METAL_FUSION_ADD_SOFTPLUS_MUL,     ops_add_softplus_mul,     {}, true, ggml_metal_fusion_check_add_softplus_mul },
    { GGML_METAL_FUSION_NORM_MUL_GATED,       ops_norm_mul_gated,       {}, true, ggml_metal_fusion_check_norm_mul_gated },
    { GGML_METAL_FUSION_GDN_STORE,            ops_gdn_store,       {0,1,2}, true, ggml_metal_fusion_check_gdn_store },
    { GGML_METAL_FUSION_SSM_CONV_REPLAY,      ops_ssm_conv_replay,     {2}, true, ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_SSM_CONV_CACHE,       ops_ssm_conv_cache,      {1}, true, ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_PLE_CONV_REPLAY,      ops_ple_conv_replay,     {2}, true, ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_PLE_CONV_CACHE,       ops_ple_conv_cache,      {1}, true, ggml_metal_fusion_check_conv_state },
    { GGML_METAL_FUSION_FILL_CONCAT_SET_ROWS, ops_fill_concat_set_rows, {}, true, ggml_metal_fusion_check_fill_concat_set_rows },
    { GGML_METAL_FUSION_KPOOL_MEAN,           ops_kpool_mean,           {}, true, ggml_metal_fusion_check_kpool_mean },
};

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

// returns raw span length (> 0) if fusion matches starting at node_idx, else 0.
// when fusion has no explicit empty ops in ops_all, skips intervening empty ops (VIEW/RESHAPE)
// to stay consistent with ggml_metal_fusion_next.
static int ggml_metal_fusion_match_alloc_span(
        const ggml_cgraph * gf, int node_idx, const ggml_metal_fusion & fusion) {
    if (fusion.ops.size() != fusion.ops_all.size()) {
        return ggml_metal_fusion_match_raw_pattern(gf, node_idx, fusion.ops_all)
            ? (int) fusion.ops_all.size() : 0;
    }

    if (node_idx < 0 || node_idx >= gf->n_nodes || gf->nodes[node_idx]->op != fusion.ops[0]) {
        return 0;
    }

    int matched = 1;
    int pos = node_idx + 1;
    while (pos < gf->n_nodes && matched < (int) fusion.ops.size()) {
        const ggml_op op = gf->nodes[pos]->op;
        if (ggml_op_is_empty(op)) {
            pos++;
            continue;
        }
        if (op != fusion.ops[matched]) {
            return 0;
        }
        matched++;
        pos++;
    }

    return matched == (int) fusion.ops.size() ? (pos - node_idx) : 0;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        int node_idx,
        int span,
        const ggml_metal_fusion * fusion) {
    const int last_node = node_idx + span - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < span; ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }

    // For dual-output HC_POST + RMS_NORM + MUL, keep the secondary output (hc) alive until mul
    // so the graph allocator cannot reuse hc's buffer for mul when hc has no external consumer.
    if (fusion && fusion->id == GGML_METAL_FUSION_DSV4_HC_POST_RMS_NORM_MUL &&
        ggml_get_unary_op(gf->nodes[node_idx]) == GGML_UNARY_OP_SIGMOID) {
        int non_empty = 0;
        for (int j = 0; j < span; ++j) {
            ggml_tensor * node = gf->nodes[node_idx + j];
            if (ggml_op_is_empty(node->op)) {
                continue;
            }
            if (non_empty == 2) {
                add_alloc_dep(user_data, node, gf->nodes[last_node]);
                break;
            }
            non_empty++;
        }
    }
    // For dual-output GDN ssm_ba fusion, keep the secondary output alive until the primary output
    // so ggml_gallocr never aliases dst_gate and dst_beta.
    if (fusion && fusion->id == GGML_METAL_FUSION_MUL_MAT_GDN_BA && !fusion->outs.empty()) {
        const int sec_idx = fusion->outs[0];
        int non_empty = 0;
        ggml_tensor * sec_node = nullptr;
        ggml_tensor * sp_node  = nullptr;
        ggml_tensor * sig_node = nullptr;
        for (int j = 0; j < span; ++j) {
            ggml_tensor * node = gf->nodes[node_idx + j];
            if (ggml_op_is_empty(node->op)) {
                continue;
            }
            if (non_empty == sec_idx) {
                sec_node = node;
            }
            if (sec_idx == 3) {
                if (non_empty == 2) {
                    sp_node = node;
                } else if (non_empty == 4) {
                    sig_node = node;
                }
            } else if (sec_idx == 1) {
                if (non_empty == 1) {
                    sig_node = node;
                } else if (non_empty == 3) {
                    sp_node = node;
                }
            }
            non_empty++;
        }
        if (sec_node && sp_node && sig_node &&
            sp_node->op == GGML_OP_UNARY && ggml_get_unary_op(sp_node) == GGML_UNARY_OP_SOFTPLUS &&
            sig_node->op == GGML_OP_UNARY && ggml_get_unary_op(sig_node) == GGML_UNARY_OP_SIGMOID) {
            add_alloc_dep(user_data, sec_node, gf->nodes[last_node]);
        }
    }

    // For dual-output paired Q/K RMS_NORM+SCALE, keep dst_q alive until dst_k so ggml_gallocr
    // cannot alias dst_q and dst_k.
    if (fusion && fusion->id == GGML_METAL_FUSION_NORM_SCALE_PAIR) {
        int non_empty = 0;
        for (int j = 0; j < span; ++j) {
            ggml_tensor * node = gf->nodes[node_idx + j];
            if (ggml_op_is_empty(node->op)) {
                continue;
            }
            if (non_empty == 1) {
                add_alloc_dep(user_data, node, gf->nodes[last_node]);
                break;
            }
            non_empty++;
        }
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best_fusion = nullptr;
        int best_ops = 0;
        int best_span = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if (fusion.id == GGML_METAL_FUSION_DSV4_HC_POST_RMS_NORM_MUL &&
                ggml_metal_fusion_hc_post_norm_disabled()) {
                continue;
            }
            if (fusion.id == GGML_METAL_FUSION_MUL_MAT_GDN_BA &&
                ggml_metal_fusion_gdn_ba_disabled()) {
                continue;
            }
            if (fusion.id == GGML_METAL_FUSION_NORM_SCALE_PAIR &&
                ggml_metal_fusion_qk_norm_disabled()) {
                continue;
            }
            if (fusion.id == GGML_METAL_FUSION_MOE_GATE_UP_SWIGLU &&
                ggml_metal_fusion_moe_gu_disabled()) {
                continue;
            }
            if (fusion.id == GGML_METAL_FUSION_MOE_DOWN_REDUCE) {
                const ggml_tensor * down = gf->nodes[i];
                if (ggml_metal_fusion_moe_dn_disabled() ||
                    down->op != GGML_OP_MUL_MAT_ID || !down->src[0] ||
                    (down->src[0]->type != GGML_TYPE_Q6_K && down->src[0]->type != GGML_TYPE_Q5_K)) {
                    continue;
                }
            }
            if ((int) fusion.ops.size() <= best_ops) {
                continue;
            }
            const int span = ggml_metal_fusion_match_alloc_span(gf, i, fusion);
            if (span > 0) {
                best_fusion = &fusion;
                best_ops    = (int) fusion.ops.size();
                best_span   = span;
            }
        }

        if (best_span > 0) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, i, best_span, best_fusion);
            i += best_span - 1;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy), so a source that is the same memory as the output is not an external read
    // source
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->data && b->data && a->data == b->data) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data) {
            return false;
        }

        ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
        ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;
        if (!ba || !bb || ba != bb) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + (a->view_src ? (int64_t) ggml_nbytes(a) : (int64_t) ggml_backend_buft_get_alloc_size(ba->buft, a));
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + (b->view_src ? (int64_t) ggml_nbytes(b) : (int64_t) ggml_backend_buft_get_alloc_size(bb->buft, b));

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (fusion->id == GGML_METAL_FUSION_GDN_STORE && nodes[j]->op == GGML_OP_CPY && s == 1) {
                    continue;
                }
                const ggml_tensor * src = nodes[j]->src[s];
                if (!src || src->op == GGML_OP_NONE || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    // collect the non-view node indices starting at idx; 0-element tensors are included so
    // that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
    int idxs[GGML_METAL_FUSION_MAX];
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        if (!fusion || total + len > GGML_METAL_FUSION_MAX) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return idxs[i_f - 1] - idx + 1;
}

// ---- structural fusion and chunk boundary cache ---------------------------

static constexpr int GGML_METAL_FUSION_CACHE_MAX_ENTRIES = 24;

struct ggml_metal_fusion_cache_node {
    int16_t fusion_idx; // -2 = uncomputed, -1 = no structural match, >= 0 = index in ggml_metal_fusions
    uint8_t n_ops;      // matched non-empty op count when fusion_idx >= 0
    uint8_t flags;      // bit 0: do not trust cached negative (ADD+ADD buffer-equality edge case)
};

struct ggml_metal_fusion_cache_chunk {
    int i0 = 0;
    int i1 = 0;

    // filtered non-empty node indices in [i0, i1) matching ggml_metal_op constructor
    std::vector<int> idxs;

    // lazy per-index STRUCTURAL match cache (1:1 with idxs)
    std::vector<ggml_metal_fusion_cache_node> nodes;
};

struct ggml_metal_fusion_cache_entry {
    bool     valid    = false;
    uint64_t uid      = 0;
    uint64_t hash_lo  = 0;
    uint64_t hash_hi  = 0;
    uint64_t last_use = 0;

    int n_nodes    = 0;
    int chunk_mode = 0;
    int param0     = 0;
    int param1     = 0;

    bool cb_starts_ready = false;
    std::vector<int> cb_starts;

    std::vector<ggml_metal_fusion_cache_chunk> chunks;
};

struct ggml_metal_fcache_id_map {
    struct entry {
        const ggml_tensor * key = nullptr;
        int32_t             id  = 0;
        uint32_t            gen = 0;
    };

    std::vector<entry> table;
    size_t             count    = 0;
    uint32_t           gen      = 0;
    int32_t            next_ext = 0;

    static inline size_t ptr_hash(const ggml_tensor * p) {
        uint64_t x = (uint64_t) (uintptr_t) p;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return (size_t) x;
    }

    void reset(int n_nodes) {
        size_t min_cap = 64;
        const size_t want = (size_t) std::max(n_nodes, 0) * 3;
        while (min_cap < want) {
            min_cap <<= 1;
        }

        if (table.size() < min_cap) {
            table.assign(min_cap, entry {});
            gen = 1;
        } else if (gen == UINT32_MAX) {
            for (entry & e : table) {
                e.gen = 0;
            }
            gen = 1;
        } else {
            ++gen;
        }

        count    = 0;
        next_ext = 0;
    }

    void grow() {
        const size_t new_cap = table.empty() ? 64 : table.size() * 2;
        std::vector<entry> next(new_cap);
        const size_t mask = new_cap - 1;

        for (const entry & e : table) {
            if (e.gen != gen) {
                continue;
            }
            size_t slot = ptr_hash(e.key) & mask;
            while (next[slot].gen == 1) {
                slot = (slot + 1) & mask;
            }
            next[slot] = entry { e.key, e.id, 1 };
        }

        table.swap(next);
        gen = 1;
    }

    void insert_node(const ggml_tensor * p, int32_t node_idx) {
        if (!p) {
            return;
        }
        if ((count + 1) * 2 >= table.size()) {
            grow();
        }
        const size_t mask = table.size() - 1;
        size_t slot = ptr_hash(p) & mask;
        while (table[slot].gen == gen) {
            if (table[slot].key == p) {
                return;
            }
            slot = (slot + 1) & mask;
        }
        table[slot] = entry { p, node_idx, gen };
        ++count;
    }

    int32_t get_or_assign_ext(const ggml_tensor * p) {
        GGML_ASSERT(p != nullptr);
        if ((count + 1) * 2 >= table.size()) {
            grow();
        }
        const size_t mask = table.size() - 1;
        size_t slot = ptr_hash(p) & mask;
        while (table[slot].gen == gen) {
            if (table[slot].key == p) {
                return table[slot].id;
            }
            slot = (slot + 1) & mask;
        }
        const int32_t id = -(next_ext + 1);
        ++next_ext;
        table[slot] = entry { p, id, gen };
        ++count;
        return id;
    }
};

struct ggml_metal_fusion_cache {
    uint64_t clock = 0;
    ggml_metal_fusion_cache_entry entries[GGML_METAL_FUSION_CACHE_MAX_ENTRIES];
    ggml_metal_fcache_id_map      id_map;
};

static inline uint64_t ggml_metal_fcache_mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 31;
    return h;
}

// Mirrors static ggml_is_constant() in ggml.c (used by ggml_can_fuse_subgraph_ext).
static inline bool ggml_metal_fcache_is_constant(const ggml_tensor * t) {
    return t->buffer != nullptr &&
           ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
           (t->flags & GGML_TENSOR_FLAG_PARAM) == 0;
}

// Compute a 128-bit strictly address-independent structural fingerprint for graphs without a
// scheduler uid (gf->uid == 0). Maps in-graph nodes to canonical indices [0, n_nodes) and
// external tensors to deterministic sequential ordinals -(ext_id + 1), never hashing raw
// pointer values or pointer deltas.
static void ggml_metal_fusion_hash_graph(
        const ggml_cgraph        * gf,
        ggml_metal_fcache_id_map & id_map,
        uint64_t                 * lo_out,
        uint64_t                 * hi_out) {
    uint64_t h0 = 0x243f6a8885a308d3ULL ^ (uint64_t) gf->n_nodes;
    uint64_t h1 = 0x13198a2e03707344ULL ^ ((uint64_t) gf->n_nodes << 32);

    id_map.reset(gf->n_nodes);
    for (int i = 0; i < gf->n_nodes; ++i) {
        id_map.insert_node(gf->nodes[i], (int32_t) i);
    }

    auto mix_dims = [&](const ggml_tensor * x) {
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            h0 = ggml_metal_fcache_mix64(h0, (uint64_t) x->ne[d]);
            h1 = ggml_metal_fcache_mix64(h1, (uint64_t) x->nb[d]);
        }
    };

    auto mix_view_chain = [&](const ggml_tensor * start, uint64_t tag) {
        uint64_t hops = 0;
        for (const ggml_tensor * v = start; v != nullptr; v = v->view_src) {
            const int32_t vid = id_map.get_or_assign_ext(v);
            const uint64_t vmeta0 =
                ((uint64_t) (uint32_t) v->op) |
                ((uint64_t) (uint32_t) v->type << 16) |
                ((uint64_t) (ggml_metal_fcache_is_constant(v) ? 1ULL : 0ULL) << 32) |
                ((uint64_t) (ggml_metal_tensor_is_weight(v) ? 1ULL : 0ULL) << 33);
            const uint64_t vmeta1 =
                ((uint64_t) (uint32_t) v->flags) |
                ((uint64_t) (uint32_t) vid << 32);

            h0 = ggml_metal_fcache_mix64(h0, vmeta0);
            h1 = ggml_metal_fcache_mix64(h1, vmeta1);
            h0 = ggml_metal_fcache_mix64(h0, (uint64_t) (int64_t) vid);
            h1 = ggml_metal_fcache_mix64(h1, (uint64_t) v->view_offs);
            h0 = ggml_metal_fcache_mix64(h0, tag + hops);
            mix_dims(v);
            ++hops;
        }
        h0 = ggml_metal_fcache_mix64(h0, tag ^ (hops + 1ULL));
        h1 = ggml_metal_fcache_mix64(h1, (tag >> 32) ^ ((hops + 1ULL) << 32));
    };

    const ggml_tensor * prev_non_empty = nullptr;

    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_tensor * t = gf->nodes[i];

        const uint64_t meta0 =
            ((uint64_t) (uint32_t) t->op) |
            ((uint64_t) (uint32_t) t->type << 16) |
            ((uint64_t) (ggml_metal_fcache_is_constant(t) ? 1ULL : 0ULL) << 32) |
            ((uint64_t) (ggml_metal_tensor_is_weight(t) ? 1ULL : 0ULL) << 33);
        const uint64_t meta1 =
            ((uint64_t) (uint32_t) ggml_node_get_use_count(gf, i)) |
            ((uint64_t) (uint32_t) t->flags << 32);

        h0 = ggml_metal_fcache_mix64(h0, meta0);
        h1 = ggml_metal_fcache_mix64(h1, meta1);
        h0 = ggml_metal_fcache_mix64(h0, (uint64_t) i);

        mix_dims(t);

        h0 = ggml_metal_fcache_mix64(h0, (uint64_t) t->view_offs);

        uint64_t params64[GGML_MAX_OP_PARAMS / sizeof(uint64_t)];
        memcpy(params64, t->op_params, sizeof(params64));
        for (size_t k = 0; k < sizeof(params64) / sizeof(params64[0]); ++k) {
            if (params64[k] != 0) {
                h0 = ggml_metal_fcache_mix64(h0, params64[k]);
                h1 = ggml_metal_fcache_mix64(h1, (uint64_t) (k + 1));
            }
        }

        // Walk full view_src chain of node t (matches ggml_can_fuse_subgraph_ext).
        mix_view_chain(t->view_src, 0x4e4f444500000000ULL);

        uint64_t src_mask = 0;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (!src) {
                continue;
            }
            src_mask |= (1ULL << s);

            const int32_t sid = id_map.get_or_assign_ext(src);
            const uint64_t smeta0 =
                ((uint64_t) (uint32_t) s) |
                ((uint64_t) (uint32_t) src->op << 8) |
                ((uint64_t) (uint32_t) src->type << 24) |
                ((uint64_t) (ggml_metal_fcache_is_constant(src) ? 1ULL : 0ULL) << 40) |
                ((uint64_t) (ggml_metal_tensor_is_weight(src) ? 1ULL : 0ULL) << 41);
            const uint64_t smeta1 =
                ((uint64_t) (uint32_t) src->flags) |
                ((uint64_t) (uint32_t) sid << 32);

            h0 = ggml_metal_fcache_mix64(h0, smeta0);
            h1 = ggml_metal_fcache_mix64(h1, smeta1);
            h0 = ggml_metal_fcache_mix64(h0, (uint64_t) (int64_t) sid);
            h1 = ggml_metal_fcache_mix64(h1, (uint64_t) src->view_offs);

            // External leaf/view tensors may not appear in gf->nodes, so fold their shape/strides too.
            mix_dims(src);

            // Walk full view_src chain of src so multi-hop views and PARAM/WEIGHTS differences never alias.
            mix_view_chain(src->view_src, 0x5352435600000000ULL | (uint64_t) s);
        }
        h0 = ggml_metal_fcache_mix64(h0, src_mask);

        // ADD_CHAIN checks backend-buffer equality (ba == bb) in STRUCTURAL mode; fold only the
        // 1-bit equality boolean for consecutive ADD nodes (never raw buffer pointers).
        if (!ggml_op_is_empty(t->op) && !ggml_is_empty(t)) {
            if (t->op == GGML_OP_ADD && prev_non_empty && prev_non_empty->op == GGML_OP_ADD) {
                const bool same_buf = ggml_metal_fusion_same_buffer(
                        t->src[1], prev_non_empty->src[1], GGML_METAL_FUSION_STRUCTURAL);
                h0 = ggml_metal_fcache_mix64(h0, same_buf ? 0x11111111ULL : 0x22222222ULL);
            }
            prev_non_empty = t;
        }
    }

    h0 = ggml_metal_fcache_mix64(h0, h1);
    h1 = ggml_metal_fcache_mix64(h1, h0);

    *lo_out = h0;
    *hi_out = h1;
}

static void ggml_metal_fusion_cache_init_chunk(
        ggml_metal_fusion_cache_chunk & chunk,
        const ggml_cgraph             * gf,
        int                             i0,
        int                             i1) {
    chunk.i0 = i0;
    chunk.i1 = i1;
    chunk.idxs.clear();
    chunk.idxs.reserve((size_t) std::max(0, i1 - i0));

    for (int i = i0; i < i1; ++i) {
        if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {
            chunk.idxs.push_back(i);
        }
    }

    chunk.nodes.assign(chunk.idxs.size(), ggml_metal_fusion_cache_node { -2, 1, 0 });
}

ggml_metal_fusion_cache * ggml_metal_fusion_cache_init(void) {
    return new ggml_metal_fusion_cache();
}

void ggml_metal_fusion_cache_free(ggml_metal_fusion_cache * cache) {
    delete cache;
}

ggml_metal_fusion_cache_entry * ggml_metal_fusion_cache_acquire(
        ggml_metal_fusion_cache * cache,
        const ggml_cgraph       * gf,
        int                       chunk_mode,
        int                       param0,
        int                       param1) {
    if (!cache || !gf || gf->n_nodes <= 0) {
        return nullptr;
    }

    const uint64_t uid = gf->uid;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;

    if (uid == 0) {
        ggml_metal_fusion_hash_graph(gf, cache->id_map, &hash_lo, &hash_hi);
    }

    int lru_idx = 0;
    uint64_t min_use = UINT64_MAX;

    for (int i = 0; i < GGML_METAL_FUSION_CACHE_MAX_ENTRIES; ++i) {
        ggml_metal_fusion_cache_entry & e = cache->entries[i];
        if (!e.valid) {
            if (min_use > 0) {
                lru_idx = i;
                min_use = 0;
            }
            continue;
        }

        const bool id_match = (uid != 0)
            ? (e.uid == uid)
            : (e.uid == 0 && e.hash_lo == hash_lo && e.hash_hi == hash_hi);

        if (id_match &&
            e.n_nodes    == gf->n_nodes &&
            e.chunk_mode == chunk_mode &&
            e.param0     == param0 &&
            e.param1     == param1) {
            e.last_use = ++cache->clock;
            return &e;
        }

        if (e.last_use < min_use) {
            min_use = e.last_use;
            lru_idx = i;
        }
    }

    ggml_metal_fusion_cache_entry & slot = cache->entries[lru_idx];
    slot.valid           = true;
    slot.uid             = uid;
    slot.hash_lo         = hash_lo;
    slot.hash_hi         = hash_hi;
    slot.last_use        = ++cache->clock;
    slot.n_nodes         = gf->n_nodes;
    slot.chunk_mode      = chunk_mode;
    slot.param0          = param0;
    slot.param1          = param1;
    slot.cb_starts_ready = false;
    slot.cb_starts.clear();
    slot.chunks.clear();

    return &slot;
}

int ggml_metal_fusion_cache_chunk_end(
        ggml_metal_fusion_cache_entry * entry,
        const ggml_cgraph             * gf,
        int                             chunk_idx,
        int                             i0,
        int                             i_target) {
    GGML_ASSERT(entry != nullptr);
    GGML_ASSERT(chunk_idx >= 0);

    if (chunk_idx < (int) entry->chunks.size()) {
        GGML_ASSERT(entry->chunks[chunk_idx].i0 == i0);
        return entry->chunks[chunk_idx].i1;
    }

    GGML_ASSERT(chunk_idx == (int) entry->chunks.size());

    int i1 = i0;
    while (i1 < i_target) {
        i1 += ggml_metal_fusion_max(gf, i1);
    }
    i1 = std::min(i1, gf->n_nodes);

    entry->chunks.emplace_back();
    ggml_metal_fusion_cache_init_chunk(entry->chunks.back(), gf, i0, i1);

    return i1;
}

void ggml_metal_fusion_cache_get_cb_starts(
        ggml_metal_fusion_cache_entry * entry,
        const ggml_cgraph             * gf,
        int                             n_cb,
        int                             n_main,
        int                           * cb_start_out) {
    GGML_ASSERT(entry != nullptr);
    GGML_ASSERT(n_cb >= 0);

    if (entry->cb_starts_ready) {
        GGML_ASSERT((int) entry->cb_starts.size() == n_cb + 1);
        for (int i = 0; i <= n_cb; ++i) {
            cb_start_out[i] = entry->cb_starts[i];
        }
        return;
    }

    entry->cb_starts.resize((size_t) (n_cb + 1));

    const int n_rest   = gf->n_nodes - std::min(n_main, gf->n_nodes);
    const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

    int i = 0;
    for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
        const int target = std::min(n_main + cb_idx * n_per_cb, gf->n_nodes);
        while (i < target) {
            i += ggml_metal_fusion_max(gf, i);
        }
        entry->cb_starts[cb_idx] = std::min(i, gf->n_nodes);
    }
    entry->cb_starts[n_cb] = gf->n_nodes;

    entry->chunks.resize((size_t) (n_cb + 1));
    ggml_metal_fusion_cache_init_chunk(entry->chunks[0], gf, 0, entry->cb_starts[0]);
    for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
        ggml_metal_fusion_cache_init_chunk(
                entry->chunks[cb_idx + 1], gf, entry->cb_starts[cb_idx], entry->cb_starts[cb_idx + 1]);
    }

    entry->cb_starts_ready = true;

    for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
        cb_start_out[cb_idx] = entry->cb_starts[cb_idx];
    }
}

ggml_metal_fusion_cache_chunk * ggml_metal_fusion_cache_get_chunk(
        ggml_metal_fusion_cache_entry * entry,
        int                             chunk_idx) {
    if (!entry || chunk_idx < 0 || chunk_idx >= (int) entry->chunks.size()) {
        return nullptr;
    }
    return &entry->chunks[chunk_idx];
}

const int * ggml_metal_fusion_cache_chunk_idxs(
        const ggml_metal_fusion_cache_chunk * chunk,
        int                                 * n_idxs_out) {
    GGML_ASSERT(chunk != nullptr && n_idxs_out != nullptr);
    *n_idxs_out = (int) chunk->idxs.size();
    return chunk->idxs.data();
}

const ggml_metal_fusion * ggml_metal_fusion_next_cached(
        ggml_metal_fusion_cache_chunk * chunk,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
        int                             n_idxs,
        int                             idx,
        ggml_metal_fusion_mode          mode,
        int                           * n_out) {
    if (!chunk) {
        return ggml_metal_fusion_next(gf, node_idxs, n_idxs, idx, mode, n_out);
    }

    GGML_ASSERT(idx >= 0 && idx < n_idxs && n_idxs == (int) chunk->nodes.size());

    ggml_metal_fusion_cache_node & slot = chunk->nodes[idx];

    if (slot.fusion_idx == -2) {
        int n_struct = 1;
        const ggml_metal_fusion * f_struct = ggml_metal_fusion_next(
                gf, node_idxs, n_idxs, idx, GGML_METAL_FUSION_STRUCTURAL, &n_struct);

        if (f_struct != nullptr) {
            const ptrdiff_t fi = f_struct - ggml_metal_fusions.data();
            GGML_ASSERT(fi >= 0 && fi < (ptrdiff_t) ggml_metal_fusions.size() && fi < INT16_MAX);
            GGML_ASSERT(n_struct > 0 && n_struct <= GGML_METAL_FUSION_MAX);
            slot.fusion_idx = (int16_t) fi;
            slot.n_ops      = (uint8_t) n_struct;
            slot.flags      = 0;
        } else {
            // ADD_CHAIN is the sole fusion whose STRUCTURAL check compares backend buffer equality
            // (ba != bb); avoid trusting a negative cache entry across ADD+ADD sequences.
            const bool add_add =
                gf->nodes[node_idxs[idx]]->op == GGML_OP_ADD &&
                idx + 1 < n_idxs &&
                gf->nodes[node_idxs[idx + 1]]->op == GGML_OP_ADD;
            slot.fusion_idx = -1;
            slot.n_ops      = 1;
            slot.flags      = add_add ? 1 : 0;
        }
    }

    if (slot.fusion_idx < 0) {
        if (slot.flags & 1) {
            return ggml_metal_fusion_next(gf, node_idxs, n_idxs, idx, mode, n_out);
        }
        *n_out = 1;
        return nullptr;
    }

    const ggml_metal_fusion * fusion = &ggml_metal_fusions[slot.fusion_idx];
    const int n_ops = (int) slot.n_ops;
    GGML_ASSERT(idx + n_ops <= n_idxs);

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        *n_out = n_ops;
        return fusion;
    }

    // Positive STRUCTURAL hit in FULL mode: always execute address/memory-dependent checks
    // (alignment, overlap, data != nullptr, same MTLBuffer, and ggml_metal_fusion_check_memory_ranges).
    const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];
    for (int j = 0; j < n_ops; ++j) {
        nodes[j] = gf->nodes[node_idxs[idx + j]];
    }

    const bool check_ok = (!fusion->check || fusion->check(fusion, nodes, gf, node_idxs, idx, GGML_METAL_FUSION_FULL)) &&
                          ggml_metal_fusion_check_memory_ranges(fusion, nodes, n_ops);
    if (check_ok) {
        *n_out = n_ops;
        return fusion;
    }

    // The longest STRUCTURAL match failed a FULL check (e.g. alignment or aliasing); fall back
    // to full table scan so any shorter prefix or tie-breaking pattern that passes FULL is returned.
    return ggml_metal_fusion_next(gf, node_idxs, n_idxs, idx, GGML_METAL_FUSION_FULL, n_out);
}
