#include "ggml-metal-device.h"
#include "ggml-metal-common.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-tuning.h"

#include "ggml-impl.h"

#include <atomic>
#include <cassert>
#include <climits>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct ggml_metal_device_deleter {
    void operator()(ggml_metal_device_t ctx) {
        ggml_metal_device_free(ctx);
    }
};

typedef std::unique_ptr<ggml_metal_device, ggml_metal_device_deleter> ggml_metal_device_ptr;

ggml_metal_device_t ggml_metal_device_get(int device, int n_devices) {
    static std::vector<ggml_metal_device_ptr> devs;

    devs.emplace_back(ggml_metal_device_init(device, n_devices));

    return devs.back().get();
}

enum ggml_metal_pipeline_hot_kind : uint8_t {
    GGML_METAL_HOT_MUL_MV = 1,
    GGML_METAL_HOT_MUL_MV_F32_DOT1,
    GGML_METAL_HOT_MUL_MV_PAIR_Q8_0_SGR,
    GGML_METAL_HOT_MUL_MV_PAIR_Q8_0_MMA,
    GGML_METAL_HOT_MUL_MV_EXT,
    GGML_METAL_HOT_MUL_MV_MMA,
    GGML_METAL_HOT_MUL_MV_MMA_2D,
    GGML_METAL_HOT_MUL_MV_MMA_Q6_K_K128,
    GGML_METAL_HOT_MUL_MV_ID,
    GGML_METAL_HOT_MUL_MV_ID_GU,
    GGML_METAL_HOT_MUL_MV_ID_MOE_DN,
    GGML_METAL_HOT_MUL_MV_Q8_0_MT,
    GGML_METAL_HOT_MUL_MV_Q8_0_CK4,
    GGML_METAL_HOT_MUL_MV_Q8_0_CK4_GDN_BA,
    GGML_METAL_HOT_MUL_MV_MMA_GDN_BA,
    GGML_METAL_HOT_MUL_MV_Q8_0_SCALE_SILU,
    GGML_METAL_HOT_MUL_MV_Q8_0_MT_SCALE_SILU,
    GGML_METAL_HOT_MUL_MV_Q8_0_NQ32_CK_SCALE_SILU,
    GGML_METAL_HOT_MUL_MV_MMA_SCALE_SILU,
    GGML_METAL_HOT_MUL_MV_MMA_SCALE_SILU_CK,
    GGML_METAL_HOT_MUL_MV_Q8_0_SGR_HC_PRE,
    GGML_METAL_HOT_MUL_MV_Q8_0_HC_PRE_SPLITH,
    GGML_METAL_HOT_MUL_MV_MMA_HC_PRE,
    GGML_METAL_HOT_MUL_MV_MMA_HC_PRE_HK,
    GGML_METAL_HOT_UNARY,
    GGML_METAL_HOT_BIN,
    GGML_METAL_HOT_NORM,
    GGML_METAL_HOT_NORM_SCALE_PAIR,
    GGML_METAL_HOT_CPY,
    GGML_METAL_HOT_GET_ROWS,
    GGML_METAL_HOT_ROPE,
    GGML_METAL_HOT_GDN,
    GGML_METAL_HOT_GDN_NAX,
    GGML_METAL_HOT_DSV4_HC_POST_RMS_NORM_MUL,
};

struct ggml_metal_pipeline_hot_key {
    uint64_t w0;
    uint64_t w1;
    uint64_t w2;

    bool operator==(const ggml_metal_pipeline_hot_key & o) const {
        return w0 == o.w0 && w1 == o.w1 && w2 == o.w2;
    }
};

struct ggml_metal_pipeline_hot_entry {
    ggml_metal_pipeline_hot_key     key;
    ggml_metal_pipeline_with_params val;
};

static inline uint64_t ggml_metal_hot_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline size_t ggml_metal_hot_hash(const ggml_metal_pipeline_hot_key & k) {
    uint64_t h = ggml_metal_hot_mix64(k.w0);
    if (k.w1 != 0) {
        h = ggml_metal_hot_mix64(h ^ (k.w1 + 0x9e3779b97f4a7c15ULL));
    }
    if (k.w2 != 0) {
        h = ggml_metal_hot_mix64(h ^ (k.w2 + 0x517cc1b727220a95ULL));
    }
    return (size_t) h;
}

struct ggml_metal_pipelines {
    static constexpr size_t HOT_SIZE   = 1024;
    static constexpr size_t HOT_MASK   = HOT_SIZE - 1;
    static constexpr size_t HOT_PROBES = 8;

    std::unordered_map<std::string, ggml_metal_pipeline_t> data;

    std::atomic<const ggml_metal_pipeline_hot_entry *>          hot_slots[HOT_SIZE];
    std::mutex                                                  hot_mutex;
    std::vector<std::unique_ptr<ggml_metal_pipeline_hot_entry>> hot_entries;

    ggml_metal_pipelines() {
        for (size_t i = 0; i < HOT_SIZE; ++i) {
            hot_slots[i].store(nullptr, std::memory_order_relaxed);
        }
    }
};

extern "C" ggml_metal_pipelines_t ggml_metal_library_get_pipelines(ggml_metal_library_t lib);

static inline bool ggml_metal_library_hot_get(
        ggml_metal_library_t                lib,
        const ggml_metal_pipeline_hot_key & key,
        ggml_metal_pipeline_with_params   * out) {
    ggml_metal_pipelines_t ppls = ggml_metal_library_get_pipelines(lib);
    const size_t base = ggml_metal_hot_hash(key) & ggml_metal_pipelines::HOT_MASK;
    for (size_t p = 0; p < ggml_metal_pipelines::HOT_PROBES; ++p) {
        const ggml_metal_pipeline_hot_entry * e =
            ppls->hot_slots[(base + p) & ggml_metal_pipelines::HOT_MASK].load(std::memory_order_acquire);
        if (!e) {
            return false;
        }
        if (e->key == key) {
            *out = e->val;
            return true;
        }
    }
    return false;
}

static void ggml_metal_library_hot_put(
        ggml_metal_library_t                    lib,
        const ggml_metal_pipeline_hot_key     & key,
        const ggml_metal_pipeline_with_params & val) {
    if (!val.pipeline) {
        return;
    }
    ggml_metal_pipelines_t ppls = ggml_metal_library_get_pipelines(lib);
    const size_t base = ggml_metal_hot_hash(key) & ggml_metal_pipelines::HOT_MASK;

    std::lock_guard<std::mutex> lock(ppls->hot_mutex);
    for (size_t p = 0; p < ggml_metal_pipelines::HOT_PROBES; ++p) {
        const size_t idx = (base + p) & ggml_metal_pipelines::HOT_MASK;
        const ggml_metal_pipeline_hot_entry * cur = ppls->hot_slots[idx].load(std::memory_order_relaxed);
        if (!cur) {
            auto entry = std::make_unique<ggml_metal_pipeline_hot_entry>(ggml_metal_pipeline_hot_entry{ key, val });
            const ggml_metal_pipeline_hot_entry * raw = entry.get();
            ppls->hot_entries.push_back(std::move(entry));
            ppls->hot_slots[idx].store(raw, std::memory_order_release);
            return;
        }
        if (cur->key == key) {
            return;
        }
    }
}

ggml_metal_pipelines_t ggml_metal_pipelines_init(void) {
    ggml_metal_pipelines_t res = new ggml_metal_pipelines();

    return res;
}

void ggml_metal_pipelines_free(ggml_metal_pipelines_t ppls) {
    if (!ppls) {
        return;
    }

    for (auto it = ppls->data.begin(); it != ppls->data.end(); ++it) {
        ggml_metal_pipeline_free(it->second);
    }

    delete ppls;
}

void ggml_metal_pipelines_add(ggml_metal_pipelines_t ppls, const char * name, ggml_metal_pipeline_t pipeline) {
    ppls->data[name] = pipeline;
}

ggml_metal_pipeline_t ggml_metal_pipelines_get(ggml_metal_pipelines_t ppls, const char * name) {
    const auto it = ppls->data.find(name);
    if (it == ppls->data.end()) {
        return nullptr;
    }

    return it->second;
}

struct ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_base(ggml_metal_library_t lib, ggml_op op) {
    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op) {
        case GGML_OP_ADD_ID: op_str = "add_id"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s", op_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cpy(ggml_metal_library_t lib, ggml_type tsrc, ggml_type tdst) {
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_CPY |
        ((uint64_t) (uint8_t) tsrc << 8) |
        ((uint64_t) (uint8_t) tdst << 16),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cpy_%s_%s", ggml_type_name(tsrc), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cpy_transpose(ggml_metal_library_t lib, ggml_type tsrc, ggml_type tdst) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cpy_transpose_%s_%s", ggml_type_name(tsrc), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mat_scale(ggml_metal_library_t lib) {
    const char * name = "kernel_mul_mat_scale";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pool_1d(ggml_metal_library_t lib, const ggml_tensor * op, ggml_op_pool op_pool) {
    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case GGML_OP_POOL_AVG: pool_str = "avg"; break;
        case GGML_OP_POOL_MAX: pool_str = "max"; break;
        default: GGML_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_pool_1d_%s_%s", pool_str, ggml_type_name(op->src[0]->type));
    snprintf(name, sizeof(name), "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pool_2d(ggml_metal_library_t lib, const ggml_tensor * op, ggml_op_pool op_pool) {
    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 && op->src[0]->type == op->type);

    const char * pool_str = "undefined";
    switch (op_pool) {
        case GGML_OP_POOL_AVG: pool_str = "avg"; break;
        case GGML_OP_POOL_MAX: pool_str = "max"; break;
        default: GGML_ASSERT(false && "not implemented");
    };

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pool_2d_%s_%s", pool_str, ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_get_rows(ggml_metal_library_t lib, ggml_type tsrc) {
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_GET_ROWS |
        ((uint64_t) (uint8_t) tsrc << 8),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_get_rows_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_kpool_mean(ggml_metal_library_t lib, ggml_type tsrc) {
    if (tsrc != GGML_TYPE_Q8_0 && tsrc != GGML_TYPE_F16 && tsrc != GGML_TYPE_F32) {
        return {};
    }

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_kpool_mean_%s_f32", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_set_rows(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const auto tsrc = op->src[0]->type;
    const auto tidx = op->src[1]->type;
    const auto tdst = op->type;

    snprintf(base, 256, "kernel_set_rows_%s_%s_%s", ggml_type_name(tsrc), ggml_type_name(tidx), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_fill_concat_set_rows(ggml_metal_library_t lib, ggml_type tidx, ggml_type tdst) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_fill_concat_set_rows_%s_%s", ggml_type_name(tidx), ggml_type_name(tdst));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_diag(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int n = op->src[0]->ne[0];

    snprintf(base, 256, "kernel_diag_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_n=%d", base, n);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nsg  = 1;
    res.smem = 0;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_repeat(ggml_metal_library_t lib, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_repeat_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_concat(ggml_metal_library_t lib, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_concat_%s", ggml_type_name(tsrc));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_unary(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_SCALE:      op_num = OP_UNARY_NUM_SCALE;      break;
        case GGML_OP_FILL:       op_num = OP_UNARY_NUM_FILL;       break;
        case GGML_OP_CLAMP:      op_num = OP_UNARY_NUM_CLAMP;      break;
        case GGML_OP_SQR:        op_num = OP_UNARY_NUM_SQR;        break;
        case GGML_OP_SQRT:       op_num = OP_UNARY_NUM_SQRT;       break;
        case GGML_OP_SIN:        op_num = OP_UNARY_NUM_SIN;        break;
        case GGML_OP_COS:        op_num = OP_UNARY_NUM_COS;        break;
        case GGML_OP_LOG:        op_num = OP_UNARY_NUM_LOG;        break;
        case GGML_OP_LEAKY_RELU: op_num = OP_UNARY_NUM_LEAKY_RELU; break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_TANH:        op_num = OP_UNARY_NUM_TANH;        break;
                case GGML_UNARY_OP_RELU:        op_num = OP_UNARY_NUM_RELU;        break;
                case GGML_UNARY_OP_SIGMOID:     op_num = OP_UNARY_NUM_SIGMOID;     break;
                case GGML_UNARY_OP_GELU:        op_num = OP_UNARY_NUM_GELU;        break;
                case GGML_UNARY_OP_GELU_ERF:    op_num = OP_UNARY_NUM_GELU_ERF;    break;
                case GGML_UNARY_OP_GELU_QUICK:  op_num = OP_UNARY_NUM_GELU_QUICK;  break;
                case GGML_UNARY_OP_SILU:        op_num = OP_UNARY_NUM_SILU;        break;
                case GGML_UNARY_OP_ELU:         op_num = OP_UNARY_NUM_ELU;         break;
                case GGML_UNARY_OP_NEG:         op_num = OP_UNARY_NUM_NEG;         break;
                case GGML_UNARY_OP_ABS:         op_num = OP_UNARY_NUM_ABS;         break;
                case GGML_UNARY_OP_SGN:         op_num = OP_UNARY_NUM_SGN;         break;
                case GGML_UNARY_OP_STEP:        op_num = OP_UNARY_NUM_STEP;        break;
                case GGML_UNARY_OP_HARDSWISH:   op_num = OP_UNARY_NUM_HARDSWISH;   break;
                case GGML_UNARY_OP_HARDSIGMOID: op_num = OP_UNARY_NUM_HARDSIGMOID; break;
                case GGML_UNARY_OP_EXP:         op_num = OP_UNARY_NUM_EXP;         break;
                case GGML_UNARY_OP_SOFTPLUS:    op_num = OP_UNARY_NUM_SOFTPLUS;    break;
                case GGML_UNARY_OP_EXPM1:       op_num = OP_UNARY_NUM_EXPM1;       break;
                case GGML_UNARY_OP_FLOOR:       op_num = OP_UNARY_NUM_FLOOR;       break;
                case GGML_UNARY_OP_CEIL:        op_num = OP_UNARY_NUM_CEIL;        break;
                case GGML_UNARY_OP_ROUND:       op_num = OP_UNARY_NUM_ROUND;       break;
                case GGML_UNARY_OP_TRUNC:       op_num = OP_UNARY_NUM_TRUNC;       break;
                case GGML_UNARY_OP_XIELU:       op_num = OP_UNARY_NUM_XIELU;       break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    };

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tdst  = op->type;

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;
    const bool is_cnt = ggml_is_contiguous(op->src[0]) && ggml_nelements(op) < 32768;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_UNARY |
        ((uint64_t) (uint8_t) tsrc0  << 8)  |
        ((uint64_t) (uint8_t) tdst   << 16) |
        ((uint64_t) (uint8_t) op_num << 24) |
        ((uint64_t) (is_c4  ? 1 : 0) << 32) |
        ((uint64_t) (is_cnt ? 1 : 0) << 33),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * t0_str = ggml_type_name(tsrc0);
    const char * t_str  = ggml_type_name(tdst);

    snprintf(base, 256, "kernel_unary_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_cnt=%d", base, op_num, is_cnt);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_UNARY + 0);
        ggml_metal_cv_set_bool (cv, is_cnt, FC_UNARY + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_cnt;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_glu(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(ggml_is_contiguous_1(op->src[0]));

    char base[256];
    char name[256];

    const char * op_str = "undefined";
    switch (op->op) {
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:        op_str = "reglu";        break;
                case GGML_GLU_OP_GEGLU:        op_str = "geglu";        break;
                case GGML_GLU_OP_SWIGLU:       op_str = "swiglu";       break;
                case GGML_GLU_OP_SWIGLU_OAI:   op_str = "swiglu_oai";   break;
                case GGML_GLU_OP_GEGLU_ERF:    op_str = "geglu_erf";    break;
                case GGML_GLU_OP_GEGLU_QUICK:  op_str = "geglu_quick";  break;
                case GGML_GLU_OP_SWIGLU_CLAMP: op_str = "swiglu_clamp"; break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_%s_%s", op_str, ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sum(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_op_sum_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sum_rows(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_SUM_ROWS: op_num = OP_SUM_ROWS_NUM_SUM_ROWS; break;
        case GGML_OP_MEAN:     op_num = OP_SUM_ROWS_NUM_MEAN;     break;
        default: GGML_ABORT("fatal error");
    };

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    const bool is_short = op->src[0]->ne[0] <= N_SHORT_ROW_NCOLS;
    const bool is_c4    = op->src[0]->ne[0] % 4 == 0 && !is_short;

    snprintf(base, 256, "kernel_sum_rows_%s%s_%s%s", is_short ? "short_" : "", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d", base, op_num);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_SUM_ROWS + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = is_short ? 0 : 32*sizeof(float);

    if (is_c4) {
        res.smem *= 4;
    }

    res.c4  = is_c4;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cumsum_blk(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_blk_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_cumsum_add(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_CUMSUM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_cumsum_add_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_tri(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_TRI);
    GGML_ASSERT(op->src[0]->nb[0] == ggml_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    const char * op_str = "tri";
    const int ttype = op->op_params[0];

    snprintf(base, 256, "kernel_%s_%s_%d", op_str, ggml_type_name(op->src[0]->type), ttype);

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_soft_max(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(!op->src[1] || op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32);

    char base[256];
    char name[256];

    const char * suffix = "";

    const bool is_short = op->src[0]->ne[0] <= N_SHORT_ROW_NCOLS;

    if (op->src[0]->ne[0] % 4 == 0 && !is_short) {
        suffix = "_4";
    }

    const ggml_type tsrc1 = op->src[1] ? op->src[1]->type : GGML_TYPE_F32;

    snprintf(base, 256, "kernel_soft_max_%s%s%s", is_short ? "short_" : "", ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = is_short ? 0 : 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_lightning_indexer(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        ggml_type type_k,
        bool has_idx,
        int16_t nbptg,
        int variant,
        bool const_w) {
    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    char base[256];
    char name[256];

    const int16_t nh = op->src[0]->ne[1];

    if (variant == 2) {
        GGML_ASSERT(nh == 4 && type_k == GGML_TYPE_F16 && !has_idx);
        snprintf(base, 256, "kernel_lightning_indexer_nax_f16_direct");
        snprintf(name, 256, "%s_nb=%d_cw=%d", base, nbptg, const_w ? 1 : 0);
    } else if (variant == 1) {
        GGML_ASSERT(nh == 4);
        snprintf(base, 256, "kernel_lightning_indexer_nax_%s", ggml_type_name(type_k));
        snprintf(name, 256, "%s_idx=%d_nb=%d_cw=%d", base, has_idx ? 1 : 0, nbptg, const_w ? 1 : 0);
    } else {
        snprintf(base, 256, "kernel_lightning_indexer_%s", ggml_type_name(type_k));
        snprintf(name, 256, "%s_nh=%d_idx=%d_nb=%d_cw=%d", base, nh, has_idx ? 1 : 0, nbptg, const_w ? 1 : 0);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        if (variant == 2) {
            ggml_metal_cv_set_bool(cv, const_w, FC_LIGHTNING_INDEXER + 3);
        } else if (variant == 1) {
            ggml_metal_cv_set_bool(cv, has_idx, FC_LIGHTNING_INDEXER + 1);
            ggml_metal_cv_set_bool(cv, const_w, FC_LIGHTNING_INDEXER + 3);
        } else {
            ggml_metal_cv_set_int16(cv, nh,      FC_LIGHTNING_INDEXER + 0);
            ggml_metal_cv_set_bool (cv, has_idx, FC_LIGHTNING_INDEXER + 1);
            ggml_metal_cv_set_int16(cv, nbptg,   FC_LIGHTNING_INDEXER + 2);
            ggml_metal_cv_set_bool (cv, const_w, FC_LIGHTNING_INDEXER + 3);
        }

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_mask(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    fill,
        bool    has_score,
        bool    has_blocks,
        bool    has_extra,
        bool    vec) {
    GGML_ASSERT(op->op == GGML_OP_TOP_K_MASK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_mask%s_%s", fill ? "_fill" : "", ggml_type_name(op->type));

    ggml_metal_pipeline_with_params res;

    ggml_metal_cv_t cv = ggml_metal_cv_init();

    if (fill) {
        snprintf(name, 256, "%s_vec=%d", base, vec ? 1 : 0);

        ggml_metal_cv_set_bool(cv, vec, FC_TOP_K_MASK + 3);
    } else {
        snprintf(name, 256, "%s_sc=%d_bl=%d_ex=%d", base, has_score ? 1 : 0, has_blocks ? 1 : 0, has_extra ? 1 : 0);

        ggml_metal_cv_set_bool(cv, has_score,  FC_TOP_K_MASK + 0);
        ggml_metal_cv_set_bool(cv, has_blocks, FC_TOP_K_MASK + 1);
        ggml_metal_cv_set_bool(cv, has_extra,  FC_TOP_K_MASK + 2);
    }

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
    }

    ggml_metal_cv_free(cv);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_rows(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    grouped,
        bool    has_score,
        bool    has_blocks,
        bool    has_extra,
        bool    use_smem) {
    GGML_ASSERT(op->op == GGML_OP_CUSTOM);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_rows%s_%s", grouped ? "_grouped" : "", ggml_type_name(op->type));
    snprintf(name, 256, "%s_sc=%d_bl=%d_ex=%d_sm=%d", base,
            has_score ? 1 : 0, has_blocks ? 1 : 0, has_extra ? 1 : 0, use_smem ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_score,  FC_TOP_K_ROWS + 0);
        ggml_metal_cv_set_bool(cv, has_blocks, FC_TOP_K_ROWS + 1);
        ggml_metal_cv_set_bool(cv, has_extra,  FC_TOP_K_ROWS + 2);
        ggml_metal_cv_set_bool(cv, use_smem,   FC_TOP_K_ROWS + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_rows_dual(
        ggml_metal_library_t lib,
        const ggml_tensor * op_mask,
        bool    grouped,
        bool    has_score,
        bool    has_blocks,
        bool    has_extra,
        bool    use_smem) {
    GGML_ASSERT(op_mask->op == GGML_OP_CUSTOM);
    GGML_ASSERT(op_mask->type == GGML_TYPE_F16 || op_mask->type == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_rows%s_dual_%s", grouped ? "_grouped" : "", ggml_type_name(op_mask->type));
    snprintf(name, 256, "%s_sc=%d_bl=%d_ex=%d_sm=%d", base,
            has_score ? 1 : 0, has_blocks ? 1 : 0, has_extra ? 1 : 0, use_smem ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_score,  FC_TOP_K_ROWS + 0);
        ggml_metal_cv_set_bool(cv, has_blocks, FC_TOP_K_ROWS + 1);
        ggml_metal_cv_set_bool(cv, has_extra,  FC_TOP_K_ROWS + 2);
        ggml_metal_cv_set_bool(cv, use_smem,   FC_TOP_K_ROWS + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_dsv4_hc(ggml_metal_library_t lib, const ggml_tensor * op) {
    char name[256];
    const char * base = nullptr;

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            base = "kernel_dsv4_hc_comb_f32";
            snprintf(name, 256, "%s", base);
            break;
        case GGML_OP_DSV4_HC_PRE:
            base = ggml_get_op_params_i32(op, 1) != 0 ? "kernel_dsv4_hc_pre_gated_f32" : "kernel_dsv4_hc_pre_f32";
            snprintf(name, 256, "%s_n_hc=%d", base, (int) op->src[0]->ne[1]);
            break;
        case GGML_OP_DSV4_HC_POST:
            base = op->src[3] ? "kernel_dsv4_hc_post_f32" : "kernel_dsv4_hc_post_nocomb_f32";
            if (op->src[3]) {
                snprintf(name, 256, "%s", base);
            } else {
                snprintf(name, 256, "%s_sig=0", base);
            }
            break;
        default:
            GGML_ABORT("fatal error");
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = nullptr;

        if (op->op == GGML_OP_DSV4_HC_PRE) {
            cv = ggml_metal_cv_init();
            ggml_metal_cv_set_int32(cv, (int32_t) op->src[0]->ne[1], FC_DSV4_HC + 0);
        } else if (op->op == GGML_OP_DSV4_HC_POST && !op->src[3]) {
            cv = ggml_metal_cv_init();
            ggml_metal_cv_set_bool(cv, false, FC_DSV4_HC + 1);
        }

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        if (cv) {
            ggml_metal_cv_free(cv);
        }
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_dsv4_hc_post_sigmoid(ggml_metal_library_t lib) {
    const char * base = "kernel_dsv4_hc_post_nocomb_f32";
    const char * name = "kernel_dsv4_hc_post_nocomb_f32_sig=1";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, true, FC_DSV4_HC + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_dsv4_hc_post_rms_norm_mul(ggml_metal_library_t lib) {
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_DSV4_HC_POST_RMS_NORM_MUL,
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * base = "kernel_dsv4_hc_post_rms_norm_mul_f32_4";
    const char * name = base;

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*sizeof(float);

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv(
        ggml_metal_library_t lib, const ggml_tensor * op, int32_t nc, bool use_silu) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";

    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    snprintf(base, 256, "kernel_ssm_conv_%s_%s%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), suffix);
    snprintf(name, 256, "%s_nc=%d_silu=%d", base, nc, use_silu ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, use_silu, FC_SSM_CONV + 1);
        ggml_metal_cv_set_int32(cv, nc,      FC_SSM_CONV + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_ch(
        ggml_metal_library_t lib, const ggml_tensor * op, int32_t nc, bool use_silu) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    char name[256];
    const char * base = "kernel_ssm_conv_f32_f32_ch";
    snprintf(name, 256, "%s_nc=%d_silu=%d", base, nc, use_silu ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool (cv, use_silu, FC_SSM_CONV + 1);
        ggml_metal_cv_set_int32(cv, nc,       FC_SSM_CONV + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_batched(
        ggml_metal_library_t lib, const ggml_tensor * op, int ssm_conv_bs, int32_t nc, bool use_silu) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->src[1]->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    snprintf(base, 256, "kernel_ssm_conv_%s_%s_batched%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), suffix);
    snprintf(name, 256, "%s_ssm_conv_bs=%d_nc=%d_silu=%d", base, ssm_conv_bs, nc, use_silu ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, ssm_conv_bs, FC_SSM_CONV + 0);
        ggml_metal_cv_set_bool(cv, use_silu,     FC_SSM_CONV + 1);
        ggml_metal_cv_set_int32(cv, nc,          FC_SSM_CONV + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_conv_state(
        ggml_metal_library_t lib, ggml_type wt, bool replay, int32_t kw, int32_t dil, bool in_place, bool keep) {
    GGML_ASSERT(wt == GGML_TYPE_F32 || wt == GGML_TYPE_F16 || wt == GGML_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_ssm_conv_state_%s", ggml_type_name(wt));
    snprintf(name, sizeof(name), "%s_rep=%d_kw=%d_dil=%d_ip=%d_keep=%d",
             base, replay ? 1 : 0, kw, dil, in_place ? 1 : 0, keep ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool (cv, replay,   FC_SSM_CONV + 3);
        ggml_metal_cv_set_int32(cv, kw,       FC_SSM_CONV + 4);
        ggml_metal_cv_set_int32(cv, dil,      FC_SSM_CONV + 5);
        ggml_metal_cv_set_bool (cv, in_place, FC_SSM_CONV + 6);
        ggml_metal_cv_set_bool (cv, keep,     FC_SSM_CONV + 7);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_scan(ggml_metal_library_t lib, const ggml_tensor * op, bool tail)  {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);

    char base[256];
    char name[256];

    const int nsg = (ne00 + 31)/32;

    snprintf(base, 256, "kernel_ssm_scan_%s%s", ggml_type_name(op->src[0]->type), tail ? "_tail" : "");
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    // Shared memory layout:
    // - sgptg * NW floats for partial sums (nsg * 32)
    // - sgptg floats for shared_x_dt (nsg)
    // - sgptg floats for shared_dA (nsg)
    // Total: nsg * (32 + 2) floats
    res.smem = GGML_PAD((32 + 2)*sizeof(float)*nsg, 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(ggml_metal_library_t lib, const ggml_tensor * op)  {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_ssm_scan_ssd_mma_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    // acs/exp(acs)/state-decay vectors + dtX + SAM rows + two 8x8 tiles per simdgroup
    res.smem = (3*OP_SSM_SCAN_SSD_CS +
                OP_SSM_SCAN_SSD_CS*OP_SSM_SCAN_SSD_HD +
                OP_SSM_SCAN_SSD_NSG*8*OP_SSM_SCAN_SSD_CS +
                OP_SSM_SCAN_SSD_NSG*2*8*8)*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rwkv(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    switch (op->op) {
        case GGML_OP_RWKV_WKV6:
            {
                GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);
                GGML_ASSERT(C % H == 0);
                GGML_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv6_%s", ggml_type_name(op->src[0]->type));
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                GGML_ASSERT(op->src[6]->type == GGML_TYPE_F32);
                GGML_ASSERT(C % H == 0);
                GGML_ASSERT(C / H == 64);

                snprintf(base, 256, "kernel_rwkv_wkv7_%s", ggml_type_name(op->src[0]->type));
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    // v is src[2], dimensions: S_v = ne[0], H = ne[1]
    const int ne20 = op->src[2]->ne[0]; // S_v
    const int ne21 = op->src[2]->ne[1]; // H
    const int ne30 = op->src[3]->ne[0]; // G
    // state is src[5], 4D [S_v, S_v, H_v, n_seqs] (s0 only); K is op param 0.
    const int K = ggml_get_op_params_i32(op, 0);
    // replay of pending tokens, see ggml_gated_delta_net_ext
    const bool replay = op->src[6] != nullptr;

    const int nsg = op->src[2]->ne[0]/32;

    GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->ne[0] == ne20 * ne21);
    GGML_ASSERT(ne20 % 32 == 0);

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_GDN |
        ((uint64_t) (uint8_t) tsrc0   << 8) |
        ((uint64_t) (replay ? 1 : 0)  << 16) |
        ((uint64_t) (uint32_t) ne20   << 32),
        (uint64_t) (uint32_t) ne30 | ((uint64_t) (uint32_t) K << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    snprintf(base, 256, "kernel_gated_delta_net_%s_%d", ggml_type_name(tsrc0), nsg);
    snprintf(name, 256, "%s_ne20=%d_ne30=%d_K=%d_rep=%d", base, ne20, ne30, K, replay ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, ne20,   FC_GATED_DELTA_NET + 0);
        ggml_metal_cv_set_int16(cv, ne30,   FC_GATED_DELTA_NET + 1);
        ggml_metal_cv_set_int16(cv, K,      FC_GATED_DELTA_NET + 2);
        ggml_metal_cv_set_bool (cv, replay, FC_GATED_DELTA_NET + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg = nsg;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gated_delta_net_nax(ggml_metal_library_t lib, const ggml_tensor * op, int nsg) {
    char base[256];
    char name[256];

    const int  ne20   = op->src[2]->ne[0]; // S_v (64 or 128)
    const bool replay = op->src[6] != nullptr;

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[5]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne20 == 64 || ne20 == 128);

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_GDN_NAX |
        ((uint64_t) (uint8_t) op->src[0]->type << 8) |
        ((uint64_t) (replay ? 1 : 0)           << 16) |
        ((uint64_t) (uint32_t) ne20            << 32),
        (uint64_t) (uint32_t) nsg,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    snprintf(base, 256, "kernel_gated_delta_net_nax_%s_d%d_nsg%d", ggml_type_name(op->src[0]->type), ne20, nsg);
    snprintf(name, 256, "%s_rep=%d", base, replay ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, replay, FC_GATED_DELTA_NET + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg = nsg;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_gdn_store(ggml_metal_library_t lib) {
    const char * name = "kernel_gdn_store_pending";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_solve_tri(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const int nsg = 8;
    const int n   = op->src[1]->ne[1];
    const int k   = op->src[1]->ne[0];

    snprintf(base, 256, "kernel_solve_tri_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d_n=%d_k=%d", base, nsg, n, k);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_SOLVE_TRI + 0);
        ggml_metal_cv_set_int16(cv, n,   FC_SOLVE_TRI + 1);
        ggml_metal_cv_set_int16(cv, k,   FC_SOLVE_TRI + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = GGML_PAD(GGML_PAD(n, 32)*nsg*sizeof(float), 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_ext(ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nxpsg, int r1ptg) {
    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    const int       ne12  = op->src[1]->ne[2];
    const int       r2    = ne12 / op->src[0]->ne[2];
    const int       r3    = op->src[1]->ne[3] / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_EXT |
        ((uint64_t) (uint8_t) tsrc0 << 8) |
        ((uint64_t) (uint8_t) tsrc1 << 16) |
        ((uint64_t) (uint32_t) r1ptg << 32),
        (uint64_t) (uint32_t) nsg | ((uint64_t) (uint32_t) nxpsg << 32),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mv_ext_%s_%s_r1_%d", ggml_type_name(tsrc0), ggml_type_name(tsrc1), r1ptg);
    snprintf(name, 256, "%s_nsg=%d_nxpsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, nxpsg, ne12, r2, r3);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, nxpsg,          FC_MUL_MV + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

// threadgroups needed to fill the GPU
// TODO: dedup
static constexpr int64_t GGML_METAL_MIN_THREADGROUPS = 128;

// few-row MMA mat-mul: 8x8 simdgroup matrices for the src1 rows of ggml_metal_mul_mat_use_mma
static constexpr int     GGML_METAL_MMA_TILE          = 8;
static constexpr int     GGML_METAL_MMA_NT_MAX        = 4;
static constexpr int     GGML_METAL_MMA_SMEM_MAX      = 16384;

// simdgroups per threadgroup for at most FEW_ROWS, at most MANY_ROWS, and more src0 rows
static constexpr int64_t GGML_METAL_MMA_FEW_ROWS      = 64;
static constexpr int64_t GGML_METAL_MMA_MANY_ROWS     = 6144;
static constexpr int     GGML_METAL_MMA_NSG_FEW_ROWS  = 32;
static constexpr int     GGML_METAL_MMA_NSG_MID_ROWS  = 16;
static constexpr int     GGML_METAL_MMA_NSG_MANY_ROWS = 8;

struct ggml_metal_mma_tiling {
    int nsg; // simdgroups per threadgroup, each over a slice of K
    int nt;  // 8-row src0 tiles per threadgroup
    int rt;  // 8-row src1 tiles per threadgroup
};

// halves n while it is above limit
static int ggml_metal_halve_to_limit(int n, int64_t limit) {
    while (n > 1 && n > limit) {
        n /= 2;
    }
    return n;
}

static size_t ggml_metal_mul_mv_mma_smem(int nsg, int nt, int rt, bool lut256) {
    // one 8x8 float simdgroup matrix per output tile; NSG == 1 writes straight from registers,
    // except f8_e4m3 (lut256) whose shader places the 256-entry LUT after nsg*nt*rt*tile_bytes
    constexpr size_t tile_bytes = 8*8*sizeof(float);
    return ((nsg > 1 || lut256) ? (size_t) nsg*nt*rt*tile_bytes : 0) + (lut256 ? 256*sizeof(uint16_t) : 0);
}

// fewer src0 rows need more simdgroups per threadgroup (a finer K split) to fill the GPU.
// the tiles become narrower when the K-slice reduction buffer is too large or when too few threadgroups fill the GPU.
static ggml_metal_mma_tiling ggml_metal_op_mul_mat_mma_tiling(const ggml_tensor * op) {
    const ggml_type type = op->src[0]->type;
    const int64_t   ne00 = op->src[0]->ne[0];
    const int64_t   ne01 = op->src[0]->ne[1];

    ggml_metal_mma_tiling res;
    res.rt = ggml_metal_mul_mv_mma_rt(op);

    const int64_t n_steps = ne00/ggml_metal_mul_mv_mma_k_step(type, res.rt);

    if (ne01 >= 1024 && n_steps <= 16) {
        // short-K wide-M: 1 simdgroup/TG eliminates threadgroup_barrier and shmem reduction completely
        res.nsg = 1;
    } else {
        int nsg = GGML_METAL_MMA_NSG_MANY_ROWS;
        if (ne01 <= GGML_METAL_MMA_FEW_ROWS) {
            nsg = GGML_METAL_MMA_NSG_FEW_ROWS;
        } else if (ne01 <= GGML_METAL_MMA_MANY_ROWS) {
            nsg = (ne01 >= 1024 && n_steps <= 128) ? 8 : GGML_METAL_MMA_NSG_MID_ROWS;
        }
        res.nsg = ggml_metal_halve_to_limit(nsg, n_steps);
    }

    const size_t  smem_1  = ggml_metal_mul_mv_mma_smem(res.nsg, 1, res.rt, op->src[0]->type == GGML_TYPE_F8_E4M3);
    const int64_t nt_smem = smem_1 > 0 ? GGML_METAL_MMA_SMEM_MAX/(int64_t) smem_1 : GGML_METAL_MMA_NT_MAX;
    const int64_t nt_rows = ne01/(GGML_METAL_MIN_THREADGROUPS*GGML_METAL_MMA_TILE);
    res.nt = ggml_metal_halve_to_limit(GGML_METAL_MMA_NT_MAX, std::min(nt_smem, nt_rows));

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_2d(
        ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nt, int ks, bool add) {
    const int ne00 = (int) op->src[0]->ne[0];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);
    GGML_ASSERT(nsg % ks == 0);

    const bool can_hot = nt >= 0 && nt <= UINT16_MAX && ks > 0 && ks <= UINT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA_2D |
        ((uint64_t) (add ? 1 : 0)   << 8) |
        ((uint64_t) (uint32_t) ne00 << 32),
        (uint64_t) (uint32_t) nsg |
        ((uint64_t) (uint16_t) nt << 32) |
        ((uint64_t) (uint16_t) ks << 48),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mv_mma_q8_0_f32_2d_nt%d_ks%d_rt1", nt, ks);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d_add=%d", base, nsg, ne12, r2, r3, ne00, add);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);
        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        ggml_metal_cv_set_bool (cv, add,            FC_MUL_MV_MMA + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    const int rs = nsg / ks;
    res.nsg  = nsg;
    res.smem = (size_t) nsg * nt * 64 * sizeof(float);
    res.nr0  = GGML_METAL_MMA_TILE * nt * rs;
    res.nr1  = GGML_METAL_MMA_TILE;

    if (can_hot && res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

static bool ggml_metal_op_mul_mat_q8_0_mma_aligned(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const bool src0_ok =
        src0->nb[0] == ggml_type_size(GGML_TYPE_Q8_0) &&
        (((uintptr_t) src0->data) % 2) == 0 &&
        (src0->ne[1] <= 1 || (src0->nb[1] % 2) == 0) &&
        (src0->ne[2] <= 1 || (src0->nb[2] % 2) == 0) &&
        (src0->ne[3] <= 1 || (src0->nb[3] % 2) == 0);
    const bool src1_ok =
        src1->nb[0] == sizeof(float) &&
        (((uintptr_t) src1->data) % 8) == 0 &&
        (src1->ne[1] <= 1 || (src1->nb[1] % 8) == 0) &&
        (src1->ne[2] <= 1 || (src1->nb[2] % 8) == 0) &&
        (src1->ne[3] <= 1 || (src1->nb[3] % 8) == 0);

    return src0_ok && src1_ok;
}

static bool ggml_metal_op_mul_mat_q6_K_mma_k128_aligned(const ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const bool src0_ok =
        src0->nb[0] == ggml_type_size(GGML_TYPE_Q6_K) &&
        !ggml_is_transposed(src0) &&
        (((uintptr_t) src0->data) % 2) == 0 &&
        (src0->ne[1] <= 1 || (src0->nb[1] % 2) == 0) &&
        (src0->ne[2] <= 1 || (src0->nb[2] % 2) == 0) &&
        (src0->ne[3] <= 1 || (src0->nb[3] % 2) == 0);
    const bool src1_ok =
        src1->nb[0] == sizeof(float) &&
        !ggml_is_transposed(src1) &&
        (((uintptr_t) src1->data) % 16) == 0 &&
        (src1->ne[1] <= 1 || (src1->nb[1] % 16) == 0) &&
        (src1->ne[2] <= 1 || (src1->nb[2] % 16) == 0) &&
        (src1->ne[3] <= 1 || (src1->nb[3] % 16) == 0);

    return src0_ok && src1_ok;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_q6_K_k128(
        ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nt, bool add) {
    const int  ne12         = (int) op->src[1]->ne[2];
    const int  ne13         = (int) op->src[1]->ne[3];
    const int  r2           = ne12 / (int) op->src[0]->ne[2];
    const int  r3           = ne13 / (int) op->src[0]->ne[3];
    const bool single_batch = (ne12 == 1 && ne13 == 1);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q6_K && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->ne[1] <= GGML_METAL_MMA_TILE);
    GGML_ASSERT(nt == 1 || nt == 2);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const bool can_hot = nsg > 0 && nt >= 0 && nt <= UINT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA_Q6_K_K128 |
        ((uint64_t) (add ? 1 : 0)          << 8) |
        ((uint64_t) (single_batch ? 1 : 0) << 9),
        (uint64_t) (uint32_t) nsg |
        ((uint64_t) (uint16_t) nt << 32),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    snprintf(base, sizeof(base), "kernel_mul_mv_mma_q6_K_f32_k128_nt%d_rt1", nt);
    snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_add=%d_sb=%d",
             base, nsg, ne12, r2, r3, add ? 1 : 0, single_batch ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        ggml_metal_cv_set_bool (cv, add,            FC_MUL_MV_MMA + 5);
        ggml_metal_cv_set_bool (cv, single_batch,   FC_MUL_MV_MMA + 7);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = ggml_metal_mul_mv_mma_smem(nsg, nt, 1, false);
    res.nr0  = GGML_METAL_MMA_TILE * nt;
    res.nr1  = GGML_METAL_MMA_TILE;

    if (can_hot && res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

// the pipeline for the tiling, with fewer simdgroups when the device cannot run that many threads
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_auto(ggml_metal_library_t lib, const ggml_tensor * op, bool add) {
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ggml_metal_library_get_device(lib));
    ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op);

    static const bool q6k_mma_k128_disable =
        std::getenv("GGML_METAL_Q6K_MMA_K128_DISABLE") != nullptr &&
        std::atoi(std::getenv("GGML_METAL_Q6K_MMA_K128_DISABLE")) != 0;

    // Specialized Q6_K K_step=128 MMA (rt == 1):
    // - nt = 1, nsg <= 16 (4 KiB smem) for ne11 <= 5
    // - nt = 2, nsg <= 16 (8 KiB smem) for ne11 >= 6
    // Treat as an optional specialization; fall back cleanly to generic mma_gen on any failure.
    if (!q6k_mma_k128_disable &&
        op->type == GGML_TYPE_F32 &&
        op->src[0]->type == GGML_TYPE_Q6_K && op->src[1]->type == GGML_TYPE_F32 &&
        tiling.rt == 1 &&
        op->src[0]->ne[0] > 0 && op->src[0]->ne[0] % 256 == 0 &&
        op->src[0]->ne[1] >= 64 &&
        ggml_metal_op_mul_mat_q6_K_mma_k128_aligned(op)) {
        const int     nt_k128   = op->src[1]->ne[1] <= 5 ? 1 : 2;
        const int64_t n_half    = op->src[0]->ne[0] / 128;
        const int     nsg_k128  = ggml_metal_halve_to_limit(16, n_half);
        const size_t  smem_k128 = ggml_metal_mul_mv_mma_smem(nsg_k128, nt_k128, 1, false);
        if (smem_k128 <= props_dev->max_theadgroup_memory_size) {
            auto p_k128 = ggml_metal_library_get_pipeline_mul_mv_mma_q6_K_k128(lib, op, nsg_k128, nt_k128, add);
            if (p_k128.pipeline != nullptr &&
                ggml_metal_pipeline_thread_execution_width(p_k128) == 32 &&
                ggml_metal_pipeline_max_theads_per_threadgroup(p_k128) >= nsg_k128 * 32 &&
                p_k128.smem <= props_dev->max_theadgroup_memory_size) {
                return p_k128;
            }
        }
    }

    // ordinary Q8_0 (rt == 1) tiling overrides:
    // - short-K mid-M (e.g. 512x2048): override both nsg and nt = 1 to raise GPU occupancy
    // - mid-K wide-M (e.g. 2048x8192, 2048x12288): use nt = 1, nsg = 16 (2x-unrolled strided-K)
    //   so all 16 simdgroups read contiguous 544 B slices per active row in lockstep
    // - long-K mid-M (e.g. 4096x2048): use 2D strided-K x row-split (nt=2, ks=8, rs=4, nsg=32, 64 rows/TG)
    //   for balanced waves and L1 src1 reuse
    // - other long-K wide-M: widen nt to 4 (8 KiB smem) to halve src1 reads
    if (op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32 && tiling.rt == 1 &&
        ggml_metal_op_mul_mat_q8_0_mma_aligned(op)) {
        const int64_t ne00    = op->src[0]->ne[0];
        const int64_t ne01    = op->src[0]->ne[1];
        const int64_t k_step  = ggml_metal_mul_mv_mma_k_step(GGML_TYPE_Q8_0, 1);
        const int64_t n_steps = (k_step > 0 && ne00 % k_step == 0) ? ne00 / k_step : 0;

        if (ne00 >= 4096 && ne01 == 2048 && n_steps >= 128) {
            constexpr int nsg_2d = 32;
            constexpr int nt_2d  = 2;
            constexpr int ks_2d  = 8;
            const size_t smem_2d = (size_t) nsg_2d * nt_2d * 64 * sizeof(float);
            if (smem_2d <= props_dev->max_theadgroup_memory_size) {
                auto p_2d = ggml_metal_library_get_pipeline_mul_mv_mma_2d(lib, op, nsg_2d, nt_2d, ks_2d, add);
                if (p_2d.pipeline != nullptr &&
                    ggml_metal_pipeline_thread_execution_width(p_2d) == 32 &&
                    ggml_metal_pipeline_max_theads_per_threadgroup(p_2d) >= nsg_2d * 32 &&
                    p_2d.smem <= props_dev->max_theadgroup_memory_size) {
                    return p_2d;
                }
            }
        }

        ggml_metal_mma_tiling custom = tiling;
        bool use_custom = false;

        if (ne01 >= 1024 && ne01 <= 2048 && n_steps >= 8 && n_steps <= 16) {
            custom.nsg = ggml_metal_halve_to_limit(GGML_METAL_MMA_NSG_MID_ROWS, n_steps);
            custom.nt  = 1;
            use_custom = (custom.nsg != tiling.nsg || custom.nt != tiling.nt);
        } else if (ne01 >= 4096 && n_steps > 16 && n_steps <= 64) {
            custom.nsg = ggml_metal_halve_to_limit(GGML_METAL_MMA_NSG_MID_ROWS, n_steps);
            custom.nt  = 1;
            use_custom = (custom.nsg != tiling.nsg || custom.nt != tiling.nt);
        } else if (tiling.nsg == 8 && ne01 >= 2048 && n_steps >= 96 && tiling.nt < GGML_METAL_MMA_NT_MAX) {
            custom.nt  = GGML_METAL_MMA_NT_MAX;
            use_custom = true;
        }

        if (use_custom) {
            const size_t custom_smem = ggml_metal_mul_mv_mma_smem(custom.nsg, custom.nt, custom.rt, false);
            if (custom_smem <= props_dev->max_theadgroup_memory_size) {
                auto custom_pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, custom.nsg, custom.nt, custom.rt, add);
                if (custom_pipeline.pipeline != nullptr &&
                    ggml_metal_pipeline_thread_execution_width(custom_pipeline) == 32 &&
                    ggml_metal_pipeline_max_theads_per_threadgroup(custom_pipeline) >= custom.nsg*32 &&
                    custom_pipeline.smem <= props_dev->max_theadgroup_memory_size) {
                    return custom_pipeline;
                }
            }
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    while (pipeline.pipeline != nullptr && tiling.nsg > 1 &&
           (ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < tiling.nsg*32 ||
            pipeline.smem > props_dev->max_theadgroup_memory_size)) {
        tiling.nsg /= 2;
        pipeline = ggml_metal_library_get_pipeline_mul_mv_mma(lib, op, tiling.nsg, tiling.nt, tiling.rt, add);
    }

    return pipeline;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma(ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nt, int rt, bool add) {
    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    const int       ne12  = op->src[1]->ne[2];
    const int       r2    = ne12 / op->src[0]->ne[2];
    const int       r3    = op->src[1]->ne[3] / op->src[0]->ne[3];

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    // the specialized kernels unroll over a compile-time row length
    const int ne00 = ggml_metal_mul_mv_mma_kind(tsrc0, rt) != GGML_METAL_MMA_KIND_GEN ? op->src[0]->ne[0] : 0;

    const bool can_hot = nt >= 0 && nt <= UINT16_MAX && rt >= 0 && rt <= UINT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA |
        ((uint64_t) (uint8_t) tsrc0 << 8) |
        ((uint64_t) (uint8_t) tsrc1 << 16) |
        ((uint64_t) (add ? 1 : 0)   << 24) |
        ((uint64_t) (uint32_t) ne00 << 32),
        (uint64_t) (uint32_t) nsg |
        ((uint64_t) (uint16_t) nt << 32) |
        ((uint64_t) (uint16_t) rt << 48),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ggml_metal_library_get_device(lib));
    const size_t smem = ggml_metal_mul_mv_mma_smem(nsg, nt, rt, tsrc0 == GGML_TYPE_F8_E4M3);
    const int    nr0  = GGML_METAL_MMA_TILE*nt;
    const int    nr1  = GGML_METAL_MMA_TILE*rt;

    auto compile_variant = [&](const char * base) -> ggml_metal_pipeline_with_params {
        char name[256];
        snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d_add=%d", base, nsg, ne12, r2, r3, ne00, add);

        ggml_metal_pipeline_with_params p = ggml_metal_library_get_pipeline(lib, name);
        if (!p.pipeline) {
            ggml_metal_cv_t cv = ggml_metal_cv_init();

            ggml_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);
            ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV_MMA + 0);
            ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
            ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
            ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
            ggml_metal_cv_set_bool (cv, add,            FC_MUL_MV_MMA + 5);

            p = ggml_metal_library_compile_pipeline(lib, base, name, cv);

            ggml_metal_cv_free(cv);
        }

        p.nsg  = nsg;
        p.smem = smem;
        p.nr0  = nr0;
        p.nr1  = nr1;
        return p;
    };

    res = {};

    // Treat the 2x-unrolled Q8_0 nt1_rt1 kernel as an optional specialization:
    // if compilation fails or runtime TEW/max_threads/smem validation fails, fall back
    // to the standard kernel_mul_mv_mma_q8_0_f32_nt1_rt1 pipeline.
    if (tsrc0 == GGML_TYPE_Q8_0 && tsrc1 == GGML_TYPE_F32 && nt == 1 && rt == 1 && nsg == 16 &&
        smem <= props_dev->max_theadgroup_memory_size &&
        ggml_metal_op_mul_mat_q8_0_mma_aligned(op)) {
        auto p_u2 = compile_variant("kernel_mul_mv_mma_q8_0_f32_nt1_rt1_u2");
        if (p_u2.pipeline != nullptr &&
            ggml_metal_pipeline_thread_execution_width(p_u2) == 32 &&
            ggml_metal_pipeline_max_theads_per_threadgroup(p_u2) >= nsg * 32 &&
            p_u2.smem <= props_dev->max_theadgroup_memory_size) {
            res = p_u2;
        }
    }

    if (!res.pipeline) {
        char base[256];
        snprintf(base, sizeof(base), "kernel_mul_mv_mma_%s_%s_nt%d_rt%d", ggml_type_name(tsrc0), ggml_type_name(tsrc1), nt, rt);
        res = compile_variant(base);
    }

    if (can_hot && res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

static ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_scale_silu(
        ggml_metal_library_t lib, const ggml_tensor * op, int nsg, int nt, bool write_scale) {
    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    const int       ne00  = (int) op->src[0]->ne[0];
    const int       ne12  = (int) op->src[1]->ne[2];
    const int       r2    = ne12 / (int) op->src[0]->ne[2];
    const int       r3    = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(tsrc0 == GGML_TYPE_Q8_0 && tsrc1 == GGML_TYPE_F32);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const bool can_hot = nt >= 0 && nt <= UINT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA_SCALE_SILU |
        ((uint64_t) (write_scale ? 1 : 0) << 8) |
        ((uint64_t) (uint32_t) ne00 << 32),
        (uint64_t) (uint32_t) nsg |
        ((uint64_t) (uint16_t) nt << 32),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mv_mma_q8_0_f32_scale_silu_nt%d_rt1", nt);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d_ws=%d",
             base, nsg, ne12, r2, r3, ne00, write_scale ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        ggml_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);
        ggml_metal_cv_set_bool (cv, write_scale,    FC_MUL_MV_MMA + 6);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = ggml_metal_mul_mv_mma_smem(nsg, nt, 1, false);
    res.nr0  = GGML_METAL_MMA_TILE * nt;
    res.nr1  = GGML_METAL_MMA_TILE;

    if (can_hot) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_scale_silu_auto(
        ggml_metal_library_t lib, const ggml_tensor * op, bool write_scale) {
    ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op);
    GGML_ASSERT(tiling.rt == 1);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_scale_silu(lib, op, tiling.nsg, tiling.nt, write_scale);
    while (pipeline.pipeline && tiling.nsg > 1 && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < tiling.nsg * 32) {
        tiling.nsg /= 2;
        pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_scale_silu(lib, op, tiling.nsg, tiling.nt, write_scale);
    }

    return pipeline;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_scale_silu_ck(
        ggml_metal_library_t lib, const ggml_tensor * op, int nsg, bool write_scale) {
    const int  ne00         = (int) op->src[0]->ne[0];
    const int  ne12         = (int) op->src[1]->ne[2];
    const int  ne13         = (int) op->src[1]->ne[3];
    const int  r2           = ne12 / (int) op->src[0]->ne[2];
    const int  r3           = ne13 / (int) op->src[0]->ne[3];
    const bool single_batch = (ne12 == 1 && ne13 == 1);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const bool can_hot = nsg > 0 && nsg <= INT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA_SCALE_SILU_CK |
        ((uint64_t) (write_scale ? 1 : 0)  << 8) |
        ((uint64_t) (single_batch ? 1 : 0) << 9) |
        ((uint64_t) (uint32_t) ne00 << 32),
        (uint64_t) (uint32_t) nsg,
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * base = "kernel_mul_mv_mma_q8_0_f32_scale_silu_ck_nt1_rt1";
    char name[256];
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d_ws=%d_sb=%d",
             base, nsg, ne12, r2, r3, ne00, write_scale ? 1 : 0, single_batch ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        ggml_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);
        ggml_metal_cv_set_bool (cv, write_scale,    FC_MUL_MV_MMA + 6);
        ggml_metal_cv_set_bool (cv, single_batch,   FC_MUL_MV_MMA + 7);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = ggml_metal_mul_mv_mma_smem(nsg, 1, 1, false);
    res.nr0  = GGML_METAL_MMA_TILE;
    res.nr1  = GGML_METAL_MMA_TILE;

    if (can_hot) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

bool ggml_metal_mul_mat_mma_is_nsg1_nt4_rt1(const struct ggml_tensor * op) {
    const ggml_metal_mma_tiling tiling = ggml_metal_op_mul_mat_mma_tiling(op);
    return tiling.nsg == 1 && tiling.nt == 4 && tiling.rt == 1;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_hc_pre(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne00 = (int) op->src[0]->ne[0];

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1);
    GGML_ASSERT(op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1);

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA_HC_PRE |
        ((uint64_t) (uint32_t) ne00 << 32),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, 256, "kernel_mul_mv_mma_q8_0_f32_hc_pre_nt4_rt1");
    snprintf(name, 256, "%s_ne00=%d", base, ne00);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, ne00, FC_MUL_MV_MMA + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = 1;
    res.smem = 0;
    res.nr0  = GGML_METAL_MMA_TILE;
    res.nr1  = GGML_METAL_MMA_TILE;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_hc_pre_hk(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne00 = (int) op->src[0]->ne[0];

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1);
    GGML_ASSERT(op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1);
    GGML_ASSERT(ne00 >= 128 && ne00 % 32 == 0);

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA_HC_PRE_HK |
        ((uint64_t) (uint32_t) ne00 << 32),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, 256, "kernel_mul_mv_mma_q8_0_f32_hc_pre_hk_nt2_k4");
    snprintf(name, 256, "%s_ne00=%d", base, ne00);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, ne00, FC_MUL_MV_MMA + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = 8;
    res.smem = 4 * 4 * 64 * sizeof(float);
    res.nr0  = GGML_METAL_MMA_TILE;
    res.nr1  = GGML_METAL_MMA_TILE;

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

// matrix loads require 16-byte aligned addresses for float and 8-byte aligned addresses for half and bfloat
// ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
static bool ggml_metal_mul_mm_is_aligned(const ggml_tensor * t) {
    size_t align = 1;

    switch (t->type) {
        case GGML_TYPE_F32:  align = 16; break;
        case GGML_TYPE_F16:  align = 8;  break;
        case GGML_TYPE_BF16: align = 8;  break;
        default: break;
    }

    if ((uintptr_t) t->data % align != 0) {
        return false;
    }

    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] > 1 && t->nb[i] % align != 0) {
            return false;
        }
    }

    return true;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm(ggml_metal_library_t lib, const ggml_tensor * op, bool split_k, bool small_n) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0 ||
        !ggml_metal_mul_mm_is_aligned(op->src[0]) ||
        !ggml_metal_mul_mm_is_aligned(op->src[1]);

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ggml_metal_library_get_device(lib));

    const bool has_tensor = props_dev->has_tensor;

    const bool prec_bf16 = props_dev->has_bfloat &&
        ggml_prec_get_src(op, 1) == GGML_PREC_BF16 && tsrc1 == GGML_TYPE_F32 &&
        (has_tensor ? tsrc0 == GGML_TYPE_F32 : tsrc0 != GGML_TYPE_BF16);

    const bool prec_f32 = ggml_prec_get_src(op, 1) == GGML_PREC_F32 && tsrc1 == GGML_TYPE_F32;

    const bool use_tensor = has_tensor && !prec_f32;

    // src0 in the operand type can wrap device memory directly, which requires aligned rows
    const bool direct = use_tensor &&
        (tsrc0 == GGML_TYPE_F16 || (tsrc0 == GGML_TYPE_BF16 && props_dev->has_bfloat)) &&
        (op->src[0]->nb[1] % 16 == 0) && ((uintptr_t) op->src[0]->data % 16 == 0);

    constexpr int NK_TENSOR = 64;
    const int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;
    const int NRB = (use_tensor && small_n) ? 64 : (SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X);

    const bool bc_out = use_tensor
        ? (op->ne[0] % NRA != 0 || op->ne[1] % NRB != 0)
        : (op->ne[0] % 64  != 0 || op->ne[1] % 32  != 0);

    GGML_ASSERT(op->src[1]->ne[2] <= INT16_MAX && op->src[1]->ne[3] <= INT16_MAX);
    const int16_t ne12 = (int16_t) op->src[1]->ne[2];
    const int16_t ne13 = (int16_t) op->src[1]->ne[3];
    const int16_t r2   = (int16_t) (ne12 / op->src[0]->ne[2]);
    const int16_t r3   = (int16_t) (ne13 / op->src[0]->ne[3]);

    const char * infix    = direct ? "_tensor_direct" : (use_tensor ? "_tensor" : "");
    const char * tile_tag = (use_tensor && small_n) ? "_64x64" : "";
    const char * suffix   = prec_f32 ? "_prec_f32" : (prec_bf16 ? "_prec_bf16" : "");
    snprintf(base, 256, "kernel_mul_mm%s%s_%s_%s%s", infix, tile_tag, ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    if (use_tensor) {
        snprintf(name, 256, "%s_bci=%d_bco=%d_ne12=%d_ne13=%d_r2=%d_r3=%d_sk=%d",
                 base, bc_inp, bc_out, ne12, ne13, r2, r3, split_k);
    } else {
        snprintf(name, 256, "%s_bci=%d_bco=%d_ne12=%d_ne13=%d_r2=%d_r3=%d",
                 base, bc_inp, bc_out, ne12, ne13, r2, r3);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);
        ggml_metal_cv_set_bool(cv, bc_out, FC_MUL_MM + 1);
        ggml_metal_cv_set_int16(cv, ne12,  FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, ne13,  FC_MUL_MM + 3);
        ggml_metal_cv_set_int16(cv, r2,    FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, r3,    FC_MUL_MM + 5);
        if (use_tensor) {
            ggml_metal_cv_set_bool(cv, split_k, FC_MUL_MM + 6);
        }

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    if (use_tensor) {
        res.nr0 = NRA;
        res.nr1 = NRB;

        const size_t smem_a = (size_t) NRA * NK_TENSOR * sizeof(ggml_fp16_t);
        res.smem = direct ? 0 : smem_a;

        if (tsrc0 == GGML_TYPE_F8_E4M3) {
            res.smem += 256*sizeof(uint16_t);
        }
    } else {
        res.nr0 = 64;
        res.nr1 = 32;

        res.smem = prec_f32 ? 12288 : (bc_out ? 8192 : (4096 + 2048));

        if (tsrc0 == GGML_TYPE_F8_E4M3 && !prec_f32) {
            res.smem += 256*sizeof(uint16_t);
        }
    }

    res.nsg = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_reduce(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_mul_mm_reduce");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_reduce", "kernel_mul_mm_reduce", nullptr);
    }
    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_tiny_m(ggml_metal_library_t lib, const ggml_tensor * op, int nsg) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    const int m = (int) op->src[0]->ne[1];

    GGML_ASSERT(m >= 1 && m <= 4);
    GGML_ASSERT(op->src[1]->ne[2] <= INT16_MAX && op->src[1]->ne[3] <= INT16_MAX);
    const int16_t ne12 = (int16_t) op->src[1]->ne[2];
    const int16_t r2   = (int16_t) (ne12 / op->src[0]->ne[2]);
    const int16_t r3   = (int16_t) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    const bool bc_inp = !ggml_metal_mul_mm_is_aligned(op->src[0]) ||
        !ggml_metal_mul_mm_is_aligned(op->src[1]);

    snprintf(base, 256, "kernel_mul_mm_tiny_m_%s_%s_m%d", ggml_type_name(tsrc0), ggml_type_name(tsrc1), m);
    snprintf(name, 256, "%s_bci=%d_ne12=%d_r2=%d_r3=%d_nsg=%d", base, bc_inp, ne12, r2, r3, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool (cv, bc_inp,        FC_MUL_MM + 0);
        ggml_metal_cv_set_int16(cv, ne12,          FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, r2,            FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, r3,            FC_MUL_MM + 5);
        ggml_metal_cv_set_int16(cv, (int16_t) nsg, FC_MUL_MM + 8);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nsg  = nsg;
    res.smem = 0;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_mt(ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne00 = (int) op->src[0]->ne[0];
    const int ne11 = (int) op->src[1]->ne[1];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    const int nb  = ne00 / 32;
    const int nsg = std::min(8, std::max(1, nb / 8));
    const int nr0 = 2;

    const bool can_hot = ne11 >= 0 && ne11 <= INT16_MAX &&
                         ne12 >= 0 && ne12 <= INT16_MAX &&
                         r2   >= 0 && r2   <= INT16_MAX &&
                         r3   >= 0 && r3   <= INT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_MT |
        ((uint64_t) (uint8_t) nsg << 8) |
        ((uint64_t) (uint32_t) ne11 << 32),
        (uint64_t) (uint16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, 256, "kernel_mul_mv_q8_0_f32_mt%d", ne11);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, ne12, r2, r3);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = ne11;
    res.nsg  = nsg;
    res.smem = 32*sizeof(float)*nr0*ne11;

    if (can_hot) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_ck4(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne11 = (int) op->src[1]->ne[1];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne11 >= 1 && ne11 <= 5);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const int nsg = 8;
    const int nr0 = 1;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_CK4 |
        ((uint64_t) (uint8_t) nsg << 8) |
        ((uint64_t) (uint32_t) ne11 << 32),
        (uint64_t) (uint16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, sizeof(base), "kernel_mul_mv_q8_0_f32_ck4_nr1_t%d", ne11);
    snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, ne12, r2, r3);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = ne11;
    res.nsg  = nsg;
    res.smem = (size_t) nsg * (size_t) ne11 * sizeof(float);

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_ck4_gdn_ba(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne11 = (int) op->src[1]->ne[1];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne11 >= 1 && ne11 <= 5);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const int nsg = 8;
    const int nr0 = 1;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_CK4_GDN_BA |
        ((uint64_t) (uint8_t) nsg << 8) |
        ((uint64_t) (uint32_t) ne11 << 32),
        (uint64_t) (uint16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, sizeof(base), "kernel_mul_mv_q8_0_f32_ck4_gdn_ba_t%d", ne11);
    snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, ne12, r2, r3);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = ne11;
    res.nsg  = nsg;
    res.smem = (size_t) nsg * (size_t) ne11 * sizeof(float);

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_mma_gdn_ba(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne00 = (int) op->src[0]->ne[0];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const int nsg = 16;
    const int nr0 = GGML_METAL_MMA_TILE;
    const int nr1 = GGML_METAL_MMA_TILE;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_MMA_GDN_BA |
        ((uint64_t) (uint8_t) nsg << 8) |
        ((uint64_t) (uint32_t) ne00 << 32),
        (uint64_t) (uint16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * base = "kernel_mul_mv_mma_q8_0_f32_nt1_u2_gdn_ba";
    char name[256];
    snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d", base, nsg, ne12, r2, r3, ne00);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        ggml_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = (size_t) nsg * 64 * sizeof(float);

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_mt_scale_silu(
        ggml_metal_library_t lib, const ggml_tensor * op, bool write_scale) {
    const int ne00 = (int) op->src[0]->ne[0];
    const int ne11 = (int) op->src[1]->ne[1];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    const int nb  = ne00 / 32;
    const int nsg = std::min(8, std::max(1, nb / 8));
    const int nr0 = 2;

    const bool can_hot = ne11 >= 0 && ne11 <= INT16_MAX &&
                         ne12 >= 0 && ne12 <= INT16_MAX &&
                         r2   >= 0 && r2   <= INT16_MAX &&
                         r3   >= 0 && r3   <= INT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_MT_SCALE_SILU |
        ((uint64_t) (uint8_t) nsg << 8) |
        ((uint64_t) (write_scale ? 1 : 0) << 16) |
        ((uint64_t) (uint32_t) ne11 << 32),
        (uint64_t) (uint16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, 256, "kernel_mul_mv_q8_0_f32_mt%d_scale_silu", ne11);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ws=%d",
             base, nsg, ne12, r2, r3, write_scale ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, write_scale,    FC_MUL_MV + 6);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = ne11;
    res.nsg  = nsg;
    res.smem = 32 * sizeof(float) * nr0 * ne11;

    if (can_hot) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_nq32_ck_scale_silu(
        ggml_metal_library_t lib, const ggml_tensor * op, bool write_scale) {
    const int ne11 = (int) op->src[1]->ne[1];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne11 == 1 || ne11 == 2);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const int nsg = 4;
    const int nr0 = 1;

    const bool can_hot = ne12 >= 0 && ne12 <= INT16_MAX &&
                         r2   >= 0 && r2   <= INT16_MAX &&
                         r3   >= 0 && r3   <= INT16_MAX;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_NQ32_CK_SCALE_SILU |
        ((uint64_t) (uint8_t) nsg << 8) |
        ((uint64_t) (write_scale ? 1 : 0) << 16) |
        ((uint64_t) (uint32_t) ne11 << 32),
        (uint64_t) (uint16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (can_hot && ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, 256, "kernel_mul_mv_q8_0_f32_nq32_ck_nr1_t%d_scale_silu", ne11);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ws=%d",
             base, nsg, ne12, r2, r3, write_scale ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, write_scale,    FC_MUL_MV + 6);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = ne11;
    res.nsg  = nsg;
    res.smem = 32 * sizeof(float) * nr0 * ne11;

    if (can_hot) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_scale_silu(
        ggml_metal_library_t lib, const ggml_tensor * op, bool write_scale) {
    GGML_TENSOR_LOCALS(int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(int32_t, ne1, op->src[1], ne);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);

    const int16_t r2 = (int16_t) (ne12 / ne02);
    const int16_t r3 = (int16_t) (ne13 / ne03);

    const int nb = ne00 / 32;
    const bool is_sgr = (nb <= 16 || ne01 >= 512);

    int    nsg  = 0;
    int    nr0  = 0;
    size_t smem = 0;

    if (is_sgr) {
        nsg  = ne01 >= 1024 ? 2 : 1;
        nr0  = 4 * nsg;
        smem = 0;
    } else {
        const int max_nsg = std::max(1, nb / 8);
        nsg  = (ne01 <= 384 && max_nsg >= 8) ? 8 : std::min(N_SG_Q8_0, max_nsg);
        nr0  = N_R0_Q8_0;
        smem = nsg > 1 ? 32 * sizeof(float) * nr0 : 0;
    }

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_SCALE_SILU |
        ((uint64_t) (is_sgr ? 1 : 0)      << 8)  |
        ((uint64_t) (write_scale ? 1 : 0) << 16) |
        ((uint64_t) (uint8_t) nsg         << 24) |
        ((uint64_t) (uint8_t) nr0         << 32),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, 256, "kernel_mul_mv_q8_0_f32%s_scale_silu", is_sgr ? "_sgr" : "");
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ws=%d",
             base, nsg, ne12, r2, r3, write_scale ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, r2,             FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, r3,             FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, write_scale,    FC_MUL_MV + 6);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = 1;
    res.nsg  = nsg;
    res.smem = smem;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_sgr_hc_pre(
        ggml_metal_library_t lib, const ggml_tensor * op, int32_t n_embd) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1);
    GGML_ASSERT(op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1);

    const int nsg = n_embd >= 256 ? 2 : 1;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_SGR_HC_PRE |
        ((uint64_t) (uint8_t) nsg << 8),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];
    snprintf(base, 256, "kernel_mul_mv_q8_0_f32_sgr_hc_pre");
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg, FC_MUL_MV + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nsg;
    res.nr1  = 1;
    res.nsg  = nsg;
    res.smem = 0;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_q8_0_hc_pre_splith(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->ne[0] == 256);
    GGML_ASSERT(op->src[0]->ne[2] == 1 && op->src[0]->ne[3] == 1);
    GGML_ASSERT(op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1);

    const int ne11 = (int) op->src[1]->ne[1];
    GGML_ASSERT(ne11 >= 2 && ne11 <= 4);

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_Q8_0_HC_PRE_SPLITH |
        ((uint64_t) (uint8_t) ne11 << 8),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char name[256];
    snprintf(name, 256, "kernel_mul_mv_q8_0_f32_hc_pre_splith_t%d", ne11);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.nr0  = 2;
    res.nr1  = ne11;
    res.nsg  = 4;
    res.smem = (size_t) (2 * ne11 * 4) * sizeof(float);

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_f32_router_simd(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int  ne00         = (int) op->src[0]->ne[0];
    const int  ne11         = (int) op->src[1]->ne[1];
    const int  ne12         = (int) op->src[1]->ne[2];
    const int  ne13         = (int) op->src[1]->ne[3];
    const int  r2           = ne12 / (int) op->src[0]->ne[2];
    const int  r3           = ne13 / (int) op->src[0]->ne[3];
    const bool single_batch = (ne12 == 1 && ne13 == 1);

    char base[256];
    char name[256];

    int  nsg        = 2;
    int  nr1        = ne11;
    bool set_fc_nsg = false;

    if (ne00 == 2048 && ne11 == 1) {
        nsg = 4;
        nr1 = 1;
        snprintf(base, sizeof(base), "kernel_mul_mv_f32_f32_ks_2048_gy_nsg4");
        snprintf(name, sizeof(name), "%s_ne12=%d_r2=%d_r3=%d_sb=%d", base, ne12, r2, r3, single_batch ? 1 : 0);
    } else if (ne00 == 2048 && ne11 == 4) {
        nsg = 8;
        nr1 = 4;
        snprintf(base, sizeof(base), "kernel_mul_mv_f32_f32_ks_2048_r1_nsg8_t4");
        snprintf(name, sizeof(name), "%s_ne12=%d_r2=%d_r3=%d_sb=%d", base, ne12, r2, r3, single_batch ? 1 : 0);
    } else if (ne00 == 2048 && ne11 == 5) {
        nsg = 4;
        nr1 = 5;
        snprintf(base, sizeof(base), "kernel_mul_mv_f32_f32_ks_2048_r1_nsg4_t5");
        snprintf(name, sizeof(name), "%s_ne12=%d_r2=%d_r3=%d_sb=%d", base, ne12, r2, r3, single_batch ? 1 : 0);
    } else {
        nsg = 2;
        nr1 = ne11;
        set_fc_nsg = true;
        snprintf(base, sizeof(base), "kernel_mul_mv_f32_f32_ks_sk_u2_t%d", ne11);
        snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_sb=%d", base, nsg, ne12, r2, r3, single_batch ? 1 : 0);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        if (set_fc_nsg) {
            ggml_metal_cv_set_int16(cv, (int16_t) nsg, FC_MUL_MV + 0);
        }
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, single_batch,   FC_MUL_MV + 7);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = 1;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = GGML_PAD((size_t) nr1 * (size_t) nsg * sizeof(float), 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_f32_dot1(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int  ne12         = (int) op->src[1]->ne[2];
    const int  ne13         = (int) op->src[1]->ne[3];
    const int  r2           = ne12 / (int) op->src[0]->ne[2];
    const int  r3           = ne13 / (int) op->src[0]->ne[3];
    const bool single_batch = (ne12 == 1 && ne13 == 1);

    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_F32_DOT1 |
        ((uint64_t) (single_batch ? 1 : 0) << 8),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * base = "kernel_mul_mv_f32_f32_dot1_nsg4";
    char name[256];
    snprintf(name, sizeof(name), "%s_ne12=%d_r2=%d_r3=%d_sb=%d",
            base, ne12, r2, r3, single_batch ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, single_batch,   FC_MUL_MV + 7);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = 1;
    res.nr1  = 1;
    res.nsg  = 4;
    res.smem = GGML_PAD((size_t) res.nsg * sizeof(float), 16);

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_pair_q8_0_sgr(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const int nsg = 1;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_PAIR_Q8_0_SGR |
        ((uint64_t) (uint8_t) nsg << 8),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * base = "kernel_pair_q8_0_f32_sgr";
    char name[256];
    snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d", base, nsg, ne12, r2, r3);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = 4 * nsg;
    res.nr1  = 1;
    res.nsg  = nsg;
    res.smem = 0;

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_pair_q8_0_mma(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const int ne00 = (int) op->src[0]->ne[0];
    const int ne12 = (int) op->src[1]->ne[2];
    const int r2   = ne12 / (int) op->src[0]->ne[2];
    const int r3   = (int) (op->src[1]->ne[3] / op->src[0]->ne[3]);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_Q8_0 && op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(ne12 <= INT16_MAX && r2 <= INT16_MAX && r3 <= INT16_MAX);

    const int nsg = 16;
    const int nt  = 2;
    const int rt  = 1;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_PAIR_Q8_0_MMA |
        ((uint64_t) (uint8_t) nsg << 8) |
        ((uint64_t) (uint32_t) ne00 << 32),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) (int16_t) r2 << 16) |
        ((uint64_t) (uint16_t) (int16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * base = "kernel_pair_mma_q8_0_f32_nt2_rt1_u2";
    char name[256];
    snprintf(name, sizeof(name), "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_ne00=%d", base, nsg, ne12, r2, r3, ne00);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg,  FC_MUL_MV_MMA + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV_MMA + 1);
        ggml_metal_cv_set_int16(cv, (int16_t) r2,   FC_MUL_MV_MMA + 2);
        ggml_metal_cv_set_int16(cv, (int16_t) r3,   FC_MUL_MV_MMA + 3);
        ggml_metal_cv_set_int32(cv, ne00,           FC_MUL_MV_MMA + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = GGML_METAL_MMA_TILE * nt;
    res.nr1  = GGML_METAL_MMA_TILE * rt;
    res.nsg  = nsg;
    res.smem = (size_t) nsg * (size_t) nt * (size_t) rt * 64 * sizeof(float);

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

static bool ggml_metal_mul_mv_t_t_4_aligned(const ggml_tensor * src0, const ggml_tensor * src1) {
    const size_t t0_sz = ggml_type_size(src0->type);
    const size_t t1_sz = ggml_type_size(src1->type);
    const size_t a0    = 4 * t0_sz;
    const size_t a1    = 4 * t1_sz;

    const bool src0_ok =
        src0->data != nullptr &&
        src0->nb[0] == t0_sz &&
        (((uintptr_t) src0->data) % a0) == 0 &&
        (src0->ne[1] <= 1 || (src0->nb[1] % a0) == 0) &&
        (src0->ne[2] <= 1 || (src0->nb[2] % a0) == 0) &&
        (src0->ne[3] <= 1 || (src0->nb[3] % a0) == 0);
    const bool src1_ok =
        src1->data != nullptr &&
        src1->nb[0] == t1_sz &&
        (((uintptr_t) src1->data) % a1) == 0 &&
        (src1->ne[1] <= 1 || (src1->nb[1] % a1) == 0) &&
        (src1->ne[2] <= 1 || (src1->nb[2] % a1) == 0) &&
        (src1->ne[3] <= 1 || (src1->nb[3] % a1) == 0);

    return src0_ok && src1_ok;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup

    size_t smem = 0; // shared memory

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const char * suffix = "";
    uint8_t suffix_id = 0;

    bool split = false;

    // use custom matrix x vector kernel
    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                if (ne00 < 32) {
                    nsg = 1;
                    nr0 = std::min(ne01, 32);
                    nr1 = 32/nr0;
                    suffix = "_short";
                    suffix_id = 1;
                } else {
                    nsg = std::min(4, (ne00 + 127) / 128);
                    nr0 = 2;
                    nr1 = 1;
                    smem = 32*sizeof(float)*nr0;
                    if (ne00 % 4 == 0 && ggml_metal_mul_mv_t_t_4_aligned(op->src[0], op->src[1])) {
                        suffix = "_4";
                        suffix_id = 2;
                    }
                }
            } break;
        case GGML_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case GGML_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
            } break;
        case GGML_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case GGML_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case GGML_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case GGML_TYPE_Q8_0:
            {
                const int nb = ne00 / 32;
                if (nb <= 16 || ne01 >= 512) {
                    // independent simdgroups, each owning 4 rows: zero threadgroup memory and zero barriers
                    suffix = "_sgr";
                    suffix_id = 3;
                    nsg = ne01 >= 1024 ? 2 : 1;
                    nr0 = 4 * nsg;
                    smem = 0;
                } else {
                    // small ne01 with large K: split K across simdgroups to fill all GPU cores
                    const int max_nsg = std::max(1, nb / 8);
                    nsg = (ne01 <= 384 && max_nsg >= 8) ? 8 : std::min(N_SG_Q8_0, max_nsg);
                    nr0 = N_R0_Q8_0;
                    smem = nsg > 1 ? 32*sizeof(float)*nr0 : 0;
                }
            } break;
        case GGML_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
            } break;
        case GGML_TYPE_NVFP4:
            {
                nsg = N_SG_NVFP4;
                nr0 = N_R0_NVFP4;
            } break;
        case GGML_TYPE_F8_E4M3:
            {
                nsg = N_SG_F8_E4M3;
                nr0 = N_R0_F8_E4M3;
                smem = 32*sizeof(float)*nr0 + 256*sizeof(float);
            } break;
        case GGML_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case GGML_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case GGML_TYPE_Q4_K:
            {
                nsg = N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
            } break;
        case GGML_TYPE_Q5_K:
            {
                nsg = N_SG_Q5_K;
                nr0 = N_R0_Q5_K;
            } break;
        case GGML_TYPE_Q6_K:
            {
                nsg = N_SG_Q6_K;
                nr0 = N_R0_Q6_K;
            } break;
        case GGML_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;

                // split the rows across threads when there are fewer than 32 chunks per row
                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_M_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_IQ4_XS:
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_IQ4_XS;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        case GGML_TYPE_TQ1_0:
            {
                nsg = N_SG_TQ1_0;
                nr0 = N_R0_TQ1_0;
            } break;
        default:
            {
                GGML_LOG_ERROR("Asserting on type %d\n", (int) tsrc0);
                GGML_ABORT("not implemented");
            }
    };

    GGML_ASSERT(ne12 <= INT16_MAX && ne13 <= INT16_MAX);
    const int16_t r2 = (int16_t) (ne12 / ne02);
    const int16_t r3 = (int16_t) (ne13 / ne03);

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV |
        ((uint64_t) (uint8_t) tsrc0     << 8)  |
        ((uint64_t) (uint8_t) tsrc1     << 16) |
        ((uint64_t) suffix_id           << 24) |
        ((uint64_t) (split ? 1 : 0)     << 28) |
        ((uint64_t) (uint8_t) nsg       << 32) |
        ((uint64_t) (uint8_t) nr0       << 40) |
        ((uint64_t) (uint8_t) nr1       << 48),
        (uint64_t) (uint16_t) (int16_t) ne12 |
        ((uint64_t) (uint16_t) r2 << 16) |
        ((uint64_t) (uint16_t) r3 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d_ne12=%d_r2=%d_r3=%d_split=%d", base, nsg, ne12, r2, r3, split);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg,            FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) ne12, FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, r2,             FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, r3,             FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, split,          FC_MUL_MV + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_map0(ggml_metal_library_t lib, int ne02, int ne20) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_mul_mm_id_map0_ne20_%d", ne20);
    snprintf(name, 256, "%s_ne02=%d", base, ne02);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int32(cv, ne02, FC_MUL_MM + 7);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    // per expert: atomic count + atomic base offset, plus per-simdgroup prefix sums (up to 32 SGs)
    res.smem = (2*(size_t) ne02 + 64)*sizeof(uint32_t);
    res.smem = GGML_PAD(res.smem, 16);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id_zero(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_mul_mm_id_zero");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_id_zero", "kernel_mul_mm_id_zero", nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm_id(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ggml_metal_library_get_device(lib));

    const bool prec_bf16 = props_dev->has_bfloat &&
        ggml_prec_get_src(op, 1) == GGML_PREC_BF16 && tsrc1 == GGML_TYPE_F32 &&
        tsrc0 != GGML_TYPE_BF16 && tsrc0 != GGML_TYPE_MXFP4 && tsrc0 != GGML_TYPE_NVFP4 && tsrc0 != GGML_TYPE_F8_E4M3;

    const bool prec_f32 = ggml_prec_get_src(op, 1) == GGML_PREC_F32 && tsrc1 == GGML_TYPE_F32;

    const bool use_tensor = props_dev->has_tensor && !prec_f32;

    const int64_t k_align = use_tensor ? 64 : 32;
    const bool bc_inp = op->src[0]->ne[0] % k_align != 0 ||
        !ggml_metal_mul_mm_is_aligned(op->src[0]) ||
        !ggml_metal_mul_mm_is_aligned(op->src[1]);

    const char * infix = use_tensor ? "_tensor" : "";
    const char * suffix = prec_f32 ? "_prec_f32" : (prec_bf16 ? "_prec_bf16" : "");
    snprintf(base, 256, "kernel_mul_mm_id%s_%s_%s%s", infix, ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_bci=%d", base, bc_inp);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, bc_inp, FC_MUL_MM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    if (use_tensor) {
        // Single-buffered sa only: NR0(64) * NK_PAD(72) * 2 bytes = 9216 (+ 256*2 LUT for f8_e4m3)
        res.smem = 64*72*2 + (tsrc0 == GGML_TYPE_F8_E4M3 ? 256*2 : 0);
    } else {
        res.smem = prec_f32 ? 12288 : 8192;
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_id(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    char base[256];
    char name[256];

    int nsg = 0; // number of simdgroups
    int nr0 = 0; // number of src0 rows per simdgroup
    int nr1 = 1; // number of src1 rows per threadgroup

    size_t smem = 0; // shared memory

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ggml_metal_library_get_device(lib));

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    const int64_t   ne20  = op->src[2]->ne[0];
    const int64_t   ne21  = op->src[2]->ne[1];
    const bool use_grp    = props_dev->has_simdgroup_reduction && ne21 >= 2 && ne20*ne21 <= 512;
    const bool use_nsg4      = ne01 >= 512 && ne01 % 32 == 0 && ne21 >= 2 && ne20*ne21 >= 16;
    const bool use_nsg4_q456 = use_nsg4 && ne21 > 8;

    const char * suffix = "";
    uint8_t suffix_id = 0;

    bool split = false;

        // use custom matrix x vector kernel
    switch (tsrc0) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            {
                nsg = std::min(4, (ne00 + 127) / 128);
                nr0 = 2;
                nr1 = 1;
                smem = 32*sizeof(float)*nr0;
                if (ne00 % 4 == 0 && ggml_metal_mul_mv_t_t_4_aligned(op->src[0], op->src[1])) {
                    suffix = "_4";
                    suffix_id = 1;
                }
            } break;
        case GGML_TYPE_Q1_0:
            {
                nsg = N_SG_Q1_0;
                nr0 = N_R0_Q1_0;
            } break;
        case GGML_TYPE_Q2_0:
            {
                nsg = N_SG_Q2_0;
                nr0 = N_R0_Q2_0;
            } break;
        case GGML_TYPE_Q4_0:
            {
                nsg = N_SG_Q4_0;
                nr0 = N_R0_Q4_0;
            } break;
        case GGML_TYPE_Q4_1:
            {
                nsg = N_SG_Q4_1;
                nr0 = N_R0_Q4_1;
            } break;
        case GGML_TYPE_Q5_0:
            {
                nsg = N_SG_Q5_0;
                nr0 = N_R0_Q5_0;
            } break;
        case GGML_TYPE_Q5_1:
            {
                nsg = N_SG_Q5_1;
                nr0 = N_R0_Q5_1;
            } break;
        case GGML_TYPE_Q8_0:
            {
                nsg = N_SG_Q8_0;
                nr0 = N_R0_Q8_0;
                smem = 32*sizeof(float)*N_R0_Q8_0;
            } break;
        case GGML_TYPE_MXFP4:
            {
                nsg = N_SG_MXFP4;
                nr0 = N_R0_MXFP4;
            } break;
        case GGML_TYPE_NVFP4:
            {
                nsg = N_SG_NVFP4;
                nr0 = N_R0_NVFP4;
            } break;
        case GGML_TYPE_F8_E4M3:
            {
                nsg = N_SG_F8_E4M3;
                nr0 = N_R0_F8_E4M3;
                smem = 32*sizeof(float)*nr0 + 256*sizeof(float);
            } break;
        case GGML_TYPE_Q2_K:
            {
                nsg = N_SG_Q2_K;
                nr0 = N_R0_Q2_K;
            } break;
        case GGML_TYPE_Q3_K:
            {
                nsg = N_SG_Q3_K;
                nr0 = N_R0_Q3_K;
            } break;
        case GGML_TYPE_Q4_K:
            {
                nsg = use_nsg4_q456 ? 4 : N_SG_Q4_K;
                nr0 = N_R0_Q4_K;
                if (ne00 <= N_R0_ID_SHORT_MAX) {
                    suffix = "_r4";
                    suffix_id = 2;
                    nr0 = N_R0_ID_Q4_K;
                }
            } break;
        case GGML_TYPE_Q5_K:
            {
                nsg = use_nsg4_q456 ? 4 : N_SG_Q5_K;
                nr0 = N_R0_ID_Q5_K;
                if (ne00 == 512) {
                    // rows of 2 super-blocks leave half of the lanes idle: two row groups a simdgroup
                    suffix = "_rg2";
                    suffix_id = 3;
                    nr0 *= 2;
                }
            } break;
        case GGML_TYPE_Q6_K:
            {
                nsg = use_nsg4_q456 ? 4 : N_SG_Q6_K;
                nr0 = N_R0_Q6_K;
                if (ne00 <= N_R0_ID_SHORT_MAX) {
                    suffix = "_r4";
                    suffix_id = 2;
                    nr0 = N_R0_ID_Q6_K;
                }
            } break;
        case GGML_TYPE_IQ2_XXS:
            {
                nsg = N_SG_IQ2_XXS;
                nr0 = N_R0_IQ2_XXS;
                smem = 256*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_XS:
            {
                nsg = N_SG_IQ2_XS;
                nr0 = N_R0_IQ2_XS;
                smem = 512*8+128;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_XS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_XXS:
            {
                nsg = N_SG_IQ3_XXS;
                nr0 = N_R0_IQ3_XXS;
                smem = 256*4+128;

                // split the rows across threads when there are fewer than 32 chunks per row
                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_XXS_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ3_S:
            {
                nsg = N_SG_IQ3_S;
                nr0 = N_R0_IQ3_S;
                smem = 512*4;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ3_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ2_S:
            {
                nsg = N_SG_IQ2_S;
                nr0 = N_R0_IQ2_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ2_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_S:
            {
                nsg = N_SG_IQ1_S;
                nr0 = N_R0_IQ1_S;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_S_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ1_M:
            {
                nsg = N_SG_IQ1_M;
                nr0 = N_R0_IQ1_M;

                const int nb32 = ne00/32;
                if (nb32 < 32 && (32 % nb32) == 0) {
                    nr0 = N_R0_IQ1_M_SPLIT;
                    split = true;
                }
            } break;
        case GGML_TYPE_IQ4_NL:
            {
                nsg = N_SG_IQ4_NL;
                nr0 = N_R0_IQ4_NL;
                smem = 32*sizeof(float);
            } break;
        case GGML_TYPE_IQ4_XS:
            {
                nsg = N_SG_IQ4_XS;
                nr0 = N_R0_ID_IQ4_XS;
                smem = 32*sizeof(float);
                if (use_grp) {
                    suffix = "_grp";
                    suffix_id = 4;
                }
            } break;
        case GGML_TYPE_TQ2_0:
            {
                nsg = N_SG_TQ2_0;
                nr0 = N_R0_TQ2_0;
            } break;
        case GGML_TYPE_TQ1_0:
            {
                nsg = N_SG_TQ1_0;
                nr0 = N_R0_TQ1_0;
            } break;
        default:
            {
                GGML_LOG_ERROR("Asserting on type %d\n", (int)op->src[2]->type);
                GGML_ABORT("not implemented");
            }
    };

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_ID |
        ((uint64_t) (uint8_t) tsrc0     << 8)  |
        ((uint64_t) (uint8_t) tsrc1     << 16) |
        ((uint64_t) suffix_id           << 24) |
        ((uint64_t) (split ? 1 : 0)     << 32),
        (uint64_t) (uint16_t) nsg |
        ((uint64_t) (uint16_t) nr0 << 16) |
        ((uint64_t) (uint16_t) nr1 << 32),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    snprintf(base, 256, "kernel_mul_mv_id_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);
    snprintf(name, 256, "%s_nsg=%d_split=%d", base, nsg, split);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_MUL_MV + 0);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 2);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 3);
        ggml_metal_cv_set_int16(cv, 1,   FC_MUL_MV + 4);
        ggml_metal_cv_set_bool (cv, split, FC_MUL_MV + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = nr1;
    res.nsg  = nsg;
    res.smem = smem;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_id_gu(
        ggml_metal_library_t lib, enum ggml_type tsrc0, int ne21) {
    const char * base = nullptr;
    uint8_t variant_id = 0;
    int nsg = 0;
    int nr0 = 0;
    size_t smem = 0;

    switch (tsrc0) {
        case GGML_TYPE_Q4_K:
            if (ne21 >= 8) {
                base = "kernel_mul_mv_id_q4_K_f32_gu_seq_r2";
                variant_id = 2;
                nsg = 2;
                nr0 = 2;
            } else {
                base = "kernel_mul_mv_id_q4_K_f32_gu_r1_f4";
                variant_id = 1;
                nsg = 2;
                nr0 = 1;
            }
            break;
        case GGML_TYPE_Q5_K:
            if (ne21 >= 5) {
                base = "kernel_mul_mv_id_q5_K_f32_gu_r2";
                variant_id = 4;
                nsg = 1;
                nr0 = 2;
            } else {
                base = "kernel_mul_mv_id_q5_K_f32_gu_r1";
                variant_id = 3;
                nsg = 1;
                nr0 = 1;
            }
            break;
        case GGML_TYPE_IQ4_XS:
            base = "kernel_mul_mv_id_iq4_xs_f32_gu_r2_sh";
            variant_id = 5;
            nsg = 2;
            nr0 = 2;
            smem = 32 * sizeof(float);
            break;
        default:
            return ggml_metal_pipeline_with_params {};
    }

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_ID_GU |
        ((uint64_t) (uint8_t) tsrc0 << 8) |
        ((uint64_t) variant_id      << 16),
        (uint64_t) (uint16_t) nsg |
        ((uint64_t) (uint16_t) nr0 << 16),
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char name[256];
    snprintf(name, sizeof(name), "%s_nsg=%d", base, nsg);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, (int16_t) nsg, FC_MUL_MV + 0);
        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    res.nr0  = nr0;
    res.nr1  = 1;
    res.nsg  = nsg;
    res.smem = smem;

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv_id_moe_dn(
        ggml_metal_library_t lib, const ggml_tensor * op) {
    const ggml_type tsrc0 = op->src[0]->type;
    const int64_t   ne00  = op->src[0]->ne[0];
    const int64_t   ne21  = op->src[2]->ne[1];
    const bool      nb2   = (ne00 == 512);

    int nsg     = 0;
    int rpsg    = 0;
    int variant = 0;
    const char * base = nullptr;

    if (tsrc0 == GGML_TYPE_Q6_K) {
        nsg = 2;
        if (ne21 >= 8) {
            variant = 2;
            rpsg    = 2;
            base    = "kernel_mul_mv_id_moe_dn_q6_K_f32_r2";
        } else {
            variant = 1;
            rpsg    = 1;
            base    = "kernel_mul_mv_id_moe_dn_q6_K_f32_r1";
        }
    } else if (tsrc0 == GGML_TYPE_Q5_K) {
        if (ne21 == 1) {
            variant = 1;
            nsg     = 1;
            rpsg    = 2;
            base    = "kernel_mul_mv_id_moe_dn_q5_K_f32_rg2_r1";
        } else {
            variant = 2;
            nsg     = (ne21 >= 8) ? 2 : 1;
            rpsg    = 4;
            base    = "kernel_mul_mv_id_moe_dn_q5_K_f32_rg2_r2";
        }
    } else {
        return { nullptr, 0, 0, 0, 0, false, false };
    }

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_MUL_MV_ID_MOE_DN |
        ((uint64_t) (uint8_t) tsrc0     << 8)  |
        ((uint64_t) (uint8_t) variant   << 16) |
        ((uint64_t) (uint8_t) nsg       << 24) |
        ((uint64_t) (nb2 ? 1ULL : 0ULL) << 32),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char name[256];
    snprintf(name, sizeof(name), "%s_nsg=%d_nb2=%d", base, nsg, nb2 ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, (int16_t) nsg, FC_MUL_MV + 0);
        ggml_metal_cv_set_bool (cv, nb2,           FC_MUL_MV + 8);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = rpsg;
    res.nr1  = 1;
    res.nsg  = nsg;
    res.smem = 0;

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argmax(ggml_metal_library_t lib, const ggml_tensor * op) {
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous_1(op->src[0]));
    GGML_ASSERT(op->src[0]->nb[0] == ggml_type_size(op->src[0]->type));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_argmax_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argmax_part(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_argmax_part_f32");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_argmax_part_f32", "kernel_argmax_part_f32", nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argmax_final(ggml_metal_library_t lib) {
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, "kernel_argmax_final_f32");
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, "kernel_argmax_final_f32", "kernel_argmax_final_f32", nullptr);
    }

    res.smem = 32*(sizeof(float) + sizeof(int32_t));

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argsort(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGSORT);

    char base[256];
    char name[256];

    ggml_sort_order order = (ggml_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_argsort_merge(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGSORT);

    char base[256];
    char name[256];

    ggml_sort_order order = (ggml_sort_order) op->op_params[0];

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_fwht(ggml_metal_library_t lib, int n, ggml_type tsrc) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_fwht_%s_%d", ggml_type_name(tsrc), n);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

// note: reuse the argsort kernel for the bitonic top_k fallback
ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    // note: the top_k kernel is always descending order
    ggml_sort_order order = GGML_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_radix(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_argmax_part(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_%s_%s_argmax_part", ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_argmax_final(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_top_k_%s_%s_argmax_final", ggml_type_name(op->src[0]->type), ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_top_k_merge(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TOP_K);

    char base[256];
    char name[256];

    ggml_sort_order order = GGML_SORT_ORDER_DESC;

    const char * order_str = "undefined";
    switch (order) {
        case GGML_SORT_ORDER_ASC:  order_str = "asc";  break;
        case GGML_SORT_ORDER_DESC: order_str = "desc"; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_argsort_merge_%s_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->type), order_str);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_topk_moe(
        ggml_metal_library_t lib, int32_t n_expert, int32_t top_k, bool with_norm, int32_t gating, bool pbias) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_topk_moe_f32");
    snprintf(name, 256, "%s_n_expert=%d_top_k=%d_with_norm=%d_gating=%d_pbias=%d",
            base, n_expert, top_k, with_norm ? 1 : 0, gating, pbias ? 1 : 0);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool (cv, with_norm, FC_TOPK_MOE + 0);
        ggml_metal_cv_set_int32(cv, n_expert,  FC_TOPK_MOE + 1);
        ggml_metal_cv_set_int32(cv, top_k,     FC_TOPK_MOE + 2);
        ggml_metal_cv_set_int32(cv, gating,    FC_TOPK_MOE + 3);
        ggml_metal_cv_set_bool (cv, pbias,     FC_TOPK_MOE + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_topk_moe_256_8(ggml_metal_library_t lib) {
    const char * name = "kernel_topk_moe_f32_256_8";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    res.smem = 0;

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_moe_reduce(ggml_metal_library_t lib, int32_t n_expert_used) {
    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_moe_reduce_f32");
    snprintf(name, 256, "%s_n_expert_used=%d", base, n_expert_used);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int32(cv, n_expert_used, FC_MOE_REDUCE + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_pad(
        ggml_metal_library_t lib,
        const struct ggml_tensor * op,
        bool    has_mask,
        bool    has_rows,
        int32_t ncpsg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_pad");

    snprintf(name, 256, "%s_mask=%d_rows=%d_ncpsg=%d",
            base,
            has_mask,
            has_rows,
            ncpsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_PAD + 0);
        ggml_metal_cv_set_bool(cv, has_rows,  FC_FLASH_ATTN_EXT_PAD + 1);
        //ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_PAD + 1);
        //ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_PAD + 2);
        //ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_PAD + 3);

        //ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_PAD + 20);
        //ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_PAD + 21);
        //ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_PAD + 22);
        //ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_PAD + 23);
        //ggml_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_PAD + 24);
        ggml_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_PAD + 25);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];

    snprintf(base, 256, "kernel_flash_attn_ext_kv_%s_f16", ggml_type_name(op->src[1]->type));

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, base, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_blk(
        ggml_metal_library_t lib,
        const struct ggml_tensor * op,
        int32_t nqptg,
        int32_t ncpsg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_UNUSED(op);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_%s",
            "flash_attn_ext_blk");

    snprintf(name, 256, "%s_nqptg=%d_ncpsg=%d",
            base,
            nqptg,
            ncpsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        //ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_BLK + 0);
        //ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_BLK + 1);
        //ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_BLK + 2);
        //ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_BLK + 3);

        //ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_BLK + 20);
        //ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_BLK + 21);
        //ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_BLK + 22);
        //ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_BLK + 23);
        ggml_metal_cv_set_int32(cv, nqptg, FC_FLASH_ATTN_EXT_BLK + 24);
        ggml_metal_cv_set_int32(cv, ncpsg, FC_FLASH_ATTN_EXT_BLK + 25);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_tensor(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool has_mask,
        bool has_sinks,
        bool has_bias,
        bool has_scap,
        enum ggml_type kv_type) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = ggml_type_name(kv_type);

    snprintf(base, 256, "kernel_flash_attn_ext_tensor_%s_dk%d_dv%d", type, dk, dv);
    snprintf(name, 256, "%s_mask=%d_sinks=%d_bias=%d_scap=%d", base, has_mask, has_sinks, has_bias, has_scap);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_TENSOR + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_TENSOR + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_TENSOR + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_TENSOR + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_tensor_rows(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool has_sinks,
        bool has_scap,
        enum ggml_type kv_type,
        int32_t qt,
        int32_t nwg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    assert(qt == 8 || qt == 32);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = ggml_type_name(kv_type);

    snprintf(base, 256, "kernel_flash_attn_ext_tensor_rows%s_%s_dk%d_dv%d", qt == 8 ? "_qt8" : "", type, dk, dv);
    snprintf(name, 256, "%s_sinks=%d_scap=%d_nwg=%d", base, has_sinks, has_scap, nwg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool (cv, true,      FC_FLASH_ATTN_EXT_TENSOR + 0);
        ggml_metal_cv_set_bool (cv, has_sinks, FC_FLASH_ATTN_EXT_TENSOR + 1);
        ggml_metal_cv_set_bool (cv, false,     FC_FLASH_ATTN_EXT_TENSOR + 2);
        ggml_metal_cv_set_bool (cv, has_scap,  FC_FLASH_ATTN_EXT_TENSOR + 3);
        ggml_metal_cv_set_int32(cv, nwg,       FC_FLASH_ATTN_EXT_TENSOR + 4);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        int32_t nsg,
        enum ggml_type kv_type,
        int32_t ns10,
        int32_t ns20) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = ggml_type_name(kv_type);

    // do bounds checks for the mask?
    const bool bc_mask = op->src[3] && (op->src[3]->ne[1] % 8 != 0);

    snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d",
            "flash_attn_ext",
            type,
            dk,
            dv);

    snprintf(name, 256, "%s_mask=%d_sinks=%d_bias=%d_scap=%d_kvpad=%d_bcm=%d_ns10=%d_ns20=%d_nsg=%d",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            bc_mask,
            ns10,
            ns20,
            nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT + 3);
        ggml_metal_cv_set_bool(cv, has_kvpad, FC_FLASH_ATTN_EXT + 4);

        ggml_metal_cv_set_bool(cv, bc_mask, FC_FLASH_ATTN_EXT + 10);

        ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT + 20);
        ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT + 21);
        ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT + 22);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_rows(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        enum ggml_type kv_type) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];

    const char * type = ggml_type_name(kv_type);

    snprintf(base, 256, "kernel_flash_attn_ext_rows_%s", type);

    GGML_UNUSED(op);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, base, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(
        ggml_metal_library_t lib,
        const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);
    assert(op->src[3]);

    char name[256];

    snprintf(name, 256, "kernel_flash_attn_ext_vec_idx");

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    GGML_UNUSED(op);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        bool    has_mask,
        bool    has_sinks,
        bool    has_bias,
        bool    has_scap,
        bool    has_kvpad,
        bool    has_sparse,
        bool    has_rows,
        int32_t nqpsg,
        int32_t ne,
        int32_t nsg,
        int32_t nwg,
        enum ggml_type kv_type,
        int32_t ns10,
        int32_t ns20) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    const int32_t dk = (int32_t) op->src[1]->ne[0];
    const int32_t dv = (int32_t) op->src[2]->ne[0];

    const char * type = ggml_type_name(kv_type);

    char qne_suffix[16] = {0};
    if (!(nqpsg == 1 && ne == ggml_metal_tuning::fa_vec_baseline_ne(dk, dv))) {
        snprintf(qne_suffix, sizeof(qne_suffix), "_q%d_ne%d", nqpsg, ne);
    }

    snprintf(base, 256, "kernel_%s_%s_dk%d_dv%d%s",
            "flash_attn_ext_vec",
            type,
            dk,
            dv,
            qne_suffix);

    snprintf(name, 256, "%s_mask=%d_sink=%d_bias=%d_scap=%d_kvpad=%d_sparse=%d_rows=%d_ns10=%d_ns20=%d_nsg=%d_nwg=%d",
            base,
            has_mask,
            has_sinks,
            has_bias,
            has_scap,
            has_kvpad,
            has_sparse,
            has_rows,
            ns10,
            ns20,
            nsg, nwg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, has_mask,  FC_FLASH_ATTN_EXT_VEC + 0);
        ggml_metal_cv_set_bool(cv, has_sinks, FC_FLASH_ATTN_EXT_VEC + 1);
        ggml_metal_cv_set_bool(cv, has_bias,  FC_FLASH_ATTN_EXT_VEC + 2);
        ggml_metal_cv_set_bool(cv, has_scap,  FC_FLASH_ATTN_EXT_VEC + 3);
        ggml_metal_cv_set_bool(cv, has_kvpad,  FC_FLASH_ATTN_EXT_VEC + 4);
        ggml_metal_cv_set_bool(cv, has_sparse, FC_FLASH_ATTN_EXT_VEC + 5);
        ggml_metal_cv_set_bool(cv, has_rows,   FC_FLASH_ATTN_EXT_VEC + 6);

        ggml_metal_cv_set_int32(cv, ns10, FC_FLASH_ATTN_EXT_VEC + 20);
        ggml_metal_cv_set_int32(cv, ns20, FC_FLASH_ATTN_EXT_VEC + 21);
        ggml_metal_cv_set_int32(cv, nsg,  FC_FLASH_ATTN_EXT_VEC + 22);
        ggml_metal_cv_set_int32(cv, nwg,  FC_FLASH_ATTN_EXT_VEC + 23);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(
        ggml_metal_library_t lib,
        const ggml_tensor * op,
        int32_t dv,
        int32_t nwg) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_flash_attn_ext_vec_reduce");
    snprintf(name, 256, "%s_dv=%d_nwg=%d", base, dv, nwg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int32(cv, dv,  FC_FLASH_ATTN_EXT_VEC_REDUCE + 0);
        ggml_metal_cv_set_int32(cv, nwg, FC_FLASH_ATTN_EXT_VEC_REDUCE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;

    GGML_UNUSED(op);
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bin(ggml_metal_library_t lib, const ggml_tensor * op, int32_t n_fuse) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op->op) {
        case GGML_OP_ADD: op_num = 0; break;
        case GGML_OP_SUB: op_num = 1; break;
        case GGML_OP_MUL: op_num = 2; break;
        case GGML_OP_DIV: op_num = 3; break;
        default: GGML_ABORT("fatal error");
    };

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_type tsrc1 = op->src[1]->type;
    const ggml_type tdst  = op->type;

    const bool is_c4 = (op->src[0]->ne[0] % 4 == 0) && (op->src[1]->ne[0] % 4 == 0) &&
        tsrc0 != GGML_TYPE_F8_E4M3 && tsrc0 != GGML_TYPE_BF16;

    const bool is_cb = op->src[0]->ne[0] != op->src[1]->ne[0];
    const bool is_rb = ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && (ggml_nrows(op->src[1]) == 1) && ggml_nelements(op) < 65536;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_BIN |
        ((uint64_t) (uint8_t) tsrc0  << 8)  |
        ((uint64_t) (uint8_t) tsrc1  << 16) |
        ((uint64_t) (uint8_t) tdst   << 24) |
        ((uint64_t) (uint8_t) op_num << 32) |
        ((uint64_t) (is_c4 ? 1 : 0)  << 40) |
        ((uint64_t) (is_rb ? 1 : 0)  << 41) |
        ((uint64_t) (is_cb ? 1 : 0)  << 42),
        (uint64_t) (uint32_t) n_fuse,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * t0_str = ggml_type_name(tsrc0);
    const char * t1_str = ggml_type_name(tsrc1);
    const char * t_str  = ggml_type_name(tdst);

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s%s", t0_str, t1_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_nf=%d_rb=%d_cb=%d", base, op_num, n_fuse, is_rb, is_cb);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        ggml_metal_cv_set_int16(cv, n_fuse, FC_BIN + 1);
        ggml_metal_cv_set_bool (cv, is_rb,  FC_BIN + 2);
        ggml_metal_cv_set_bool (cv, is_cb,  FC_BIN + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_rb;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bin_sigmoid_mul(
        ggml_metal_library_t lib,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    char base[256];
    char name[256];

    const int op_num = 4; // src0 * sigmoid(src1)
    const int n_fuse = 1;

    const ggml_type tsrc0 = src0->type;
    const ggml_type tsrc1 = src1->type;
    const ggml_type tdst  = dst->type;

    const bool is_c4 = (src0->ne[0] % 4 == 0) && (src1->ne[0] % 4 == 0) &&
        (src0->nb[1] % 16 == 0) && (src0->nb[2] % 16 == 0) && (src0->nb[3] % 16 == 0) &&
        (src1->nb[1] % 16 == 0) && (src1->nb[2] % 16 == 0) && (src1->nb[3] % 16 == 0) &&
        (dst->nb[1]  % 16 == 0) && (dst->nb[2]  % 16 == 0) && (dst->nb[3]  % 16 == 0) &&
        (((uintptr_t) src0->data) % 16 == 0) && (((uintptr_t) src1->data) % 16 == 0) && (((uintptr_t) dst->data) % 16 == 0) &&
        tsrc0 == GGML_TYPE_F32 && tsrc1 == GGML_TYPE_F32 && tdst == GGML_TYPE_F32;

    const bool is_cb = src0->ne[0] != src1->ne[0];
    const bool is_rb = ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) && (ggml_nrows(src1) == 1) && ggml_nelements(dst) < 65536;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_BIN |
        ((uint64_t) (uint8_t) tsrc0  << 8)  |
        ((uint64_t) (uint8_t) tsrc1  << 16) |
        ((uint64_t) (uint8_t) tdst   << 24) |
        ((uint64_t) (uint8_t) op_num << 32) |
        ((uint64_t) (is_c4 ? 1 : 0)  << 40) |
        ((uint64_t) (is_rb ? 1 : 0)  << 41) |
        ((uint64_t) (is_cb ? 1 : 0)  << 42),
        (uint64_t) (uint32_t) n_fuse,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * t0_str = ggml_type_name(tsrc0);
    const char * t1_str = ggml_type_name(tsrc1);
    const char * t_str  = ggml_type_name(tdst);

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s%s", t0_str, t1_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s_op=%d_nf=%d_rb=%d_cb=%d", base, op_num, n_fuse, is_rb, is_cb);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        ggml_metal_cv_set_int16(cv, n_fuse, FC_BIN + 1);
        ggml_metal_cv_set_bool (cv, is_rb,  FC_BIN + 2);
        ggml_metal_cv_set_bool (cv, is_cb,  FC_BIN + 3);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.c4  = is_c4;
    res.cnt = is_rb;

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_sigmoid_mul_add_4(ggml_metal_library_t lib) {
    const char * base = "kernel_sigmoid_mul_add_f32_rowgate_4";
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, base, nullptr);
    }
    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_add_softplus_mul(ggml_metal_library_t lib) {
    const char * base = "kernel_add_softplus_mul_f32";
    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, base);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, base, nullptr);
    }
    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_bin_one(ggml_metal_library_t lib, ggml_op op) {
    char base[256];
    char name[256];

    int op_num = -1;

    switch (op) {
        case GGML_OP_ADD: op_num = 0; break;
        case GGML_OP_SUB: op_num = 1; break;
        case GGML_OP_MUL: op_num = 2; break;
        case GGML_OP_DIV: op_num = 3; break;
        default: GGML_ABORT("fatal error");
    };

    snprintf(base, 256, "kernel_bin_fuse_%s_%s_%s", "f32", "f32", "f32");
    snprintf(name, 256, "%s_op=%d_nf=%d", base, op_num, 1);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, op_num, FC_BIN + 0);
        ggml_metal_cv_set_int16(cv, 1,      FC_BIN + 1);
        ggml_metal_cv_set_bool (cv, false,  FC_BIN + 2);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_l2_norm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_L2_NORM);

    char base[256];
    char name[256];

    const bool is_c4 = op->src[0]->ne[0] % 4 == 0;

    const char * t0_str = ggml_type_name(op->src[0]->type);
    const char * t_str  = ggml_type_name(op->type);

    snprintf(base, 256, "kernel_l2_norm_%s_%s%s", t0_str, t_str, is_c4 ? "_4" : "");
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.c4   = is_c4;
    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_group_norm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_GROUP_NORM);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_group_norm_f32");

    const ggml_tensor * src0 = op->src[0];

    const bool flat = src0->nb[1] == src0->ne[0]*src0->nb[0] &&
                      src0->nb[2] == src0->nb[1]*src0->ne[1] &&
                      op->nb[1]   == op->ne[0] *op->nb[0]    &&
                      op->nb[2]   == op->nb[1] *op->ne[1];

    if (flat) {
        snprintf(name, 256, "%s", base);
    } else {
        snprintf(name, 256, "%s_strided", base);
    }

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, flat, FC_GROUP_NORM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm(ggml_metal_library_t lib, const ggml_tensor * op, int n_fuse, ggml_type add_type) {
    assert(op->op == GGML_OP_NORM || op->op == GGML_OP_RMS_NORM);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    const bool is_rms   = op->op == GGML_OP_RMS_NORM;
    const bool is_bf16  = op->src[0]->type == GGML_TYPE_BF16;
    const bool is_c4    = op->ne[0] % 4 == 0;
    const bool add_bf16 = add_type == GGML_TYPE_BF16;

    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_NORM |
        ((uint64_t) (is_rms   ? 1 : 0) << 8)  |
        ((uint64_t) (is_bf16  ? 1 : 0) << 9)  |
        ((uint64_t) (is_c4    ? 1 : 0) << 10) |
        ((uint64_t) (add_bf16 ? 1 : 0) << 11),
        (uint64_t) (uint32_t) n_fuse,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    const char * suffix = is_c4 ? "_4" : "";

    switch (op->op) {
        case GGML_OP_NORM:
            switch (n_fuse) {
                case 1: snprintf(base, 256, "kernel_norm_f32%s", suffix);         break;
                case 2: snprintf(base, 256, "kernel_norm_mul_f32%s", suffix);     break;
                case 3: snprintf(base, 256, "kernel_norm_mul_add_f32%s", suffix); break;
                default: GGML_ABORT("fatal error");
            } break;
        case GGML_OP_RMS_NORM:
            if (is_bf16) {
                switch (n_fuse) {
                    case 1: snprintf(base, 256, "kernel_rms_norm_bf16");                 break;
                    case 2: snprintf(base, 256, "kernel_rms_norm_mul_bf16");             break;
                    case 3: snprintf(base, 256, "kernel_rms_norm_mul_add_bf16_%s",
                            add_bf16 ? "bf16" : "f32");                                  break;
                    default: GGML_ABORT("fatal error");
                }
                break;
            }
            switch (n_fuse) {
                case 1: snprintf(base, 256, "kernel_rms_norm_f32%s", suffix);          break;
                case 2: snprintf(base, 256, "kernel_rms_norm_mul_f32%s", suffix);      break;
                case 3: snprintf(base, 256, "kernel_rms_norm_mul_add_f32%s", suffix);  break;
                case 4: snprintf(base, 256, "kernel_rms_norm_mul_sig_f32%s", suffix);  break;
                case 5: snprintf(base, 256, "kernel_rms_norm_mul_silu_f32%s", suffix); break;
                default: GGML_ABORT("fatal error");
            } break;
        default: GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s", base);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, false, FC_NORM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm_scale(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_NORM || op->op == GGML_OP_RMS_NORM);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    char base[256];
    char name[256];

    const char * suffix = "";
    if (op->ne[0] % 4 == 0) {
        suffix = "_4";
    }

    switch (op->op) {
        case GGML_OP_NORM:     snprintf(base, 256, "kernel_norm_mul_f32%s", suffix);     break;
        case GGML_OP_RMS_NORM: snprintf(base, 256, "kernel_rms_norm_mul_f32%s", suffix); break;
        default: GGML_ABORT("fatal error");
    }

    snprintf(name, 256, "%s_use_scale", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, true, FC_NORM + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_norm_scale_pair(ggml_metal_library_t lib) {
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_NORM_SCALE_PAIR,
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    const char * base = "kernel_rms_norm_scale_pair_f32_4";
    const char * name = base;

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.smem = 0;

    if (res.pipeline) {
        ggml_metal_library_hot_put(lib, hot_key, res);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_rope(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ROPE || op->op == GGML_OP_ROPE_BACK);

    const bool is_back = op->op == GGML_OP_ROPE_BACK;

    const int mode = ((const int32_t *) op->op_params)[2];

    const bool is_neox   = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope  = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    uint8_t mode_kind = 0;
    if (is_neox) {
        mode_kind = 1;
    } else if ((is_mrope || is_imrope) && !is_vision) {
        GGML_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        mode_kind = 2;
    } else if (is_vision) {
        GGML_ASSERT(op->src[1]->ne[0]*4 >= op->src[0]->ne[2]); // need at least 4 pos per token
        mode_kind = 3;
    }

    const ggml_type tsrc0 = op->src[0]->type;
    const ggml_metal_pipeline_hot_key hot_key = {
        (uint64_t) GGML_METAL_HOT_ROPE |
        ((uint64_t) (uint8_t) tsrc0    << 8)  |
        ((uint64_t) mode_kind          << 16) |
        ((uint64_t) (is_imrope ? 1 : 0) << 24) |
        ((uint64_t) (is_back   ? 1 : 0) << 25),
        0,
        0,
    };

    ggml_metal_pipeline_with_params res;
    if (ggml_metal_library_hot_get(lib, hot_key, &res)) {
        return res;
    }

    char base[256];
    char name[256];

    if (mode_kind == 1) {
        snprintf(base, 256, "kernel_rope_neox_%s", ggml_type_name(tsrc0));
    } else if (mode_kind == 2) {
        snprintf(base, 256, "kernel_rope_multi_%s", ggml_type_name(tsrc0));
    } else if (mode_kind == 3) {
        snprintf(base, 256, "kernel_rope_vision_%s", ggml_type_name(tsrc0));
    } else {
        snprintf(base, 256, "kernel_rope_norm_%s", ggml_type_name(tsrc0));
    }

    snprintf(name, 256, "%s_imrope=%d_is_back=%d", base, is_imrope ? 1 : 0, is_back ? 1 : 0);

    res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, is_imrope, FC_ROPE + 0);
        ggml_metal_cv_set_bool(cv, is_back,   FC_ROPE + 1);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    ggml_metal_library_hot_put(lib, hot_key, res);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_im2col(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_IM2COL);

    GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F16 || op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_BF16);

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;
    const int64_t KH = is_2D ? ne01 : 1;
    const int64_t KW = ne00;

    char base[256];
    char name[256];

    if (KH*KW <= 1024) {
        snprintf(base, 256, "kernel_im2col_%s", ggml_type_name(op->type));
    } else {
        snprintf(base, 256, "kernel_im2col_ext_%s", ggml_type_name(op->type));
    }
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_transpose_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_TRANSPOSE_1D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_1d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_col2im_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_COL2IM_1D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_col2im_1d_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_snake(ggml_metal_library_t lib, enum ggml_type type) {
    GGML_ASSERT(type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_snake_%s", ggml_type_name(type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_transpose_2d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_TRANSPOSE_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous(op->src[1]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_transpose_2d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d_mm(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    const bool has_tensor = ggml_metal_device_get_props(ggml_metal_library_get_device(lib))->has_tensor;

    if (has_tensor) {
        // nr0 output positions per threadgroup, nr1 output channels, same tiles as kernel_mul_mm
        snprintf(base, 256, "kernel_conv_2d_mm_tensor_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
        snprintf(name, 256, "%s", base);

        ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
        if (!res.pipeline) {
            res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
        }

        res.nr0  = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;
        res.nr1  = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
        res.nsg  = N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;
        res.smem = res.nr0 * N_MM_NK_TOTAL * sizeof(ggml_fp16_t);

        return res;
    }

    const int nr0 = op->src[0]->ne[3] <= 32 ? 32 : 64;
    const int nr1 = 2048/nr0;

    snprintf(base, 256, "kernel_conv_2d_mm_%s_%s_%dx%d", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), nr0, nr1);
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    res.nr0 = nr0;
    res.nr1 = nr1;
    res.nsg = N_SG_CONV_2D;

    res.smem = nr0*nr1*sizeof(float);

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d_mm_reduce(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_2D);
    GGML_UNUSED(op);

    const char * name = "kernel_conv_2d_mm_reduce";

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_2d_dw(ggml_metal_library_t lib, const ggml_tensor * op, bool tiled) {
    assert(op->op == GGML_OP_CONV_2D_DW);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_2d_dw%s_%s_%s",
             tiled ? "_tiled" : "",
             ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_conv_3d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_CONV_3D);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_conv_3d_%s_%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_upscale(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_UPSCALE);

    char base[256];
    char name[256];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);
    const ggml_scale_mode mode = (ggml_scale_mode) (mode_flags & 0xFF);

    const bool antialias = (mode_flags & GGML_SCALE_FLAG_ANTIALIAS);

    if (mode == GGML_SCALE_MODE_BILINEAR) {
        snprintf(base, 256, "kernel_upscale_bilinear_%s", ggml_type_name(op->src[0]->type));
    } else if (mode == GGML_SCALE_MODE_BICUBIC) {
        snprintf(base, 256, "kernel_upscale_bicubic_%s", ggml_type_name(op->src[0]->type));
    } else {
        snprintf(base, 256, "kernel_upscale_nearest_%s", ggml_type_name(op->src[0]->type));
    }
    snprintf(name, 256, "%s_aa=%d", base, antialias);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, antialias, FC_UPSCALE + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_roll(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ROLL);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_roll_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pad(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_PAD);

    char base[256];
    char name[256];

    const bool circular = ggml_get_op_params_i32(op, 8) != 0;

    snprintf(base, 256, "kernel_pad_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_circular=%d", base, circular);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool(cv, circular, FC_PAD + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_pad_reflect_1d(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_PAD_REFLECT_1D);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_pad_reflect_1d_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_arange(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARANGE);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_arange_%s", ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_timestep_embedding(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_TIMESTEP_EMBEDDING);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_timestep_embedding_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_opt_step_adamw(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_OPT_STEP_ADAMW);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_adamw_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_opt_step_sgd(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_OPT_STEP_SGD);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_opt_step_sgd_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_silu_back(ggml_metal_library_t lib, const ggml_tensor * op) {
    assert(op->op == GGML_OP_SILU_BACK);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_silu_back_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_memset(ggml_metal_library_t lib, const ggml_tensor *  op) {
    GGML_ASSERT(op->type == GGML_TYPE_I64);

    char base[256];
    char name[256];

    snprintf(base, 256, "kernel_memset_%s", ggml_type_name(op->type));
    snprintf(name, 256, "%s", base);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        res = ggml_metal_library_compile_pipeline(lib, base, name, nullptr);
    }

    return res;
}

ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_count_equal(ggml_metal_library_t lib, const ggml_tensor *  op) {
    assert(op->op == GGML_OP_COUNT_EQUAL);

    GGML_TENSOR_LOCALS(int64_t, ne0, op->src[0], ne);

    GGML_ASSERT(op->src[0]->type == op->src[1]->type);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type == GGML_TYPE_I64);

    // note: the kernel only supports i32 output due to metal atomic add only supporting atomic_int
    GGML_ASSERT(ggml_nelements(op->src[0]) < (1LL << 31));

    char base[256];
    char name[256];

    int nsg = 1;
    while (32*nsg < ne00 && nsg < 32) {
        nsg *= 2;
    }

    snprintf(base, 256, "kernel_count_equal_%s", ggml_type_name(op->src[0]->type));
    snprintf(name, 256, "%s_nsg=%d", base, nsg);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_int16(cv, nsg, FC_COUNT_EQUAL + 0);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.smem = 32 * sizeof(int32_t);
    res.nsg  = nsg;

    return res;
}
