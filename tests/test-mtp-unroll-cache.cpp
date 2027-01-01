#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "llama-adapter.h"
#include "llama-batch.h"
#include "llama-context.h"
#include "llama-graph.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-vocab.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static int g_fails = 0;

static void check(bool cond, const char * name, const char * detail = nullptr) {
    if (!cond) {
        if (detail) {
            fprintf(stderr, "[FAIL] %s: %s\n", name, detail);
        } else {
            fprintf(stderr, "[FAIL] %s\n", name);
        }
        g_fails++;
    }
}

static bool env_set(const char * key, const char * val) {
#if defined(_WIN32)
    return _putenv_s(key, val) == 0;
#else
    return setenv(key, val, 1) == 0;
#endif
}

static bool env_unset(const char * key) {
#if defined(_WIN32)
    return _putenv_s(key, "") == 0;
#else
    return unsetenv(key) == 0;
#endif
}

// Synthetic input matching llm_graph_input_mtp_unroll::can_reuse() in src/models/qwen4exp.cpp.
struct mock_mtp_unroll_input : public llm_graph_input_i {
    struct step_inputs {
        uint32_t n_tok = 0;
        uint32_t n_new = 0;
        uint32_t n_group = 0;
        ggml_tensor * pos           = nullptr;
        ggml_tensor * k_idxs        = nullptr;
        ggml_tensor * v_idxs        = nullptr;
        ggml_tensor * pool_cells    = nullptr;
        ggml_tensor * pool_idxs     = nullptr;
        ggml_tensor * pool_mask     = nullptr;
        ggml_tensor * tail_idxs     = nullptr;
        ggml_tensor * new_pool_idxs = nullptr;
        ggml_tensor * new_pool_rep  = nullptr;
        ggml_tensor * new_pool_pos  = nullptr;
    };

    const llama_memory_hybrid_idx_context * mctx_hyb = nullptr;
    const llm_mtp_unroll_cfg cfg;
    const uint32_t n_pos_per_embd  = 1;
    const uint32_t n_pool          = 0;
    const uint32_t n_kv            = 0;
    const uint32_t kpool           = 0;
    const uint32_t n_stream        = 0;
    const bool     has_h_rows      = false;
    const uint32_t n_ubatch_tokens = 0;

    ggml_tensor * tokens  = nullptr;
    ggml_tensor * h_rows  = nullptr;
    ggml_tensor * out_ids = nullptr;
    ggml_tensor * bias    = nullptr;
    std::vector<step_inputs> steps;

    mock_mtp_unroll_input(
            const llama_memory_hybrid_idx_context * mctx_hyb,
            const llm_mtp_unroll_cfg & cfg,
            uint32_t n_pos_per_embd,
            uint32_t n_pool,
            uint32_t n_kv,
            uint32_t kpool,
            bool has_h_rows) :
        mctx_hyb(mctx_hyb),
        cfg(cfg),
        n_pos_per_embd(n_pos_per_embd),
        n_pool(n_pool),
        n_kv(n_kv),
        kpool(kpool),
        n_stream(mctx_hyb->get_n_stream()),
        has_h_rows(has_h_rows),
        n_ubatch_tokens(cfg.total_tokens()) {
        steps.resize(cfg.n_steps);
    }

    static uint32_t sel_group_tokens(const llama_cparams & cparams, uint32_t n_tok, uint32_t n_seq) {
        if (!cparams.fused_kv_rows || n_seq == 0) {
            return 1;
        }
        return std::max<uint32_t>(1, n_tok / n_seq);
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(mctx_hyb != nullptr && ubatch != nullptr);
        GGML_ASSERT(ubatch->token != nullptr);
        GGML_ASSERT(ubatch->n_seqs_unq == cfg.n_seq);
        GGML_ASSERT(ubatch->n_tokens == n_ubatch_tokens);

        {
            GGML_ASSERT(ggml_backend_buffer_is_host(tokens->buffer));
            llama_token * dst = (llama_token *) tokens->data;
            uint32_t dst_i = 0;
            uint32_t u_off = 0;
            for (uint32_t q = 0; q < cfg.n_seq; ++q) {
                const uint32_t n_s0 = cfg.seq_keep(q) + 1;
                for (uint32_t j = 0; j < n_s0; ++j) {
                    dst[dst_i++] = ubatch->token[u_off + j];
                }
                u_off += cfg.seq_len(q);
            }
            GGML_ASSERT(dst_i == cfg.n_step0_tok && u_off == n_ubatch_tokens);
        }

        if (has_h_rows) {
            GGML_ASSERT(ggml_backend_buffer_is_host(h_rows->buffer));
            GGML_ASSERT(ubatch->data != nullptr && ubatch->data->embd_state_row.size() == (size_t) ubatch->n_tokens);
            int32_t * dst = (int32_t *) h_rows->data;
            uint32_t dst_i = 0;
            uint32_t u_off = 0;
            for (uint32_t q = 0; q < cfg.n_seq; ++q) {
                const uint32_t n_s0 = cfg.seq_keep(q) + 1;
                for (uint32_t j = 0; j < n_s0; ++j) {
                    dst[dst_i++] = ubatch->data->embd_state_row[u_off + j];
                }
                u_off += cfg.seq_len(q);
            }
            GGML_ASSERT(dst_i == cfg.n_step0_tok && u_off == n_ubatch_tokens);
        }

        {
            GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
            int32_t * dst = (int32_t *) out_ids->data;
            uint32_t step0_off = 0;
            for (uint32_t q = 0; q < cfg.n_seq; ++q) {
                const uint32_t keep_q = cfg.seq_keep(q);
                dst[q] = (int32_t) (step0_off + keep_q);
                step0_off += keep_q + 1;
            }
            GGML_ASSERT(step0_off == cfg.n_step0_tok);
        }

        for (uint32_t s = 0; s < cfg.n_steps; ++s) {
            auto & st = steps[s];
            GGML_ASSERT(ggml_backend_buffer_is_host(st.pos->buffer));
            int32_t * pdata = (int32_t *) st.pos->data;
            if (s == 0) {
                for (uint32_t d = 0; d < n_pos_per_embd; ++d) {
                    uint32_t dst_i = 0;
                    uint32_t u_off = 0;
                    for (uint32_t q = 0; q < cfg.n_seq; ++q) {
                        const uint32_t n_s0 = cfg.seq_keep(q) + 1;
                        for (uint32_t j = 0; j < n_s0; ++j) {
                            pdata[d * cfg.n_step0_tok + dst_i++] = ubatch->pos[d * ubatch->n_tokens + u_off + j];
                        }
                        u_off += cfg.seq_len(q);
                    }
                }
            } else {
                for (uint32_t d = 0; d < n_pos_per_embd; ++d) {
                    uint32_t u_off = 0;
                    for (uint32_t q = 0; q < cfg.n_seq; ++q) {
                        const uint32_t t = cfg.seq_keep(q) + s;
                        pdata[d * cfg.n_seq + q] = ubatch->pos[d * ubatch->n_tokens + u_off + t];
                        u_off += cfg.seq_len(q);
                    }
                }
            }

            mctx_hyb->set_input_attn_idxs_step(s, st.k_idxs, st.v_idxs, ubatch);
            mctx_hyb->set_input_kpool_step(
                    s,
                    st.pool_cells,
                    st.pool_idxs,
                    st.pool_mask,
                    st.tail_idxs,
                    st.new_pool_idxs,
                    st.new_pool_rep,
                    st.new_pool_pos,
                    ubatch);
        }

        // Encode (seed_token, seed_pos, n_keep, n_steps, step) into per-step F32 logits bias
        // so every cached/rebuilt run produces a deterministic, input-sensitive token sequence.
        // Step 0 uses a small bias (1.0f) strictly below the row-dependent h_nextn_src peak (12.0f),
        // so step 0 argmax is directly controlled by the gathered h_rows vector (catching stale h_rows).
        {
            GGML_ASSERT(ggml_backend_buffer_is_host(bias->buffer));
            const int64_t n_vocab = bias->ne[0];
            float * bdata = (float *) bias->data;
            std::fill(bdata, bdata + ggml_nelements(bias), 0.0f);

            uint32_t u_off = 0;
            for (uint32_t q = 0; q < cfg.n_seq; ++q) {
                const uint32_t keep_q = cfg.seq_keep(q);
                const llama_token seed_tok = ubatch->token[u_off + keep_q];
                const llama_pos seed_pos   = ubatch->pos[u_off + keep_q];
                for (uint32_t s = 0; s < cfg.n_steps; ++s) {
                    const uint32_t target_id =
                        (uint32_t) ((seed_tok + seed_pos * 3 + keep_q * 7 + s * 11 + q * 13) % n_vocab);
                    bdata[(s * cfg.n_seq + q) * n_vocab + target_id] = (s == 0) ? 1.0f : 20.0f;
                }
                u_off += cfg.seq_len(q);
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (!params.mtp_unroll.enabled() || params.mtp_unroll != cfg) {
            return false;
        }
        if (params.mctx == nullptr) {
            return false;
        }
        const auto * m = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);
        if (m->get_idx() == nullptr || m->get_n_stream() != n_stream) {
            return false;
        }
        const bool p_has_rows = params.ubatch.data && !params.ubatch.data->embd_state_row.empty();
        if (p_has_rows != has_h_rows || params.ubatch.token == nullptr) {
            return false;
        }
        if (n_kv != m->get_idx()->get_n_kv() || n_pool != m->get_n_kpool()) {
            return false;
        }
        for (uint32_t s = 0; s < cfg.n_steps; ++s) {
            if (steps[s].n_new != m->get_n_kpool_new_step(s)) {
                return false;
            }
            const uint32_t g = sel_group_tokens(params.cparams, steps[s].n_tok, cfg.n_seq);
            if (steps[s].n_group != g) {
                return false;
            }
        }
        mctx_hyb = m;
        return true;
    }
};

struct mock_graph_context : public llm_graph_context {
    int32_t & non_unroll_builds;
    int32_t & norm_pin_mismatches;
    int32_t & norm_pin_checks;
    int32_t & last_unroll_nodes;
    int32_t   extra_norm_nodes = 0;
    int32_t   extra_chain_ops  = 0;

    mock_graph_context(
            const llm_graph_params & params,
            int32_t & unroll_builds,
            int32_t & non_unroll_builds,
            int32_t & norm_pin_mismatches,
            int32_t & norm_pin_checks,
            int32_t & last_unroll_nodes,
            bool large_scratch,
            int32_t extra_norm_nodes,
            int32_t extra_chain_ops) :
        llm_graph_context(params),
        non_unroll_builds(non_unroll_builds),
        norm_pin_mismatches(norm_pin_mismatches),
        norm_pin_checks(norm_pin_checks),
        last_unroll_nodes(last_unroll_nodes),
        extra_norm_nodes(extra_norm_nodes),
        extra_chain_ops(extra_chain_ops) {
        if (params.mtp_unroll.enabled()) {
            unroll_builds++;
            build_unrolled(params);
            return;
        }
        non_unroll_builds++;

        // Minimal non-unrolled graph for reserve / process_ubatch / decode / pool growth tests.
        auto inp = std::make_unique<llm_graph_input_embd>(hparams.n_embd_inp());
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        ggml_tensor * cur = ggml_cast(ctx0, inp->tokens, GGML_TYPE_F32);
        // Reduce across all tokens so any stale/mismatched input token alters the output logits.
        ggml_tensor * cur_sum = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, cur, n_tokens, 1));
        if (large_scratch) {
            // Allocate a 16 MiB intermediate tensor on MTL0 to force shared GPU pool reallocation (pool->gen++).
            ggml_tensor * big = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1024, 4096);
            big = ggml_scale(ctx0, big, 0.0f);
            cb(big, "norm", 1);
            cur_sum = ggml_add(ctx0, ggml_reshape_1d(ctx0, cur_sum, 1), ggml_view_1d(ctx0, big, 1, 0));
        } else {
            // Reserve a modest 64 KiB baseline scratch on MTL0 (like a real model's sched_reserve)
            // without moving cur/logits off CPU, so both CPU and MTL0 pools cover n_keep=0..4.
            ggml_tensor * gpu_pad = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 128, 128);
            gpu_pad = ggml_scale(ctx0, gpu_pad, 0.0f);
            cb(gpu_pad, "norm", 1);
            if (ubatch.n_tokens < 32) {
                ggml_backend_t b = ggml_backend_sched_get_tensor_backend(params.sched, gpu_pad);
                norm_pin_checks++;
                if (b == nullptr || ggml_backend_get_device(b) != model.dev_layer(1)) {
                    norm_pin_mismatches++;
                }
            }
            ggml_build_forward_expand(gf, gpu_pad);
        }

        const int64_t n_vocab = model.vocab.n_tokens();
        ggml_tensor * logits = ggml_repeat(ctx0, ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, cur_sum, 1, 0), 1, 1),
                ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_vocab, std::max<int64_t>(1, n_outputs)));
        // Add a deterministic non-zero offset depending on n_tokens and n_outputs to catch wrong cache keys.
        logits = ggml_scale_bias(ctx0, logits, 1.0f, (float) (n_tokens * 100 + n_outputs));
        ggml_set_output(logits);
        ggml_backend_sched_set_tensor_backend(params.sched, logits, params.backend_cpu);
        res->t_logits = logits;
        ggml_build_forward_expand(gf, logits);

        if (cparams.embeddings) {
            ggml_tensor * embd = ggml_repeat(ctx0, ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, cur_sum, 1, 0), 1, 1),
                    ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd, n_tokens));
            cb(embd, "result_embd", -1);
            res->t_embd = embd;
            ggml_build_forward_expand(gf, embd);
        }

        if (cparams.embeddings_nextn && !cparams.embeddings_nextn_masked) {
            ggml_tensor * hn = ggml_repeat(ctx0, ggml_reshape_2d(ctx0, ggml_view_1d(ctx0, cur_sum, 1, 0), 1, 1),
                    ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_nextn(), n_tokens));
            res->t_h_nextn = hn;
            ggml_build_forward_expand(gf, hn);
        }

        res->add_input(std::move(inp));
    }

    void build_unrolled(const llm_graph_params & params) {
        const auto & ucfg = params.mtp_unroll;
        const uint32_t n_steps     = ucfg.n_steps;
        const uint32_t n_seq       = ucfg.n_seq;
        const uint32_t n_step0_tok = ucfg.n_step0_tok;

        const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(mctx);
        const auto * mctx_idx = mctx_hyb->get_idx();
        const uint32_t kpool  = hparams.indexer_kpool;
        const uint32_t n_pool = mctx_hyb->get_n_kpool();
        const uint32_t n_kv   = mctx_idx->get_n_kv();
        const bool has_h_rows = ubatch.data && !ubatch.data->embd_state_row.empty();

        auto inp = std::make_unique<mock_mtp_unroll_input>(
                mctx_hyb, ucfg, hparams.n_pos_per_embd(), n_pool, n_kv, kpool, has_h_rows);

        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_step0_tok);
        ggml_set_input(inp->tokens);
        ggml_build_forward_expand(gf, inp->tokens);

        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_step0_tok);
        ggml_set_input(inp->h_rows);

        inp->out_ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seq);
        ggml_set_input(inp->out_ids);
        ggml_build_forward_expand(gf, inp->out_ids);

        for (uint32_t s = 0; s < n_steps; ++s) {
            auto & st = inp->steps[s];
            st.n_tok   = (s == 0) ? n_step0_tok : n_seq;
            st.n_new   = mctx_hyb->get_n_kpool_new_step(s);
            st.n_group = mock_mtp_unroll_input::sel_group_tokens(cparams, st.n_tok, n_seq);

            st.pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) st.n_tok * hparams.n_pos_per_embd());
            ggml_set_input(st.pos);
            ggml_build_forward_expand(gf, st.pos);

            st.k_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, st.n_tok);
            ggml_set_input(st.k_idxs);
            ggml_build_forward_expand(gf, st.k_idxs);
            st.v_idxs = st.k_idxs;

            st.pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
            st.pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
            st.pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, st.n_tok);
            st.tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, st.n_tok);
            st.new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, st.n_new);
            st.new_pool_rep  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, st.n_new);
            st.new_pool_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4 * (int64_t) st.n_new);

            for (ggml_tensor * t : { st.pool_cells, st.pool_idxs, st.pool_mask, st.tail_idxs,
                                     st.new_pool_idxs, st.new_pool_rep, st.new_pool_pos }) {
                ggml_set_input(t);
                ggml_build_forward_expand(gf, t);
            }
        }

        const int64_t n_vocab = model.vocab.n_tokens();
        inp->bias = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_vocab, n_seq, n_steps);
        ggml_set_input(inp->bias);

        // Read h_nextn_src rows and feed the selected row directly into step logits so
        // stale or misindexed h_rows inputs immediately change the argmax output token.
        ggml_tensor * prev_h = ggml_get_rows(ctx0, h_nextn_src, inp->h_rows); // [32, n_step0_tok]
        ggml_tensor * h_sel  = ggml_get_rows(ctx0, prev_h, inp->out_ids);     // [32, n_seq]
        ggml_tensor * h_cur  = ggml_concat(ctx0, h_sel, ggml_scale(ctx0, h_sel, 0.5f), 0); // [64, n_seq]

        // Exercise cb(..., "norm", il) pinning on active_sched (regression guard for P0 #1).
        const auto dev_layer1 = model.dev_layer(1);
        auto probe_norm = [&](ggml_tensor * cur) {
            cb(cur, "norm", 1);
            if (ubatch.n_tokens < 32) {
                ggml_backend_t b = ggml_backend_sched_get_tensor_backend(params.sched, cur);
                norm_pin_checks++;
                if (b == nullptr || ggml_backend_get_device(b) != dev_layer1) {
                    norm_pin_mismatches++;
                }
            }
        };

        for (int32_t i = 0; i < extra_norm_nodes; ++i) {
            h_cur = ggml_scale(ctx0, h_cur, 1.0f);
            probe_norm(h_cur);
        }

        for (int32_t i = 0; i < extra_chain_ops; ++i) {
            h_cur = ggml_scale(ctx0, h_cur, 1.0f);
        }

        ggml_tensor * packed = nullptr;
        for (uint32_t s = 0; s < n_steps; ++s) {
            ggml_tensor * logits_s = ggml_view_2d(ctx0, inp->bias, n_vocab, n_seq, inp->bias->nb[1], s * inp->bias->nb[2]);
            logits_s = ggml_add(ctx0, logits_s, h_cur);
            probe_norm(logits_s);
            ggml_tensor * tok_2d = ggml_top_k(ctx0, logits_s, 1); // I32 [1, n_seq]
            ggml_tensor * tok_col = ggml_reshape_2d(ctx0, tok_2d, n_seq, 1);
            packed = packed ? ggml_concat(ctx0, packed, tok_col, 1) : tok_col;
        }

        res->add_input(std::move(inp));
        res->t_mtp_tok_ids = packed; // I32 [n_seq, n_steps]
        ggml_set_name(res->t_mtp_tok_ids, "mtp_unroll_tok_ids");
        ggml_build_forward_expand(gf, res->t_mtp_tok_ids);
        last_unroll_nodes = ggml_graph_n_nodes(gf);
    }
};

struct dummy_qwen4_mtp_model : public llama_model_base {
    mutable int32_t unroll_builds = 0;
    mutable int32_t non_unroll_builds = 0;
    mutable int32_t norm_pin_mismatches = 0;
    mutable int32_t norm_pin_checks = 0;
    mutable int32_t last_unroll_nodes = 0;
    bool    large_scratch    = false;
    bool    big_graph_cap    = false;
    int32_t extra_norm_nodes = 0;
    int32_t extra_chain_ops  = 0;
    ggml_context_ptr dummy_tensor_ctx;

    explicit dummy_qwen4_mtp_model(const llama_model_params & params, bool big_graph_cap = false) :
        llama_model_base(params), big_graph_cap(big_graph_cap) {
        arch = LLM_ARCH_QWEN4EXP;
        auto & hp = hparams;
        hp.n_layer_all            = 3;
        hp.n_layer_nextn          = 1;
        hp.n_embd                 = 32;
        hp.dsv4_hc_mult           = 1;
        hp.n_embd_head_k_full     = 16;
        hp.n_embd_head_v_full     = 16;
        hp.n_head_arr.fill(2);
        hp.n_head_kv_arr.fill(1);
        hp.indexer_head_size      = 16;
        hp.indexer_kpool          = 4;
        hp.indexer_kpool_row      = 2;
        hp.indexer_kpool_by_order = true;
        hp.indexer_top_k          = 16;
        hp.dsv4_compress_ratios.fill(4);
        hp.rope_type              = LLAMA_ROPE_TYPE_NONE;
        hp.swa_type               = LLAMA_SWA_TYPE_NONE;
        hp.n_swa                  = 0;
        hp.n_ctx_train            = 256;
        hp.causal_attn            = true;
        hp.vocab_only             = false;

        // Include GPU backend (Metal) if available so we exercise real Metal compute buffer pooling.
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu != nullptr) {
            devices.push_back({ false, gpu });
        }

        // Load a minimal no_vocab metadata header in memory to set vocab.n_tokens() and dev_layer/dev_output.
        gguf_context * meta = gguf_init_empty();
        gguf_set_val_str(meta, "general.architecture", "qwen4exp");
        gguf_set_val_str(meta, "tokenizer.ggml.model", "no_vocab");
        gguf_set_val_u32(meta, "qwen4exp.vocab_size", 64);

        std::vector<std::string> splits;
        auto noop_set_tensor_data = [](ggml_tensor *, void *) {};
        llama_model_loader ml(
                meta, noop_set_tensor_data, nullptr, "", splits, nullptr,
                LLAMA_LOAD_MODE_NONE, false, false, true, nullptr, nullptr);
        vocab.load(ml, LLM_KV(LLM_ARCH_QWEN4EXP));
        llama_model_base::load_tensors(ml);
        gguf_free(meta);

        if (big_graph_cap) {
            ggml_init_params ip = { ggml_tensor_overhead() * 2, nullptr, true };
            dummy_tensor_ctx.reset(ggml_init(ip));
            ggml_tensor * t = ggml_new_tensor_1d(dummy_tensor_ctx.get(), GGML_TYPE_F32, 1);
            tensors_by_name.emplace_back("dummy", t);
        }
    }

    ~dummy_qwen4_mtp_model() override {
        tensors_by_name.clear();
    }

    uint32_t graph_nodes_per_tensor() const override {
        return big_graph_cap ? 4096u : 8u;
    }

    void load_stats  (llama_model_loader &) override {}
    void load_hparams(llama_model_loader &) override {}
    void load_vocab  (llama_model_loader &) override {}
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}

    llama_memory_i * create_memory(const llama_memory_params & params, const llama_cparams & cparams) const override {
        auto filter_attn = [](int32_t il) { return il == 1; };
        auto filter_recr = [](int32_t)    { return false; };
        auto filter_idx  = [](int32_t il) { return il == 1; };

        return new llama_memory_hybrid_idx(
                *this,
                /* no_alloc   */ true,
                /* type_k     */ params.type_k,
                /* type_v     */ params.type_v,
                /* v_trans    */ !cparams.flash_attn,
                /* kv_size    */ cparams.n_ctx_seq,
                /* n_swa      */ 0,
                /* swa_type   */ LLAMA_SWA_TYPE_NONE,
                /* type_r     */ GGML_TYPE_F32,
                /* type_s     */ GGML_TYPE_F32,
                /* rs_size    */ std::max<uint32_t>(1, cparams.n_seq_max),
                /* n_seq_max  */ cparams.n_seq_max,
                /* n_rs_seq   */ 0,
                /* rs_replay  */ false,
                /* offload    */ cparams.offload_kqv,
                /* unified    */ cparams.kv_unified,
                filter_attn,
                filter_recr,
                filter_idx);
    }

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & params) const override {
        return std::make_unique<mock_graph_context>(
                params,
                unroll_builds,
                non_unroll_builds,
                norm_pin_mismatches,
                norm_pin_checks,
                last_unroll_nodes,
                large_scratch,
                extra_norm_nodes,
                extra_chain_ops);
    }
};

static bool seed_seq(llama_context & ctx, llama_seq_id seq_id, uint32_t count) {
    llama_memory_t mem = ctx.get_memory();
    const auto & vocab = ctx.get_model().vocab;
    llama_batch_ext batch(count, 0, 0, (llama_seq_id) ctx.n_seq_max(), mem, 64, 1);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t idx = batch.add_token(seq_id);
        batch.set_token_id(idx, (llama_token) (10 + i));
        llama_pos pos[4] = { (llama_pos) i, 0, 0, 0 };
        batch.set_token_pos(idx, pos);
        batch.set_output(idx, i + 1 == count);
    }
    llama_batch_allocr balloc(1, false);
    if (!balloc.init(batch, vocab, false)) {
        return false;
    }
    auto mctx = mem->init_batch(balloc, ctx.n_ubatch(), false);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS || !mctx->apply()) {
        return false;
    }
    while (mctx->next()) {
    }
    return true;
}

static bool run_unroll_round(
        llama_context & ctx,
        const std::vector<llama_seq_id> & seq_ids,
        const std::vector<uint32_t> & n_keep_seq,
        uint32_t n_steps,
        llama_pos start_pos,
        llama_token seed_tok,
        std::vector<llama_token> & out_toks) {
    const uint32_t n_seq = (uint32_t) seq_ids.size();
    uint32_t n_total = 0;
    uint32_t n_step0 = 0;
    std::vector<int32_t> keep_i32(n_seq, 0);
    for (uint32_t q = 0; q < n_seq; ++q) {
        n_total += n_keep_seq[q] + n_steps;
        n_step0 += n_keep_seq[q] + 1;
        keep_i32[q] = (int32_t) n_keep_seq[q];
    }

    llama_batch_ext batch(n_total, 0, 0, (llama_seq_id) ctx.n_seq_max(), ctx.get_memory(), 64, 1);
    for (uint32_t q = 0; q < n_seq; ++q) {
        const uint32_t len_q = n_keep_seq[q] + n_steps;
        for (uint32_t t = 0; t < len_q; ++t) {
            const int32_t idx = batch.add_token(seq_ids[q]);
            const llama_token tok_id = (t == n_keep_seq[q]) ? seed_tok : (llama_token) ((seed_tok + t + 1) % 64);
            batch.set_token_id(idx, tok_id);
            batch.set_token_state_row(idx, (int32_t) ((seed_tok + t + q * 3) % 8));
            llama_pos pos[4] = { start_pos + (llama_pos) t, 0, 0, 0 };
            batch.set_token_pos(idx, pos);
            batch.set_output(idx, t == n_keep_seq[q]);
        }
    }

    llama_mtp_unroll_params params = {};
    params.n_steps        = (int32_t) n_steps;
    params.n_seq          = (int32_t) n_seq;
    params.n_keep         = n_seq == 1 ? keep_i32[0] : 0;
    params.n_step0_tok    = (int32_t) n_step0;
    params.n_keep_per_seq = n_seq > 1 ? keep_i32.data() : nullptr;

    out_toks.assign((size_t) n_steps * n_seq, LLAMA_TOKEN_NULL);
    llama_mtp_unroll_out out = { out_toks.data() };

    const int32_t rc = ctx.process_mtp_unroll(batch, params, out);
    if (rc != 0) {
        fprintf(stderr, "process_mtp_unroll failed with rc=%d\n", rc);
        return false;
    }

    for (llama_seq_id sid : seq_ids) {
        if (!ctx.get_memory()->seq_rm(sid, start_pos, -1)) {
            fprintf(stderr, "seq_rm rollback failed for seq %d\n", sid);
            return false;
        }
    }
    return true;
}

static bool run_non_unroll_ubatch(
        llama_context & ctx,
        llama_seq_id seq_id,
        llama_pos pos0,
        uint32_t n_tok = 1,
        bool do_sync = true) {
    llama_memory_t mem = ctx.get_memory();
    const auto & vocab = ctx.get_model().vocab;
    llama_batch_ext batch(n_tok, 0, 0, (llama_seq_id) ctx.n_seq_max(), mem, 64, 1);
    for (uint32_t i = 0; i < n_tok; ++i) {
        const int32_t idx = batch.add_token(seq_id);
        batch.set_token_id(idx, (llama_token) (5 + i));
        llama_pos pos[4] = { pos0 + (llama_pos) i, 0, 0, 0 };
        batch.set_token_pos(idx, pos);
        batch.set_output(idx, i + 1 == n_tok);
    }

    llama_batch_allocr balloc(1, false);
    if (!balloc.init(batch, vocab, false)) {
        return false;
    }
    auto mctx = mem->init_batch(balloc, ctx.n_ubatch(), false);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return false;
    }
    const llama_ubatch ubatch = mctx->get_ubatch();
    ggml_status ret = GGML_STATUS_FAILED;
    auto * res = ctx.process_ubatch(ubatch, LLM_GRAPH_TYPE_DECODER_MTP, mctx.get(), ret);
    if (do_sync) {
        ctx.synchronize();
    }
    if (!res || ret != GGML_STATUS_SUCCESS) {
        return false;
    }
    while (mctx->next()) {
    }
    return mem->seq_rm(seq_id, pos0, -1);
}

static bool run_async_decode_no_output(llama_context & ctx, llama_seq_id seq_id, llama_pos pos0, uint32_t n_tok = 1) {
    llama_memory_t mem = ctx.get_memory();
    llama_batch_ext batch(n_tok, 0, 0, (llama_seq_id) ctx.n_seq_max(), mem, 64, 1);
    for (uint32_t i = 0; i < n_tok; ++i) {
        const int32_t idx = batch.add_token(seq_id);
        batch.set_token_id(idx, (llama_token) (7 + i));
        llama_pos pos[4] = { pos0 + (llama_pos) i, 0, 0, 0 };
        batch.set_token_pos(idx, pos);
        batch.set_output(idx, false);
    }
    if (ctx.decode(batch) != 0) {
        return false;
    }
    return mem->seq_rm(seq_id, pos0, -1);
}

static bool reset_synthetic_h_rows(llama_context & ctx_src) {
    const int64_t n_embd_nextn = ctx_src.get_model().hparams.n_embd_nextn();
    std::vector<float> rows((size_t) 8 * n_embd_nextn, 0.0f);
    for (int64_t r = 0; r < 8; ++r) {
        for (int64_t c = 0; c < n_embd_nextn; ++c) {
            rows[(size_t) r * n_embd_nextn + c] = 0.1f * (float) ((r + c) % 5);
        }
        // Distinct dominant peak per row so changing h_rows directly changes step-0 argmax.
        const int64_t peak_col = (r * 4 + 1) % n_embd_nextn;
        rows[(size_t) r * n_embd_nextn + peak_col] = 12.0f;
    }
    return ctx_src.set_h_nextn_rows(0, 8, rows.data());
}

static bool make_ctx_pair(
        dummy_qwen4_mtp_model & model,
        bool share_compute_bufs,
        std::unique_ptr<llama_context> & ctx_src,
        std::unique_ptr<llama_context> & ctx_dft) {
    llama_context_params p_src = llama_context_default_params();
    p_src.n_ctx           = 256;
    p_src.n_batch         = 64;
    p_src.n_ubatch        = 64;
    p_src.n_seq_max       = 2;
    p_src.kv_unified      = true;
    p_src.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p_src.offload_kqv     = !model.devices.empty();
    p_src.op_offload      = !model.devices.empty();
    ctx_src = std::make_unique<llama_context>(model, p_src);
    ctx_src->set_embeddings_nextn(true, false);
    if (!ctx_src->set_embeddings_nextn_dev(true)) {
        return false;
    }

    if (!reset_synthetic_h_rows(*ctx_src)) {
        return false;
    }

    llama_context_params p_dft = llama_context_default_params();
    p_dft.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
    p_dft.n_ctx           = 256;
    p_dft.n_batch         = 64;
    p_dft.n_ubatch        = 64;
    p_dft.n_seq_max       = 2;
    p_dft.kv_unified      = true;
    p_dft.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p_dft.offload_kqv     = !model.devices.empty();
    p_dft.op_offload      = !model.devices.empty();
    p_dft.ctx_other       = share_compute_bufs ? ctx_src.get() : nullptr;
    ctx_dft = std::make_unique<llama_context>(model, p_dft);
    return ctx_dft->set_ctx_state_src(ctx_src.get());
}

int main() {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;

    // 1. Reference sequence with LLAMA_MTP_UNROLL_CACHE_DISABLE=1.
    const std::vector<uint32_t> keep_seq = { 0, 1, 2, 3, 1, 2, 0, 3 };
    const uint32_t n_steps = 3;
    const uint32_t prior   = 16;
    std::vector<std::vector<llama_token>> ref_outputs;
    {
        check(env_set("LLAMA_MTP_UNROLL_CACHE_DISABLE", "1"), "setenv_disable");
        dummy_qwen4_mtp_model model(mparams);
        std::unique_ptr<llama_context> ctx_src, ctx_dft;
        const bool pair_ok = make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft;
        check(pair_ok, "make_ctx_pair_disabled");
        if (!pair_ok) {
            env_unset("LLAMA_MTP_UNROLL_CACHE_DISABLE");
            return 1;
        }
        check(seed_seq(*ctx_dft, 0, prior), "seed_seq_disabled");

        for (size_t i = 0; i < keep_seq.size(); ++i) {
            std::vector<llama_token> toks;
            const llama_token seed_tok = (llama_token) (20 + i);
            const bool ok = run_unroll_round(*ctx_dft, { 0 }, { keep_seq[i] }, n_steps,
                    (llama_pos) prior, seed_tok, toks);
            check(ok, "disabled_round_ok");
            const llama_token exp_step0 = (llama_token) ((((seed_tok + keep_seq[i]) % 8) * 4 + 1) % 32);
            check(!toks.empty() && toks[0] == exp_step0, "disabled_step0_reflects_h_rows");
            ref_outputs.push_back(std::move(toks));
        }
        check(ref_outputs.size() == keep_seq.size() && ref_outputs[0][0] != ref_outputs[6][0],
                "h_rows_changes_argmax_across_same_n_keep");

        check(ctx_dft->get_mtp_unroll_cache_hits() == 0, "disabled_hits_zero");
        check(ctx_dft->get_mtp_unroll_cache_misses() == 0, "disabled_misses_zero");
        check(ctx_dft->get_mtp_unroll_cache_size() == 0, "disabled_size_zero");
        check(model.unroll_builds == (int32_t) keep_seq.size(), "disabled_rebuilds_all");

        ctx_dft.reset();
        ctx_src.reset();
        check(env_unset("LLAMA_MTP_UNROLL_CACHE_DISABLE"), "unsetenv_disable");
    }

    // 2. Cache enabled (explicit LLAMA_MTP_UNROLL_CACHE_CAP=4 to verify LRU eviction at 4):
    //    alternating n_keep, bit-exact parity, LRU eviction,
    //    non-unroll non-growing reuse, pool->gen invalidation, graph_reserve clear, n_seq=2 bypass.
    {
        check(env_set("LLAMA_MTP_UNROLL_CACHE_CAP", "4"), "setenv_unroll_cap_4");
        dummy_qwen4_mtp_model model(mparams);
        std::unique_ptr<llama_context> ctx_src, ctx_dft;
        const bool pair_ok = make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft;
        check(pair_ok, "make_ctx_pair_enabled");
        if (!pair_ok) {
            env_unset("LLAMA_MTP_UNROLL_CACHE_CAP");
            return 1;
        }
        check(ctx_dft->get_mtp_unroll_cache_cap() == 4, "unroll_cap_env_4");
        check(seed_seq(*ctx_dft, 0, prior), "seed_seq_enabled_0");
        check(seed_seq(*ctx_dft, 1, prior), "seed_seq_enabled_1");

        // 2a. Alternating 0,1,2,3,1,2,0,3 -> 4 misses, 4 hits, 0 rebuilds on repeats.
        for (size_t i = 0; i < keep_seq.size(); ++i) {
            std::vector<llama_token> toks;
            const bool ok = run_unroll_round(*ctx_dft, { 0 }, { keep_seq[i] }, n_steps,
                    (llama_pos) prior, (llama_token) (20 + i), toks);
            check(ok, "cached_round_ok");
            check(toks == ref_outputs[i], "cached_bit_exact_parity");
        }
        check(ctx_dft->get_mtp_unroll_cache_size() == 4, "cache_size_4");
        check(ctx_dft->get_mtp_unroll_cache_misses() == 4, "cache_misses_4");
        check(ctx_dft->get_mtp_unroll_cache_hits() == 4, "cache_hits_4");
        check(model.unroll_builds == 4, "cache_zero_rebuilds_on_repeat");

        // 2b. LRU eviction at cap=4: order after {0,1,2,3,1,2,0,3} is oldest [1,2,0,3] newest.
        {
            std::vector<llama_token> toks;
            check(run_unroll_round(*ctx_dft, { 0 }, { 4 }, n_steps, (llama_pos) prior, 30, toks), "lru_insert_4");
            check(ctx_dft->get_mtp_unroll_cache_size() == 4, "lru_size_capped_4");
            check(ctx_dft->get_mtp_unroll_cache_misses() == 5, "lru_miss_on_4");
            check(model.unroll_builds == 5, "lru_build_on_4");

            // 2, 0, 3 must still be resident and hit cleanly.
            check(run_unroll_round(*ctx_dft, { 0 }, { 2 }, n_steps, (llama_pos) prior, 31, toks), "lru_hit_2");
            check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 32, toks), "lru_hit_0");
            check(run_unroll_round(*ctx_dft, { 0 }, { 3 }, n_steps, (llama_pos) prior, 33, toks), "lru_hit_3");
            check(ctx_dft->get_mtp_unroll_cache_hits() == 7, "lru_hits_after_2_0_3");
            check(model.unroll_builds == 5, "lru_no_rebuild_for_2_0_3");

            // 1 was evicted and must miss once.
            check(ctx_dft->get_mtp_unroll_cache_evictions() == 1, "lru_evictions_1");
            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, n_steps, (llama_pos) prior, 34, toks), "lru_miss_1");
            check(ctx_dft->get_mtp_unroll_cache_misses() == 6, "lru_misses_after_1");
            check(ctx_dft->get_mtp_unroll_cache_evictions() == 2, "lru_evictions_2");
            check(model.unroll_builds == 6, "lru_build_after_1");
        }

        // 2c. Non-unrolled graph on main sched WITHOUT growing pool keeps cached slots valid.
        {
            model.large_scratch = false;
            check(run_non_unroll_ubatch(*ctx_dft, 0, (llama_pos) prior), "non_unroll_small_ok");
            const int32_t builds_before = model.unroll_builds;
            const int32_t hits_before   = ctx_dft->get_mtp_unroll_cache_hits();
            std::vector<llama_token> toks0, toks3;
            check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 26, toks0), "post_small_0_ok");
            check(run_unroll_round(*ctx_dft, { 0 }, { 3 }, n_steps, (llama_pos) prior, 27, toks3), "post_small_3_ok");
            check(toks0 == ref_outputs[6], "post_small_0_exact");
            check(toks3 == ref_outputs[7], "post_small_3_exact");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_before + 2, "post_small_hits");
            check(model.unroll_builds == builds_before, "post_small_zero_rebuilds");
        }

        // 2d. Larger non-unrolled graph on main sched reallocates pool (pool->gen++),
        //     invalidating all cached child schedulers automatically without UAF.
        {
            auto sched_buf_total = [](llama_context & c) -> size_t {
                ggml_backend_sched_t s = c.get_sched();
                size_t total = 0;
                for (int b = 0; b < ggml_backend_sched_get_n_backends(s); ++b) {
                    total += ggml_backend_sched_get_buffer_size(s, ggml_backend_sched_get_backend(s, b));
                }
                return total;
            };
            const size_t buf_before = sched_buf_total(*ctx_dft);
            model.large_scratch = true;
            // Use n_tok=2 so main sched misses gf_res_prev and actually builds the 16 MiB graph.
            check(run_non_unroll_ubatch(*ctx_dft, 0, (llama_pos) prior, 2), "non_unroll_grow_ok");
            model.large_scratch = false;
            const size_t buf_after = sched_buf_total(*ctx_dft);
            check(buf_after > buf_before + 8 * 1024 * 1024, "pool_buffer_actually_grew");

            const int32_t builds_before = model.unroll_builds;
            const int32_t misses_before = ctx_dft->get_mtp_unroll_cache_misses();
            const int32_t hits_before   = ctx_dft->get_mtp_unroll_cache_hits();
            for (uint32_t k = 0; k < 4; ++k) {
                std::vector<llama_token> toks;
                check(run_unroll_round(*ctx_dft, { 0 }, { k }, n_steps, (llama_pos) prior, (llama_token) (20 + k), toks),
                        "post_pool_gen_round_ok");
                check(toks == ref_outputs[k], "post_pool_gen_exact");
            }
            check(model.unroll_builds == builds_before + 4, "post_pool_gen_rebuilt_all_4");
            check(ctx_dft->get_mtp_unroll_cache_misses() == misses_before + 4, "post_pool_gen_misses_4");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_before, "post_pool_gen_no_stale_hit");
        }

        // 2e. graph_reserve() clears the cache explicitly.
        {
            auto mctx_full = ctx_dft->get_memory()->init_full();
            check(ctx_dft->graph_reserve(4, 1, 1, mctx_full.get()) != nullptr, "graph_reserve_ok");
            check(ctx_dft->get_mtp_unroll_cache_size() == 0, "graph_reserve_clears_cache");

            const int32_t builds_before = model.unroll_builds;
            std::vector<llama_token> toks;
            check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks), "post_reserve_0_ok");
            check(toks == ref_outputs[0], "post_reserve_0_exact");
            check(ctx_dft->get_mtp_unroll_cache_size() == 1, "post_reserve_size_1");
            check(model.unroll_builds == builds_before + 1, "post_reserve_rebuilt");
        }

        // 2f. Multi-sequence (n_seq=2) bypasses the solo greedy cache cleanly.
        {
            const int32_t hits_before   = ctx_dft->get_mtp_unroll_cache_hits();
            const int32_t misses_before = ctx_dft->get_mtp_unroll_cache_misses();
            const size_t  size_before   = ctx_dft->get_mtp_unroll_cache_size();
            std::vector<llama_token> toks;
            check(run_unroll_round(*ctx_dft, { 0, 1 }, { 1, 2 }, n_steps, (llama_pos) prior, 22, toks), "n_seq_2_ok");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_before, "n_seq_2_bypass_hits");
            check(ctx_dft->get_mtp_unroll_cache_misses() == misses_before, "n_seq_2_bypass_misses");
            check(ctx_dft->get_mtp_unroll_cache_size() == size_before, "n_seq_2_bypass_size");
        }

        // 2g. Repeated norm-pinned slot rebuilds/evictions must target active_sched only (P0 #1).
        {
            check(model.norm_pin_checks > 0, "norm_pin_checks_nonzero");
            check(model.norm_pin_mismatches == 0, "norm_pin_on_active_sched");

            // Ensure main sched stays un-reset while child slots rebuild >2000 distinct "norm" nodes
            // (exceeding main sched hash_set capacity for max_nodes=1024).
            check(run_non_unroll_ubatch(*ctx_dft, 0, (llama_pos) prior), "pre_norm_stress_main_ok");
            model.extra_norm_nodes = 120;
            for (int r = 0; r < 20; ++r) {
                std::vector<llama_token> toks;
                const uint32_t k = (uint32_t) (r % 5);
                check(run_unroll_round(*ctx_dft, { 0 }, { k }, n_steps, (llama_pos) prior, (llama_token) (40 + (r % 10)), toks),
                        "norm_stress_round_ok");
            }
            model.extra_norm_nodes = 0;
            check(model.norm_pin_mismatches == 0, "norm_stress_no_pin_mismatch");
        }

        // 2h. Unsynchronized decode(..., output=false) and unsynchronized process_ubatch()
        //     followed directly by cached process_mtp_unroll() must synchronize safely (P1 #1).
        {
            std::vector<llama_token> toks_prime, toks_after_decode, toks_after_ubatch;
            check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks_prime), "sync_prime_0");
            check(toks_prime == ref_outputs[0], "sync_prime_0_exact");

            const int32_t hits_before = ctx_dft->get_mtp_unroll_cache_hits();
            const int32_t builds_before = model.unroll_builds;
            check(run_async_decode_no_output(*ctx_dft, 0, (llama_pos) prior, 2), "async_decode_no_output_ok");
            check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks_after_decode),
                    "post_async_decode_unroll_ok");
            check(toks_after_decode == ref_outputs[0], "post_async_decode_unroll_exact");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_before + 1, "post_async_decode_cache_hit");
            check(model.unroll_builds == builds_before, "post_async_decode_no_rebuild");

            check(run_non_unroll_ubatch(*ctx_dft, 0, (llama_pos) prior, 1, /* do_sync */ false),
                    "async_ubatch_no_sync_ok");
            check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks_after_ubatch),
                    "post_async_ubatch_unroll_ok");
            check(toks_after_ubatch == ref_outputs[0], "post_async_ubatch_unroll_exact");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_before + 2, "post_async_ubatch_cache_hit");
            check(model.unroll_builds == builds_before, "post_async_ubatch_no_rebuild");
        }

        // 2i. Varying n_steps (2 vs 3) at identical n_keep uses distinct cache slots.
        {
            std::vector<llama_token> toks_s3, toks_s2, toks_s2_hit, toks_s3_hit;
            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, 3, (llama_pos) prior, 21, toks_s3), "var_steps_3_prime");
            check(toks_s3 == ref_outputs[1], "var_steps_3_exact");

            const int32_t misses_before = ctx_dft->get_mtp_unroll_cache_misses();
            const int32_t hits_before   = ctx_dft->get_mtp_unroll_cache_hits();
            const int32_t builds_before = model.unroll_builds;

            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, 2, (llama_pos) prior, 21, toks_s2), "var_steps_2_miss");
            check(toks_s2.size() == 2, "var_steps_2_len");
            check(toks_s2[0] == toks_s3[0] && toks_s2[1] == toks_s3[1], "var_steps_2_exact_prefix");
            check(ctx_dft->get_mtp_unroll_cache_misses() == misses_before + 1, "var_steps_2_missed");
            check(model.unroll_builds == builds_before + 1, "var_steps_2_rebuilt");

            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, 2, (llama_pos) prior, 21, toks_s2_hit), "var_steps_2_hit");
            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, 3, (llama_pos) prior, 21, toks_s3_hit), "var_steps_3_hit");
            check(toks_s2_hit == toks_s2, "var_steps_2_hit_exact");
            check(toks_s3_hit == toks_s3, "var_steps_3_hit_exact");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_before + 2, "var_steps_both_hit");
            check(model.unroll_builds == builds_before + 1, "var_steps_no_extra_rebuild");
        }

        // 2j. set_adapters_lora() and set_adapter_cvec() invalidate the cache via sched_reserve().
        {
            std::vector<llama_token> toks;
            llama_adapter_lora dummy_lora(&model);
            llama_adapter_lora * lora_ptr = &dummy_lora;
            float lora_scale = 1.0f;

            const int32_t builds_lora0 = model.unroll_builds;
            const int32_t hits_lora0   = ctx_dft->get_mtp_unroll_cache_hits();
            ctx_dft->set_adapters_lora(&lora_ptr, 1, &lora_scale);
            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, n_steps, (llama_pos) prior, 21, toks), "post_lora_set_ok");
            check(toks == ref_outputs[1], "post_lora_set_exact");
            check(ctx_dft->get_mtp_unroll_cache_size() == 1, "post_lora_set_size_1");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_lora0, "post_lora_set_no_hit");
            check(model.unroll_builds == builds_lora0 + 1, "post_lora_set_rebuilt");

            ctx_dft->set_adapters_lora(nullptr, 0, nullptr);
            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, n_steps, (llama_pos) prior, 21, toks), "post_lora_clear_ok");
            check(toks == ref_outputs[1], "post_lora_clear_exact");
            check(ctx_dft->get_mtp_unroll_cache_size() == 1, "post_lora_clear_size_1");
            check(model.unroll_builds == builds_lora0 + 2, "post_lora_clear_rebuilt");

            std::vector<float> cvec_data(model.hparams.n_embd, 0.0f);
            const int32_t builds_cvec0 = model.unroll_builds;
            const int32_t hits_cvec0   = ctx_dft->get_mtp_unroll_cache_hits();
            check(ctx_dft->set_adapter_cvec(cvec_data.data(), cvec_data.size(), (int32_t) model.hparams.n_embd, 0, 1),
                    "cvec_set_ok");
            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, n_steps, (llama_pos) prior, 21, toks), "post_cvec_set_ok");
            check(toks == ref_outputs[1], "post_cvec_set_exact");
            check(ctx_dft->get_mtp_unroll_cache_size() == 1, "post_cvec_set_size_1");
            check(ctx_dft->get_mtp_unroll_cache_hits() == hits_cvec0, "post_cvec_set_no_hit");
            check(model.unroll_builds == builds_cvec0 + 1, "post_cvec_set_rebuilt");

            check(ctx_dft->set_adapter_cvec(nullptr, 0, (int32_t) model.hparams.n_embd, 0, 1), "cvec_clear_ok");
            check(run_unroll_round(*ctx_dft, { 0 }, { 1 }, n_steps, (llama_pos) prior, 21, toks), "post_cvec_clear_ok");
            check(toks == ref_outputs[1], "post_cvec_clear_exact");
            check(ctx_dft->get_mtp_unroll_cache_size() == 1, "post_cvec_clear_size_1");
            check(model.unroll_builds == builds_cvec0 + 2, "post_cvec_clear_rebuilt");
        }

        ctx_dft.reset();
        ctx_src.reset();
        check(env_unset("LLAMA_MTP_UNROLL_CACHE_CAP"), "unsetenv_unroll_cap_4");
    }

    // 3. Standalone draft context (not sharing parent compute buffers) clean lifecycle teardown.
    {
        dummy_qwen4_mtp_model model(mparams);
        std::unique_ptr<llama_context> ctx_src, ctx_dft;
        const bool pair_ok = make_ctx_pair(model, false, ctx_src, ctx_dft) && ctx_src && ctx_dft;
        check(pair_ok, "make_ctx_pair_standalone");
        if (!pair_ok) {
            return 1;
        }
        check(seed_seq(*ctx_dft, 0, prior), "seed_seq_standalone");
        for (size_t i = 0; i < keep_seq.size(); ++i) {
            std::vector<llama_token> toks;
            check(run_unroll_round(*ctx_dft, { 0 }, { keep_seq[i] }, n_steps,
                    (llama_pos) prior, (llama_token) (20 + i), toks), "standalone_round_ok");
            check(toks == ref_outputs[i], "standalone_bit_exact");
        }
        check(ctx_dft->get_mtp_unroll_cache_hits() == 4, "standalone_hits_4");
        check(ctx_dft->get_mtp_unroll_cache_misses() == 4, "standalone_misses_4");
        check(model.norm_pin_checks > 0 && model.norm_pin_mismatches == 0, "standalone_norm_pins_ok");
        ctx_dft.reset();
        ctx_src.reset();
    }

    // 4. Graph exceeding draft_max_nodes hash capacity (>2053 nodes+leafs) triggers ggml_backend_sched_fit_graph.
    {
        dummy_qwen4_mtp_model model(mparams, /* big_graph_cap */ true);
        model.extra_chain_ops = 2200;
        std::unique_ptr<llama_context> ctx_src, ctx_dft;
        const bool pair_ok = make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft;
        check(pair_ok, "make_ctx_pair_fit_graph");
        if (!pair_ok) {
            return 1;
        }
        check(seed_seq(*ctx_dft, 0, prior), "seed_seq_fit_graph");

        std::vector<llama_token> toks0, toks1;
        check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks0), "fit_graph_miss_ok");
        check(model.last_unroll_nodes > 2053, "fit_graph_exceeds_2053");
        check(toks0 == ref_outputs[0], "fit_graph_miss_exact");
        check(ctx_dft->get_mtp_unroll_cache_misses() == 1, "fit_graph_misses_1");

        check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks1), "fit_graph_hit_ok");
        check(toks1 == ref_outputs[0], "fit_graph_hit_exact");
        check(ctx_dft->get_mtp_unroll_cache_hits() == 1, "fit_graph_hits_1");
        check(model.unroll_builds == 1, "fit_graph_single_build");
        check(model.norm_pin_checks > 0 && model.norm_pin_mismatches == 0, "fit_graph_norm_pins_ok");

        ctx_dft.reset();
        ctx_src.reset();
    }

    // 5. LLAMA_MTP_UNROLL_CACHE_CAP default (8) and clamping [1, 12], plus
    //    multi-slot decode verify graph cache tests (T=3,4,5,4,5,3 parity, LRU eviction,
    //    async cross-scheduler switching, pool->gen++ invalidation, norm pinning, embeddings bypass).
    {
        // 5a. Cap default and clamping.
        {
            dummy_qwen4_mtp_model model(mparams);
            std::unique_ptr<llama_context> ctx_src, ctx_dft;
            check(make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft, "cap_default_pair");
            check(ctx_dft->get_mtp_unroll_cache_cap() == 8, "unroll_cap_default_8");
            ctx_dft.reset();
            ctx_src.reset();

            check(env_set("LLAMA_MTP_UNROLL_CACHE_CAP", "0"), "setenv_unroll_cap_0");
            check(make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft, "cap_low_pair");
            check(ctx_dft->get_mtp_unroll_cache_cap() == 1, "unroll_cap_clamp_low_1");
            ctx_dft.reset();
            ctx_src.reset();

            check(env_set("LLAMA_MTP_UNROLL_CACHE_CAP", "99"), "setenv_unroll_cap_99");
            check(make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft, "cap_high_pair");
            check(ctx_dft->get_mtp_unroll_cache_cap() == 12, "unroll_cap_clamp_high_12");
            ctx_dft.reset();
            ctx_src.reset();
            check(env_unset("LLAMA_MTP_UNROLL_CACHE_CAP"), "unsetenv_unroll_cap_clamp");
        }

        auto run_verify_decode = [](llama_context & ctx, llama_seq_id seq_id, llama_pos pos0, uint32_t n_tok,
                llama_token tok_base, bool all_out, std::vector<float> & out_logits) -> bool {
            llama_memory_t mem = ctx.get_memory();
            llama_batch_ext batch(n_tok, 0, 0, (llama_seq_id) ctx.n_seq_max(), mem, 64, 1);
            for (uint32_t i = 0; i < n_tok; ++i) {
                const int32_t idx = batch.add_token(seq_id);
                batch.set_token_id(idx, (llama_token) ((tok_base + i) % 64));
                llama_pos pos[4] = { pos0 + (llama_pos) i, 0, 0, 0 };
                batch.set_token_pos(idx, pos);
                batch.set_output(idx, all_out || i + 1 == n_tok);
            }
            if (ctx.decode(batch) != 0) {
                return false;
            }
            ctx.synchronize();
            const uint32_t n_out = all_out ? n_tok : 1;
            const int64_t n_vocab = ctx.get_model().vocab.n_tokens();
            out_logits.resize((size_t) n_out * n_vocab);
            for (uint32_t i = 0; i < n_out; ++i) {
                const float * ptr = ctx.get_logits_ith((int32_t) i);
                if (!ptr) {
                    return false;
                }
                std::memcpy(out_logits.data() + (size_t) i * n_vocab, ptr, (size_t) n_vocab * sizeof(float));
            }
            return mem->seq_rm(seq_id, pos0, -1);
        };

        const std::vector<uint32_t> verify_seq = { 3, 4, 5, 4, 5, 3 };
        std::vector<std::vector<float>> ref_logits;

        // 5b. Reference with LLAMA_VERIFY_GRAPH_CACHE_DISABLE=1.
        {
            check(env_set("LLAMA_VERIFY_GRAPH_CACHE_DISABLE", "1"), "setenv_vcache_disable");
            dummy_qwen4_mtp_model model(mparams);
            std::unique_ptr<llama_context> ctx_src, ctx_dft;
            check(make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft, "vcache_disabled_pair");
            check(seed_seq(*ctx_src, 0, prior), "vcache_disabled_seed");

            // Warmup reserve before resetting build counter.
            {
                std::vector<float> warmup_logits;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 1, 1, true, warmup_logits), "vcache_disabled_warmup");
            }
            const int32_t builds_before = model.non_unroll_builds;
            for (size_t i = 0; i < verify_seq.size(); ++i) {
                std::vector<float> logits;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, verify_seq[i], (llama_token) (10 + i * 3), true, logits),
                        "vcache_disabled_step_ok");
                ref_logits.push_back(std::move(logits));
            }
            check(model.non_unroll_builds == builds_before + (int32_t) verify_seq.size(), "vcache_disabled_rebuilds_all");
            check(ctx_src->get_verify_graph_cache_size() == 0, "vcache_disabled_size_0");
            check(ctx_src->get_verify_graph_cache_hits() == 0, "vcache_disabled_hits_0");
            check(ctx_src->get_verify_graph_cache_misses() == 0, "vcache_disabled_misses_0");
            check(ctx_src->get_verify_graph_cache_evictions() == 0, "vcache_disabled_evict_0");
            ctx_dft.reset();
            ctx_src.reset();
            check(env_unset("LLAMA_VERIFY_GRAPH_CACHE_DISABLE"), "unsetenv_vcache_disable");
        }

        // 5c. Enabled: T=3,4,5,4,5,3 -> 3 misses, 3 hits, 0 evictions, 0 rebuilds on repeats, bit-exact parity.
        {
            dummy_qwen4_mtp_model model(mparams);
            std::unique_ptr<llama_context> ctx_src, ctx_dft;
            check(make_ctx_pair(model, true, ctx_src, ctx_dft) && ctx_src && ctx_dft, "vcache_enabled_pair");
            check(seed_seq(*ctx_src, 0, prior), "vcache_enabled_seed_src");
            check(seed_seq(*ctx_dft, 0, prior), "vcache_enabled_seed_dft");

            // Ensure sched_reserve has already run before measuring per-step builds.
            {
                std::vector<float> warmup_logits;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 1, 1, true, warmup_logits), "vcache_warmup_ok");
            }
            check(ctx_src->get_verify_graph_cache_size() == 1, "vcache_warmup_size_1");
            // Reset by running graph_reserve so T=3,4,5 start from an empty cache.
            {
                auto mctx_full = ctx_src->get_memory()->init_full();
                check(ctx_src->graph_reserve(4, 1, 1, mctx_full.get()) != nullptr, "vcache_reserve_clear_ok");
                check(ctx_src->get_verify_graph_cache_size() == 0, "vcache_reserve_clears_cache");
            }

            const int32_t builds_before = model.non_unroll_builds;
            for (size_t i = 0; i < verify_seq.size(); ++i) {
                std::vector<float> logits;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, verify_seq[i], (llama_token) (10 + i * 3), true, logits),
                        "vcache_enabled_step_ok");
                check(logits.size() == ref_logits[i].size() &&
                        std::memcmp(logits.data(), ref_logits[i].data(), logits.size() * sizeof(float)) == 0,
                        "vcache_bit_exact_logits");
            }
            check(ctx_src->get_verify_graph_cache_size() == 3, "vcache_size_3");
            check(ctx_src->get_verify_graph_cache_misses() == 4, "vcache_misses_4_incl_warmup");
            check(ctx_src->get_verify_graph_cache_hits() == 3, "vcache_hits_3");
            check(ctx_src->get_verify_graph_cache_evictions() == 0, "vcache_evict_0");
            check(model.non_unroll_builds == builds_before + 3, "vcache_zero_rebuilds_on_repeat");
            check(model.norm_pin_checks > 0 && model.norm_pin_mismatches == 0, "vcache_norm_pin_active_sched");

            // 5d. LRU eviction at cap=3: order after {3,4,5,4,5,3} is oldest [4,5,3] newest.
            {
                std::vector<float> logits;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 6, 40, true, logits), "vcache_lru_insert_6");
                check(ctx_src->get_verify_graph_cache_size() == 3, "vcache_lru_size_3");
                check(ctx_src->get_verify_graph_cache_evictions() == 1, "vcache_lru_evict_1");

                const int32_t hits_b   = ctx_src->get_verify_graph_cache_hits();
                const int32_t builds_b = model.non_unroll_builds;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 5, 16, true, logits), "vcache_lru_hit_5");
                check(logits == ref_logits[2], "vcache_lru_hit_5_exact");
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 3, 25, true, logits), "vcache_lru_hit_3");
                check(logits == ref_logits[5], "vcache_lru_hit_3_exact");
                check(ctx_src->get_verify_graph_cache_hits() == hits_b + 2, "vcache_lru_hits_5_3");
                check(model.non_unroll_builds == builds_b, "vcache_lru_no_rebuild_5_3");

                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 4, 13, true, logits), "vcache_lru_miss_4");
                check(logits == ref_logits[1], "vcache_lru_miss_4_exact");
                check(ctx_src->get_verify_graph_cache_evictions() == 2, "vcache_lru_evict_2");
                check(model.non_unroll_builds == builds_b + 1, "vcache_lru_rebuild_4");
            }

            // 5e. MTP draft context is excluded from verify_graph_cache, while async cross-scheduler
            // switching between main sched and mtp_unroll_cache remains exact.
            {
                check(reset_synthetic_h_rows(*ctx_src), "vcache_xsched_reset_h_rows");
                std::vector<llama_token> toks_ref, toks_after;
                check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks_ref), "vcache_xsched_prime");
                check(toks_ref == ref_outputs[0], "vcache_xsched_prime_exact");

                const int32_t dft_hits_b = ctx_dft->get_mtp_unroll_cache_hits();
                check(run_async_decode_no_output(*ctx_dft, 0, (llama_pos) prior, 4), "vcache_xsched_async_t4");
                check(run_async_decode_no_output(*ctx_dft, 0, (llama_pos) prior, 5), "vcache_xsched_async_t5");
                check(run_async_decode_no_output(*ctx_dft, 0, (llama_pos) prior, 10), "vcache_xsched_async_t10");
                check(run_async_decode_no_output(*ctx_dft, 0, (llama_pos) prior, 4), "vcache_xsched_async_t4_repeat");
                check(run_unroll_round(*ctx_dft, { 0 }, { 0 }, n_steps, (llama_pos) prior, 20, toks_after), "vcache_xsched_unroll");
                check(toks_after == ref_outputs[0], "vcache_xsched_unroll_exact");
                check(ctx_dft->get_mtp_unroll_cache_hits() == dft_hits_b + 1, "vcache_xsched_unroll_hit");
                check(ctx_dft->get_verify_graph_cache_size() == 0, "vcache_xsched_dft_no_verify_cache");
                check(ctx_dft->get_verify_graph_cache_hits() == 0, "vcache_xsched_dft_verify_hits_0");
                check(ctx_dft->get_verify_graph_cache_misses() == 0, "vcache_xsched_dft_verify_misses_0");
            }

            // 5f. 16 MiB growing graph on main sched (T=10) triggers pool->gen++ invalidation.
            {
                auto sched_buf_total = [](llama_context & c) -> size_t {
                    ggml_backend_sched_t s = c.get_sched();
                    size_t total = 0;
                    for (int b = 0; b < ggml_backend_sched_get_n_backends(s); ++b) {
                        total += ggml_backend_sched_get_buffer_size(s, ggml_backend_sched_get_backend(s, b));
                    }
                    return total;
                };
                std::vector<float> logits;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 3, 10, true, logits), "vcache_pre_grow_3");
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 4, 13, true, logits), "vcache_pre_grow_4");
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 5, 16, true, logits), "vcache_pre_grow_5");

                const size_t buf_before = sched_buf_total(*ctx_src);
                model.large_scratch = true;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 10, 5, true, logits), "vcache_grow_t10_ok");
                model.large_scratch = false;
                const size_t buf_after = sched_buf_total(*ctx_src);
                check(buf_after > buf_before + 8 * 1024 * 1024, "vcache_pool_actually_grew");

                const int32_t hits_b   = ctx_src->get_verify_graph_cache_hits();
                const int32_t misses_b = ctx_src->get_verify_graph_cache_misses();
                const int32_t builds_b = model.non_unroll_builds;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 3, 10, true, logits), "vcache_post_grow_3");
                check(logits == ref_logits[0], "vcache_post_grow_3_exact");
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 4, 13, true, logits), "vcache_post_grow_4");
                check(logits == ref_logits[1], "vcache_post_grow_4_exact");
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 5, 16, true, logits), "vcache_post_grow_5");
                check(logits == ref_logits[2], "vcache_post_grow_5_exact");
                check(ctx_src->get_verify_graph_cache_hits() == hits_b, "vcache_post_grow_no_stale_hit");
                check(ctx_src->get_verify_graph_cache_misses() == misses_b + 3, "vcache_post_grow_misses_3");
                check(model.non_unroll_builds == builds_b + 3, "vcache_post_grow_rebuilt_3");
            }

            // 5g. Embeddings mode bypasses verify_graph_cache.
            {
                ctx_src->set_embeddings(true);
                const int32_t hits_b   = ctx_src->get_verify_graph_cache_hits();
                const int32_t misses_b = ctx_src->get_verify_graph_cache_misses();
                check(run_async_decode_no_output(*ctx_src, 0, (llama_pos) prior, 3), "vcache_embd_bypass_ok");
                ctx_src->synchronize();
                ctx_src->set_embeddings(false);
                check(ctx_src->get_verify_graph_cache_hits() == hits_b, "vcache_embd_bypass_hits");
                check(ctx_src->get_verify_graph_cache_misses() == misses_b, "vcache_embd_bypass_misses");
            }

            // 5g2. Backend samplers bypass verify_graph_cache so per-graph sampler bindings stay isolated.
            {
                auto run_sampler_decode = [](llama_context & ctx, llama_seq_id seq_id, llama_pos pos0,
                        uint32_t n_tok, llama_token tok_base, llama_token & out_tok) -> bool {
                    llama_memory_t mem = ctx.get_memory();
                    llama_batch_ext batch(n_tok, 0, 0, (llama_seq_id) ctx.n_seq_max(), mem, 64, 1);
                    for (uint32_t i = 0; i < n_tok; ++i) {
                        const int32_t idx = batch.add_token(seq_id);
                        batch.set_token_id(idx, (llama_token) ((tok_base + i) % 64));
                        llama_pos pos[4] = { pos0 + (llama_pos) i, 0, 0, 0 };
                        batch.set_token_pos(idx, pos);
                        batch.set_output(idx, i + 1 == n_tok);
                    }
                    if (ctx.decode(batch) != 0) {
                        return false;
                    }
                    ctx.synchronize();
                    out_tok = llama_get_sampled_token_ith(&ctx, -1);
                    return mem->seq_rm(seq_id, pos0, -1);
                };

                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_dist(42));
                const bool attached = ctx_src->set_sampler(0, chain);
                check(attached, "vcache_sampler_attach_ok");
                const int32_t hits_b   = ctx_src->get_verify_graph_cache_hits();
                const int32_t misses_b = ctx_src->get_verify_graph_cache_misses();
                const int64_t n_vocab  = model.vocab.n_tokens();
                llama_token tok0 = LLAMA_TOKEN_NULL;
                llama_token tok1 = LLAMA_TOKEN_NULL;
                check(run_sampler_decode(*ctx_src, 0, (llama_pos) prior, 3, 10, tok0), "vcache_sampler_bypass_t3");
                check(tok0 >= 0 && (int64_t) tok0 < n_vocab, "vcache_sampler_tok0_valid");
                check(run_sampler_decode(*ctx_src, 0, (llama_pos) prior, 3, 13, tok1), "vcache_sampler_bypass_t3_repeat");
                check(tok1 >= 0 && (int64_t) tok1 < n_vocab, "vcache_sampler_tok1_valid");
                check(ctx_src->get_verify_graph_cache_hits() == hits_b, "vcache_sampler_bypass_hits");
                check(ctx_src->get_verify_graph_cache_misses() == misses_b, "vcache_sampler_bypass_misses");
                check(ctx_src->set_sampler(0, nullptr), "vcache_sampler_detach_ok");
                llama_sampler_free(chain);
                std::vector<float> logits;
                check(run_verify_decode(*ctx_src, 0, (llama_pos) prior, 3, 10, true, logits), "vcache_post_sampler_t3");
                check(logits == ref_logits[0], "vcache_post_sampler_t3_exact");
            }

            // 5h. Multi-ubatch decode() and pipelined async cross-scheduler switches must not flush perf counters early.
            {
                llama_context_params p_multi = llama_context_default_params();
                p_multi.n_ctx           = 256;
                p_multi.n_batch         = 64;
                p_multi.n_ubatch        = 9;
                p_multi.n_seq_max       = 2;
                p_multi.kv_unified      = true;
                p_multi.no_perf         = false;
                p_multi.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
                p_multi.offload_kqv     = !model.devices.empty();
                p_multi.op_offload      = !model.devices.empty();
                std::unique_ptr<llama_context> ctx_multi = std::make_unique<llama_context>(model, p_multi);
                ctx_multi->perf_reset();

                // Single decode(n_tokens=12, n_ubatch=9): ubatch 0 (9) runs on main sched, ubatch 1 (3) on verify_graph_cache.
                check(run_async_decode_no_output(*ctx_multi, 0, 0, 12), "vcache_multi_ubatch_decode_ok");
                check(ctx_multi->get_verify_graph_cache_size() == 1, "vcache_multi_ubatch_used_vcache");
                check(ctx_multi->get_verify_graph_cache_misses() == 1, "vcache_multi_ubatch_vcache_miss_1");
                // perf_get_data() clamps n_p_eval with std::max(1, n_p_eval), so 1 + t_p_eval_ms == 0 proves no early flush.
                const auto p_mid = ctx_multi->perf_get_data();
                check(p_mid.n_p_eval == 1, "vcache_multi_ubatch_no_early_n_p_eval");
                check(p_mid.t_p_eval_ms == 0.0, "vcache_multi_ubatch_no_early_t_p_eval");

                ctx_multi->synchronize();
                const auto p_end = ctx_multi->perf_get_data();
                check(p_end.n_p_eval == 12, "vcache_multi_ubatch_full_n_p_eval_12");
                check(p_end.t_p_eval_ms > 0.0, "vcache_multi_ubatch_positive_t_p_eval");

                // Pipelined async decode(3) on verify_graph_cache -> decode(9) on main sched (with pool growth clearing vcache).
                ctx_multi->perf_reset();
                check(run_async_decode_no_output(*ctx_multi, 0, 0, 3), "vcache_pipe_t3_ok");
                model.large_scratch = true;
                check(run_async_decode_no_output(*ctx_multi, 0, 3, 9), "vcache_pipe_t9_grow_ok");
                model.large_scratch = false;
                const auto p_pipe_mid = ctx_multi->perf_get_data();
                check(p_pipe_mid.n_p_eval == 1, "vcache_pipe_no_early_n_p_eval");
                check(p_pipe_mid.t_p_eval_ms == 0.0, "vcache_pipe_no_early_t_p_eval");

                ctx_multi->synchronize();
                const auto p_pipe_end = ctx_multi->perf_get_data();
                check(p_pipe_end.n_p_eval == 12, "vcache_pipe_full_n_p_eval_12");
                check(p_pipe_end.t_p_eval_ms > 0.0, "vcache_pipe_positive_t_p_eval");
                ctx_multi.reset();
            }

            ctx_dft.reset();
            ctx_src.reset();
        }
    }

    // Print exact compiled structural byte footprint per slot for draft_max_nodes = 1536 and verify_max_nodes = 12288.
    auto print_slot_footprint = [](const char * label, size_t max_nodes, size_t cap) {
        const size_t max_split_inputs = 30;
        const size_t nodes_size = max_nodes + max_nodes * max_split_inputs * 2;
        const size_t ctx_buf = max_nodes * max_split_inputs * 2 * sizeof(ggml_tensor)
                + ggml_graph_overhead_custom(max_nodes, false);
        const size_t ids_buf = 4 * nodes_size * sizeof(int);
        const size_t hash_buf = max_nodes * (sizeof(ggml_tensor *) + sizeof(int) + 2 * sizeof(ggml_tensor *) + sizeof(bool));
        const size_t res_meta = ggml_tensor_overhead() * max_nodes
                + ggml_graph_overhead_custom(max_nodes, false);
        const size_t slot_total = ctx_buf + ids_buf + hash_buf + res_meta;
        printf("footprint[%s](max_nodes=%zu): sizeof(ggml_tensor)=%zu ctx_buf=%zu ids_buf=%zu hash_buf_approx=%zu res_meta=%zu slot_approx=%.2f MiB x%zu=%.2f MiB\n",
                label, max_nodes, sizeof(ggml_tensor), ctx_buf, ids_buf, hash_buf, res_meta,
                slot_total / (1024.0 * 1024.0),
                cap,
                (double) cap * slot_total / (1024.0 * 1024.0));
    };
    print_slot_footprint("draft", 1536, 8);
    print_slot_footprint("verify", 12288, 3);

    printf("test-mtp-unroll-cache: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
