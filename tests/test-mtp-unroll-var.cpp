#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"
#include "llama-vocab.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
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

struct dummy_llama_model : public llama_model {
    explicit dummy_llama_model(const llama_model_params & params) : llama_model(params) {}
    void load_stats  (llama_model_loader &) override {}
    void load_hparams(llama_model_loader &) override {}
    void load_vocab  (llama_model_loader &) override {}
    bool load_tensors(llama_model_loader &) override { return false; }
    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

struct synthetic_mtp_env {
    llama_model_params mparams;
    std::unique_ptr<dummy_llama_model> model;
    std::unique_ptr<llama_memory_hybrid_idx> mem;

    synthetic_mtp_env(bool unified, bool has_recr_layer, uint32_t kv_size = 256, uint32_t n_seq_max = 4)
        : mparams(llama_model_default_params()) {
        model = std::make_unique<dummy_llama_model>(mparams);
        auto & hp = model->hparams;
        hp.n_layer_all            = 2;
        hp.n_layer_nextn          = 1;
        hp.n_embd                 = 64;
        hp.n_embd_head_k_full     = 32;
        hp.n_embd_head_v_full     = 32;
        hp.n_head_arr.fill(2);
        hp.n_head_kv_arr.fill(1);
        hp.indexer_head_size      = 32;
        hp.indexer_kpool          = 4;
        hp.indexer_kpool_row      = 2;
        hp.indexer_kpool_by_order = true;
        hp.rope_type              = LLAMA_ROPE_TYPE_NONE;
        hp.swa_type               = LLAMA_SWA_TYPE_NONE;
        hp.n_swa                  = 0;
        hp.ssm_d_conv             = 4;
        hp.ssm_d_state            = 16;
        hp.ssm_d_inner            = 32;
        hp.ssm_n_group            = 1;
        hp.ssm_dt_rank            = 1;
        hp.dsv4_compress_ratios.fill(4);

        auto filter_attn = [](int32_t il) { return il == 1; };
        auto filter_recr = [has_recr_layer](int32_t il) { return has_recr_layer && il == 0; };
        auto filter_idx  = [](int32_t il) { return il == 1; };

        mem = std::make_unique<llama_memory_hybrid_idx>(
            *model,
            /* no_alloc   */ true,
            /* type_k     */ GGML_TYPE_F16,
            /* type_v     */ GGML_TYPE_F16,
            /* v_trans    */ false,
            /* kv_size    */ kv_size,
            /* n_swa      */ 0,
            /* swa_type   */ LLAMA_SWA_TYPE_NONE,
            /* type_r     */ GGML_TYPE_F32,
            /* type_s     */ GGML_TYPE_F32,
            /* rs_size    */ n_seq_max,
            /* n_seq_max  */ n_seq_max,
            /* n_rs_seq   */ 0,
            /* rs_replay  */ false,
            /* offload    */ false,
            /* unified    */ unified,
            filter_attn,
            filter_recr,
            filter_idx);
    }
};

// Seed a single sequence with `count` tokens at positions [start_pos .. start_pos + count - 1]
// using standard init_batch + apply + next.
static bool seed_sequence(
        synthetic_mtp_env & env,
        const llama_vocab & vocab,
        llama_seq_id seq_id,
        llama_pos start_pos,
        uint32_t count) {
    if (count == 0) {
        return true;
    }
    llama_batch_ext batch(count, 0, 0, 4, env.mem.get(), 1000, 1);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t idx = batch.add_token(seq_id);
        batch.set_token_id(idx, (llama_token) (10 + i));
        llama_pos pos[4] = { start_pos + (llama_pos) i, 0, 0, 0 };
        batch.set_token_pos(idx, pos);
        batch.set_output(idx, i + 1 == count);
    }

    llama_batch_allocr balloc(1, false);
    if (!balloc.init(batch, vocab, false)) {
        return false;
    }
    auto mctx = env.mem->init_batch(balloc, 512, false);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return false;
    }
    auto * mctx_hyb = dynamic_cast<llama_memory_hybrid_idx_context *>(mctx.get());
    if (!mctx_hyb) {
        return false;
    }
    if (!mctx_hyb->apply()) {
        return false;
    }
    while (mctx_hyb->next()) {
    }
    return true;
}

struct host_tensor_arena {
    ggml_backend_t cpu = nullptr;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;

    host_tensor_arena() {
        cpu = ggml_backend_cpu_init();
        ggml_init_params p = { ggml_tensor_overhead() * 64, nullptr, true };
        ctx = ggml_init(p);
    }

    ~host_tensor_arena() {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
        if (ctx) {
            ggml_free(ctx);
        }
        if (cpu) {
            ggml_backend_free(cpu);
        }
    }

    bool alloc() {
        buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        return buf != nullptr;
    }
};

// End-to-end verification of variable-length (or equal-length) MTP unroll on a real llama_memory_hybrid_idx:
// verifies KV cell allocation, per-step attn k_idxs/v_idxs, pool_cells, pool_idxs, pool_mask, tail_idxs,
// new_pool_idxs, new_pool_rep, new_pool_pos, step-0 compact packing / out_ids, and rollback cleanup.
static bool run_unroll_case(
        const char * case_name,
        const std::vector<llama_seq_id> & seq_ids,
        const std::vector<uint32_t> & prior_counts,
        const std::vector<uint32_t> & rollback_counts,
        const std::vector<uint32_t> & n_keep_seq,
        uint32_t n_steps,
        bool test_rollback_cleanup) {
    synthetic_mtp_env env(/* unified */ true, /* has_recr_layer */ false, /* kv_size */ 256, /* n_seq_max */ 4);
    llama_vocab vocab;

    const uint32_t n_seq = (uint32_t) seq_ids.size();
    const uint32_t kpool = env.mem->get_kpool();
    const uint32_t kv_size = env.mem->get_mem_idx()->get_size();

    std::vector<uint32_t> effective_prior(n_seq, 0);
    for (uint32_t q = 0; q < n_seq; ++q) {
        if (!seed_sequence(env, vocab, seq_ids[q], 0, prior_counts[q])) {
            fprintf(stderr, "[FAIL] %s: seed_sequence failed for q=%u\n", case_name, q);
            return false;
        }
        if (rollback_counts[q] > 0) {
            const llama_pos p_rm = (llama_pos) (prior_counts[q] - rollback_counts[q]);
            if (!env.mem->seq_rm(seq_ids[q], p_rm, -1)) {
                fprintf(stderr, "[FAIL] %s: pre-unroll seq_rm failed for q=%u\n", case_name, q);
                return false;
            }
            effective_prior[q] = prior_counts[q] - rollback_counts[q];
        } else {
            effective_prior[q] = prior_counts[q];
        }
    }

    const uint32_t used_before = env.mem->get_mem_attn()->get_cells(0).get_used();
    uint32_t expected_used_before = 0;
    for (uint32_t c : effective_prior) {
        expected_used_before += c;
    }
    if (used_before != expected_used_before) {
        fprintf(stderr, "[FAIL] %s: used_before=%u != expected=%u\n", case_name, used_before, expected_used_before);
        return false;
    }

    // Build unroll batch: [catchup(n_keep[q]), seed(pos0), dummy(pos0+1..pos0+n_steps-1)] per seq.
    std::vector<uint32_t> seq_lens(n_seq, 0);
    std::vector<uint32_t> seq_offs(n_seq, 0);
    std::vector<uint32_t> step0_offs(n_seq, 0);
    uint32_t n_total = 0;
    uint32_t n_step0 = 0;
    bool all_equal = true;
    for (uint32_t q = 0; q < n_seq; ++q) {
        if (q > 0 && n_keep_seq[q] != n_keep_seq[0]) {
            all_equal = false;
        }
        seq_offs[q]   = n_total;
        step0_offs[q] = n_step0;
        seq_lens[q]   = n_keep_seq[q] + n_steps;
        n_total += seq_lens[q];
        n_step0 += n_keep_seq[q] + 1;
    }

    llama_batch_ext batch(n_total, 0, 0, 4, env.mem.get(), 10000, 1);
    std::vector<llama_token> exp_step0_tokens;
    std::vector<int32_t>     exp_step0_hrows;
    std::vector<llama_pos>   exp_step0_pos;
    std::vector<int32_t>     exp_out_ids(n_seq, -1);

    for (uint32_t q = 0; q < n_seq; ++q) {
        const llama_seq_id s_q = seq_ids[q];
        const llama_pos p_start = (llama_pos) effective_prior[q];
        for (uint32_t t = 0; t < seq_lens[q]; ++t) {
            const int32_t idx = batch.add_token(s_q);
            const llama_token tok_id = (llama_token) (1000 + q * 100 + t);
            const int32_t h_row = (int32_t) (50 + q * 20 + t);
            const llama_pos pos_val = p_start + (llama_pos) t;
            llama_pos pos[4] = { pos_val, 0, 0, 0 };
            batch.set_token_id(idx, tok_id);
            batch.set_token_pos(idx, pos);
            batch.set_token_state_row(idx, h_row);
            batch.set_output(idx, t == n_keep_seq[q]);

            if (t <= n_keep_seq[q]) {
                exp_step0_tokens.push_back(tok_id);
                exp_step0_hrows.push_back(h_row);
                exp_step0_pos.push_back(pos_val);
            }
        }
        exp_out_ids[q] = (int32_t) (step0_offs[q] + n_keep_seq[q]);
    }

    llama_batch_allocr balloc(1, false);
    if (!balloc.init(batch, vocab, false)) {
        fprintf(stderr, "[FAIL] %s: balloc.init failed\n", case_name);
        return false;
    }

    llama_memory_context_ptr mctx = all_equal
        ? env.mem->init_batch(balloc, 512, false)
        : env.mem->init_batch_mtp_unroll(balloc, 512);
    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        fprintf(stderr, "[FAIL] %s: init_batch failed\n", case_name);
        return false;
    }

    auto * mctx_hyb = dynamic_cast<llama_memory_hybrid_idx_context *>(mctx.get());
    if (!mctx_hyb || !mctx_hyb->has_single_ubatch()) {
        fprintf(stderr, "[FAIL] %s: not single ubatch\n", case_name);
        return false;
    }

    const auto & ubatch = mctx_hyb->get_ubatch();
    if (ubatch.n_tokens != n_total || ubatch.n_seqs_unq != n_seq) {
        fprintf(stderr, "[FAIL] %s: ubatch shape mismatch\n", case_name);
        return false;
    }
    if (all_equal != ubatch.equal_seqs()) {
        fprintf(stderr, "[FAIL] %s: equal_seqs mismatch (all_equal=%d equal_seqs=%d)\n",
                case_name, (int) all_equal, (int) ubatch.equal_seqs());
        return false;
    }

    if (!mctx_hyb->can_kpool_unroll(n_steps, n_keep_seq, ubatch)) {
        fprintf(stderr, "[FAIL] %s: can_kpool_unroll returned false\n", case_name);
        return false;
    }

    if (!mctx_hyb->apply()) {
        fprintf(stderr, "[FAIL] %s: apply failed\n", case_name);
        return false;
    }

    // Verify exact physical KV cells allocated (ZERO dummy cells!) and mem_recr pos tracking.
    const uint32_t used_after = env.mem->get_mem_attn()->get_cells(0).get_used();
    const uint32_t used_idx   = env.mem->get_mem_idx()->get_cells(0).get_used();
    if (used_after != used_before + n_total || used_idx != used_before + n_total) {
        fprintf(stderr, "[FAIL] %s: used_after=%u used_idx=%u expected=%u\n",
                case_name, used_after, used_idx, used_before + n_total);
        return false;
    }
    for (uint32_t q = 0; q < n_seq; ++q) {
        const llama_seq_id s_q = seq_ids[q];
        const uint32_t exp_cells_q = effective_prior[q] + seq_lens[q];
        const llama_pos exp_pos_max = (llama_pos) exp_cells_q - 1;
        if (env.mem->get_mem_attn()->get_cells(0).seq_n_cells(s_q) != exp_cells_q ||
            env.mem->get_mem_idx()->get_cells(0).seq_n_cells(s_q)  != exp_cells_q ||
            env.mem->seq_pos_max(s_q) != exp_pos_max ||
            env.mem->get_mem_recr()->seq_pos_max(s_q) != exp_pos_max) {
            fprintf(stderr, "[FAIL] %s: seq %d cell/pos mismatch (recr_max=%d hybrid_max=%d exp=%d)\n",
                    case_name, (int) s_q, (int) env.mem->get_mem_recr()->seq_pos_max(s_q),
                    (int) env.mem->seq_pos_max(s_q), (int) exp_pos_max);
            return false;
        }
    }

    if (!mctx_hyb->kpool_build_unroll(n_steps, n_keep_seq, ubatch)) {
        fprintf(stderr, "[FAIL] %s: kpool_build_unroll failed\n", case_name);
        return false;
    }

    // Verify step-0 compact token/h_row/pos/out_ids layout via llm_mtp_unroll_cfg helper math.
    llm_mtp_unroll_cfg cfg = { n_steps, n_seq, all_equal ? n_keep_seq[0] : 0u, n_step0, n_keep_seq };
    if (cfg.total_tokens() != n_total || cfg.equal_keep() != all_equal) {
        fprintf(stderr, "[FAIL] %s: llm_mtp_unroll_cfg helper mismatch\n", case_name);
        return false;
    }
    {
        uint32_t dst_i = 0;
        uint32_t step0_off = 0;
        for (uint32_t q = 0; q < n_seq; ++q) {
            const uint32_t u_off = cfg.seq_off(q);
            if (u_off != seq_offs[q] || cfg.seq_len(q) != seq_lens[q]) {
                fprintf(stderr, "[FAIL] %s: cfg offset/len mismatch for q=%u\n", case_name, q);
                return false;
            }
            for (uint32_t j = 0; j <= cfg.seq_keep(q); ++j) {
                if (ubatch.token[u_off + j] != exp_step0_tokens[dst_i] ||
                    ubatch.data->embd_state_row[u_off + j] != exp_step0_hrows[dst_i] ||
                    ubatch.pos[u_off + j] != exp_step0_pos[dst_i]) {
                    fprintf(stderr, "[FAIL] %s: step-0 packing mismatch at dst_i=%u\n", case_name, dst_i);
                    return false;
                }
                ++dst_i;
            }
            const int32_t out_id = (int32_t) (step0_off + cfg.seq_keep(q));
            if (out_id != exp_out_ids[q]) {
                fprintf(stderr, "[FAIL] %s: out_ids[%u]=%d != exp=%d\n", case_name, q, out_id, exp_out_ids[q]);
                return false;
            }
            step0_off += cfg.seq_keep(q) + 1;
        }
        if (dst_i != n_step0 || step0_off != n_step0) {
            fprintf(stderr, "[FAIL] %s: step-0 count mismatch\n", case_name);
            return false;
        }
    }

    // Build ground-truth cell map from mem_idx cells for each active sequence.
    // Sorted by (pos, cell), identical to kpool_layout by_order mode.
    std::map<llama_seq_id, std::vector<std::pair<llama_pos, uint32_t>>> gt_cells;
    for (uint32_t q = 0; q < n_seq; ++q) {
        const llama_seq_id s_q = seq_ids[q];
        const auto & sp = env.mem->get_mem_idx()->get_cells(0).seq_pos_get(s_q);
        gt_cells[s_q].assign(sp.begin(), sp.end());
    }

    // Collect global physical cells for all real pool reps across all sequences.
    std::set<int64_t> all_real_reps;
    std::map<std::pair<llama_seq_id, uint32_t>, uint32_t> gt_pool_done_step;
    // Map (seq_id, pos) -> step for tokens in this ubatch.
    std::map<std::pair<llama_seq_id, llama_pos>, uint32_t> tok_step_map;
    for (uint32_t q = 0; q < n_seq; ++q) {
        for (uint32_t t = 0; t < seq_lens[q]; ++t) {
            const uint32_t s_step = (t <= n_keep_seq[q]) ? 0u : (t - n_keep_seq[q]);
            tok_step_map[{ seq_ids[q], ubatch.pos[seq_offs[q] + t] }] = s_step;
        }
    }

    for (llama_seq_id s = 0; s < 4; ++s) {
        auto it_seq = gt_cells.find(s);
        if (it_seq == gt_cells.end()) {
            continue;
        }
        const auto & cells = it_seq->second;
        const uint32_t n_pools_s = (uint32_t) cells.size() / kpool;
        for (uint32_t pi = 0; pi < n_pools_s; ++pi) {
            const uint32_t j = pi * kpool;
            all_real_reps.insert((int64_t) cells[j + kpool - 1].second);
            int32_t max_step = -1;
            for (uint32_t k = 0; k < kpool; ++k) {
                auto it_ts = tok_step_map.find({ s, cells[j + k].first });
                if (it_ts != tok_step_map.end()) {
                    max_step = std::max<int32_t>(max_step, (int32_t) it_ts->second);
                }
            }
            gt_pool_done_step[{ s, pi }] = max_step < 0 ? 0u : (uint32_t) max_step;
        }
    }

    // Allocate host tensors and invoke set_input_attn_idxs_step + set_input_kpool_step for EVERY step!
    const uint32_t n_pool = mctx_hyb->get_n_kpool();
    const uint32_t n_kv   = mctx_hyb->get_idx()->get_n_kv();
    const int32_t sentinel = (int32_t) n_kv;
    std::set<int64_t> all_pad_reps_across_steps;

    // Safe read cell is token (q=0, t=0)'s cell.
    const int64_t expected_safe_cell = (int64_t) gt_cells[seq_ids[0]][effective_prior[0]].second;

    // Expected seq_pool_start in ascending seq_id order (same as kpool_layout loop).
    std::vector<llama_seq_id> sorted_seqs = seq_ids;
    std::sort(sorted_seqs.begin(), sorted_seqs.end());
    std::map<llama_seq_id, uint32_t> seq_pool_start;
    uint32_t n_pool_ub_gt = 0;
    for (llama_seq_id s : sorted_seqs) {
        seq_pool_start[s] = n_pool_ub_gt;
        n_pool_ub_gt += (uint32_t) gt_cells[s].size() / kpool;
    }

    for (uint32_t step = 0; step < n_steps; ++step) {
        const uint32_t n_tok_s = (step == 0) ? n_step0 : n_seq;
        const uint32_t n_new_g = mctx_hyb->get_n_kpool_new_step(step);

        host_tensor_arena arena;
        ggml_tensor * k_idxs        = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I64, n_tok_s);
        ggml_tensor * v_idxs        = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I64, n_tok_s);
        ggml_tensor * pool_cells    = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, n_pool);
        ggml_tensor * pool_idxs     = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * pool_mask     = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_F32, n_pool, n_tok_s);
        ggml_tensor * tail_idxs     = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_I32, kpool - 1, n_tok_s);
        ggml_tensor * new_pool_idxs = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_I32, kpool, n_new_g);
        ggml_tensor * new_pool_rep  = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I64, n_new_g);
        ggml_tensor * new_pool_pos  = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, 4 * n_new_g);
        if (!arena.alloc()) {
            fprintf(stderr, "[FAIL] %s: arena alloc failed\n", case_name);
            return false;
        }

        mctx_hyb->set_input_attn_idxs_step(step, k_idxs, v_idxs, &ubatch);
        mctx_hyb->set_input_kpool_step(
            step, pool_cells, pool_idxs, pool_mask, tail_idxs,
            new_pool_idxs, new_pool_rep, new_pool_pos, &ubatch);

        // 1. Verify k_idxs == v_idxs match exact physical KV cell of each token in this step.
        const int64_t * kdata = (const int64_t *) k_idxs->data;
        const int64_t * vdata = (const int64_t *) v_idxs->data;
        if (step == 0) {
            uint32_t local_i = 0;
            for (uint32_t q = 0; q < n_seq; ++q) {
                const llama_seq_id s_q = seq_ids[q];
                for (uint32_t j = 0; j <= n_keep_seq[q]; ++j) {
                    const uint32_t rank = effective_prior[q] + j;
                    const int64_t exp_c = (int64_t) gt_cells[s_q][rank].second;
                    if (kdata[local_i] != exp_c || vdata[local_i] != exp_c) {
                        fprintf(stderr, "[FAIL] %s step 0: k_idxs[%u]=%lld != exp=%lld\n",
                                case_name, local_i, (long long) kdata[local_i], (long long) exp_c);
                        return false;
                    }
                    ++local_i;
                }
            }
        } else {
            for (uint32_t q = 0; q < n_seq; ++q) {
                const llama_seq_id s_q = seq_ids[q];
                const uint32_t rank = effective_prior[q] + n_keep_seq[q] + step;
                const int64_t exp_c = (int64_t) gt_cells[s_q][rank].second;
                if (kdata[q] != exp_c || vdata[q] != exp_c) {
                    fprintf(stderr, "[FAIL] %s step %u: k_idxs[%u]=%lld != exp=%lld\n",
                            case_name, step, q, (long long) kdata[q], (long long) exp_c);
                    return false;
                }
            }
        }

        // 2. Verify pool_cells and pool_idxs for every pool slot (live vs future-step vs padded).
        const int32_t * pcell = (const int32_t *) pool_cells->data;
        const int32_t * pidx  = (const int32_t *) pool_idxs->data;
        for (llama_seq_id s : sorted_seqs) {
            const auto & cells = gt_cells[s];
            const uint32_t n_ps = (uint32_t) cells.size() / kpool;
            const uint32_t p0   = seq_pool_start[s];
            for (uint32_t pi = 0; pi < n_ps; ++pi) {
                const uint32_t ip = p0 + pi;
                const uint32_t done_s = gt_pool_done_step[{ s, pi }];
                if (done_s <= step) {
                    const int32_t exp_rep = (int32_t) cells[pi * kpool + kpool - 1].second;
                    if (pcell[ip] != exp_rep) {
                        fprintf(stderr, "[FAIL] %s step %u: pool_cells[%u]=%d != exp_rep=%d\n",
                                case_name, step, ip, pcell[ip], exp_rep);
                        return false;
                    }
                    for (uint32_t k = 0; k < kpool; ++k) {
                        const int32_t exp_m = (int32_t) cells[pi * kpool + k].second;
                        if (pidx[ip * kpool + k] != exp_m) {
                            fprintf(stderr, "[FAIL] %s step %u: pool_idxs[%u,%u]=%d != exp=%d\n",
                                    case_name, step, ip, k, pidx[ip * kpool + k], exp_m);
                            return false;
                        }
                    }
                } else {
                    if (pcell[ip] != (int32_t) expected_safe_cell) {
                        fprintf(stderr, "[FAIL] %s step %u: future pool_cells[%u]=%d != safe=%lld\n",
                                case_name, step, ip, pcell[ip], (long long) expected_safe_cell);
                        return false;
                    }
                    for (uint32_t k = 0; k < kpool; ++k) {
                        if (pidx[ip * kpool + k] != sentinel) {
                            fprintf(stderr, "[FAIL] %s step %u: future pool_idxs[%u,%u]=%d != sentinel=%d\n",
                                    case_name, step, ip, k, pidx[ip * kpool + k], sentinel);
                            return false;
                        }
                    }
                }
            }
        }
        for (uint32_t ip = n_pool_ub_gt; ip < n_pool; ++ip) {
            if (pcell[ip] != (int32_t) expected_safe_cell) {
                fprintf(stderr, "[FAIL] %s step %u: pad pool_cells[%u]=%d != safe=%lld\n",
                        case_name, step, ip, pcell[ip], (long long) expected_safe_cell);
                return false;
            }
            for (uint32_t k = 0; k < kpool; ++k) {
                if (pidx[ip * kpool + k] != sentinel) {
                    fprintf(stderr, "[FAIL] %s step %u: pad pool_idxs[%u,%u]=%d != sentinel\n",
                            case_name, step, ip, k, pidx[ip * kpool + k]);
                    return false;
                }
            }
        }

        // 3. Verify pool_mask and tail_idxs for EVERY token in this step.
        const float   * pmask = (const float *) pool_mask->data;
        const int32_t * tidx  = (const int32_t *) tail_idxs->data;
        for (uint32_t i = 0; i < n_tok_s; ++i) {
            llama_seq_id s_i = -1;
            uint32_t rank_i = 0;
            if (step == 0) {
                uint32_t cur = 0;
                for (uint32_t q = 0; q < n_seq; ++q) {
                    const uint32_t len_s0 = n_keep_seq[q] + 1;
                    if (i < cur + len_s0) {
                        s_i = seq_ids[q];
                        rank_i = effective_prior[q] + (i - cur);
                        break;
                    }
                    cur += len_s0;
                }
            } else {
                s_i = seq_ids[i];
                rank_i = effective_prior[i] + n_keep_seq[i] + step;
            }

            const uint32_t p0_s = seq_pool_start[s_i];
            const uint32_t n_ps = (uint32_t) gt_cells[s_i].size() / kpool;
            const uint32_t nv_max = std::min<uint32_t>(n_ps, (rank_i + 1) / kpool);

            for (uint32_t ip = 0; ip < n_pool; ++ip) {
                bool exp_vis = false;
                if (ip >= p0_s && ip < p0_s + nv_max) {
                    const uint32_t pi = ip - p0_s;
                    if (gt_pool_done_step[{ s_i, pi }] <= step) {
                        exp_vis = true;
                    }
                }
                const float val = pmask[(size_t) i * n_pool + ip];
                const bool got_vis = (val == 0.0f);
                const bool got_drop = std::isinf(val) && val < 0.0f;
                if (exp_vis ? !got_vis : !got_drop) {
                    fprintf(stderr, "[FAIL] %s step %u tok %u pool %u: mask=%f exp_vis=%d\n",
                            case_name, step, i, ip, val, (int) exp_vis);
                    return false;
                }
            }

            const uint32_t n_tail = (rank_i + 1) % kpool;
            for (uint32_t k = 0; k < kpool - 1; ++k) {
                const int32_t exp_t = (k < n_tail) ? (int32_t) gt_cells[s_i][rank_i - k].second : sentinel;
                const int32_t got_t = tidx[(size_t) i * (kpool - 1) + k];
                if (got_t != exp_t) {
                    fprintf(stderr, "[FAIL] %s step %u tok %u tail %u: got=%d exp=%d\n",
                            case_name, step, i, k, got_t, exp_t);
                    return false;
                }
            }
        }

        // 4. Verify new_pool_idxs, new_pool_rep, new_pool_pos:
        //    - real entries match completed pools for this step
        //    - padding entries read safe_read_cell and scatter to globally distinct non-rep cells
        const int32_t * nidx = (const int32_t *) new_pool_idxs->data;
        const int64_t * nrep = (const int64_t *) new_pool_rep->data;
        const int32_t * npos = (const int32_t *) new_pool_pos->data;

        std::set<int64_t> step_reps;
        uint32_t n_real_found = 0;
        for (uint32_t i = 0; i < n_new_g; ++i) {
            const int64_t rep = nrep[i];
            if (rep < 0 || rep >= (int64_t) kv_size) {
                fprintf(stderr, "[FAIL] %s step %u: new_pool_rep[%u]=%lld out of bounds\n",
                        case_name, step, i, (long long) rep);
                return false;
            }
            if (!step_reps.insert(rep).second) {
                fprintf(stderr, "[FAIL] %s step %u: duplicate new_pool_rep=%lld\n",
                        case_name, step, (long long) rep);
                return false;
            }
            if (all_real_reps.count(rep)) {
                ++n_real_found;
                // Find the real pool and verify its members, done_step == step, and first member pos.
                bool matched = false;
                for (llama_seq_id s : sorted_seqs) {
                    const auto & cells = gt_cells[s];
                    const uint32_t n_ps = (uint32_t) cells.size() / kpool;
                    for (uint32_t pi = 0; pi < n_ps; ++pi) {
                        const uint32_t j = pi * kpool;
                        if ((int64_t) cells[j + kpool - 1].second == rep) {
                            if (gt_pool_done_step[{ s, pi }] != step) {
                                fprintf(stderr, "[FAIL] %s step %u: pool rep=%lld scheduled in wrong step (done=%u)\n",
                                        case_name, step, (long long) rep, gt_pool_done_step[{ s, pi }]);
                                return false;
                            }
                            for (uint32_t k = 0; k < kpool; ++k) {
                                if (nidx[(size_t) i * kpool + k] != (int32_t) cells[j + k].second) {
                                    fprintf(stderr, "[FAIL] %s step %u: new_pool_idxs mismatch\n", case_name, step);
                                    return false;
                                }
                            }
                            if (npos[0 * n_new_g + i] != cells[j].first || npos[3 * n_new_g + i] != cells[j].first) {
                                fprintf(stderr, "[FAIL] %s step %u: new_pool_pos mismatch\n", case_name, step);
                                return false;
                            }
                            matched = true;
                            break;
                        }
                    }
                    if (matched) {
                        break;
                    }
                }
                if (!matched) {
                    fprintf(stderr, "[FAIL] %s step %u: real rep=%lld not found\n", case_name, step, (long long) rep);
                    return false;
                }
            } else {
                // Padding entry: must read safe_read_cell and never collide with another step's pad rep.
                for (uint32_t k = 0; k < kpool; ++k) {
                    if (nidx[(size_t) i * kpool + k] != (int32_t) expected_safe_cell) {
                        fprintf(stderr, "[FAIL] %s step %u: pad new_pool_idxs[%u,%u]=%d != safe=%lld\n",
                                case_name, step, i, k, nidx[(size_t) i * kpool + k], (long long) expected_safe_cell);
                        return false;
                    }
                }
                if (!all_pad_reps_across_steps.insert(rep).second) {
                    fprintf(stderr, "[FAIL] %s step %u: pad rep=%lld reused across steps\n",
                            case_name, step, (long long) rep);
                    return false;
                }
            }
        }

        // Verify EVERY newly completed pool in this ubatch whose done_step == step was included.
        uint32_t exp_min_real = 0;
        for (llama_seq_id s : sorted_seqs) {
            const auto & cells = gt_cells[s];
            const uint32_t n_ps = (uint32_t) cells.size() / kpool;
            for (uint32_t pi = 0; pi < n_ps; ++pi) {
                const uint32_t j = pi * kpool;
                bool touched = false;
                for (uint32_t k = 0; k < kpool; ++k) {
                    if (tok_step_map.count({ s, cells[j + k].first })) {
                        touched = true;
                        break;
                    }
                }
                if (touched && gt_pool_done_step[{ s, pi }] == step) {
                    ++exp_min_real;
                }
            }
        }
        if (n_real_found < exp_min_real) {
            fprintf(stderr, "[FAIL] %s step %u: missing new pools (got=%u < exp_min=%u)\n",
                    case_name, step, n_real_found, exp_min_real);
            return false;
        }
    }

    if (test_rollback_cleanup) {
        // Simulate cleanup_applied() rollback after post-apply failure.
        for (uint32_t q = 0; q < n_seq; ++q) {
            const llama_seq_id s_q = seq_ids[q];
            const llama_pos p_min = (llama_pos) effective_prior[q];
            if (!env.mem->seq_rm(s_q, p_min, -1)) {
                fprintf(stderr, "[FAIL] %s: rollback seq_rm failed for seq %d\n", case_name, (int) s_q);
                return false;
            }
        }
        const uint32_t used_rb = env.mem->get_mem_attn()->get_cells(0).get_used();
        const uint32_t used_idx_rb = env.mem->get_mem_idx()->get_cells(0).get_used();
        if (used_rb != used_before || used_idx_rb != used_before) {
            fprintf(stderr, "[FAIL] %s: rollback used=%u idx=%u != before=%u\n",
                    case_name, used_rb, used_idx_rb, used_before);
            return false;
        }
        for (uint32_t q = 0; q < n_seq; ++q) {
            const llama_pos exp_max = effective_prior[q] == 0 ? -1 : (llama_pos) effective_prior[q] - 1;
            if (env.mem->seq_pos_max(seq_ids[q]) != exp_max) {
                fprintf(stderr, "[FAIL] %s: rollback pos_max=%d != exp=%d\n",
                        case_name, (int) env.mem->seq_pos_max(seq_ids[q]), (int) exp_max);
                return false;
            }
        }
    } else {
        while (mctx_hyb->next()) {
        }
    }

    return true;
}

int main() {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);

    // 1. unroll_sinfo_map: variable-length unified + rejection of non-unified variable-length + invalid inputs.
    {
        using smap_t = llama_memory_hybrid_idx_context::unroll_sinfo_map;
        auto make_sinfo = [](const std::vector<llama_seq_id> & strm, const std::vector<std::vector<uint32_t>> & idxs) {
            llama_kv_cache::slot_info si;
            si.s0 = 0;
            si.s1 = 0;
            si.strm = strm;
            si.idxs = idxs;
            return si;
        };

        bool ok = true;
        // Variable unified: seq0 len=3, seq1 len=6 -> total=9
        {
            smap_t m;
            auto si = make_sinfo({ 0 }, { { 10, 11, 12, 20, 21, 22, 23, 24, 25 } });
            ok = ok && smap_t::init(si, std::vector<uint32_t>{ 3, 6 }, 1, m) && m.unified;
            ok = ok && m.seq_len == 0 && m.n_total == 9;
            ok = ok && si.idxs[m.stream_idx(0)][m.token_idx(0, 0)] == 10;
            ok = ok && si.idxs[m.stream_idx(0)][m.token_idx(0, 2)] == 12;
            ok = ok && si.idxs[m.stream_idx(1)][m.token_idx(1, 0)] == 20;
            ok = ok && si.idxs[m.stream_idx(1)][m.token_idx(1, 5)] == 25;
        }
        // Reject variable lengths on non-unified KV cache (n_stream_kv > 1).
        {
            smap_t m;
            auto si = make_sinfo({ 0, 1 }, { { 1, 2, 3 }, { 4, 5, 6 } });
            ok = ok && !smap_t::init(si, std::vector<uint32_t>{ 2, 4 }, 2, m);
            auto si_u = make_sinfo({ 0 }, { { 1, 2, 3, 4, 5, 6 } });
            ok = ok && !smap_t::init(si_u, std::vector<uint32_t>{ 2, 4 }, 2, m);
        }
        // Reject zero length, empty vector, uint32 overflow.
        {
            smap_t m;
            auto si = make_sinfo({ 0 }, { { 0, 1 } });
            ok = ok && !smap_t::init(si, std::vector<uint32_t>{}, 1, m);
            ok = ok && !smap_t::init(si, std::vector<uint32_t>{ 0, 2 }, 1, m);
            ok = ok && !smap_t::init(si, std::vector<uint32_t>{ 0xFFFFFFFFu, 1u }, 1, m);
        }
        check(ok, "unroll_sinfo_map_variable");
        printf("[%s] unroll_sinfo_map_variable\n", ok ? "PASS" : "FAIL");
    }

    // 2. Variable-length dual-slot MTP unroll across required pairs and kpool=4 boundaries!
    {
        const std::vector<std::pair<uint32_t, uint32_t>> pairs = {
            { 0, 1 }, { 0, 3 }, { 1, 3 }, { 2, 0 }, { 3, 2 }, { 1, 2 }, { 2, 1 }, { 2, 2 }
        };
        const std::vector<std::pair<uint32_t, uint32_t>> priors = {
            { 0, 0 }, { 3, 1 }, { 2, 3 }, { 1, 2 }, { 5, 6 }, { 7, 4 }
        };

        bool ok = true;
        int n_cases = 0;
        for (uint32_t n_steps : { 2u, 3u }) {
            for (const auto & pr : pairs) {
                for (const auto & pri : priors) {
                    char buf[128];
                    snprintf(buf, sizeof(buf), "dual_K%u_keep(%u,%u)_prior(%u,%u)",
                             n_steps, pr.first, pr.second, pri.first, pri.second);
                    const bool pass = run_unroll_case(
                        buf,
                        { 0, 1 },
                        { pri.first, pri.second },
                        { 0, 0 },
                        { pr.first, pr.second },
                        n_steps,
                        /* test_rollback_cleanup */ (n_cases % 5 == 0));
                    ok = ok && pass;
                    ++n_cases;
                }
            }
        }
        check(ok, "dual_slot_variable_kpool_matrix");
        printf("[%s] dual_slot_variable_kpool_matrix (%d cases)\n", ok ? "PASS" : "FAIL", n_cases);
    }

    // 3. Stale-pool rollback before variable-length unroll (simulating real verify rejection asymmetry)
    //    plus non-contiguous seq_ids ({2, 0}), 3-slot variable ({0, 2, 1}), and single-slot zero-regression.
    {
        bool ok = true;
        ok = ok && run_unroll_case("stale_rb_keep(0,3)",   { 0, 1 }, { 6, 9 }, { 2, 3 }, { 0, 3 }, 3, false);
        ok = ok && run_unroll_case("stale_rb_keep(3,2)",   { 0, 1 }, { 8, 5 }, { 1, 2 }, { 3, 2 }, 3, true);
        ok = ok && run_unroll_case("stale_rb_keep(2,0)",   { 0, 1 }, { 7, 4 }, { 3, 1 }, { 2, 0 }, 2, false);
        ok = ok && run_unroll_case("reversed_seqs_(2,0)",  { 2, 0 }, { 3, 5 }, { 0, 1 }, { 1, 3 }, 3, false);
        ok = ok && run_unroll_case("triple_slot_(0,2,1)",  { 0, 1, 2 }, { 3, 2, 7 }, { 0, 0, 1 }, { 0, 2, 1 }, 3, true);
        ok = ok && run_unroll_case("single_slot_keep3",    { 0 }, { 5 }, { 1 }, { 3 }, 3, false);
        check(ok, "stale_rollback_and_multi_slot_cases");
        printf("[%s] stale_rollback_and_multi_slot_cases\n", ok ? "PASS" : "FAIL");
    }

    // 3b. Multi-round alternating variable/equal unroll with asymmetric verify rollbacks on one live cache.
    {
        synthetic_mtp_env env(/* unified */ true, /* has_recr_layer */ false, /* kv_size */ 256, /* n_seq_max */ 4);
        llama_vocab vocab;
        bool ok = seed_sequence(env, vocab, 0, 0, 2) && seed_sequence(env, vocab, 1, 0, 3);

        uint32_t len0 = 2;
        uint32_t len1 = 3;
        struct round_spec {
            uint32_t k0;
            uint32_t k1;
            uint32_t n_steps;
            uint32_t rej0;
            uint32_t rej1;
        };
        const std::vector<round_spec> rounds = {
            { 0, 3, 3, 2, 1 }, // variable (0,3) -> reject 2 on slot0, 1 on slot1
            { 2, 1, 3, 0, 2 }, // variable (2,1) -> reject 0 on slot0, 2 on slot1
            { 1, 1, 3, 1, 1 }, // equal (1,1)    -> reject 1 on both
            { 3, 0, 2, 1, 0 }, // variable (3,0) -> reject 1 on slot0, 0 on slot1
            { 2, 3, 3, 2, 2 }, // variable (2,3) -> reject 2 on both
            { 0, 0, 2, 0, 0 }, // equal (0,0)
        };

        for (size_t r = 0; r < rounds.size() && ok; ++r) {
            const auto & rs = rounds[r];
            const bool eq = (rs.k0 == rs.k1);
            const uint32_t sl0 = rs.k0 + rs.n_steps;
            const uint32_t sl1 = rs.k1 + rs.n_steps;
            const uint32_t n_tot = sl0 + sl1;

            llama_batch_ext batch(n_tot, 0, 0, 4, env.mem.get(), 10000, 1);
            for (uint32_t t = 0; t < sl0; ++t) {
                int32_t idx = batch.add_token(0);
                batch.set_token_id(idx, (llama_token) (100 + r * 20 + t));
                llama_pos p[4] = { (llama_pos) (len0 + t), 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_token_state_row(idx, (int32_t) t);
                batch.set_output(idx, t == rs.k0);
            }
            for (uint32_t t = 0; t < sl1; ++t) {
                int32_t idx = batch.add_token(1);
                batch.set_token_id(idx, (llama_token) (200 + r * 20 + t));
                llama_pos p[4] = { (llama_pos) (len1 + t), 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_token_state_row(idx, (int32_t) (10 + t));
                batch.set_output(idx, t == rs.k1);
            }

            llama_batch_allocr balloc(1, false);
            ok = ok && balloc.init(batch, vocab, false);
            auto mctx = eq ? env.mem->init_batch(balloc, 512, false)
                           : env.mem->init_batch_mtp_unroll(balloc, 512);
            ok = ok && mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS;
            auto * mctx_hyb = ok ? dynamic_cast<llama_memory_hybrid_idx_context *>(mctx.get()) : nullptr;
            ok = ok && mctx_hyb != nullptr && mctx_hyb->has_single_ubatch();
            const std::vector<uint32_t> nk = { rs.k0, rs.k1 };
            ok = ok && mctx_hyb->can_kpool_unroll(rs.n_steps, nk, mctx_hyb->get_ubatch());
            ok = ok && mctx_hyb->apply();
            ok = ok && mctx_hyb->kpool_build_unroll(rs.n_steps, nk, mctx_hyb->get_ubatch());

            // Exercise set_input_attn_idxs_step + set_input_kpool_step on every step.
            const uint32_t n_pool = mctx_hyb->get_n_kpool();
            for (uint32_t s = 0; s < rs.n_steps && ok; ++s) {
                const uint32_t n_tok_s = (s == 0) ? (rs.k0 + rs.k1 + 2) : 2u;
                const uint32_t n_new_g = mctx_hyb->get_n_kpool_new_step(s);
                host_tensor_arena arena;
                ggml_tensor * ki = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I64, n_tok_s);
                ggml_tensor * pc = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, n_pool);
                ggml_tensor * pi = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_I32, 4, n_pool);
                ggml_tensor * pm = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_F16, n_pool, n_tok_s);
                ggml_tensor * ti = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_I32, 3, n_tok_s);
                ggml_tensor * ni = ggml_new_tensor_2d(arena.ctx, GGML_TYPE_I32, 4, n_new_g);
                ggml_tensor * nr = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I64, n_new_g);
                ggml_tensor * np = ggml_new_tensor_1d(arena.ctx, GGML_TYPE_I32, 4 * n_new_g);
                ok = ok && arena.alloc();
                if (ok) {
                    mctx_hyb->set_input_attn_idxs_step(s, ki, ki, &mctx_hyb->get_ubatch());
                    mctx_hyb->set_input_kpool_step(s, pc, pi, pm, ti, ni, nr, np, &mctx_hyb->get_ubatch());
                }
            }
            if (ok) {
                while (mctx_hyb->next()) {
                }
            }

            len0 += sl0;
            len1 += sl1;
            ok = ok && env.mem->seq_pos_max(0) == (llama_pos) len0 - 1;
            ok = ok && env.mem->seq_pos_max(1) == (llama_pos) len1 - 1;

            if (rs.rej0 > 0) {
                len0 -= rs.rej0;
                ok = ok && env.mem->seq_rm(0, (llama_pos) len0, -1);
            }
            if (rs.rej1 > 0) {
                len1 -= rs.rej1;
                ok = ok && env.mem->seq_rm(1, (llama_pos) len1, -1);
            }
            ok = ok && env.mem->get_mem_attn()->get_cells(0).get_used() == len0 + len1;
            ok = ok && env.mem->get_mem_idx()->get_cells(0).get_used()  == len0 + len1;
            ok = ok && env.mem->seq_pos_max(0) == (llama_pos) len0 - 1;
            ok = ok && env.mem->seq_pos_max(1) == (llama_pos) len1 - 1;
        }
        check(ok, "multi_round_alternating_var_equal_rollback");
        printf("[%s] multi_round_alternating_var_equal_rollback\n", ok ? "PASS" : "FAIL");
    }

    // 4. Graph reuse key (llm_mtp_unroll_cfg & llm_graph_params::allow_reuse) mismatch rejection!
    {
        bool ok = true;
        const llm_mtp_unroll_cfg cfg_1_2 = { 3, 2, 0, 5, { 1, 2 } };
        const llm_mtp_unroll_cfg cfg_2_1 = { 3, 2, 0, 5, { 2, 1 } };
        const llm_mtp_unroll_cfg cfg_1_1 = { 3, 2, 1, 4, { 1, 1 } };
        const llm_mtp_unroll_cfg cfg_0_2 = { 3, 2, 0, 4, { 0, 2 } };
        const llm_mtp_unroll_cfg cfg_1_3 = { 3, 2, 0, 6, { 1, 3 } };

        ok = ok && (cfg_1_2 != cfg_2_1);
        ok = ok && (cfg_1_1 != cfg_0_2);
        ok = ok && (cfg_1_2 != cfg_1_3);
        ok = ok && (cfg_1_2 == llm_mtp_unroll_cfg{ 3, 2, 0, 5, { 1, 2 } });

        auto make_gp = [](const llm_mtp_unroll_cfg & c, bool eq_seqs) {
            llm_graph_params gp = {};
            gp.n_outputs = c.n_seq;
            gp.mtp_unroll = c;
            gp.ubatch.b_equal_seqs = eq_seqs ? 1u : 0u;
            gp.ubatch.n_tokens = c.total_tokens();
            gp.ubatch.n_seq_tokens = eq_seqs ? (c.n_keep + c.n_steps) : 1u;
            gp.ubatch.n_seqs = eq_seqs ? c.n_seq : c.total_tokens();
            gp.ubatch.n_seqs_unq = c.n_seq;
            static llama_token dummy_tok = 1;
            gp.ubatch.token = &dummy_tok;
            return gp;
        };

        // Same n_step0_tok (5) and same n_tokens (9), but (1,2) vs (2,1) MUST NOT reuse!
        const auto gp_1_2 = make_gp(cfg_1_2, false);
        const auto gp_2_1 = make_gp(cfg_2_1, false);
        ok = ok && !gp_1_2.allow_reuse(gp_2_1);
        ok = ok &&  gp_1_2.allow_reuse(make_gp(cfg_1_2, false));

        // Same n_step0_tok (4) and same n_tokens (8), but (1,1) vs (0,2) MUST NOT reuse!
        const auto gp_1_1 = make_gp(cfg_1_1, true);
        const auto gp_0_2 = make_gp(cfg_0_2, false);
        ok = ok && !gp_1_1.allow_reuse(gp_0_2);
        ok = ok && !gp_0_2.allow_reuse(gp_1_1);

        // Different total tokens (1,2) vs (1,3) MUST NOT reuse!
        ok = ok && !gp_1_2.allow_reuse(make_gp(cfg_1_3, false));

        check(ok, "graph_reuse_key_rejection");
        printf("[%s] graph_reuse_key_rejection\n", ok ? "PASS" : "FAIL");
    }

    // 5. Negative / invalid-input error paths (non-unified, non-empty recr, shared seq_cp, API guards).
    {
        bool ok = true;
        llama_vocab vocab;

        // 5a. Non-unified KV cache must reject init_batch_mtp_unroll with nullptr.
        {
            synthetic_mtp_env env(/* unified */ false, /* has_recr_layer */ false);
            llama_batch_ext batch(7, 0, 0, 4, env.mem.get(), 1000, 1);
            for (int t = 0; t < 3; ++t) {
                int32_t idx = batch.add_token(0);
                batch.set_token_id(idx, 10 + t);
                llama_pos p[4] = { t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 0);
            }
            for (int t = 0; t < 4; ++t) {
                int32_t idx = batch.add_token(1);
                batch.set_token_id(idx, 20 + t);
                llama_pos p[4] = { t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 1);
            }
            llama_batch_allocr balloc(1, false);
            ok = ok && balloc.init(batch, vocab, false);
            auto mctx = env.mem->init_batch_mtp_unroll(balloc, 512);
            ok = ok && (mctx == nullptr);
        }

        // 5b. Non-empty recurrent component must reject init_batch_mtp_unroll with nullptr.
        {
            synthetic_mtp_env env(/* unified */ true, /* has_recr_layer */ true);
            llama_batch_ext batch(7, 0, 0, 4, env.mem.get(), 1000, 1);
            for (int t = 0; t < 3; ++t) {
                int32_t idx = batch.add_token(0);
                batch.set_token_id(idx, 10 + t);
                llama_pos p[4] = { t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 0);
            }
            for (int t = 0; t < 4; ++t) {
                int32_t idx = batch.add_token(1);
                batch.set_token_id(idx, 20 + t);
                llama_pos p[4] = { t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 1);
            }
            llama_batch_allocr balloc(1, false);
            ok = ok && balloc.init(batch, vocab, false);
            auto mctx = env.mem->init_batch_mtp_unroll(balloc, 512);
            ok = ok && (mctx == nullptr);
        }

        // 5c. Shared KV cells (via seq_cp) must be rejected by can_kpool_unroll.
        {
            synthetic_mtp_env env(/* unified */ true, /* has_recr_layer */ false);
            ok = ok && seed_sequence(env, vocab, 0, 0, 4);
            env.mem->seq_cp(0, 1, -1, -1);

            llama_batch_ext batch(7, 0, 0, 4, env.mem.get(), 1000, 1);
            for (int t = 0; t < 3; ++t) {
                int32_t idx = batch.add_token(0);
                batch.set_token_id(idx, 10 + t);
                llama_pos p[4] = { 4 + t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 0);
            }
            for (int t = 0; t < 4; ++t) {
                int32_t idx = batch.add_token(1);
                batch.set_token_id(idx, 20 + t);
                llama_pos p[4] = { 4 + t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 1);
            }
            llama_batch_allocr balloc(1, false);
            ok = ok && balloc.init(batch, vocab, false);
            auto mctx = env.mem->init_batch_mtp_unroll(balloc, 512);
            ok = ok && mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS;
            if (mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
                auto * mctx_hyb = dynamic_cast<llama_memory_hybrid_idx_context *>(mctx.get());
                ok = ok && mctx_hyb != nullptr;
                ok = ok && !mctx_hyb->can_kpool_unroll(3, std::vector<uint32_t>{ 0, 1 }, mctx_hyb->get_ubatch());
            }
        }

        // 5d. Public C API null/invalid parameter guards.
        {
            llama_token toks[4] = { LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL, LLAMA_TOKEN_NULL };
            const int32_t neg_keep[2] = { 1, -1 };
            const int32_t ovf_keep[2] = { std::numeric_limits<int32_t>::max(), 0 };
            llama_mtp_unroll_params p_neg = { 2, 2, 0, 2, neg_keep };
            llama_mtp_unroll_params p_ovf = { 2, 2, 0, 2, ovf_keep };
            llama_mtp_unroll_out uo = { toks };
            ok = ok && llama_process_mtp_unroll(nullptr, nullptr, &p_neg, &uo) == -1;
            ok = ok && llama_process_mtp_unroll(nullptr, nullptr, &p_ovf, &uo) == -1;
            ok = ok && llama_process_mtp_unroll(nullptr, nullptr, nullptr, &uo) == -1;
        }

        // 5e. Shared KV cells exceeding kpool_n_max() must NOT flip kpool_shared / kpool_reserve_stale().
        {
            synthetic_mtp_env env(/* unified */ true, /* has_recr_layer */ false, /* kv_size */ 16, /* n_seq_max */ 4);
            const uint32_t kpool_max_before = env.mem->kpool_n_max();
            ok = ok && kpool_max_before == 4u;
            ok = ok && !env.mem->kpool_reserve_stale();
            ok = ok && seed_sequence(env, vocab, 0, 0, 8);
            env.mem->seq_cp(0, 1, -1, -1);

            // 8 shared cells -> 2+2 = 4 pools before; +3 on seq0 and +4 on seq1 -> 2+3 = 5 pools > kpool_n_max (4).
            llama_batch_ext batch(7, 0, 0, 4, env.mem.get(), 1000, 1);
            for (int t = 0; t < 3; ++t) {
                int32_t idx = batch.add_token(0);
                batch.set_token_id(idx, 10 + t);
                llama_pos p[4] = { 8 + t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 0);
            }
            for (int t = 0; t < 4; ++t) {
                int32_t idx = batch.add_token(1);
                batch.set_token_id(idx, 20 + t);
                llama_pos p[4] = { 8 + t, 0, 0, 0 };
                batch.set_token_pos(idx, p);
                batch.set_output(idx, t == 1);
            }
            llama_batch_allocr balloc(1, false);
            ok = ok && balloc.init(batch, vocab, false);
            auto mctx = env.mem->init_batch_mtp_unroll(balloc, 512);
            ok = ok && !env.mem->kpool_reserve_stale();
            ok = ok && env.mem->kpool_n_max() == kpool_max_before;
            ok = ok && mctx != nullptr && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS;
            if (mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
                auto * mctx_hyb = dynamic_cast<llama_memory_hybrid_idx_context *>(mctx.get());
                ok = ok && mctx_hyb != nullptr;
                ok = ok && !mctx_hyb->can_kpool_unroll(3, std::vector<uint32_t>{ 0, 1 }, mctx_hyb->get_ubatch());
            }
        }

        // 5f. Recurrent find_slot(!equal_seqs()): reject non-contiguous/non-monotonic spans and
        //     preserve head/cells/tails atomically on failure; handle shared-cell split with tight n_seq_max.
        {
            synthetic_mtp_env env(/* unified */ true, /* has_recr_layer */ false, /* kv_size */ 64, /* n_seq_max */ 2);
            auto * recr = env.mem->get_mem_recr();
            ok = ok && recr != nullptr && recr->is_empty() && recr->size == 2;

            // Helper to construct a minimal non-equal_seqs ubatch on stack buffers.
            auto make_var_ubatch = [](
                    std::vector<llama_pos> & pos_buf,
                    std::vector<int32_t> & n_seq_id_buf,
                    std::vector<llama_seq_id> & seq_val_buf,
                    std::vector<llama_seq_id *> & seq_ptr_buf,
                    const std::vector<std::pair<llama_seq_id, llama_pos>> & toks,
                    uint32_t n_seqs_unq) {
                const uint32_t nt = (uint32_t) toks.size();
                pos_buf.resize(nt);
                n_seq_id_buf.assign(nt, 1);
                seq_val_buf.resize(nt);
                seq_ptr_buf.resize(nt);
                for (uint32_t i = 0; i < nt; ++i) {
                    seq_val_buf[i] = toks[i].first;
                    pos_buf[i]     = toks[i].second;
                    seq_ptr_buf[i] = &seq_val_buf[i];
                }
                llama_ubatch ub = {};
                ub.b_equal_seqs = 0;
                ub.n_tokens     = nt;
                ub.n_seq_tokens = 1;
                ub.n_seqs       = nt;
                ub.n_seqs_unq   = n_seqs_unq;
                ub.pos          = pos_buf.data();
                ub.n_seq_id     = n_seq_id_buf.data();
                ub.seq_id       = seq_ptr_buf.data();
                return ub;
            };

            std::vector<llama_pos> pos_buf;
            std::vector<int32_t> n_seq_id_buf;
            std::vector<llama_seq_id> seq_val_buf;
            std::vector<llama_seq_id *> seq_ptr_buf;

            // Interleaved (non-contiguous) tokens for seq 0 must be rejected.
            {
                auto ub = make_var_ubatch(pos_buf, n_seq_id_buf, seq_val_buf, seq_ptr_buf,
                        { { 0, 0 }, { 1, 0 }, { 0, 1 } }, 2);
                ok = ok && !recr->find_slot(ub);
                ok = ok && recr->used == 0;
            }
            // Non-monotonic positions within seq 0 must be rejected.
            {
                auto ub = make_var_ubatch(pos_buf, n_seq_id_buf, seq_val_buf, seq_ptr_buf,
                        { { 0, 2 }, { 0, 1 } }, 1);
                ok = ok && !recr->find_slot(ub);
                ok = ok && recr->used == 0;
            }
            // Atomic failure on s > 0: cell 0 has shared {0, 1, 2} (needs 2 empty cells to split),
            // only 1 empty cell exists -> s=0 plans cell 2, s=1 fails -> head/cells/tails untouched!
            {
                synthetic_mtp_env env3(/* unified */ true, /* has_recr_layer */ false, /* kv_size */ 64, /* n_seq_max */ 3);
                auto * r3 = env3.mem->get_mem_recr();
                ok = ok && r3 != nullptr && r3->size == 3;
                r3->cells[0].seq_id = { 0, 1, 2 };
                r3->cells[0].pos    = 3;
                r3->cells[0].src    = 0;
                r3->cells[0].tail   = 0;
                r3->cells[1].seq_id = { 99 };
                r3->cells[1].pos    = 7;
                r3->cells[1].src    = 1;
                r3->cells[1].tail   = 0;
                r3->cells[2].tail   = 0;
                r3->head            = 1;
                r3->used            = 2;

                auto ub = make_var_ubatch(pos_buf, n_seq_id_buf, seq_val_buf, seq_ptr_buf,
                        { { 0, 4 }, { 1, 4 }, { 1, 5 }, { 2, 4 } }, 3);
                ok = ok && !r3->find_slot(ub);
                ok = ok && r3->head == 1 && r3->used == 2;
                ok = ok && r3->cells[0].seq_id == std::set<llama_seq_id>{ 0, 1, 2 };
                ok = ok && r3->cells[0].tail == 0 && r3->cells[1].tail == 0 && r3->cells[2].tail == 0;
                ok = ok && r3->cells[1].seq_id == std::set<llama_seq_id>{ 99 };
                ok = ok && r3->cells[2].is_empty();

                // Now free cell 1: shared {0, 1, 2} split into 3 distinct cells must succeed!
                r3->cells[1].seq_id.clear();
                r3->cells[1].pos = -1;
                r3->cells[1].src = -1;
                r3->used = 1;
                ok = ok && r3->find_slot(ub);
                ok = ok && r3->used == 3;
                ok = ok && r3->seq_pos_max(0) == 4 && r3->seq_pos_max(1) == 5 && r3->seq_pos_max(2) == 4;
            }
        }

        check(ok, "negative_and_invalid_input_paths");
        printf("[%s] negative_and_invalid_input_paths\n", ok ? "PASS" : "FAIL");
    }

    printf("test-mtp-unroll-var: %d failures\n", g_fails);
    return g_fails == 0 ? 0 : 1;
}
