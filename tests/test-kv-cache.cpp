#include "llama-kv-cache.h"
#include "llama-model.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    // Quest bounds follow physical occupancy, while mandatory rows follow sequence positions and the original mask.
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_embd_head_k_full = 256;
        model->hparams.n_embd_head_v_full = 256;
        model->hparams.n_head_arr.fill(8);
        model->hparams.n_head_kv_arr.fill(2);
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 70, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        kv.enable_quest();

        llama_seq_id seq = 0;
        std::vector<llama_pos> pos(70);
        std::vector<int32_t> n_seq_id(70, 1);
        std::vector<llama_seq_id *> seq_ids(70, &seq);
        for (int32_t i = 0; i < 70; ++i) {
            pos[i] = 69 - i;
        }
        llama_ubatch ubatch = {};
        ubatch.n_tokens = ubatch.n_seq_tokens = 70;
        ubatch.n_seqs = ubatch.n_seqs_unq = ubatch.n_pos = 1;
        ubatch.pos = pos.data();
        ubatch.n_seq_id = n_seq_id.data();
        ubatch.seq_id = seq_ids.data();
        ubatch.seq_id_unq = &seq;
        auto sinfo = kv.find_slot(ubatch, false);
        GGML_ASSERT(!sinfo.empty());
        kv.apply_ubatch(sinfo, ubatch);

        std::vector<ggml_fp16_t> keys(256*2*70);
        for (int32_t r = 0; r < 70; ++r) {
            for (int32_t h = 0; h < 2; ++h) {
                for (int32_t d = 0; d < 256; ++d) {
                    keys[(r*2 + h)*256 + d] = ggml_fp32_to_fp16(r + 100*h + d/512.0f);
                }
            }
        }
        ggml_backend_tensor_set(kv.get_k_storage(0), keys.data(), 0, keys.size()*sizeof(ggml_fp16_t));

        ggml_context_ptr ctx(ggml_init({ 32*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        auto * pages = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 70);
        auto * forced = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_I32, 68, 1, 1, 1);
        auto * mask = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, 70, 1, 1, 1);
        auto * update = kv.build_quest_update(ctx.get(), 0, nullptr, pages, sinfo);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, update);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buffer);
        ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
        GGML_ASSERT(backend);

        kv.set_input_quest_pages(pages, &sinfo);
        auto * page_data = static_cast<int32_t *>(pages->data);
        GGML_ASSERT(page_data[0] == 0 && page_data[1] == 0xffff);
        GGML_ASSERT(page_data[8] == 4 && page_data[9] == 0x3f && page_data[10] == -1);
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        std::vector<ggml_fp16_t> bounds(ggml_nelements(update));
        ggml_backend_tensor_get(update, bounds.data(), 0, ggml_nbytes(update));
        for (int32_t h = 0; h < 2; ++h) {
            for (int32_t d = 0; d < 256; ++d) {
                GGML_ASSERT(bounds[(h*5)*512 + d] == keys[h*256 + d]);
                GGML_ASSERT(bounds[(h*5)*512 + 256 + d] == keys[(15*2 + h)*256 + d]);
                GGML_ASSERT(bounds[(h*5 + 4)*512 + 256 + d] == keys[(69*2 + h)*256 + d]);
            }
        }

        std::vector<ggml_fp16_t> mask_data(70, ggml_fp32_to_fp16(0.0f));
        mask_data[0] = ggml_fp32_to_fp16(-INFINITY);
        ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
        ubatch.n_tokens = ubatch.n_seq_tokens = 1;
        kv.set_input_quest_forced(forced, mask, &ubatch);
        const auto * forced_data = static_cast<const int32_t *>(forced->data);
        for (int32_t i = 0; i < 4; ++i) {
            GGML_ASSERT(forced_data[i] == 69 - i);
        }
        for (int32_t i = 4; i < 68; ++i) {
            GGML_ASSERT(forced_data[i] == 68 - i);
        }

        kv.seq_cp(0, 1, -1, -1);
        GGML_ASSERT(!kv.get_has_quest_dirty());
        kv.seq_rm(0, 69, 70);
        GGML_ASSERT(!kv.get_has_quest_dirty());
        kv.seq_rm(1, 69, 70);
        GGML_ASSERT(kv.get_has_quest_dirty());
        kv.set_input_quest_pages(pages, nullptr);
        GGML_ASSERT(page_data[0] == 0 && page_data[1] == 0xfffe && page_data[2] == -1);
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(update, bounds.data(), 0, ggml_nbytes(update));
        for (int32_t h = 0; h < 2; ++h) {
            for (int32_t d = 0; d < 256; ++d) {
                GGML_ASSERT(bounds[(h*5)*512 + d] == keys[(2 + h)*256 + d]);
                GGML_ASSERT(bounds[(h*5)*512 + 256 + d] == keys[(15*2 + h)*256 + d]);
            }
        }

        pos[0] = 100;
        auto overwrite = kv.find_slot(ubatch, false);
        GGML_ASSERT(!overwrite.empty() && overwrite.head() == 0);
        kv.apply_ubatch(overwrite, ubatch);
        for (int32_t h = 0; h < 2; ++h) {
            for (int32_t d = 0; d < 256; ++d) {
                keys[h*256 + d] = ggml_fp32_to_fp16(1000 + 100*h + d/512.0f);
            }
        }
        ggml_backend_tensor_set(kv.get_k_storage(0), keys.data(), 0, 512*sizeof(ggml_fp16_t));
        kv.set_input_quest_pages(pages, &overwrite);
        GGML_ASSERT(page_data[0] == 0 && page_data[1] == 0xffff && page_data[2] == -1);
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(update, bounds.data(), 0, ggml_nbytes(update));
        for (int32_t h = 0; h < 2; ++h) {
            for (int32_t d = 0; d < 256; ++d) {
                GGML_ASSERT(bounds[(h*5)*512 + d] == keys[(2 + h)*256 + d]);
                GGML_ASSERT(bounds[(h*5)*512 + 256 + d] == keys[h*256 + d]);
            }
        }
        kv.clear(false);
        GGML_ASSERT(!kv.get_has_quest_dirty());
    }

    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_head_arr.fill(8);
        model->hparams.n_head_kv_arr.fill(2);
        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, false, 17, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        kv.enable_quest();
        llama_seq_id seq = 1;
        llama_seq_id * seq_ptr = &seq;
        llama_pos pos = 0;
        int32_t n_seq_id = 1;
        llama_ubatch ubatch = {};
        ubatch.n_tokens = ubatch.n_seq_tokens = ubatch.n_seqs = ubatch.n_seqs_unq = ubatch.n_pos = 1;
        ubatch.pos = &pos;
        ubatch.n_seq_id = &n_seq_id;
        ubatch.seq_id = &seq_ptr;
        ubatch.seq_id_unq = &seq;
        const auto sinfo = kv.find_slot(ubatch, false);
        GGML_ASSERT(!sinfo.empty() && sinfo.s0 == 1);
        kv.apply_ubatch(sinfo, ubatch);
        std::vector<ggml_fp16_t> keys(8, ggml_fp32_to_fp16(7.0f));
        ggml_backend_tensor_set(kv.get_k_storage(0), keys.data(), kv.get_k_storage(0)->nb[2], keys.size()*sizeof(ggml_fp16_t));
        ggml_context_ptr ctx(ggml_init({ 16*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
        auto * pages = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 1);
        auto * update = kv.build_quest_update(ctx.get(), 0, nullptr, pages, sinfo);
        auto * graph = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(graph, update);
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buffer);
        ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
        GGML_ASSERT(backend);
        kv.set_input_quest_pages(pages, &sinfo);
        const auto * data = static_cast<const int32_t *>(pages->data);
        GGML_ASSERT(data[0] == 0 && data[1] == 1);
        GGML_ASSERT(ggml_backend_graph_compute(backend.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_fp16_t bounds[8];
        ggml_backend_tensor_get(update, bounds, 0, sizeof(bounds));
        for (auto bound : bounds) {
            GGML_ASSERT(bound == ggml_fp32_to_fp16(7.0f));
        }
    }

    llama_backend_free();
    return 0;
}
