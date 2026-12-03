#include "generate.hpp"

#include "backend.hpp"
#include "common.hpp"
#include "ggml_extend.hpp"

#include "ggml-backend.h"
#include "ggml.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace mt {

// Host-side fallback for embed_rows_f32: fetch each selected row's raw bytes
// from the (possibly device) weight buffer via ggml_backend_tensor_get and
// dequantize on the CPU with the type's to_float trait. This is the reference
// dequantization, so results match the get_rows graph path. Needed because
// ggml's GPU backends implement GET_ROWS only for a subset of quant types
// (CUDA has no K-quant get_rows kernels as of ggml 0.15) and submitting the
// op anyway GGML_ABORTs the whole process (mudler/LocalAI#10862).
static bool embed_rows_f32_host(struct ggml_tensor* tok, const int32_t* ids,
                                int n_ids, int hidden,
                                std::vector<float>* out) {
    const ggml_type type = tok->type;
    const ggml_type_traits* traits = ggml_get_type_traits(type);
    if (type != GGML_TYPE_F32 && (!traits || !traits->to_float)) {
        MT_LOGE("embed_rows_f32_host: no to_float for type %s",
                ggml_type_name(type));
        return false;
    }
    if (!tok->buffer) {
        MT_LOGE("embed_rows_f32_host: token_embd has no buffer");
        return false;
    }
    // The flat per-row offset math below needs dense rows.
    const size_t row_bytes = ggml_row_size(type, tok->ne[0]);
    if (tok->nb[1] != row_bytes) {
        MT_LOGE("embed_rows_f32_host: token_embd rows are not dense");
        return false;
    }
    for (int p = 0; p < n_ids; ++p) {
        if (ids[p] < 0 || ids[p] >= tok->ne[1]) {
            MT_LOGE("embed_rows_f32_host: token id %d out of range", (int)ids[p]);
            return false;
        }
    }
    out->resize((size_t)n_ids * (size_t)hidden);
    std::vector<uint8_t> raw(row_bytes);
    for (int p = 0; p < n_ids; ++p) {
        ggml_backend_tensor_get(tok, raw.data(), (size_t)ids[p] * row_bytes,
                                row_bytes);
        float* dst = out->data() + (size_t)p * (size_t)hidden;
        if (type == GGML_TYPE_F32) {
            std::memcpy(dst, raw.data(), (size_t)hidden * sizeof(float));
        } else {
            traits->to_float(raw.data(), dst, hidden);
        }
    }
    return true;
}

bool embed_rows_f32(struct ggml_tensor* tok, const int32_t* ids,
                    int n_ids, int hidden, std::vector<float>* out) {
    if (!tok || !ids || n_ids <= 0 || hidden <= 0 || tok->ne[0] != hidden || !out) return false;

    const bool host = htp_enabled();
    static const bool direct_gather = [] {
        const char* value = std::getenv("MTD_HTP_HOST_GATHER");
        return value && std::strcmp(value, "1") == 0;
    }();
    // The HTP model loader keeps the tied table in its original CPU layout.
    // Reading its rows directly avoids building a CPU graph for each token.
    if (host && direct_gather && tok->buffer && ggml_backend_buffer_is_host(tok->buffer)) {
        return embed_rows_f32_host(tok, ids, n_ids, hidden, out);
    }

    const size_t max_nodes = 8;
    size_t buf_sz = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead() +
                    (1u << 16);
    std::vector<uint8_t> buf(buf_sz);
    GgmlCtxPtr cctx = make_ctx_buf(buf.data(), buf.size(), /*no_alloc=*/true);
    ggml_context* ctx = cctx.get();
    if (!ctx) return false;

    struct ggml_tensor* idt = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);
    ggml_set_input(idt);
    struct ggml_tensor* rows = ggml_get_rows(ctx, tok, idt);  // [hidden, n_ids] F32
    ggml_set_output(rows);

    // GPU backends support GET_ROWS only for a subset of src types (ggml's
    // CUDA backend aborts on K-quants), so ask first and dequantize the rows
    // on the host when the op can't run on the active backend.
    if (!host && !ggml_backend_supports_op(backend(), rows)) {
        static std::once_flag warn_once;
        std::call_once(warn_once, [&] {
            MT_LOGW("embed lookup: %s GET_ROWS unsupported on %s backend, "
                    "using host-side dequant",
                    ggml_type_name(tok->type), backend_name());
        });
        return embed_rows_f32_host(tok, ids, n_ids, hidden, out);
    }

    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, rows);

    const bool ok = compute_graph_with_inputs(gf, [&]() {
        ggml_backend_tensor_set(idt, ids, 0, (size_t)n_ids * sizeof(int32_t));
    }, host ? GraphTarget::Host : GraphTarget::Primary);
    if (!ok) return false;
    return read_tensor_f32(rows, out);
}

std::vector<float> fuse_embeds(ModelLoader& m,
                               const std::vector<int32_t>& input_ids,
                               const std::vector<float>& audio_embeds,
                               int n_audio, int hidden, int audio_token_id) {
    std::vector<float> out;
    if (hidden <= 0) {
        MT_LOGE("fuse_embeds: invalid hidden=%d", hidden);
        return out;
    }
    struct ggml_tensor* tok = m.tensor("token_embd.weight");
    if (!tok) {
        MT_LOGE("fuse_embeds: missing token_embd.weight");
        return out;
    }
    // token_embd.weight ne=[hidden, vocab]: column t is the embedding of token
    // id t, laid out feature-fastest (token_embd_data[t*hidden + h]).
    if ((int)tok->ne[0] != hidden) {
        MT_LOGE("fuse_embeds: token_embd hidden %lld != %d",
                (long long)tok->ne[0], hidden);
        return out;
    }
    const int64_t vocab = tok->ne[1];
    const size_t  seq   = input_ids.size();
    if (seq == 0) return out;

    // Validate ids before the get_rows lookup (out-of-range ids would read
    // garbage rows).
    for (size_t p = 0; p < seq; ++p) {
        int32_t t = input_ids[p];
        if (t < 0 || t >= vocab) {
            MT_LOGE("fuse_embeds: input_ids[%zu]=%d out of range [0,%lld)",
                    p, t, (long long)vocab);
            return out;
        }
    }

    // 1) Embed lookup via ggml_get_rows: dequantizes rows for ANY token_embd
    //    type (F32/F16/quant) and returns F32 rows [hidden, seq]. On an F32
    //    token_embd this is bit-identical to the old raw column copy.
    if (!embed_rows_f32(tok, input_ids.data(), (int)seq, hidden, &out)) {
        MT_LOGE("fuse_embeds: get_rows lookup failed");
        out.clear();
        return out;
    }

    // 2) Audio injection (masked_scatter): walk positions in increasing index;
    //    the k-th position with id==audio_token_id gets audio_embeds row k.
    int k = 0;
    for (size_t p = 0; p < seq; ++p) {
        if (input_ids[p] != audio_token_id) continue;
        if (k >= n_audio) {
            MT_LOGE("fuse_embeds: more audio positions than audio rows "
                    "(n_audio=%d)", n_audio);
            out.clear();
            return out;
        }
        const float* src = audio_embeds.data() + (size_t)k * (size_t)hidden;
        float* dst = out.data() + p * (size_t)hidden;
        for (int h = 0; h < hidden; ++h) dst[h] = src[h];
        ++k;
    }
    if (k != n_audio) {
        MT_LOGW("fuse_embeds: consumed %d of %d audio rows", k, n_audio);
    }
    return out;
}

std::vector<float> embed_token(ModelLoader& m, int32_t t, int hidden) {
    std::vector<float> out;
    if (hidden <= 0) return out;
    struct ggml_tensor* tok = m.tensor("token_embd.weight");
    if (!tok) { MT_LOGE("embed_token: missing token_embd.weight"); return out; }
    if ((int)tok->ne[0] != hidden) {
        MT_LOGE("embed_token: token_embd hidden %lld != %d", (long long)tok->ne[0], hidden);
        return out;
    }
    const int64_t vocab = tok->ne[1];
    if (t < 0 || t >= vocab) {
        MT_LOGE("embed_token: id %d out of range [0,%lld)", (int)t, (long long)vocab);
        return out;
    }
    // Single-row lookup via ggml_get_rows: dequantizes for ANY token_embd type
    // (F32/F16/quant), F32 result [hidden]. Bit-identical to the old raw read
    // on an F32 token_embd.
    if (!embed_rows_f32(tok, &t, 1, hidden, &out)) {
        MT_LOGE("embed_token: get_rows lookup failed for id %d", (int)t);
        out.clear();
    }
    return out;
}

std::vector<int32_t> greedy_generate(Qwen3Decoder& dec, ModelLoader& m,
                                     const std::vector<float>& fused, int seq,
                                     int max_new, int eos) {
    std::vector<int32_t> ids;
    const int H = dec.hidden();
    if (H <= 0 || seq <= 0 || max_new <= 0) {
        MT_LOGE("greedy_generate: bad args (H=%d seq=%d max_new=%d)", H, seq, max_new);
        return ids;
    }

    const bool timing = std::getenv("MTD_TIMING") != nullptr;
    using Clock = std::chrono::steady_clock;
    double prefill_ms = 0, gather_ms = 0, decode_ms = 0, vocab_ms = 0;
    const auto measure = [timing](double& elapsed, auto fn) {
        if (!timing) return fn();
        const auto since = Clock::now();
        auto result = fn();
        elapsed += std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        return result;
    };

    std::vector<float> last;
    if (!measure(prefill_ms, [&] { return dec.prefill_last(fused, seq, &last); }) ||
        last.size() != static_cast<size_t>(H)) {
        MT_LOGE("greedy_generate: prefill failed");
        return ids;
    }

    int32_t token = measure(vocab_ms, [&] { return dec.greedy_token_from_hidden(last); });
    ids.reserve((size_t)max_new);
    for (;;) {
        if (token < 0) { MT_LOGE("greedy_generate: logits failed"); return {}; }
        ids.push_back(token);
        if (token == eos || static_cast<int>(ids.size()) >= max_new) break;

        auto emb = measure(gather_ms, [&] { return embed_token(m, token, H); });
        if (emb.empty()) { MT_LOGE("greedy_generate: embed failed @%d", token); return {}; }
        auto h1 = measure(decode_ms, [&] { return dec.decode_one(emb); });
        if ((int)h1.size() < H) { MT_LOGE("greedy_generate: decode_one failed"); return {}; }
        token = measure(vocab_ms, [&] { return dec.greedy_token_from_hidden(h1); });
    }
    if (timing) {
        MT_LOGI("time decoder: prefill=%.1f ms gather=%.1f ms decode=%.1f ms vocab=%.1f ms",
                prefill_ms, gather_ms, decode_ms, vocab_ms);
    }
    return ids;
}

bool greedy_generate_pair(Qwen3Decoder& first, Qwen3Decoder& second, ModelLoader& model,
                          const std::array<std::vector<float>, 2>& prompts,
                          const std::array<int, 2>& positions, int max_new, int eos,
                          std::array<std::vector<int32_t>, 2>& output) {
    int32_t next[2];
    Qwen3Decoder* decoder[2] = {&first, &second};
    for (int i = 0; i < 2; ++i) {
        std::vector<float> last;
        if (!decoder[i]->prefill_last(prompts[i], positions[i], &last)) return false;
        next[i] = decoder[i]->greedy_token_from_hidden(last);
        if (next[i] < 0) return false;
        output[i].clear();
        output[i].reserve(max_new);
    }

    const int hidden = first.hidden();
    bool active[2] = {true, true};
    int paired_steps = 0;
    while (active[0] || active[1]) {
        for (int i = 0; i < 2; ++i) {
            if (!active[i]) continue;
            if (next[i] < 0) return false;
            output[i].push_back(next[i]);
            active[i] = next[i] != eos && static_cast<int>(output[i].size()) < max_new;
        }
        if (active[0] && active[1]) {
            std::vector<float> embeddings;
            if (!embed_rows_f32(model.tensor("token_embd.weight"), next, 2, hidden, &embeddings)) return false;
            auto rows = first.decode_pair(second, embeddings);
            if (rows.size() != 2u * hidden || !first.greedy_pair_from_hidden(rows, next)) return false;
            ++paired_steps;
        } else if (active[0] || active[1]) {
            const int i = active[0] ? 0 : 1;
            auto embedding = embed_token(model, next[i], hidden);
            if (embedding.empty()) return false;
            auto row = decoder[i]->decode_one(embedding);
            if (row.empty()) return false;
            next[i] = decoder[i]->greedy_token_from_hidden(row);
        }
    }
    MT_LOGI("paired decode: %d shared steps, tokens=%zu,%zu",
            paired_steps, output[0].size(), output[1].size());
    return true;
}

}  // namespace mt
