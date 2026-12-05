#include "qwen3_decoder.hpp"

#include "backend.hpp"
#include "ggml_extend.hpp"
#include "common.hpp"   // MT_LOGE

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace mt {

Qwen3Decoder::~Qwen3Decoder() {
    if (kv_buffer_) ggml_backend_buffer_free(kv_buffer_);
}

bool Qwen3Decoder::load(const ModelLoader& m, int max_seq) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    m_        = &m;
    max_seq_  = max_seq;
    past_len_ = 0;

    // Hparams come from mt::Config (mtd.text.*), NOT from qwen3.* KV: the
    // converter did not write the qwen3.* metadata block.
    const Config& c = m.config();
    hp_.hidden       = c.text_hidden;
    hp_.n_heads      = c.text_heads;
    hp_.n_kv_heads   = c.text_kv_heads;
    hp_.head_dim     = c.text_head_dim;   // 128 — independent of hidden/n_heads
    hp_.intermediate = c.text_ffn;
    hp_.n_layers     = c.text_layers;
    hp_.text_vocab   = c.text_vocab;
    hp_.rope_base    = c.text_rope_theta;  // 1e6
    hp_.rms_eps      = c.text_rms_eps;     // 1e-6
    hp_.use_rope     = true;
    const char* swiglu = std::getenv("MTD_HTP_FUSED_SWIGLU");
    hp_.use_fused_swiglu = htp_enabled() && swiglu && std::strcmp(swiglu, "1") == 0;
    const char* argmax = std::getenv("MTD_HTP_HOST_ARGMAX");
    host_argmax_ = htp_enabled() && argmax && std::strcmp(argmax, "1") == 0;
    const char* flash = std::getenv("MTD_HTP_FLASH_ATTN");
    hp_.use_flash_attn = htp_enabled() && flash && std::strcmp(flash, "1") == 0;
    if (hp_.use_flash_attn && !backend_supports_flash_attn()) {
        MT_LOGE("Qwen3Decoder: requested HTP flash attention is unavailable");
        return false;
    }
    const auto kv_type = hp_.use_flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    if (hp_.hidden <= 0 || hp_.n_layers <= 0 || hp_.n_heads <= 0 ||
        hp_.n_kv_heads <= 0 || hp_.head_dim <= 0 || max_seq_ <= 0) {
        MT_LOGE("Qwen3Decoder: bad hparams");
        return false;
    }

    layers_.assign(hp_.n_layers, Qwen3Layer{});
    for (int i = 0; i < hp_.n_layers; ++i) {
        if (!qwen3_load_layer(m, "qwen3", i, &layers_[i])) {
            MT_LOGE("Qwen3Decoder: failed to load layer %d", i);
            return false;
        }
    }

    output_norm_ = m.tensor("qwen3.output_norm.weight");
    if (!output_norm_) { MT_LOGE("Qwen3Decoder: missing qwen3.output_norm.weight"); return false; }

    token_embd_ = m.tensor("token_embd.weight");   // [hidden, vocab] — tied lm_head
    if (!token_embd_) { MT_LOGE("Qwen3Decoder: missing token_embd.weight"); return false; }

    // Persistent device-resident K/V cache: 2 tensors per layer,
    // [head_dim, n_kv_heads, max_seq, 1].
    const auto cache_started = Clock::now();
    const int L = hp_.n_layers;
    kv_ctx_ = make_ctx(ggml_tensor_overhead() * (size_t)(2 * L) + 1024, /*no_alloc=*/true);
    if (!kv_ctx_) return false;
    k_cache_.assign(L, nullptr);
    v_cache_.assign(L, nullptr);
    for (int l = 0; l < L; ++l) {
        k_cache_[l] = ggml_new_tensor_4d(kv_ctx_.get(), kv_type,
                                         hp_.head_dim, hp_.n_kv_heads, max_seq_, 1);
        v_cache_[l] = ggml_new_tensor_4d(kv_ctx_.get(), kv_type,
                                         hp_.head_dim, hp_.n_kv_heads, max_seq_, 1);
    }
    kv_buffer_ = allocate_ctx_tensors(kv_ctx_.get());
    if (!kv_buffer_) { MT_LOGE("Qwen3Decoder: KV cache alloc failed"); return false; }

    const auto cache_allocated = Clock::now();

    // Reused metadata-ctx buffer for every run() graph (avoids a big malloc
    // per step). Sized to the node budget.
    scratch_.resize(ggml_tensor_overhead() * 2 * 4096
                  + ggml_graph_overhead_custom(4096, false)
                  + (1u << 20));
    if (std::getenv("MTD_TIMING")) {
        using Millis = std::chrono::duration<double, std::milli>;
        MT_LOGI("time decoder initialization: weights=%.3f ms kv_alloc=%.3f ms scratch=%.3f ms kv_bytes=%zu",
                Millis(cache_started - started).count(), Millis(cache_allocated - cache_started).count(),
                Millis(Clock::now() - cache_allocated).count(), ggml_backend_buffer_get_size(kv_buffer_));
    }
    return true;
}

void Qwen3Decoder::reset() {
    past_len_ = 0;  // views are bounded by past_len_; stale cache bytes are never read
}

bool Qwen3Decoder::run(const std::vector<float>& embeds, int T,
                       std::vector<float>* out_hidden, bool last_only, Qwen3Decoder* other) {
    const int L    = hp_.n_layers;
    const int H    = hp_.hidden;
    const int past = past_len_;
    const int kv   = past + (other ? 1 : T);

    if (embeds.size() < (size_t)H * T) { MT_LOGE("Qwen3Decoder: embeds too small"); return false; }
    if (kv > max_seq_ || (other && other->past_len_ >= other->max_seq_)) {
        MT_LOGE("Qwen3Decoder: sequence exceeds max_seq");
        return false;
    }

    const auto building = GraphTiming::tick();
    auto cctx = make_ctx_buf(scratch_.data(), scratch_.size(), /*no_alloc=*/true);
    struct ggml_context* ctx = cctx.get();

    struct ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, T);
    ggml_set_input(x);
    struct ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    ggml_set_input(pos);
    // Causal mask only needed when T>1 (prefill). For a T=1 decode step every
    // cached key is causally valid, so mask=null (no bias).
    struct ggml_tensor* mask = nullptr;
    if (T > 1 && !other) {
        const auto type = hp_.use_flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
        mask = ggml_new_tensor_2d(ctx, type, kv, T);  // ne0=key, ne1=query
        ggml_set_input(mask);
    }

    auto* gf = ggml_new_graph_custom(ctx, 4096, false);

    struct ggml_tensor* h = x;
    for (int l = 0; l < L; ++l) {
        Qwen3KVSlot second{};
        if (other) second = {other->k_cache_[l], other->v_cache_[l], other->past_len_};
        auto lo = qwen3_layer_forward(ctx, h, pos, mask, /*k_past=*/nullptr, /*v_past=*/nullptr,
                                      layers_[l], hp_, gf, k_cache_[l], v_cache_[l], past,
                                      other ? &second : nullptr);
        h = lo.y;
    }

    // Every position populated KV above. Greedy prefill only needs the
    // final position's normalized hidden state for the vocabulary head.
    if (last_only && T > 1) {
        h = ggml_view_2d(ctx, h, H, 1, h->nb[1], static_cast<size_t>(T - 1) * h->nb[1]);
    }
    struct ggml_tensor* y = ggml_mul(ctx, ggml_rms_norm(ctx, h, hp_.rms_eps), output_norm_);
    ggml_set_output(y);
    ggml_build_forward_expand(gf, y);

    const float ninf = -std::numeric_limits<float>::infinity();
    auto set_inputs = [&]() {
        upload_tensor(x, embeds.data(), (size_t)H * T * sizeof(float));

        std::vector<int32_t> p(T);
        for (int i = 0; i < T; ++i) p[i] = past + i;
        if (other) p[1] = other->past_len_;
        upload_tensor(pos, p.data(), (size_t)T * sizeof(int32_t));

        if (mask) {
            // mask[query i][key j]: attend iff key j <= query abs pos past+i.
            std::vector<float> mvec((size_t)kv * T);
            for (int i = 0; i < T; ++i)
                for (int j = 0; j < kv; ++j)
                    mvec[(size_t)i * kv + j] = (j <= past + i) ? 0.0f : ninf;
            if (hp_.use_flash_attn) {
                std::vector<ggml_fp16_t> half(mvec.size());
                ggml_fp32_to_fp16_row(mvec.data(), half.data(), mvec.size());
                upload_tensor(mask, half.data(), half.size() * sizeof(ggml_fp16_t));
            } else {
                upload_tensor(mask, mvec.data(), mvec.size() * sizeof(float));
            }
        }
    };

    GraphTiming::add(&GraphTiming::build_ms, building);
    if (!compute_graph_with_inputs(gf, set_inputs)) return false;

    if (!read_tensor_f32(y, out_hidden)) return false;
    past_len_ = kv;
    if (other) ++other->past_len_;
    return true;
}

bool Qwen3Decoder::prefill(const std::vector<float>& embeds, int S,
                           std::vector<float>* all_hidden) {
    reset();
    return run(embeds, S, all_hidden);
}

bool Qwen3Decoder::prefill_last(const std::vector<float>& embeds, int S,
                               std::vector<float>* last_hidden) {
    reset();
    return run(embeds, S, last_hidden, true);
}

std::vector<float> Qwen3Decoder::decode_one(const std::vector<float>& embed) {
    std::vector<float> hidden;
    if (!run(embed, 1, &hidden)) hidden.clear();
    return hidden;
}

std::vector<float> Qwen3Decoder::decode_pair(Qwen3Decoder& other, const std::vector<float>& embeds) {
    std::vector<float> hidden;
    if (&other == this || !m_ || m_ != other.m_ || !hp_.use_flash_attn || !other.hp_.use_flash_attn) {
        MT_LOGE("Qwen3Decoder: paired decoding requires two histories on the same HTP flash model");
        return hidden;
    }
    if (!run(embeds, 2, &hidden, false, &other)) hidden.clear();
    return hidden;
}

namespace {

int32_t first_max(const float* values, int64_t count) {
    int32_t best = 0;
    for (int64_t i = 1; i < count; ++i) {
        if (values[i] > values[best]) best = static_cast<int32_t>(i);
    }
    return best;
}

}  // namespace

std::vector<float> Qwen3Decoder::logits_from_hidden(const std::vector<float>& hidden_row) {
    std::vector<float> out;
    project_logits(hidden_row, &out, nullptr);
    return out;
}

int32_t Qwen3Decoder::greedy_token_from_hidden(const std::vector<float>& hidden_row) {
    if (host_argmax_) {
        int32_t selected = -1;
        return project_logits(hidden_row, nullptr, &selected) ? selected : -1;
    }
    const auto logits = logits_from_hidden(hidden_row);
    return logits.empty() ? -1 : first_max(logits.data(), logits.size());
}

bool Qwen3Decoder::greedy_pair_from_hidden(const std::vector<float>& hidden_rows, int32_t* selected) {
    return project_logits(hidden_rows, nullptr, selected, 2);
}

bool Qwen3Decoder::project_logits(const std::vector<float>& hidden_row, std::vector<float>* all,
                                 int32_t* selected, int rows) {
    const int H = hp_.hidden;
    if (hidden_row.size() < static_cast<size_t>(H) * rows || !token_embd_) return false;

    const auto building = GraphTiming::tick();
    // token_embd_ ne=[hidden, vocab]; mul_mat with [hidden,1] -> [vocab,1].
    size_t buf_sz = ggml_tensor_overhead() * 8 + ggml_graph_overhead() + (1u << 16);
    std::vector<uint8_t> buf(buf_sz);
    auto cctx = make_ctx_buf(buf.data(), buf.size(), /*no_alloc=*/true);
    struct ggml_context* ctx = cctx.get();

    struct ggml_tensor* hin = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, rows);
    ggml_set_input(hin);
    struct ggml_tensor* logits = ggml_mul_mat(ctx, token_embd_, hin);
    ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
    ggml_set_output(logits);

    auto* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, logits);

    auto set_inputs = [&]() {
        upload_tensor(hin, hidden_row.data(), ggml_nbytes(hin));
    };
    const auto target = htp_enabled() ? GraphTarget::Host : GraphTarget::Primary;
    GraphTiming::add(&GraphTiming::build_ms, building);
    if (!compute_graph_with_inputs(gf, set_inputs, target)) return false;
    if (selected) {
        if (!ggml_backend_buffer_is_host(logits->buffer) || !ggml_is_contiguous(logits)) return false;
        const auto* data = static_cast<const float*>(logits->data);
        for (int i = 0; i < rows; ++i) {
            selected[i] = first_max(data + i * logits->ne[0], logits->ne[0]);
        }
        return true;
    }
    return read_tensor_f32(logits, all);
}

}  // namespace mt
