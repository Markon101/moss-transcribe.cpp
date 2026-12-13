#include "whisper_encoder.hpp"

#include "backend.hpp"
#include "common.hpp"
#include "ggml_extend.hpp"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mt {

namespace {
// Fetch a required encoder tensor by name; logs if missing.
ggml_tensor* req(ModelLoader& m, const std::string& name) {
    ggml_tensor* t = m.tensor(name);
    if (!t) MT_LOGE("whisper_encoder: missing tensor '%s'", name.c_str());
    return t;
}

// 1-D convolution with "same" (half-kernel) padding, computed entirely in F32.
// ggml_conv_1d_ph hardcodes an F16 im2col (requiring an F16 kernel); our conv
// weights are F32, so we replicate ggml_conv_1d with an F32 im2col to preserve
// precision for the parity gate.
// a: kernel ne=[K, IC, OC]; b: input ne=[L, IC] -> result ne=[OL, OC].
ggml_tensor* conv1d_ph_f32(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b,
                           int s0, int d0, long channel_tile = 0) {
    const int p0 = (int)a->ne[0] / 2;
    ggml_tensor* im2col = ggml_im2col(ctx, a, b, s0, 0, p0, 0, d0, 0,
                                      /*is_2D=*/false, GGML_TYPE_F32);  // [N, OL, IC*K]
    auto* patches = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1]);
    auto* weights = ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1], a->ne[2]);
    // Bound the F32 weight working set passed as the second operand.
    auto* result = mul_mat_tiled_rhs(ctx, patches, weights, channel_tile >= 128 ? channel_tile : 0);
    result = ggml_reshape_3d(ctx, result, im2col->ne[1], a->ne[2], im2col->ne[2]);  // [OL, OC, N]
    return result;
}
}  // namespace

WhisperEncoder::WhisperEncoder(ModelLoader& m) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    const Config& c = m.config();
    d_model_     = c.audio_d_model;
    n_layers_    = c.audio_layers;
    n_heads_     = c.audio_heads;
    ffn_         = c.audio_ffn;
    max_src_pos_ = c.audio_max_src_pos;

    conv1_w_   = req(m, "enc.conv1.w");
    conv1_b_   = req(m, "enc.conv1.b");
    conv2_w_   = req(m, "enc.conv2.w");
    conv2_b_   = req(m, "enc.conv2.b");
    pos_embd_  = req(m, "enc.pos_embd");
    ln_post_w_ = req(m, "enc.ln_post.w");
    ln_post_b_ = req(m, "enc.ln_post.b");

    layers_.resize(n_layers_);
    for (int i = 0; i < n_layers_; ++i) {
        const std::string p = "enc.blk." + std::to_string(i) + ".";
        WhisperLayer& L = layers_[i];
        L.attn_ln_w = req(m, p + "attn_ln.w");
        L.attn_ln_b = req(m, p + "attn_ln.b");
        L.q_w       = req(m, p + "attn_q.w");
        L.q_b       = req(m, p + "attn_q.b");
        L.k_w       = req(m, p + "attn_k.w");   // no bias
        L.v_w       = req(m, p + "attn_v.w");
        L.v_b       = req(m, p + "attn_v.b");
        L.o_w       = req(m, p + "attn_out.w");
        L.o_b       = req(m, p + "attn_out.b");
        L.ffn_ln_w  = req(m, p + "ffn_ln.w");
        L.ffn_ln_b  = req(m, p + "ffn_ln.b");
        L.fc1_w     = req(m, p + "ffn_1.w");
        L.fc1_b     = req(m, p + "ffn_1.b");
        L.fc2_w     = req(m, p + "ffn_2.w");
        L.fc2_b     = req(m, p + "ffn_2.b");
    }
    if (std::getenv("MTD_TIMING")) {
        MT_LOGI("time whisper initialization: %.3f ms",
                std::chrono::duration<double, std::milli>(Clock::now() - started).count());
    }
}

void WhisperEncoder::encode(const std::vector<float>& mel, int n_mels, int n_frames,
                            std::vector<float>& out, int& out_T, int& out_D, int read_frames) {
    const auto building = GraphTiming::tick();
    const int d  = d_model_;
    const int H  = n_heads_;
    const int hd = d / H;

    const size_t max_nodes = 8192;
    const size_t mem = ggml_tensor_overhead() * max_nodes +
                       ggml_graph_overhead_custom(max_nodes, false);
    scratch_.resize(mem);
    GgmlCtxPtr ctx_ptr = make_ctx_buf(scratch_.data(), mem, /*no_alloc=*/true);
    ggml_context* ctx = ctx_ptr.get();

    ggml_cgraph* gf = ggml_new_graph_custom(ctx, max_nodes, false);

    // mel input: ne=[L=n_frames, IC=n_mels] (t fastest == L fastest).
    ggml_tensor* mel_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_frames, n_mels);
    ggml_set_name(mel_in, "mel");
    ggml_set_input(mel_in);

    const bool htp = htp_enabled() && !htp_cpu_encoder();
    const char* activation_setting = std::getenv("MTD_HTP_FAST_GELU");
    const bool fast_gelu = htp && activation_setting && std::strcmp(activation_setting, "1") == 0;
    const auto activate = [&](ggml_tensor* input) {
        if (fast_gelu) {
            auto* approximate = ggml_gelu(ctx, input);
            if (ggml_backend_supports_op(backend(), approximate)) return approximate;
        }
        return ggml_gelu_erf(ctx, input);
    };
    if (fast_gelu && !logged_profile_) MT_LOGI("Whisper: approximate GELU requested on HTP");
    const char* conv_setting = std::getenv("MTD_HTP_CONV_TILE");
    const long conv_tile = htp && conv_setting ? std::strtol(conv_setting, nullptr, 10) : 0;

    // conv stem: conv1 (stride 1) -> +bias -> gelu_erf; conv2 (stride 2) -> +bias -> gelu_erf.
    ggml_tensor* cur = conv1d_ph_f32(ctx, conv1_w_, mel_in, 1, 1);     // [n_frames, d]
    cur = ggml_add(ctx, cur, ggml_reshape_2d(ctx, conv1_b_, 1, d));
    cur = activate(cur);
    cur = conv1d_ph_f32(ctx, conv2_w_, cur, 2, 1, conv_tile);                     // [1500, d]
    cur = ggml_add(ctx, cur, ggml_reshape_2d(ctx, conv2_b_, 1, d));
    cur = activate(cur);

    const int T = (int)cur->ne[0];  // 1500

    // transpose to [d_model, T] (feature fastest), add positional embeddings.
    cur = ggml_cont(ctx, ggml_transpose(ctx, cur));   // [d, T]
    cur = ggml_add(ctx, cur, pos_embd_);              // enc.pos_embd ne=[d, T]

    const float kq_scale = 1.0f / std::sqrt((float)hd);
    const char* setting = std::getenv("MTD_ENCODER_FLASH_ATTN");
    const bool host = htp_cpu_encoder() || ggml_backend_is_cpu(backend());
    const bool flash = setting && std::strcmp(setting, "1") == 0 && (htp || host);
    if (flash && !logged_profile_) MT_LOGI("Whisper: fused attention (%s KV)", htp ? "F16" : "F32");
    logged_profile_ = true;

    // Split independent projection columns. Attention still sees the whole window.
    const char* tile_setting = std::getenv("MTD_HTP_TILE");
    const long tile = htp && tile_setting ? std::strtol(tile_setting, nullptr, 10) : 0;
    const auto project = [&](ggml_tensor* weight, ggml_tensor* bias, ggml_tensor* input) {
        if ((weight->type != GGML_TYPE_Q8_0 && weight->type != GGML_TYPE_Q4_0) ||
            weight->ne[0] % 128 ||
            weight->ne[1] > 16384 || tile < 256 || tile > 1024 || T <= tile) {
            return linear(ctx, weight, bias, input);
        }
        auto* result = mul_mat_tiled_rhs(ctx, weight, input, tile);
        return bias ? ggml_add(ctx, result, bias) : result;
    };

    for (int il = 0; il < n_layers_; ++il) {
        const WhisperLayer& L = layers_[il];

        ggml_tensor* res = cur;
        ggml_tensor* x   = layer_norm(ctx, cur, L.attn_ln_w, L.attn_ln_b, 1e-5f);

        ggml_tensor* q = project(L.q_w, L.q_b, x);       // [d, T]
        ggml_tensor* k = project(L.k_w, nullptr, x);     // [d, T] (no bias)
        ggml_tensor* v = project(L.v_w, L.v_b, x);       // [d, T]

        // [d,T] -> [hd,H,T] -> [hd,T,H]
        ggml_tensor* Q = ggml_permute(ctx, ggml_reshape_3d(ctx, q, hd, H, T), 0, 2, 1, 3);
        ggml_tensor* K = ggml_permute(ctx, ggml_reshape_3d(ctx, k, hd, H, T), 0, 2, 1, 3);

        ggml_tensor* merged;
        if (flash) {
            auto* V = ggml_permute(ctx, ggml_reshape_3d(ctx, v, hd, H, T), 0, 2, 1, 3);
            if (htp) {
                K = ggml_cast(ctx, K, GGML_TYPE_F16);
                V = ggml_cast(ctx, V, GGML_TYPE_F16);
            }
            // No mask. Flash output is already [head_dim, heads, tokens].
            merged = ggml_flash_attn_ext(ctx, Q, K, V, nullptr, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_prec(merged, GGML_PREC_F32);
        } else {
            auto* scores = ggml_mul_mat(ctx, K, Q);  // [T, T, H]
            ggml_mul_mat_set_prec(scores, GGML_PREC_F32);
            auto* attn = ggml_soft_max_ext(ctx, scores, nullptr, kq_scale, 0.0f);
            auto* V = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, v, hd, H, T), 1, 2, 0, 3));
            auto* KQV = ggml_mul_mat(ctx, V, attn);
            merged = ggml_permute(ctx, KQV, 0, 2, 1, 3);
        }
        x = htp && flash && ggml_is_contiguous(merged)
            ? ggml_reshape_2d(ctx, merged, d, T)
            : ggml_cont_2d(ctx, merged, d, T);

        x   = project(L.o_w, L.o_b, x);
        cur = ggml_add(ctx, res, x);

        ggml_tensor* res2 = cur;
        x = layer_norm(ctx, cur, L.ffn_ln_w, L.ffn_ln_b, 1e-5f);
        x = project(L.fc1_w, L.fc1_b, x);
        x = activate(x);
        x = project(L.fc2_w, L.fc2_b, x);
        cur = ggml_add(ctx, res2, x);
    }

    // final LayerNorm.
    cur = layer_norm(ctx, cur, ln_post_w_, ln_post_b_, 1e-5f);
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);

    GraphTiming::add(&GraphTiming::build_ms, building);
    const bool ok = compute_graph_with_inputs(gf, [&]() {
        upload_tensor(mel_in, mel.data(), mel.size() * sizeof(float));
    }, htp_cpu_encoder() ? GraphTarget::Host : GraphTarget::Primary);
    if (!ok) {
        MT_LOGE("whisper_encoder: graph compute failed");
        out.clear();
        out_T = out_D = 0;
        return;
    }

    out_D = (int)cur->ne[0];   // d_model
    out_T = (int)cur->ne[1];   // T
    if (read_frames > 0 && read_frames < out_T && cur->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(cur)) {
        // The adaptor would immediately discard the remaining frames.
        out_T = read_frames;
        out.resize(static_cast<size_t>(out_D) * out_T);
        read_tensor(cur, out.data(), out.size() * sizeof(float));
    } else if (!read_tensor_f32(cur, &out)) {
        out.clear();
        out_T = out_D = 0;
    }
}

}  // namespace mt
