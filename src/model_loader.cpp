#include "model_loader.hpp"
#include "backend.hpp"
#include "audio_cache.hpp"
#include "common.hpp"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <unordered_set>
#include <utility>
#include <cstring>
#include <vector>

namespace mt {

namespace {

ggml_backend_buffer_t allocate_host_weights(const std::vector<ggml_tensor*>& weights) {
    const auto type = ggml_backend_cpu_buffer_type();
    const size_t alignment = ggml_backend_buft_get_alignment(type);
    const auto aligned_size = [=](const ggml_tensor* t) {
        const size_t bytes = ggml_backend_buft_get_alloc_size(type, t);
        return ((bytes + alignment - 1) / alignment) * alignment;
    };
    size_t size = 0;
    for (const auto* t : weights) size += aligned_size(t);
    auto buffer = ggml_backend_buft_alloc_buffer(type, size);
    if (!buffer) return nullptr;
    auto* data = static_cast<unsigned char*>(ggml_backend_buffer_get_base(buffer));
    for (auto* t : weights) {
        if (ggml_backend_tensor_alloc(buffer, t, data) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buffer);
            return nullptr;
        }
        data += aligned_size(t);
    }
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

struct WeightUpload {
    ggml_tensor* target;
    std::vector<int64_t> indices;
};

// A packed tensor replaces its input weights in the allocation and consumes
// their original quantized GGUF rows. Hexagon repacks the combined bytes once on upload.
void add_packed_projection(ggml_context* ctx, gguf_context* gguf,
                           ggml_context* gguf_tensors, const std::string& prefix,
                           const char* target, int64_t width,
                           std::initializer_list<std::pair<const char*, int64_t>> inputs,
                           std::vector<WeightUpload>& uploads,
                           std::unordered_set<int64_t>& consumed) {
    if (width <= 0 || width % 128) return;
    std::vector<int64_t> indices;
    int64_t rows = 0;
    ggml_type type = GGML_TYPE_COUNT;
    for (const auto& [suffix, expected_rows] : inputs) {
        const std::string name = prefix + suffix;
        const int64_t index = gguf_find_tensor(gguf, name.c_str());
        const auto* t = ggml_get_tensor(gguf_tensors, name.c_str());
        if (index < 0 || !t || (t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q4_0) ||
            (type != GGML_TYPE_COUNT && t->type != type) ||
            ggml_n_dims(t) != 2 || t->ne[0] != width ||
            expected_rows <= 0 || t->ne[1] != expected_rows) return;
        type = t->type;
        rows += expected_rows;
        indices.push_back(index);
    }
    if (rows > 16384) return;
    auto* packed = ggml_new_tensor_2d(ctx, type, width, rows);
    ggml_set_name(packed, (prefix + target).c_str());
    for (int64_t index : indices) consumed.insert(index);
    uploads.push_back({packed, std::move(indices)});
}

}  // namespace

ModelLoader::ModelLoader() = default;

ModelLoader::~ModelLoader() {
    if (host_promote_buffer_) ggml_backend_buffer_free(host_promote_buffer_);
    if (promote_buffer_) ggml_backend_buffer_free(promote_buffer_);
    if (promote_ctx_)    ggml_free(promote_ctx_);
    if (backend_buffer_) ggml_backend_buffer_free(backend_buffer_);
    if (host_buffer_)    ggml_backend_buffer_free(host_buffer_);
    if (gguf_)           gguf_free(gguf_);
    if (packed_ctx_)     ggml_free(packed_ctx_);
    if (ctx_)            ggml_free(ctx_);
}

bool ModelLoader::load(const std::string& path) {
    if (gguf_ || ctx_) {
        MT_LOGE("ModelLoader::load called twice");
        return false;
    }

    // Load gguf metadata only (no_alloc=true). The actual tensor data is
    // copied into a backend buffer below so it lives wherever ggml's
    // active backend wants — CPU RAM by default, GPU VRAM when CUDA /
    // Metal / Vulkan / hipBLAS is selected.
    struct gguf_init_params p {};
    p.no_alloc = true;
    p.ctx      = &ctx_;

    gguf_ = gguf_init_from_file(path.c_str(), p);
    if (!gguf_) {
        MT_LOGE("ModelLoader: gguf_init_from_file failed for %s", path.c_str());
        return false;
    }

    const int64_t n = gguf_get_n_tensors(gguf_);
    tensor_names_.reserve(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const char* name = gguf_get_tensor_name(gguf_, i);
        if (!name) continue;
        struct ggml_tensor* t = ggml_get_tensor(ctx_, name);
        if (!t) {
            MT_LOGW("ModelLoader: tensor %s present in gguf header but missing from ctx", name);
            continue;
        }
        tensor_names_.emplace_back(name);
        tensor_by_name_.emplace(name, t);
    }

    // Reject the other MOSS GGUF schemas before allocating or copying weights.
    read_config();
    if (n > 0) {
        if (cfg_.arch != "moss_transcribe_diarize" ||
            gguf_find_key(gguf_, "mtd.text.hidden") < 0 ||
            gguf_find_key(gguf_, "mtd.audio.d_model") < 0 ||
            gguf_find_key(gguf_, "tokenizer.tokens") < 0 ||
            !tensor("mel_filters") || !tensor("token_embd.weight") ||
            !tensor("enc.conv1.w") || !tensor("qwen3.blk.0.attn_q.weight")) {
            MT_LOGE("ModelLoader: incompatible GGUF schema; need moss-transcribe.cpp mtd.* weights");
            return false;
        }
        if (!mt::backend()) {
            MT_LOGE("ModelLoader: requested backend unavailable");
            return false;
        }
    }

    audio_cache_identity_ = audio_cache_model_identity(path);
    const char* pack = std::getenv("MTD_HTP_PACKED_PROJECTIONS");
    const bool packed = n > 0 && htp_enabled() && pack && std::strcmp(pack, "1") == 0;
    std::vector<WeightUpload> uploads;
    uploads.reserve(static_cast<size_t>(n));
    std::unordered_set<int64_t> consumed;
    auto* weight_ctx = ctx_;
    if (packed) {
        ggml_init_params params{};
        params.no_alloc = true;
        params.mem_size = (static_cast<size_t>(n) + 1) * ggml_tensor_overhead();
        packed_ctx_ = ggml_init(params);
        if (!packed_ctx_) return false;
        weight_ctx = packed_ctx_;
        const int64_t q_rows = static_cast<int64_t>(cfg_.text_heads) * cfg_.text_head_dim;
        const int64_t kv_rows = static_cast<int64_t>(cfg_.text_kv_heads) * cfg_.text_head_dim;
        for (int layer = 0; layer < cfg_.text_layers; ++layer) {
            const auto prefix = "qwen3.blk." + std::to_string(layer) + ".";
            add_packed_projection(weight_ctx, gguf_, ctx_, prefix, "attn_qkv.weight", cfg_.text_hidden,
                                  {{"attn_q.weight", q_rows}, {"attn_k.weight", kv_rows},
                                   {"attn_v.weight", kv_rows}}, uploads, consumed);
            add_packed_projection(weight_ctx, gguf_, ctx_, prefix, "ffn_gate_up.weight", cfg_.text_hidden,
                                  {{"ffn_gate.weight", cfg_.text_ffn},
                                   {"ffn_up.weight", cfg_.text_ffn}}, uploads, consumed);
        }
        MT_LOGI("ModelLoader: packed %zu decoder projections replacing %zu source tensors",
                uploads.size(), consumed.size());
        tensor_names_.clear();
        tensor_by_name_.clear();
    }
    for (int64_t index = 0; index < n; ++index) {
        const char* name = gguf_get_tensor_name(gguf_, index);
        if (!name || consumed.count(index)) continue;
        auto* tensor = ggml_get_tensor(ctx_, name);
        if (!tensor) continue;
        if (packed) {
            tensor = ggml_dup_tensor(weight_ctx, tensor);
            ggml_set_name(tensor, name);
        }
        uploads.push_back({tensor, {index}});
    }
    if (packed) {
        for (const auto& upload : uploads) {
            const char* name = ggml_get_name(upload.target);
            tensor_names_.emplace_back(name);
            tensor_by_name_.emplace(name, upload.target);
        }
    }

    // Keep the tied token table in its original layout for CPU gathers and
    // logits. Optionally keep Whisper weights on the same host buffer.
    if (n > 0 && htp_enabled()) {
        std::vector<ggml_tensor*> host_weights{tensor("token_embd.weight")};
        if (htp_cpu_encoder()) {
            for (const auto& name : tensor_names_) {
                if (name.compare(0, 4, "enc.") == 0 || name == "mel_filters") {
                    host_weights.push_back(tensor(name));
                }
            }
        }
        host_buffer_ = allocate_host_weights(host_weights);
        if (!host_buffer_) {
            MT_LOGE("ModelLoader: host weight allocation failed");
            return false;
        }
        MT_LOGI("ModelLoader: %zu host tensors, Whisper=%s", host_weights.size(),
                htp_cpu_encoder() ? "CPU" : "HTP scheduled");
    }

    // Allocate all remaining tensors in the active backend's buffer. After
    // this each ggml_tensor's `data` pointer references backend memory
    // (host pages on CPU; device VRAM on GPU). Reads/writes have to go
    // through ggml_backend_tensor_{set,get}. Tensor-less ggufs (e.g. the
    // tokenizer-only file) skip allocation entirely.
    if (n > 0) {
        backend_buffer_ = ggml_backend_alloc_ctx_tensors(weight_ctx, mt::backend());
        if (!backend_buffer_) {
            MT_LOGE("ModelLoader: backend_alloc_ctx_tensors failed");
            return false;
        }
    }

    if (n == 0) {
        MT_LOGI("loaded %s: %lld tensors, %lld kv (no tensor data)",
                    path.c_str(), 0LL, static_cast<long long>(gguf_get_n_kv(gguf_)));
        return true;
    }

    // Stream tensor bytes from disk. CPU-owned tensors have native storage
    // and can be read directly. Accelerator tensors use a staging buffer
    // so their backend can upload or repack the bytes.
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        MT_LOGE("ModelLoader: fopen %s failed", path.c_str());
        return false;
    }
    const size_t data_off = gguf_get_data_offset(gguf_);
    const bool cpu_backend = ggml_backend_is_cpu(mt::backend());
    std::vector<uint8_t> stage;
    for (const auto& upload : uploads) {
        auto* t = upload.target;
        const size_t bytes = ggml_nbytes(t);
        if (!bytes) continue;
        const bool direct = cpu_backend || t->buffer == host_buffer_;
        if (!direct && stage.size() < bytes) stage.resize(bytes);
        auto* destination = direct ? static_cast<uint8_t*>(t->data) : stage.data();
        size_t written = 0;
        for (const auto index : upload.indices) {
            const size_t offset = data_off + gguf_get_tensor_offset(gguf_, index);
            const size_t size = gguf_get_tensor_size(gguf_, index);
            if (size > bytes - written ||
                std::fseek(fp, static_cast<long>(offset), SEEK_SET) != 0 ||
                std::fread(destination + written, 1, size, fp) != size) {
                MT_LOGE("ModelLoader: read failed for tensor %s", ggml_get_name(t));
                std::fclose(fp);
                return false;
            }
            written += size;
        }
        if (written != bytes) {
            MT_LOGE("ModelLoader: GGUF size mismatch for tensor %s", ggml_get_name(t));
            std::fclose(fp);
            return false;
        }
        if (!direct) ggml_backend_tensor_set(t, stage.data(), 0, bytes);
    }
    std::fclose(fp);

    MT_LOGI("loaded %s: %lld tensors, %lld kv (backend=%s)",
                path.c_str(),
                static_cast<long long>(n),
                static_cast<long long>(gguf_get_n_kv(gguf_)),
                mt::backend_name());
    return true;
}

void ModelLoader::read_config() {
    // Text (Qwen3).
    cfg_.text_vocab    = (int) get_u32("mtd.text.vocab_size", 151936);
    cfg_.text_hidden   = (int) get_u32("mtd.text.hidden", 1024);
    cfg_.text_ffn      = (int) get_u32("mtd.text.ffn", 3072);
    cfg_.text_layers   = (int) get_u32("mtd.text.n_layers", 28);
    cfg_.text_heads    = (int) get_u32("mtd.text.n_heads", 16);
    cfg_.text_kv_heads = (int) get_u32("mtd.text.n_kv_heads", 8);
    cfg_.text_head_dim = (int) get_u32("mtd.text.head_dim", 128);
    cfg_.text_rms_eps  = get_f32("mtd.text.rms_eps", 1e-6f);
    cfg_.text_rope_theta = get_f32("mtd.text.rope_theta", 1e6f);
    cfg_.text_max_pos  = (int) get_u32("mtd.text.max_pos", 40960);
    cfg_.text_tied     = get_bool("mtd.text.tied", true);

    // Audio (Whisper).
    cfg_.audio_mel_bins    = (int) get_u32("mtd.audio.mel_bins", 80);
    cfg_.audio_d_model     = (int) get_u32("mtd.audio.d_model", 1024);
    cfg_.audio_layers      = (int) get_u32("mtd.audio.n_layers", 24);
    cfg_.audio_heads       = (int) get_u32("mtd.audio.n_heads", 16);
    cfg_.audio_ffn         = (int) get_u32("mtd.audio.ffn", 4096);
    cfg_.audio_max_src_pos = (int) get_u32("mtd.audio.max_src_pos", 1500);
    cfg_.audio_act         = get_str("mtd.audio.act", "gelu");
    cfg_.audio_scale_embed = get_bool("mtd.audio.scale_embed", false);

    // Bridge.
    cfg_.audio_token_id   = (int) get_u32("mtd.audio_token_id", 151671);
    cfg_.audio_merge_size = (int) get_u32("mtd.audio_merge_size", 4);
    cfg_.adaptor_input_dim = (int) get_u32("mtd.adaptor_input_dim", 4096);
    cfg_.adaptor_norm_eps  = get_f32("mtd.adaptor_norm_eps", 1e-6f);

    // Mel front-end.
    cfg_.feat_sr            = (int) get_u32("mtd.feat.sr", 16000);
    cfg_.feat_n_fft         = (int) get_u32("mtd.feat.n_fft", 400);
    cfg_.feat_hop           = (int) get_u32("mtd.feat.hop", 160);
    cfg_.feat_size          = (int) get_u32("mtd.feat.feature_size", 80);
    cfg_.feat_n_samples     = (int) get_u32("mtd.feat.n_samples", 480000);
    cfg_.feat_nb_max_frames = (int) get_u32("mtd.feat.nb_max_frames", 3000);
    cfg_.feat_dither        = get_f32("mtd.feat.dither", 0.0f);

    // Audio-span.
    cfg_.audio_tokens_per_second   = get_f32("mtd.audio_tokens_per_second", 12.5f);
    cfg_.time_marker_every_seconds = (int) get_u32("mtd.time_marker_every_seconds", 5);
    cfg_.enable_time_marker        = get_bool("mtd.enable_time_marker", true);

    // Generation.
    cfg_.eos_token_id          = (int) get_u32("mtd.eos_token_id", 151645);
    cfg_.pad_token_id          = (int) get_u32("mtd.pad_token_id", 151643);
    cfg_.default_max_new_tokens = (int) get_u32("mtd.default_max_new_tokens", 5120);
    cfg_.default_prompt        = get_str("mtd.default_prompt", "");
    cfg_.digit_token_ids       = get_i32_array("mtd.digit_token_ids");

    // Architecture.
    cfg_.arch = get_str("general.architecture", "");
}

struct ggml_tensor* ModelLoader::tensor(const std::string& name) const {
    auto it = tensor_by_name_.find(name);
    return (it == tensor_by_name_.end()) ? nullptr : it->second;
}

void ModelLoader::promote_small_f16_to_f32(size_t max_elems) {
    if (!ctx_ || promote_ctx_) return;
    // Identify f16 tensors small enough to be worth promoting (norm
    // scales, biases, gammas, tiny embeddings — anything ggml's CPU
    // element-wise ops won't auto-cast).
    size_t to_promote = 0;
    for (const auto& kv : tensor_by_name_) {
        const struct ggml_tensor* t = kv.second;
        if (!t || t->type != GGML_TYPE_F16) continue;
        if ((size_t)ggml_nelements(t) > max_elems) continue;
        ++to_promote;
    }
    if (to_promote == 0) return;

    // Sibling ctx for the promoted tensor metadata. no_alloc=true — the
    // data lives in a backend buffer we allocate after building the ctx,
    // mirroring the main load() path so promoted tensors are usable on
    // any backend (CPU, CUDA, etc.).
    const size_t mem_size = (to_promote + 1) * ggml_tensor_overhead() + 64ull * 1024;
    struct ggml_init_params ip {};
    ip.mem_size = mem_size;
    ip.no_alloc = true;
    promote_ctx_ = ggml_init(ip);
    if (!promote_ctx_) {
        MT_LOGE("promote: ggml_init(%zu) failed", mem_size);
        return;
    }

    // Build the new f32 tensors first, then allocate the backend buffer
    // for them in one shot. This matches the gguf load pattern.
    struct PromotionEntry { struct ggml_tensor* nt; std::string key; };
    std::vector<PromotionEntry> pending;
    pending.reserve(to_promote);
    std::vector<ggml_tensor*> host_promotions;
    size_t f32_bytes = 0;
    for (const auto& kv : tensor_by_name_) {
        struct ggml_tensor* t = kv.second;
        if (!t || t->type != GGML_TYPE_F16) continue;
        const size_t n = ggml_nelements(t);
        if (n > max_elems) continue;
        struct ggml_tensor* nt = ggml_new_tensor(promote_ctx_, GGML_TYPE_F32,
                                                  ggml_n_dims(t), t->ne);
        if (!nt) continue;
        ggml_set_name(nt, kv.first.c_str());
        pending.push_back({nt, kv.first});
        if (host_buffer_ && t->buffer == host_buffer_) host_promotions.push_back(nt);
        f32_bytes += n * sizeof(float);
    }
    if (!host_promotions.empty()) {
        host_promote_buffer_ = allocate_host_weights(host_promotions);
        if (!host_promote_buffer_) {
            MT_LOGE("promote: host weight allocation failed");
            return;
        }
    }
    if (host_promotions.size() != pending.size()) {
        promote_buffer_ = ggml_backend_alloc_ctx_tensors(promote_ctx_, mt::backend());
        if (!promote_buffer_) {
            MT_LOGE("promote: backend_alloc_ctx_tensors failed");
            return;
        }
    }

    // Convert each f16 source to f32 via a CPU staging buffer (read from
    // backend, convert in CPU code, write back to the destination
    // backend buffer). Same path works whether backend is CPU or GPU.
    std::vector<ggml_fp16_t> stage_in;
    std::vector<float>       stage_out;
    for (auto& e : pending) {
        struct ggml_tensor* src_t = tensor_by_name_[e.key];
        const size_t n = ggml_nelements(src_t);
        if (stage_in.size() < n)  stage_in.resize(n);
        if (stage_out.size() < n) stage_out.resize(n);
        ggml_backend_tensor_get(src_t, stage_in.data(), 0, n * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < n; ++i) stage_out[i] = ggml_fp16_to_fp32(stage_in[i]);
        ggml_backend_tensor_set(e.nt, stage_out.data(), 0, n * sizeof(float));
        // Repoint the lookup map so callers see the f32 promoted tensor.
        tensor_by_name_[e.key] = e.nt;
    }
    MT_LOGI("promoted %zu small f16 tensors to f32 (threshold %zu elems, %.1f MB)",
                pending.size(), max_elems, f32_bytes / (1024.0 * 1024.0));
}

bool ModelLoader::has(const std::string& name) const {
    return tensor_by_name_.count(name) > 0;
}

namespace {
int64_t find_key(struct gguf_context* g, const std::string& key) {
    return gguf_find_key(g, key.c_str());  // returns -1 if missing
}
}  // namespace

int32_t ModelLoader::get_i32(const std::string& key, int32_t def) const {
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    enum gguf_type t = gguf_get_kv_type(gguf_, k);
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(gguf_, k);
    if (t == GGUF_TYPE_UINT32) return static_cast<int32_t>(gguf_get_val_u32(gguf_, k));
    return def;
}

int64_t ModelLoader::get_i64(const std::string& key, int64_t def) const {
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    enum gguf_type t = gguf_get_kv_type(gguf_, k);
    if (t == GGUF_TYPE_INT64)  return gguf_get_val_i64(gguf_, k);
    if (t == GGUF_TYPE_UINT64) return static_cast<int64_t>(gguf_get_val_u64(gguf_, k));
    if (t == GGUF_TYPE_INT32)  return gguf_get_val_i32(gguf_, k);
    if (t == GGUF_TYPE_UINT32) return gguf_get_val_u32(gguf_, k);
    return def;
}

uint32_t ModelLoader::get_u32(const std::string& key, uint32_t def) const {
    return static_cast<uint32_t>(get_i32(key, static_cast<int32_t>(def)));
}

float ModelLoader::get_f32(const std::string& key, float def) const {
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    enum gguf_type t = gguf_get_kv_type(gguf_, k);
    if (t == GGUF_TYPE_FLOAT32) return gguf_get_val_f32(gguf_, k);
    if (t == GGUF_TYPE_FLOAT64) return static_cast<float>(gguf_get_val_f64(gguf_, k));
    return def;
}

bool ModelLoader::get_bool(const std::string& key, bool def) const {
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    if (gguf_get_kv_type(gguf_, k) == GGUF_TYPE_BOOL) return gguf_get_val_bool(gguf_, k);
    return def;
}

std::string ModelLoader::get_str(const std::string& key, const std::string& def) const {
    if (!gguf_) return def;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return def;
    if (gguf_get_kv_type(gguf_, k) != GGUF_TYPE_STRING) return def;
    const char* s = gguf_get_val_str(gguf_, k);
    return s ? std::string(s) : def;
}

std::vector<int32_t> ModelLoader::get_i32_array(const std::string& key) const {
    std::vector<int32_t> out;
    if (!gguf_) return out;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return out;
    if (gguf_get_kv_type(gguf_, k) != GGUF_TYPE_ARRAY) return out;
    enum gguf_type at = gguf_get_arr_type(gguf_, k);
    if (at != GGUF_TYPE_INT32 && at != GGUF_TYPE_UINT32) return out;
    const size_t n = gguf_get_arr_n(gguf_, k);
    out.resize(n);
    const auto* data = static_cast<const int32_t*>(gguf_get_arr_data(gguf_, k));
    if (data && n) std::memcpy(out.data(), data, n * sizeof(int32_t));
    return out;
}

std::vector<float> ModelLoader::get_f32_array(const std::string& key) const {
    std::vector<float> out;
    if (!gguf_) return out;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return out;
    if (gguf_get_kv_type(gguf_, k) != GGUF_TYPE_ARRAY) return out;
    if (gguf_get_arr_type(gguf_, k) != GGUF_TYPE_FLOAT32) return out;
    const size_t n = gguf_get_arr_n(gguf_, k);
    out.resize(n);
    const auto* data = static_cast<const float*>(gguf_get_arr_data(gguf_, k));
    if (data && n) std::memcpy(out.data(), data, n * sizeof(float));
    return out;
}

std::vector<std::string> ModelLoader::get_str_array(const std::string& key) const {
    std::vector<std::string> out;
    if (!gguf_) return out;
    int64_t k = find_key(gguf_, key);
    if (k < 0) return out;
    if (gguf_get_kv_type(gguf_, k) != GGUF_TYPE_ARRAY) return out;
    if (gguf_get_arr_type(gguf_, k) != GGUF_TYPE_STRING) return out;
    const size_t n = gguf_get_arr_n(gguf_, k);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const char* s = gguf_get_arr_str(gguf_, k, i);
        out.emplace_back(s ? s : "");
    }
    return out;
}

}  // namespace mt
