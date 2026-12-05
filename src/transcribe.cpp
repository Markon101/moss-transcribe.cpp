#include "transcribe.hpp"

#include "audio_io.hpp"
#include "backend.hpp"
#include "audio_encoder.hpp"
#include "audio_cache.hpp"
#include "audio_span.hpp"
#include "tokenizer.hpp"
#include "generate.hpp"
#include "qwen3_decoder.hpp"
#include "common.hpp"

#include <string>
#include <chrono>
#include <cstdlib>
#include <vector>

namespace mt {

static std::string strip(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && (unsigned char)s[b] <= ' ') ++b;
    while (e > b && (unsigned char)s[e - 1] <= ' ') --e;
    return s.substr(b, e - b);
}

using Clock = std::chrono::steady_clock;

static double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

static bool prepare_clip(ModelLoader& m, const std::vector<float>& samples, Tokenizer& tok,
                         std::vector<float>& fused, int& seq, Clock::time_point& encoded,
                         AudioEncoder* audio = nullptr, bool tokenizer_ready = false,
                         bool allow_disk_cache = true, bool fast_audio = false) {
    const Config& c = m.config();
    const int hidden = c.text_hidden;

    // 2. Audio front end -> audio_embeds [hidden x n_tokens].
    int n_tokens = 0;
    std::vector<float> audio_embeds;
    const bool timing = std::getenv("MTD_TIMING") != nullptr;
    const auto cache = allow_disk_cache ? audio_cache_path(samples, m.audio_cache_identity()) : std::string{};
    if (read_audio_cache(cache, hidden, audio_embeds)) {
        n_tokens = static_cast<int>(audio_embeds.size() / hidden);
        MT_LOGI("audio cache: hit");
    } else {
        if (audio) {
            audio_embeds = audio->encode(samples, n_tokens, hidden);
        } else {
            const auto started = Clock::now();
            AudioEncoder local(m, fast_audio);
            if (timing) MT_LOGI("time audio initialization: %.3f ms", milliseconds(Clock::now() - started));
            audio_embeds = local.encode(samples, n_tokens, hidden);
        }
        if (!cache.empty() && n_tokens > 0 && !audio_embeds.empty()) {
            write_audio_cache(cache, audio_embeds);
            MT_LOGI("audio cache: miss");
        }
    }
    if (audio_embeds.empty() || n_tokens <= 0) {
        MT_LOGE("transcribe_pcm16k: audio encoding failed");
        return false;
    }

    encoded = Clock::now();

    // 3. Tokenizer + input_ids (prompt with time-marker-interleaved audio span).
    if (!tokenizer_ready) {
        const auto started = Clock::now();
        if (!tok.load(m)) { MT_LOGE("transcribe_pcm16k: tokenizer load failed"); return false; }
        if (timing) MT_LOGI("time tokenizer initialization: %.3f ms", milliseconds(Clock::now() - started));
    }
    std::vector<int32_t> input_ids =
        build_input_ids(tok, c, c.default_prompt, n_tokens);
    if (input_ids.empty()) { MT_LOGE("transcribe_pcm16k: build_input_ids empty"); return false; }

    // 4. Fuse: embed lookup + masked_scatter audio injection.
    fused =
        fuse_embeds(m, input_ids, audio_embeds, n_tokens, hidden, c.audio_token_id);
    if (fused.empty()) { MT_LOGE("transcribe_pcm16k: fuse_embeds failed"); return false; }

    seq = static_cast<int>(input_ids.size());
    return true;
}

std::string transcribe_pcm16k(ModelLoader& m, const std::vector<float>& samples, int max_new) {
    const Config& c = m.config();
    const auto started = Clock::now();
    Clock::time_point encoded;
    Tokenizer tok;
    std::vector<float> fused;
    int seq = 0;
    if (!prepare_clip(m, samples, tok, fused, seq, encoded)) return {};

    // 5. Greedy generate.
    Qwen3Decoder dec;
    if (!dec.load(m, seq + max_new + 16)) { MT_LOGE("transcribe_pcm16k: decoder load failed"); return {}; }
    const auto prepared = Clock::now();
    std::vector<int32_t> new_ids =
        greedy_generate(dec, m, fused, seq, max_new, c.eos_token_id);
    if (new_ids.empty()) { MT_LOGE("transcribe_pcm16k: no tokens generated"); return {}; }

    if (std::getenv("MTD_TIMING")) {
        const auto ms = [](Clock::duration d) {
            return std::chrono::duration<double, std::milli>(d).count();
        };
        MT_LOGI("time: audio=%.1f ms prompt=%.1f ms generate=%.1f ms prompt_tokens=%d output_tokens=%zu",
                ms(encoded - started), ms(prepared - encoded), ms(Clock::now() - prepared),
                seq, new_ids.size());
    }

    // 6. Decode (skips special tokens, dropping the trailing EOS) + strip.
    std::string text = tok.decode(new_ids);
    return strip(text);
}

LiveTranscriber::LiveTranscriber(ModelLoader& model, bool fast_audio, bool reuse, bool allow_disk_cache)
    : model_(model), fast_audio_(fast_audio), reuse_(reuse), allow_disk_cache_(allow_disk_cache) {}

bool LiveTranscriber::transcribe(const std::vector<float>& samples, int max_new, std::string& text) {
    const bool timing = std::getenv("MTD_TIMING") != nullptr;
    GraphTiming graphs(timing);
    const auto started = Clock::now();
    if (reuse_ && !audio_) {
        audio_ = std::make_unique<AudioEncoder>(model_, fast_audio_);
        if (timing) MT_LOGI("time audio initialization: %.3f ms", milliseconds(Clock::now() - started));
    }
    Tokenizer local_tokenizer;
    if (reuse_ && !tokenizer_) {
        const auto since = Clock::now();
        auto tokenizer = std::make_unique<Tokenizer>();
        if (!tokenizer->load(model_)) return false;
        tokenizer_ = std::move(tokenizer);
        if (timing) MT_LOGI("time tokenizer initialization: %.3f ms", milliseconds(Clock::now() - since));
    }
    Tokenizer& tok = tokenizer_ ? *tokenizer_ : local_tokenizer;
    std::vector<float> fused;
    int seq = 0;
    Clock::time_point encoded;
    const bool clip_ready = prepare_clip(model_, samples, tok, fused, seq, encoded, audio_.get(),
                                         tokenizer_ != nullptr, allow_disk_cache_, fast_audio_);
    if (audio_ && !allow_disk_cache_) audio_->release_audio();
    if (!clip_ready) return false;

    Qwen3Decoder local_decoder;
    const int needed = seq + max_new + 16;
    const auto prompted = Clock::now();
    if (reuse_ && needed > decoder_capacity_) {
        // Round up in small blocks. The maximum legal window and token cap
        // bound the high-water allocation without paying for them up front.
        decoder_.reset();
        decoder_capacity_ = 0;
        auto decoder = std::make_unique<Qwen3Decoder>();
        const int capacity = ((needed + 127) / 128) * 128;
        if (!decoder->load(model_, capacity)) return false;
        decoder_capacity_ = capacity;
        decoder_ = std::move(decoder);
    }
    if (!reuse_ && !local_decoder.load(model_, needed)) return false;
    const auto prepared = Clock::now();
    if (timing) {
        MT_LOGI("time live prepare: audio_and_startup=%.3f ms prompt=%.3f ms decoder_setup=%.3f ms kv_positions=%d",
                milliseconds(encoded - started), milliseconds(prompted - encoded),
                milliseconds(prepared - prompted), decoder_ ? decoder_capacity_ : needed);
    }
    Qwen3Decoder& dec = decoder_ ? *decoder_ : local_decoder;
    // prefill_last resets the cache before building a new causal prefix.
    const auto ids = greedy_generate(dec, model_, fused, seq, max_new, model_.config().eos_token_id);
    if (ids.empty()) return false;
    const auto generated = Clock::now();
    text = strip(tok.decode(ids));
    if (timing) {
        MT_LOGI("time live generate: generate=%.3f ms detokenize=%.3f ms prompt_tokens=%d output_tokens=%zu stop=%s",
                milliseconds(generated - prepared), milliseconds(Clock::now() - generated),
                seq, ids.size(), ids.back() == model_.config().eos_token_id ? "eos" : "cap");
    }
    return true;
}

std::string transcribe_wav(ModelLoader& m, const std::string& wav_path, int max_new,
                           double* audio_seconds) {
    // 1. Load + resample audio to 16 kHz mono, then run the shared PCM core.
    Audio a;
    if (!load_audio_16k_mono(wav_path, a)) {
        MT_LOGE("transcribe_wav: failed to load %s", wav_path.c_str());
        return {};
    }
    if (audio_seconds) *audio_seconds = static_cast<double>(a.samples.size()) / a.sample_rate;
    return transcribe_pcm16k(m, a.samples, max_new);
}

bool transcribe_wav_pair(ModelLoader& m, const std::array<std::string, 2>& paths, int max_new,
                         std::array<std::string, 2>& transcripts, double& audio_seconds) {
    if (!htp_enabled()) {
        MT_LOGE("Paired transcription requires HTP flash attention");
        return false;
    }
    const auto started = Clock::now();
    std::array<std::vector<float>, 2> prompts;
    std::array<int, 2> positions{};
    Tokenizer tokenizers[2];
    Qwen3Decoder decoders[2];
    audio_seconds = 0;
    for (int i = 0; i < 2; ++i) {
        Audio audio;
        if (!load_audio_16k_mono(paths[i], audio)) return false;
        audio_seconds += static_cast<double>(audio.samples.size()) / audio.sample_rate;
        Clock::time_point encoded;
        if (!prepare_clip(m, audio.samples, tokenizers[i], prompts[i], positions[i], encoded)) return false;
    }
    for (int i = 0; i < 2; ++i) {
        if (!decoders[i].load(m, positions[i] + max_new + 16) || !decoders[i].hparams().use_flash_attn) {
            MT_LOGE("Unable to prepare both clips for HTP flash decoding");
            return false;
        }
    }
    const auto prepared = Clock::now();
    std::array<std::vector<int32_t>, 2> ids;
    if (!greedy_generate_pair(decoders[0], decoders[1], m, prompts, positions, max_new,
                              m.config().eos_token_id, ids)) return false;
    for (int i = 0; i < 2; ++i) {
        transcripts[i] = strip(tokenizers[i].decode(ids[i]));
        if (transcripts[i].empty()) return false;
    }
    if (std::getenv("MTD_TIMING")) {
        using Milliseconds = std::chrono::duration<double, std::milli>;
        MT_LOGI("time pair: prepare=%.1f ms generate=%.1f ms output_tokens=%zu,%zu",
                Milliseconds(prepared - started).count(), Milliseconds(Clock::now() - prepared).count(),
                ids[0].size(), ids[1].size());
    }
    return true;
}

}  // namespace mt
