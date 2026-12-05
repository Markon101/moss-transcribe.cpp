#include "audio_encoder.hpp"

#include "common.hpp"   // MT_LOGE / MT_LOGW

#include <algorithm>
#include <cstddef>
#include <vector>

#include <chrono>
#include <cstdlib>

namespace mt {

AudioEncoder::AudioEncoder(ModelLoader& m, bool fast_audio)
    : m_(m), mel_(m), encoder_(m), adaptor_(m), fast_audio_(fast_audio) {}

std::vector<float> AudioEncoder::encode(const std::vector<float>& samples16k,
                                        int& n_tokens, int hidden) {
    n_tokens = 0;
    std::vector<float> out;

    const Config& c = m_.config();
    const int chunk_samples = c.feat_n_samples;              // 480000 (30 s)
    // stride = feat_hop * WHISPER_ENCODER_STRIDE(2) * audio_merge_size.
    const int WHISPER_ENCODER_STRIDE = 2;
    const int stride = c.feat_hop * WHISPER_ENCODER_STRIDE * c.audio_merge_size;  // 1280
    if (chunk_samples <= 0 || stride <= 0) {
        MT_LOGE("AudioEncoder: bad config (chunk=%d stride=%d)", chunk_samples, stride);
        return out;
    }
    if (samples16k.empty()) {
        MT_LOGE("AudioEncoder: empty input samples");
        return out;
    }

    // Accumulate trimmed encoder frames from every chunk, feature-fastest
    // (concat[t*eD + d]), then run the adaptor once on the whole thing.
    concat_.clear();
    int eD = 0;
    int total_token_len = 0;

    const bool timing = std::getenv("MTD_TIMING") != nullptr;
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::duration duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
    };
    double mel_ms = 0, encoder_ms = 0;
    const size_t total = samples16k.size();
    for (size_t off = 0; off < total; off += (size_t)chunk_samples) {
        const size_t unpadded = std::min((size_t)chunk_samples, total - off);
        const int token_len = (int)((unpadded - 1) / (size_t)stride) + 1;
        total_token_len += token_len;

        // Pad chunk to feat_n_samples.
        chunk_.assign(samples16k.begin() + off, samples16k.begin() + off + unpadded);
        chunk_.resize((size_t)chunk_samples, 0.0f);

        int n_mels = 0, T = 0;
        const auto started = Clock::now();
        mel_.compute(chunk_, features_, n_mels, T, fast_audio_);
        const auto after_mel = Clock::now();

        const int Ttrim = token_len * c.audio_merge_size;
        int eT = 0, cD = 0;
        encoder_.encode(features_, n_mels, T, encoded_, eT, cD, fast_audio_ ? Ttrim : 0);
        mel_ms += ms(after_mel - started);
        encoder_ms += ms(Clock::now() - after_mel);
        if (eD == 0) eD = cD;
        else if (cD != eD) { MT_LOGE("AudioEncoder: eD mismatch %d vs %d", cD, eD); return out; }

        if (Ttrim > eT) { MT_LOGE("AudioEncoder: trim %d > eT=%d", Ttrim, eT); return out; }

        concat_.insert(concat_.end(), encoded_.begin(),
                       encoded_.begin() + (size_t)Ttrim * (size_t)eD);
    }

    if (concat_.empty() || eD <= 0) { MT_LOGE("AudioEncoder: no encoder frames"); return out; }

    const int concatT = (int)(concat_.size() / (size_t)eD);
    int N = 0, H = 0;
    const auto started = Clock::now();
    adaptor_.apply(concat_, concatT, eD, out, N, H);
    if (timing) {
        MT_LOGI("time audio: mel=%.1f ms whisper=%.1f ms adaptor=%.1f ms",
                mel_ms, encoder_ms, ms(Clock::now() - started));
    }
    if (N != total_token_len) {
        MT_LOGW("AudioEncoder: adaptor N=%d != Sum(token_len)=%d", N, total_token_len);
    }
    if (hidden > 0 && H != hidden) {
        MT_LOGE("AudioEncoder: adaptor H=%d != expected hidden=%d", H, hidden);
        out.clear();
        return out;
    }
    n_tokens = N;
    return out;
}

void AudioEncoder::release_audio() {
    mel_.release_samples();
    chunk_.clear();
    features_.clear();
    encoded_.clear();
    concat_.clear();
}

}  // namespace mt
