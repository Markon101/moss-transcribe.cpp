#ifndef MT_TRANSCRIBE_HPP
#define MT_TRANSCRIBE_HPP

// Top-level transcription: wav -> text.
//
// Chains audio_io -> AudioEncoder -> build_input_ids -> fuse_embeds ->
// greedy_generate -> tokenizer.decode, reproducing the reference pipeline.

#include "model_loader.hpp"
#include "audio_encoder.hpp"
#include "qwen3_decoder.hpp"
#include "tokenizer.hpp"

#include <array>
#include <memory>
#include <string>
#include <vector>

namespace mt {

// Transcribe a wav file. Loads and resamples the audio to 16 kHz mono, runs the
// full pipeline, and returns the decoded transcript text (trailing EOS dropped,
// whitespace stripped). Returns an empty string on error.
std::string transcribe_wav(ModelLoader& m, const std::string& wav_path, int max_new,
                           double* audio_seconds = nullptr);

// Two independent clips share the decoder's weight projections.
bool transcribe_wav_pair(ModelLoader& m, const std::array<std::string, 2>& paths, int max_new,
                         std::array<std::string, 2>& transcripts, double& audio_seconds);

// Transcribe already-decoded 16 kHz mono float PCM. Runs the audio front end,
// prompt/fusion, greedy generation and detokenization -- the shared core behind
// both transcribe_wav and the C-API PCM entry point. `samples` MUST already be
// 16 kHz mono. Returns an empty string on error.
std::string transcribe_pcm16k(ModelLoader& m, const std::vector<float>& samples,
                              int max_new);

// Serial, independent live windows on one model and backend. A cache slot is
// reused only after prefill has reset its logical length to position zero.
class LiveTranscriber {
public:
    LiveTranscriber(ModelLoader& model, bool fast_audio, bool reuse, bool allow_disk_cache);
    bool transcribe(const std::vector<float>& samples, int max_new, std::string& text);

private:
    ModelLoader& model_;
    bool fast_audio_, reuse_, allow_disk_cache_;
    std::unique_ptr<AudioEncoder> audio_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<Qwen3Decoder> decoder_;
    int decoder_capacity_ = 0;
};

}  // namespace mt

#endif  // MT_TRANSCRIBE_HPP
