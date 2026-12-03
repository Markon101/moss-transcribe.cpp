# Working on moss-transcribe.cpp

Start with the [project constitution](CONSTITUTION.md) and
[documentation index](docs/README.md).

This fork keeps the upstream C++17 and ggml build and adds an opt-in Termux
Hexagon build for Snapdragon v79. Read [the Termux guide](docs/TERMUX_HTP.md),
[the backend notes](docs/HTP_BACKEND.md), and
[the validation record](docs/HTP_VALIDATION.md) before changing placement,
quantization, or mobile inference defaults.

## Repository map

- `src/audio_encoder.cpp`, `src/whisper_encoder.cpp`, and
  `src/audio_adaptor.cpp` build the audio features.
- `src/transcribe.cpp` coordinates the pipeline. `src/generate.cpp` builds
  the prompt, gathers token rows, and greedily samples decoder logits.
- `src/qwen3.cpp` and `src/qwen3_decoder.cpp` implement the transformer,
  persistent KV, and tied output projection.
- `src/model_loader.cpp` owns model buffers and decides weight placement.
  `src/backend.cpp` owns the process-wide backend, graph allocators, HTP
  scheduler, and optional placement logging.
- `tools/termux/` holds the runtime snapshot helper, monitored launcher,
  and numerical dispatch probe. `tests/fixtures/` contains public WAVs.

## Changes and validation

- Keep the ordinary upstream build usable without Android, a DSP, or the
  external runtime. Use an explicit Termux CMake build directory.
- Preserve a CPU control on the exact same checkpoint, WAV, and output token
  cap. Compare text, segment boundaries, and recording-local speaker labels.
  Report timestamp or transcription differences explicitly.
- Keep ggml headers, host libraries, and the DSP skeleton from one build.
  The NPU runtime and external Qwen checkout are independent dependencies.
- Two-chunk decode shares projection rows and keeps separate Flash
  Attention reads, KV buffers, positions and stop conditions. Compare
  paired output with serial output on distinct clips of unequal lengths.
  Check the single-chunk tail and resume with one cached chunk.
- Follow the real backing buffer for views and in-place operators. For
  repacked tensors, use only operations supported by that exact ggml build.
  A successful tiny HTP probe validates dispatch and fallback, with full
  transcription checked separately.
- Keep Termux foreground during timed runs. Review recorded foreground,
  allowed CPU list, RAM and swap, and distinguish diagnostic traces from
  placement-disabled timing. Use both a sample and a longer audio fixture
  for changes affecting the encoder or prefill.
- Put private recordings, derived audio, transcripts, runtime binaries,
  checkpoints, and run logs in ignored local storage. Keep public examples
  to bundled fixtures and aggregate private validation results.
- Run `git diff --check` and record tests that skipped for missing external
  fixtures. Link reproducible commands and describe the limits of new claims.
