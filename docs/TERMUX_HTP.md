# Termux on Snapdragon Hexagon v79

For [standalone CPU inference](ANDROID_CPU_AUDIT.md#reproduction-and-controls),
skip this setup. Even `run.py --device cpu` below requires the matched
runtime snapshot. That control uses CPU throughout. The default
`--encoder cpu` controls Whisper placement only.

This build links the same ggml/FastRPC runtime used by the
[Qwen3-TTS NPU-Max fork](https://github.com/Markon101/qwen3-tts.cpp/tree/npu-max-icl-fix).
The WAV runner, `tools/termux/run.py`, defaults to CPU Whisper and F32
decoder KV. It runs the audio adaptor and eligible decoder operations on
HTP0 and keeps the tied vocabulary projection on CPU. Select `--encoder htp`
for scheduled Whisper on HTP. Add `--flash-attn` for fused HTP decoder
attention with F16 KV. The live microphone launcher enables HTP scheduling
and flash attention for Whisper and the decoder. [Live microphone guide](LIVE_MICROPHONE.md)

## Build

Use Termux with Python 3.11+, Git, Clang, CMake, and Ninja. Put the
Qwen3-TTS repository at a path of your choice and build the NPU-Max
runtime there using its [v79 build notes](https://github.com/Markon101/qwen3-tts.cpp/blob/npu-max-icl-fix/docs/NPU_V79.md).
The initial MOSS validation used Qwen3-TTS commit `941d301` and ggml
`717597a2aa208a78b773a146544f4d28825ff08b`.

Build from the root of this MOSS checkout.

```sh
python tools/termux/snapshot.py /path/to/qwen3-tts.cpp
cmake -S . -B build -G Ninja -DMT_GGML_RUNTIME_DIR="$PWD/.cache/npu-runtime" -DMT_BUILD_TESTS=ON
cmake --build build --parallel 1
```

The snapshot copies ggml headers, shared libraries, versioned library
links, and the DSP skeleton. It records their hashes. Use `--build` on
`snapshot.py` if the ggml build is outside Qwen's `.cache/npu-max/build`.
Use `--runtime` and `--build` on `run.py` for alternative directories.
The standalone upstream build still uses the `third_party/ggml` submodule.
For a clean upstream build, clone recursively and omit `MT_GGML_RUNTIME_DIR`.

## Checkpoint and audio

The pinned release contains both port-specific GGUFs. Put the checkpoint
for your entry point in `models/` or pass its path with `--model`.

| Entry point | Default checkpoint |
| --- | --- |
| `./transcribe-live.sh` | `moss-transcribe-q4_0.gguf` |
| `tools/termux/run.py` and `tools/termux/transcribe_links.py` | `moss-transcribe-q8_0.gguf` |

Verify the Q8_0 checkpoint against this SHA-256 before diagnosing hardware
issues. [Pinned GGUF release](https://huggingface.co/mudler/moss-transcribe.cpp-gguf/tree/54e4bbd17da3f84adf1c1bcf7791b9b9266f741e)

```text
ed6c35d0d527c5d03171c3eb448e2150a42c76a51e3e73aa821e351c3da8307c
```

The loader expects `moss_transcribe_diarize`, `mtd.*` metadata,
`tokenizer.tokens`, and the port's encoder and decoder tensor names.
A GGUF with architecture `moss` and metadata `stt.moss.*` uses a
different schema. See the original Q8_0 controls and the later live
Q4_0 comparisons. [HTP validation](HTP_VALIDATION.md) · [Live benchmarks](LIVE_OPTIMIZATION_PASS_2.md)

Use FFmpeg to convert other formats to PCM WAV.

```sh
ffmpeg -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le input.wav
```

The pinned Q4_0 checkpoint is 535,272,448 bytes and supports the
optimized HTP projection tiles and decoder packing on this runtime.
The Q4_0 file has SHA-256
`571dc83e4dd4567bcf2070151d209454be4f6396d98b590ab92dfb49cddde178`.
[Q4_0 release](https://huggingface.co/mudler/moss-transcribe.cpp-gguf/tree/54e4bbd17da3f84adf1c1bcf7791b9b9266f741e)

## Run

Keep Termux on screen during each run. The launcher hashes the runtime
and records available memory, swap, foreground status, process RSS,
and allowed CPUs. It stops and reaps its own process on memory pressure,
loss of foreground, timeout, SIGINT, or SIGTERM.

```sh
python tools/termux/run.py --check
python tools/termux/run.py --probe
python tools/termux/run.py tests/fixtures/short.wav --device cpu --max-new 128 --format json
python tools/termux/run.py tests/fixtures/short.wav --max-new 128 --format json
python tools/termux/run.py tests/fixtures/short.wav --encoder htp --max-new 128 --format json
python tools/termux/run.py tests/fixtures/long.wav --flash-attn --max-new 384 --format json
```

The defaults are four CPU threads, four HVX workers, 256 generated
tokens and a 180-second time limit. Use `MTD_THREADS`,
`GGML_HEXAGON_NHVX`, `--max-new`, and `--timeout` as needed. A low
token cap can intentionally truncate the transcript. The admission
guard accounts for checkpoint size, predicted KV memory, work buffers,
and a memory reserve. It is an estimate for this phone class.

Transcripts go to stdout and logs to stderr. The stderr header names
the run directory under `.cache/runs/`, with process status, memory and
placement JSONL. Set `MTD_TIMING=1` to log audio, prompt, and generation
stage timings. Use `--no-placement` for timing comparisons and run a
separate placement-enabled control. See [validation](HTP_VALIDATION.md).

Two independent HTP switches are available for comparative testing.
`MTD_HTP_FUSED_SWIGLU=1` replaces the decoder's separate SiLU and
multiply with ggml's fused SwiGLU. `MTD_HTP_HOST_GATHER=1` reads the
CPU-owned token table one row at a time through ggml's backend API,
avoiding a separate gather graph. Both switches default off and apply
with either decoder attention mode. Run records include the requested
switch settings.

## Live microphone

After the Termux build, grant microphone access and check capture with
`./transcribe-live.sh --mic-check`. Run `./transcribe-live.sh` to transcribe,
or add `--ephemeral --allow-background` for display-only output across
Android foreground changes. Use `--profile-stages` in a persistent session
to collect stage timings in `engine.log`. [Live setup, capture options and privacy](LIVE_MICROPHONE.md) · [Live benchmarks](LIVE_OPTIMIZATION_PASS_2.md)

## Combine the optional acceleration paths

Use `--encoder htp --encoder-flash-attn` for the mixed Whisper graph
with fused F16 attention. The CPU encoder can also use
`--encoder-flash-attn` with F32 attention. Both are experimental.
The HTP route retains CPU fallback for the large Whisper projections.
The link launcher saves the encoder flags and decoder switches
with the batch for resume.

`MTD_HTP_PACKED_PROJECTIONS=1` packs eligible Q8_0 or Q4_0 Q/K/V and gate/up
weights while loading. The loader replaces the separate tensors in
its backend allocation and preserves them for groups with unsupported
shapes or types. The packed gate/up graph uses fused SwiGLU.
`MTD_HTP_HOST_ARGMAX=1` selects the first maximum directly in the
CPU vocabulary output buffer. Greedy prefill returns one hidden row.
The full-logits and full-prefill interfaces remain available for parity
checks.

Set `MTD_AUDIO_CACHE_DIR` to a private directory to reuse post-adaptor
audio embeddings across runs with the same audio, model, and encoder
settings. This feature requires a build with OpenSSL. Cache files use
checksums and atomic publication. The decoder runs again on each hit,
so decoder settings can vary while reusing the same encoded input.

```sh
MTD_TIMING=1 MTD_MEL_THREADS=4 MTD_HTP_PACKED_PROJECTIONS=1 \
  MTD_HTP_HOST_GATHER=1 MTD_HTP_HOST_ARGMAX=1 \
  MTD_AUDIO_CACHE_DIR="$PWD/.cache/audio-embeddings" \
  python tools/termux/run.py tests/fixtures/short.wav \
    --encoder htp --encoder-flash-attn --flash-attn --max-new 128 --format json
```

`MTD_TIMING=1` also reports mel, Whisper, adaptor, decoder prefill,
decode steps, token gather, and vocabulary projection with selection.
Use a warm cache to compare decoder variants on identical embeddings.

## Optimized link launcher

The workspace's `transcribe-links.sh` passes `--optimized`,
`--allow-background`, and `--no-ram-guard`. The equivalent options for
a direct call are shown below.

```sh
python tools/termux/transcribe_links.py --optimized --allow-background --no-ram-guard \
  --transcript-dir '/sdcard/Moss transcriptions'
```

The optimized profile uses HTP Whisper with flash attention,
768-position projection tiles, 512-channel convolution tiles and
approximate GELU. It also enables decoder flash attention, packed
projections, fused SwiGLU, host gather and selection, and four mel
workers. Audio embeddings are cached in `.cache/audio-embeddings` on
builds with OpenSSL.

The workspace wrapper exports completed transcripts to
`/sdcard/Moss transcriptions` as timestamped `.txt`, structured `.json`,
and `.plain.txt` with just the transcript text. Names are based on video
titles. It adds a numeric suffix when a different transcript already
uses the same name. The local batch directory holds audio, chunk state,
logs and all three transcript formats. Use `--transcript-dir` to choose
a different export directory.

New links get these defaults. Saved links retain their encoder and
decoder settings so a resumed transcript uses the same numerical
profile. The RAM bypass skips the admission threshold and low-memory
stop on every chunk. Memory telemetry and the timeout remain active.
Pass `--ram-guard` to restore admission and runtime memory checks.

## Two independent chunks per decoder step

Pass `--batch-size 2` to the link launcher to pair adjacent chunks
that still need transcription. Batch size one is the default.
The batch shares one model load and packs the two active tokens into
one transformer projection and one CPU vocabulary projection.
Whisper encoding and prompt prefill run per clip. The two sequences
retain independent attention, KV caches, positions and EOS handling.
When one sequence finishes, the other continues through ordinary
single-token decode.

```sh
python tools/termux/transcribe_links.py --optimized --batch-size 2 'https://youtu.be/VIDEO_ID'
```

For local WAVs, pass `--pair-with second.wav --flash-attn --format json`
to `tools/termux/run.py`. The output is an array of two transcript
arrays in input order. The paired mode requires HTP Flash Attention
and uses two KV caches. The link runner saves each result individually
and resumes with the saved batch size. A cached partner leaves the
pending chunk on the single path.

## Performance and device summaries

The Termux launchers show RTF, playback-relative speed and device
averages on stderr. [Hexagon Observatory](OBSERVATORY.md) documents the
live dashboard, per-session telemetry and optional FastRPC and DSP
profiling. The [performance guide](PERFORMANCE.md) covers background
execution, memory admission and experimental encoder settings.

## Diagnose a failed run

- Missing HTP0 or HTP registry mismatch fails the explicit NPU request.
  Check DSP architecture, runtime paths, manifest hashes, and whether
  the handset's FastRPC driver loads.
- A timeout before any logged placement can happen before a graph
  finishes. `GGML_HEXAGON_VERBOSE=1` shows operation and buffer dispatch
  in the matching backend. Keep verbose runs out of timing summaries.
- A graph with matrix products assigned entirely to CPU is rejected in
  HTP mode. CPU-only vocabulary and optional Whisper graphs use
  deliberate CPU execution and have no HTP placement rows.
- Long clips grow the F32 KV and attention footprint. The currently
  validated scope is recorded in [validation](HTP_VALIDATION.md).

## Scan local recordings

From the checkout root, run the scanner on a directory of recordings.
Install Termux FFmpeg for both ffmpeg and ffprobe.

```sh
python tools/termux/transcribe_local.py /sdcard/STT --ram-guard --no-allow-background
```

The scanner defaults to Q4_0 in the parent workspace's models directory,
then checks this checkout's models directory if that file is absent.
Use `--model` to select an explicit GGUF. It defaults to paired decoding,
allows background execution and disables the RAM guard unless overridden.
It skips TXT and JSON files and writes timestamped TXT, plain TXT and JSON
beside the recordings. Rerun the same command to resume cached chunks.
The scanner removes converted WAVs after export and keeps transcript state
under `.cache/local-transcripts`. Original recordings remain in place.
