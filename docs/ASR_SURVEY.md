# ASR compatibility and evaluation, 2026-12-25

See the subsequent [S25 pilot](ASR_PILOT.md) for local Qwen and AISpeech inference, conversion and held-out split details. The availability checks below predate that run.
Keep the S25 Diarize path as the control. Try English alternatives with an
existing runner before porting any graph. File listings establish availability.
Only the local MOSS profiles below have prior device evidence in this checkout.

## What works here

At 8b59f08, termux-htp is 17 commits ahead and zero behind
[LocalAI master](https://github.com/localai-org/moss-transcribe.cpp/commit/190a569c13)
(July 17, CUDA K-quant host embedding fallback). Recheck with
`git rev-list --left-right --count upstream/master...HEAD` after refreshing refs.
The fork adds an external matched v79 runtime, placement and telemetry,
Whisper tiling and fusion, Flash Attention, packed projections, paired decoding,
resident microphone and resumable batch tools. Standalone CPU and ordinary
ggml CUDA, Metal, Vulkan and HIP builds are separate from the Termux runtime.
See [placement](HTP_BACKEND.md), [CPU](ANDROID_CPU_AUDIT.md) and [defaults](TERMUX_HTP.md).
Direct and links use Q8_0, live and the parent scanner use Q4_0.

* Read both local GGUF metadata and tensor directories. Same 684 names and
  shapes, 341 F32 and 343 Q4_0 or Q8_0 including the 1024 × 151936 embedding.
  [mudler](https://huggingface.co/mudler/moss-transcribe.cpp-gguf/tree/main)
  also lists F16 and K-quants. The local converter's quantization allowlist
  covers F16 and Q8_0. Use the published Q4_0 for reproduction.
* A range read of the first 10 MB of [cstr Q8_0](https://huggingface.co/cstr/MOSS-Transcribe-Diarize-GGUF/tree/main)
  at 17b039a39 found 685 tensors, 339 F32, 150 F16 including embedding,
  196 Q8_0. Same architecture string, but moss_diarize.* and audio.mel_filters
  fail [loader](../src/model_loader.cpp) requirements for mtd.*, tokenizer.tokens
  and mel_filters. Renaming the file cannot fix this. Use CrispASR for this file.
* [Prior live replay](LIVE_OPTIMIZATION_PASS_2.md) found Q8 about 11% slower
  and five of seven objects different. [Q8 CPU versus HTP](HTP_VALIDATION.md)
  preserved short and long fixture text and labels with up to 70 ms boundary
  drift. Neither comparison establishes WER. CPU Whisper with HTP downstream
  and HTP-scheduled Whisper need separate placement records.
* First mixed trial should keep the audio encoder and tied embedding/output
  at Q8_0 and use Q4_0 decoder blocks, then isolate each change. This needs
  a conversion recipe and validation. Keep Q/K/V and gate/up groups internally
  uniform or add_packed_projection skips packing. Check host embedding reads,
  DSP mappings and fallback. Treat KV precision as a separate factor.

## Existing implementations

Checked [CrispASR main](https://github.com/CrispStrobe/CrispASR/tree/fbe674f7335bfa34ecf5f98bd048387f986c1b24)
and Hub file lists. Recent changes include [Diarize beam and sampling](https://github.com/CrispStrobe/CrispASR/commit/71c6b39ec),
[shared KV views](https://github.com/CrispStrobe/CrispASR/commit/d23625805)
and [draft verification](https://github.com/CrispStrobe/CrispASR/commit/313e91d48).
Compare greedy first. No verified v79 placement for these runners here.

| Candidate and files | Route and reason to test |
| --- | --- |
| [Qwen3-ASR 0.6B](https://huggingface.co/cstr/qwen3-asr-0.6b-GGUF/tree/main) and [1.7B](https://huggingface.co/cstr/qwen3-asr-1.7b-GGUF/tree/main) | CrispASR qwen3, Q8_0 and Q4_K for both, also Q4_0 for 1.7B. Compare small versus large at Q8 first. Keep importance-matrix variants separate. [ggml-org](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/tree/main) provides separate llama.cpp model and mmproj files. Test that route for Hexagon decoder placement before integrating another runtime. |
| [Odesa 1 Mini](https://huggingface.co/cstr/odesa-1-mini-GGUF/tree/main), [Oruk Fourier](https://huggingface.co/cstr/oruk-fourier-2b-GGUF/tree/main), [Musci 1019](https://huggingface.co/cstr/musci-asr-qwen-1019-GGUF/tree/main) | Existing Qwen derivatives with F16, Q8_0 and Q4_K. Prioritize Odesa for English, check Oruk's noncommercial license. Musci adds a multilingual comparison. |
| [MOSS preview 2B](https://huggingface.co/cstr/MOSS-Transcribe-preview-2B-GGUF/tree/main) | CrispASR moss-transcribe, including F16 and Q4_K. Windowed Omni encoder and gated adapter differ from Whisper and VQAdaptor in moss-diarize. Score plain English separately from speaker tasks. |
| [MOSS Audio 4B Instruct](https://huggingface.co/cstr/MOSS-Audio-4B-Instruct-GGUF/tree/main) | CrispASR moss-audio F16 or Q4_K. DeepStack feature injection and 36-layer LM require a different graph. [Audio understanding](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-4B-Instruct) warrants a separate prompt-controlled test for invented words and paraphrase. |
| [Parakeet v3](https://huggingface.co/cstr/parakeet-tdt-0.6b-v3-GGUF/tree/main) and [Fluid Speech Pro](https://huggingface.co/cstr/fluid-speech-pro-GGUF/tree/main) | CrispASR Parakeet family. Compare Fluid standard and clean Q8_0 on identical noisy and quiet clips, checking deletions. Both families also have Q4_K. |

### AISpeech conversion check

[1206](https://huggingface.co/AISpeech/aispeech-ASR-1206-hf) at 39b01beff
ships safetensors. No matching public GGUF surfaced in the AISpeech-ASR search.
Read bytes 0–199999 of model.safetensors, decode the little-endian uint64
header length then JSON, omit __metadata__, and apply the HF direct and regex
tables in the [Crisp converter](https://github.com/CrispStrobe/CrispASR/blob/fbe674f7335bfa34ecf5f98bd048387f986c1b24/models/convert-qwen3-asr-to-gguf.py).
707 keys mapped to 707 distinct names with zero misses. Config has 24 audio
layers at 1024, 28 text layers at 2048, tied embeddings and 151936 vocabulary.
Try this converter first. Verify shapes, tokenizer merges, audio special IDs,
English prompt and greedy tokens against Transformers before quantizing.
The author's beam-3 WERs include AMI 6.43%, URGENT2024 8.34% and VoiceCodeBench
3.29%. These motivate tests, with no local or quiet-speech result implied.
[Pro 1212](https://huggingface.co/AISpeech/aispeech-ASR-pro-1212-hf) is an
ensemble with additional recognizers, routing and error correction including
a noise-dependent LoRA. A single converted 1206 cannot reproduce it.

### GTX 1080 Ti

Use [CUDA 12.9 or earlier](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers)
with sm_61 support. On the GPU host, start with the vendored ggml path.

```sh
cmake -S . -B build-pascal -DMT_GGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DMT_BUILD_CLI=ON
cmake --build build-pascal -j4
```

ggml-cuda/common.cuh sets the DP4A threshold to 610 and mmq.cu checks
compiled capability. Confirm actual integer dot instructions with cuobjdump
on the loaded CUDA binary and profile active kernels separately for decode
and prefill. Compare default dispatch with GGML_CUDA_FORCE_MMQ in a separate
build, including host lookup costs. No Pascal build, speed or VRAM result here.
Only pursue new kernels after identifying missed dispatch or a measured bottleneck.

## Offline paired evaluation

Reuse [CrispASR benchmark records](https://github.com/CrispStrobe/CrispASR/blob/fbe674f7335bfa34ecf5f98bd048387f986c1b24/tests/benchmark_asr.py)
and local tools/termux telemetry. The scorer consumes one exported run per
file. It never starts inference. From the checkout run

```sh
python tests/python/test_score_asr.py
python scripts/score_asr.py "$PRIVATE/manifest.jsonl" "$PRIVATE/q8.jsonl"
python scripts/score_asr.py "$PRIVATE/manifest.jsonl" "$PRIVATE/q4.jsonl"
```

Example manifest row followed by a synthetic result row in a separate file

```jsonl
{"id":"s01","condition":"quiet","seconds":3,"reference":"Use C++ on Hexagon","terms":["C++","Hexagon"]}
{"id":"s01","status":"ok","text":"Use C on Hexagon","wall_s":1,"peak_rss_mib":500}
```

WER is summed edit distance divided by reference words, casefolded with
apostrophes removed and punctuation split. Term hits count case-insensitive
literal phrases with word boundaries once per listed item. Review false
positives manually. Give silence its own condition. RTFx uses total audio
over total wall time for serial clips. Missing telemetry yields null.
IDs must match exactly and failed runs stop scoring. Retain failures separately.

Freeze consented, human-checked references and PCM hashes by speaker and
session before tuning. Keep derived variants together. Reserve separate
calibration, development and sealed test speakers. Exclude test recordings
from importance matrices, weight edits and prompt selection. Existing short
and long WAVs are regression controls. No held-out corpus was created here.

Pair natural soft speech with ordinary conversation, overlap, technical
dictation, room tone and silence. Add fixed gain-only attenuation and fixed
noise mixes at 20, 10 and 0 dB SNR with saved seeds and no clipping. Compare
fixed cuts against live VAD to locate dropped quiet speech. Preserve raw
outputs, term errors, speaker permutations and boundary drift. Record model,
binary, prompt, caps, audio hashes and split revision. Separate cold and warm,
foreground and background, traced and untraced. Sample child CPU affinity,
RAM, swap, DSP allocation or VRAM and thermals. Compare per-condition deltas
against the same parent model before attributing any effect to weight edits.
