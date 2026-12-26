# English ASR pilot on the S25 Ultra

2026-12-25. Small integration experiment. Sources selected before decoding.
No accuracy ranking for natural soft speech, overlapping conversation or new
speakers follows from this pilot. See the [format survey](ASR_SURVEY.md).

## Corpus and splits

[Trelis English scripted test 500](https://huggingface.co/datasets/Trelis/cv-en-scripted-test-500/tree/7f718b7a0cb0a5120d1483ef6f71e11b572d57b7)
labels the speech and text CC0-1.0 and identifies Common Voice English 25.0
test as its source. The [original Mozilla listing](https://mozilladatacollective.com/datasets/cmndapwry02jnmh07dyo46mot)
now reports removal. Provenance relies on the subset card. The downloaded
Parquet matched the published LFS hash. Keep audio, transcript data and
speaker metadata local. No redistribution of the source clips in Git.

* 500 prompted recordings, 494 distinct speaker IDs. The pilot uses three
  technical sentences and three conversational questions from six IDs.
  References are community-validated prompts. No manual re-transcription.
* Reserve 100 other speaker IDs by salted hash order for future held-out
  evaluation. All other speakers go to development. All derivatives follow
  their source. Do not calibrate or select weights on the reserved partition.
  This split cannot rule out prior model exposure to Common Voice.
* Original means FFmpeg decode, mono PCM16 at 16 kHz. Gain-only -24 dB
  also lowers existing background sound. White noise uses a seeded generator
  at +10 dB whole-clip SNR with common peak protection. Separate 3 s zeros
  control. No VAD. Each speech condition contains the same 57 reference words.
* Use the pilot to catch regressions and design tests. For natural spontaneous
  speech investigate [Mozilla English spontaneous](https://mozilladatacollective.com/datasets/cmxnwwbq500f707o0fs87uskh)
  separately, including access terms and reference quality.

From the maintained checkout in Termux, with Node 24 and FFmpeg 9.1

```sh
d="$PWD/.cache/asr"
mkdir -p "$d"
npm install --prefix "$d" --ignore-scripts --no-audit --no-fund hyparquet@1.35.3
curl -fLsS https://huggingface.co/datasets/Trelis/cv-en-scripted-test-500/resolve/7f718b7a0cb0a5120d1483ef6f71e11b572d57b7/data/test-00000-of-00001.parquet -o "$d/cv.parquet"
node scripts/prepare_cv.mjs "$d" pilot
python scripts/prepare_array_probe.py
python tests/python/test_asr_pilot.py
python tests/python/test_score_asr.py
```

The builder validates the Parquet digest and records each WAV digest.
Pilot manifest SHA-256 on this build was
`2645c69b9eb4c2dd772a59f59573d15c90c792834339f9a6c0c1a206305fa7c6`.
Pass dev or heldout explicitly to prepare the other partitions. The runner
only accepts pilot and its synthetic array derivative.

## Local conversion and deployment

Keep the [MOSS setup](TERMUX_HTP.md) and sibling
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp/tree/5700f127e38dd53c4735ea23ef743b4b538eacd4)
separate. The latter already has a strict CPU Qwen3-ASR implementation.
Its checkout was at 5700f12. Existing binaries are identified by digest,
not assumed built from current HEAD. The optional offline conversion uses
NumPy, sibling name tables and ggml_quantize_chunk in the verified local
runtime. Expect about 8.5 GB of model files including the BF16 source.

```sh
python tools/termux/run.py --check --model ../models/moss-transcribe-q8_0.gguf
curl -fLsS https://huggingface.co/handy-computer/Qwen3-ASR-1.7B-gguf/resolve/0e0a596e3959c3f3f2ab7d443a5b6f0f4a4bba6f/Qwen3-ASR-1.7B-Q8_0.gguf -o "$d/qwen.gguf"
for f in config.json tokenizer.json processor_config.json model.safetensors; do
  curl -fLsS "https://huggingface.co/AISpeech/aispeech-ASR-1206-hf/resolve/39b01beffffe49f1c86a214d0d05341d6fbb903a/$f" -o "$d/$f" || break
done
python scripts/prepare_aispeech_q8.py
```

The conversion checks pinned hashes, matches all 151705 defined IDs and
151387 merges, and replaces all 707 learned tensors after BF16, shape,
byte count and name checks. Among tensors, only the filterbank and window come from
the Qwen template. The file retains Qwen deployment settings, special token
handling and prompt. Treat inherited base language metadata as unverified for this English fine-tune. Output SHA-256 here was
`6cd44c67e981611ef0945b393af677d09140da60187d563c1fc55607a8ad0e60`.
This tests an English greedy Q8 deployment of [1206](https://huggingface.co/AISpeech/aispeech-ASR-1206-hf).
Transformers BF16 parity and the author's beam-3 recipe remain untested.

## Reproduction

Run one command at a time with Termux foreground and no competing inference.
Use a fresh destination each time. For interrupted runs add
`--continue-from "$d/previous"` to reuse only completed rows after model,
binary, profile and manifest checks. Keep the previous folder for diagnostics.

```sh
python scripts/run_asr_pilot.py moss "$d/run-moss"
python scripts/run_asr_pilot.py moss4 "$d/run-moss4"
python scripts/run_asr_pilot.py qwen "$d/run-qwen"
python scripts/run_asr_pilot.py aispeech "$d/run-ai"
python scripts/run_asr_pilot.py aispeech "$d/run-array" --suite array
python scripts/score_asr.py "$d/pilot/manifest.jsonl" "$d/run-ai/results.jsonl"
```

Each clip starts a process with four threads and uncached model state.
OS file cache is warm after hashing. Elapsed time includes spawn, model load,
decode, JSON, output redirection, watchdog polling and teardown. Hashing and
preparation are outside the interval. No interactive rendering or placement
logging in timed processes. The runner samples child cgroup, allowed CPUs,
memory and swap about every 100 ms and device telemetry every fifth sample.
Peak RSS is a sampled host maximum. It includes mapped CPU pages and omits
DSP allocations. Missing readings stay unavailable. RTFx is summed audio
seconds divided by summed wall seconds. Single pass, fixed order, thermal
and cache effects possible. Compare platforms as deployed.

MOSS uses 128 new tokens, scheduled HTP encoder, fused attention, approximate
GELU, tiling and packed decoder. A separate trace on 39812523-original
showed 291 HTP and zero CPU encoder matmuls, two HTP adaptor matmuls,
112 HTP matmuls and 28 HTP flash nodes on the first decoder graph.
Untiled scheduled encoder without encoder flash used 192 CPU matmuls
and two HTP matmuls on that graph. Both emitted identical JSON. The Qwen
models use strict CPU, English hint and context 512 with the CLI's own decode
budget. There is no matching HTP path in the installed transcribe.cpp binary.

## Pilot results

One row per deployment. Errors are Levenshtein counts out of 57 for each
column. Technical hits use ten literal phrases per condition, case ignored.
The speed column excludes the silence control. Speech duration including
derivatives is 90.18 seconds.

| Model | Original | -24 dB | +10 dB SNR | Terms /30 | Words on silence | Wall s | RTFx | Sampled RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AISpeech 1206 Q8 CPU | 0 | 0 | 0 | 29 | 0 | 59.60 | 1.51 | 2531 |
| Qwen3-ASR 1.7B Q8 CPU | 1 | 1 | 0 | 30 | 1 | 69.07 | 1.31 | 2531 |
| MOSS Diarize Q8 HTP | 3 | 2 | 1 | 28 | 0 | 49.69 | 1.81 | 270 |
| MOSS Diarize Q4 HTP | 2 | 2 | 1 | 28 | 0 | 47.56 | 1.90 | 199 |

Run m4 used the Q4_0 file with the same requested HTP settings.
All 19 MOSS pairs matched in segment count and speaker labels. Six
raw JSON results were equal. Two inputs differed in segment text.
Median absolute boundary change was zero and maximum was 430 ms.
These are single-speaker clips plus silence. This cannot validate
diarization accuracy. Placement was traced separately for Q8 only.

AISpeech rendered “X ray” once where the reference says “X-ray”. The literal
term check caught that distinction. Qwen substituted “a” for “the” twice
and produced “Okay.” on zeros. MOSS Q8 joined “dye penetrant” into
“dipenetrant” twice. The small improvements with noise do not justify
adding noise to the production pipeline. These errors are relative to
written prompts. Check the spoken wording before attributing each to ASR.

Run directories under `.cache/asr` for the Q8 models are ai2, q1 and moss3 (parent moss2).
The first eight Q8 MOSS clips came from moss2. The next noisy attempt
remained busy for 68 seconds before losing foreground and was terminated.
The retry completed. Successful-clip throughput excludes that failed work.
Earlier harness attempts include a stopped MOSS process and a parser error
on the transcribe.cpp batch header. Raw logs are retained locally.
Successful child samples showed CPUs 0-7 and foreground. Some teardown
samples lost the cgroup after RSS disappeared and the process exited
within 100 ms. Minimum available RAM was 2854 MiB across these three runs.
Minimum swap free was 90 MiB. Sampled individual CPU zone maxima ranged
from 84.1 to 105.4 °C across runs, battery 33.2 to 37.3 °C. These were
sequential runs with different starting conditions. Repeated counterbalanced
runs would be required for causal throughput comparisons.
MOSS binary SHA-256 was
`96e79a2bdd4408748969f9c1145fc2d5e22936616ded0e1cb81a6d0da64278bc`,
transcribe-cli was
`90e9fa4e4eaa67d892e15f9e1ae2180605a2ea1aa7da5795f8e76a5f1c6d09ca`.

## How to test a multi-microphone advantage

The optional array probe takes the same six original recordings and adds
independent Gaussian noise on two simulated channels at -5 dB whole-clip
SNR. Channel two has a known four-sample delay (250 microseconds). Compare
one channel, naive average and delay-compensated average. Duplicating the
first channel gives a bit-identical average. Compare aligned output against
the same clean target after a shared gain adjustment. This is an optimistic
test with exact delay, no reverberation, no clock drift and no competing
speech. It does not model an actual S25 capture.

AISpeech 1206 Q8 on CPU, run array1, produced these paired results.
Signal-to-error includes timing distortion and is averaged across utterances.

| Simulated input | Signal-to-error dB | Errors /57 | WER | Technical hits /10 |
| --- | ---: | ---: | ---: | ---: |
| Single channel | -5.00 | 15 | 26.3% | 8 |
| Both, unaligned | -2.51 | 11 | 19.3% | 9 |
| Both, aligned | -1.99 | 7 | 12.3% | 10 |

On 38504667, “request bus” became “refresh clock” with one channel
and with unaligned averaging. The aligned input recovered both words.
On 644390, all three hypotheses were wrong. The aligned output “I'm just
curious” was fluent but unsupported. Six utterances and one noise draw
per utterance cannot establish robustness. There was no human comparison.
The single and aligned WAVs are under `.cache/asr/array/` with suffixes
`-single.wav` and `-aligned.wav` for listening. No microphone was opened.

The [earlier phone test](LIVE_MICROPHONE.md) established stereo PCM up to
48 kHz. The next hardware check should use consented recordings and inspect
[active microphones](https://developer.android.com/reference/android/media/AudioRecord#getActiveMicrophones())
and [channel mappings](https://developer.android.com/reference/android/media/MicrophoneInfo#getChannelMapping()).
Check if a source moved left to right changes the measured delay in sign,
whether channels are duplicates, and how AGC or other processing affects
them. Keep both channels at native rate until after alignment. Compare
each mic, simple average, delay-and-sum and adaptive beamforming on the
same scenes. Use headsets or USB arrays only as separate conditions.

A motion sensor can update steering when the phone rotates. It cannot
supply missing words. A synchronized close mic or visible mouth movements
can supply independent information. Test each additional sensor with
time-shuffled and muted controls. Include exact silence, one speaker
masked by another, off-target talkers and unfamiliar terminology. Use
independent human listeners, a close-mic adjudicated reference, matched
access to recordings and replay time, and report word errors, speaker
attribution, unsupported insertions and abstention coverage. Separate
a sensor advantage from decoder quality on identical input.
