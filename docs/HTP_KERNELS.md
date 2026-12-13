# Hexagon attention and matrix kernels on SM8750

The v79 runtime comes from the external ggml build. MOSS builds the
graphs and chooses tensor layouts. Its CLI executable does not contain
the code that runs on the DSP.

## Profile a bundled fixture

Start in the checkout root after following [the build guide](TERMUX_HTP.md).
Keep Termux foreground. Use a fresh process and disable the embedding cache
so the encoder is measured. This example uses the parent workspace's Q8 file.

```sh
export MTD_TIMING=1 MTD_HTP_TILE=768 MTD_HTP_CONV_TILE=512 MTD_HTP_FAST_GELU=1
export MTD_HTP_PACKED_PROJECTIONS=1 MTD_HTP_FUSED_SWIGLU=1 MTD_MEL_THREADS=4
export MTD_HTP_HOST_ARGMAX=1 MTD_HTP_HOST_GATHER=1
unset MTD_AUDIO_CACHE_DIR
mkdir -p .cache/kernel-check
python tools/termux/run.py tests/fixtures/long.wav --model ../models/moss-transcribe-q8_0.gguf \
  --encoder htp --encoder-flash-attn --flash-attn --format json --max-new 384 \
  --no-placement --telemetry log --htp-profile \
  >.cache/kernel-check/long.json 2>.cache/kernel-check/long.log
record=$(sed -n 's/^Run records: //p' .cache/kernel-check/long.log)
python tools/termux/profile_kernels.py "$record/htp-profile.log"
```

The CSV groups verbose profile rows by projection, type and shape. It
sums operator times and cycles. For attention the shape describes Q and
the last columns show the observed KV range. Stage names are inferred
from the MOSS head geometry and projection names. A two-row matrix can
also occur outside paired generation. Compact records without shapes
cannot be classified. Omit `--htp-profile` for wall comparisons.

## Device observations

The pinned ggml revision is `717597a2aa208a78b773a146544f4d28825ff08b`.
The following are summed DSP operator milliseconds from single diagnostic
runs, with host telemetry logged, no dashboard and placement disabled.
The phone was compiling trial binaries concurrently. Compare the work
distribution within each run. Use separate timing runs to assess speed.

| Stage | Q8 short | Q8 long | Q8 pair | Q4 short |
| --- | ---: | ---: | ---: | ---: |
| Whisper attention | 633.5 | 1270.0 | 1908.0 | 633.1 |
| Whisper matrix products | 304.9 | 599.0 | 900.0 | 249.9 |
| Prefill attention | 41.3 | 179.5 | 222.6 | 43.7 |
| Prefill matrix products | 69.1 | 97.3 | 164.9 | 46.6 |
| Decode attention | 405.4 | 2262.4 | 2589.0 | 324.3 |
| Decode matrix products | 657.5 | 2657.9 | 2824.9 | 407.4 |

Q8 long generated 293 tokens. Its 292 single-token steps ran 8,176
attention calls at 652–943 keys and 32,704 matrix products. Gate/up
accounted for 1,041 ms, QKV 699 ms, down 545 ms and attention output
373 ms. The vocabulary head runs on CPU. The pair shared 70 matrix
steps (739 ms) and continued with a single stream (2,086 ms). The
histories still require independent attention. Q4 is a separate model
control and has no implied quality equivalence to Q8.

## What the external runtime does

Under `ggml/src/ggml-hexagon/htp/`, `flash-attn-ops.c` first tries HMX
for these head dimensions and F16 K/V. In `hmx-flash-attn-ops.c`, two
query heads share each KV head. With one query token only two rows are
useful in a 32-row HMX tile. The block search favors three or more KV
blocks to overlap HMX and HVX work. That introduces queue operations and
worker barriers even for a single token. The attention experiment keeps
the same block search and switches to the existing sequential HMX loop
for unmasked, single-query, 128-wide heads with a grouping factor of two.
Whisper and multi-token prefill keep their existing schedule.

In `matmul-ops.c`, matrices with fewer than 32 activation rows use HVX.
Single-token quantized projections stream weight rows through a circular
VTCM buffer. The matrix trial doubles its depth from 16 to 32 rows.
This also increases scratch memory for other products sharing that
constant. Check both encoder and decoder before considering deployment.

## Isolated trial builds

Use a trusted Qwen3-TTS NPU-Max tree with its existing Ninja build,
v79 objects, emulated compiler and SDK. The builder executes compiler
commands from that build. It verifies the clean ggml source revision
and snapshot manifest, copies DSP objects to temporary storage, recompiles
one translation unit for each changed arm and links the skeleton there.
The control just relinks the original objects. Use fresh output paths.

```sh
qwen=$HOME/qwen3-tts-workspace/repos/Markon101-qwen3-tts.cpp
for arm in control attention matmul; do
  python tools/termux/build_kernel_trial.py "$qwen" "$arm" ".cache/kernel-check/$arm" || break
  python tools/termux/run.py --runtime ".cache/kernel-check/$arm" --probe || break
done
```

Pass `--runtime .cache/kernel-check/attention` or the corresponding
directory to the fixture command. Omitting that flag uses the installed
snapshot. Compare against the same checkpoint, token cap and settings
with `cmp` on JSON output. Use `short.wav --pair-with tests/fixtures/long.wav`
with the full path to the first WAV for paired tests. Keep experiments
out of the installed runtime and the normal batch launchers.

## Attention schedule results

The isolated attention skeleton SHA-256 was
`2cc932c68fffad3d9be8c551e340d4aebdb3eafcf98595d40dff71444a4bbc55`.
It passed all three numerical probe graphs on HTP0 with maximum
absolute error 0.00029104. For diagnostics, a local test executable
printed the generated integer sequences immediately before tokenization
was reversed in `src/transcribe.cpp`. The table compares each trial
against its own stock runtime control. Both the token sequences and
the parsed JSON matched exactly, including timestamps and speakers.

| Fixture | Generated IDs | Stock decode attention ms | Sequential decode attention ms |
| --- | ---: | ---: | ---: |
| Q8 short | 71 | 405.4 | 195.7 |
| Q8 long | 293 | 2262.4 | 1970.3 |
| Q8 short + long paired | 71 + 293 | 2589.0 | 2154.2 |
| Q4 short | 71 | 324.3 | 200.1 |

The estimated DSP active clocks were 2,125–2,128 MHz across these
diagnostics. The short Q8 run covered 228–297 keys. In the 228–255
range the mean per-call count dropped from 401k to 196k cycles.
At 896–943 keys on the longer clip it dropped from 633k to 574k.
Longer histories may benefit from overlap again. The experiment changes
all matching single-query lengths, including lengths beyond this test.
Keep the trial opt-in. These clips do not establish long-form or
multilingual quality or bitwise equality of internal activations.

## Matrix buffer results and build controls

The unmodified relink matched the installed DSP library byte for byte
(SHA-256 `b6dad7785e4eee9a50d5cbe7ad1f2474dc0147e51d1b5a6cf43475d92b99f94f`).
All three links warned about an expected activate and weight pair in
`core_dot_chunk_fp16`. The warning also occurred on the unchanged control.
The matrix trial produced SHA-256
`995bd900ff59fea1b582831e043d5c701334059642317d058b754adbc5287e79`.
It passed the probe with the same maximum error and matched the Q8
short and long token sequences and JSON. Its first decode matrix totals
were 621.1 and 2,586.5 ms. The stock diagnostics above ran during
compilation, while these two diagnostics ran after linking finished.
Small differences here are inconclusive.

The local model SHA-256 values were
`ed6c35d0d527c5d03171c3eb448e2150a42c76a51e3e73aa821e351c3da8307c`
for Q8 and
`571dc83e4dd4567bcf2070151d209454be4f6396d98b590ab92dfb49cddde178`
for Q4. New launcher records include `runtime_manifest_sha256` and
`runtime_dir` in `status.json` to distinguish runtime selections.

## Unprofiled Q8 timing

After compilation finished, the ordinary CLI ran cold with no placement,
DSP profiling or token logging. Stage timing and hardware logs stayed on
with no dashboard. All 15 JSON results matched their stock references.
The table reports child wall seconds and decoder step milliseconds
excluding prefill and the separate CPU vocabulary head.

| Clip and arm | Wall samples (s) | Median wall (s) | Median RTF | Median decoder (ms) |
| --- | --- | ---: | ---: | ---: |
| 11 s stock | 4.032, 4.031, 4.028 | 4.031 | 0.366 | 1178.5 |
| 11 s attention | 3.693, 3.843, 3.844 | 3.843 | 0.349 | 973.2 |
| 11 s matrix | 3.842, 3.892, 4.025 | 3.892 | 0.354 | 1174.2 |
| 44 s stock | 11.190, 11.547 | 11.369 | 0.258 | 5644.0 |
| 44 s attention | 11.195, 11.346 | 11.271 | 0.256 | 5384.3 |
| 44 s matrix | 11.492, 11.759 | 11.626 | 0.264 | 5713.4 |

Order was stock, attention, matrix, matrix, attention, stock on both
clips, with an additional attention, stock, matrix sequence on short.
All 211 samples were foreground with CPUs 0–7. Minimum available RAM
was 3,261 MiB, minimum free swap 1,226 MiB and peak sampled child RSS
273 MiB. Mean policy6 frequency ranged from 1,466 to 1,690 MHz and
battery temperature from 38.8 to 40.8 °C during discharge.

Sequential attention reduced median short wall by 4.7% and decoder
time by 17.4%. Long decoder time fell 4.6% but the wall difference
was within observed variation. The larger matrix buffer gave no
consistent decoder benefit. Keep the original matrix scheduling.

## Sixty-second history check

Repeat long.wav PCM and truncate at 60 seconds. Use the same profile
command with a 640-token cap. This synthetic length check generated
410 Q8 IDs in each arm. IDs and JSON matched exactly. Across 11,452
decoder attention calls with 860–1,268 keys, stock took 4,099.1 ms and
the attention trial took 3,833.3 ms (6.5% less). Both reported an
estimated 1,954 MHz active clock. In the final 1,216–1,268 range, mean
cycles fell only from 778k to 759k. Profiled wall was 16.84 versus
16.70 s. All 68 samples were foreground with CPUs 0–7. This repeated
speech fixture only extends the tested length range.
