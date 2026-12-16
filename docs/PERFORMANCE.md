# Performance, quality and device telemetry

[Project constitution](../CONSTITUTION.md) · [Documentation index](README.md) · [Termux setup](TERMUX_HTP.md) · [HTP validation](HTP_VALIDATION.md)

## Run and interpret the measurements

Both Termux launchers print the real-time factor (RTF) and the reciprocal
speed on stderr. Processing 60 seconds of audio in 20 seconds gives
RTF 0.333 and 3.00x. At 1.00x, execution and audio take equal time.
The WAV runner includes child startup, model load and output generation.
The link launcher shows each new chunk and sums successful child wall
time and audio duration across the batch. The native CLI also reports
speed on stderr.

```sh
python tools/termux/run.py recording.wav --encoder htp --encoder-flash-attn --flash-attn --live-stats
python tools/termux/transcribe_links.py --encoder htp --encoder-flash-attn --allow-background
```

- Both Termux launchers write device averages at completion. Use
  `--live-stats` for samples about every two seconds. Per-sensor readings
  and memory are in `memory.jsonl`, with averages, peaks, sample counts,
  battery states and run settings in `status.json`.
- CPU process usage uses 100% for one busy core. CPU frequency is
  sampled per Linux frequency policy, with `cpuinfo_max_freq` as the
  device-reported maximum. Raw samples also include the current policy limit.
  The CPU and NPU temperature summaries each
  show the highest sensor mean for that group. RSS is host process
  resident memory.
- Battery temperature, percentage, charging state and current use the
  readable Android battery sources. The runner uses readable sysfs fields, a checked Android API 37
  battery-service path and Termux:API when needed.
  Unavailable fields are reported as such. Battery current covers the device.
- Direct NPU clocks and load depend on sysfs access. `--htp-profile` enables
  the snapshot runtime's DSP operation timings and active-clock estimate.
  It writes the detailed trace to `htp-profile.log`. Clock estimates cover
  profiled DSP operations. Treat this as a diagnostic run.
- Use `--allow-background` to continue across Android scheduling groups.
  Check the child's sampled foreground state and allowed CPUs for timing
  comparisons. The logger observes temperature and applies no cooldown.
  `--min-available-mib` sets the launch admission threshold if the default
  estimate is unsuitable. The runtime available-memory watchdog remains active.

## Reproducing the experimental HTP encoder

Use fixed model and audio, decoder flash, fixed worker counts, a token
cap that reaches EOS, and a trace-disabled timing bracket. Use separate
runs with placement or DSP profiling to inspect execution. Compare full
JSON bytes first, then text, speaker IDs and matched timestamp deltas where
bytes differ. Retain failed trials and device state with their outputs.

```sh
MTD_TIMING=1 MTD_MEL_THREADS=4 MTD_HTP_TILE=768 MTD_HTP_CONV_TILE=512 \
  MTD_HTP_PACKED_PROJECTIONS=1 MTD_HTP_HOST_GATHER=1 MTD_HTP_HOST_ARGMAX=1 \
  python tools/termux/run.py tests/fixtures/long.wav --encoder htp --encoder-flash-attn \
    --flash-attn --max-new 384 --format json --no-placement > tiled.json
```

Set both tile variables to `0` for the corresponding untiled control.
The experimental tile is 256–1,024 positions per eligible Q8_0 or Q4_0 projection.
It keeps the full 1,500-position Whisper attention window and applies bias
after joining independently projected columns. The matched runtime limits
Q8 multiplication to 1,024 input rows. The tile allows the decoder-sized
hardware kernel to handle the larger encoder window. Controls default off,
and link resumes retain the chosen tiles.

## Snapdragon 8 Elite and mapping

The measured handset reports SM-S938U and SM8750. Its Oryon frequency
policies report maxima of 3,532.8 MHz on CPUs 0–5 and 4,473.6 MHz on CPUs
6–7. Qualcomm specifies LPDDR5X up to 5,300 MHz for the platform. This
rate describes the memory interface. Effective kernel bandwidth requires
a workload measurement. [Qualcomm platform brief](https://docs.qualcomm.com/doc/87-83196-1/87-83196-1_REV_C_S_Snapdragon_8_Elite_Mobile_Platform_Product_Brief.pdf)

The matched Hexagon runtime has 32 resident DSP mapping slots and a
3,200 MiB default virtual mapping budget. `GGML_HEXAGON_VMEM` changes
that budget in MiB. It describes DSP mappings, while available memory
and RSS describe host observations. `GGML_HEXAGON_OPBATCH` controls
operations per dispatch. Reducing it can alter queue and mapping reuse.
Use bounded, independently tested settings on each chipset. The
`GGML_HEXAGON_TRANSFER_TRACE` counter file reports logical host tensor
gets and sets. Hardware DDR traffic requires hardware counters.
[Hexagon v79 manual](https://docs.qualcomm.com/doc/80-N2040-60) · [ggml Snapdragon developer guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/snapdragon/developer.md)

Qualcomm's HTP guide describes tiling, the on-DSP VTCM working set and
the bandwidth cost of autoregressive decode. This fork's pinned backend
uses ggml and FastRPC, so translate those principles to the matching
runtime's allocator, queues and kernel shapes. Profile a map or batch
change on the intended runtime. Preserve the scratchpad layout and alias
checks when reducing transfers or introducing reuse.
[Qualcomm HTP guide](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html)

## Frontier results on SM8750

These trials used the same Q8_0 checkpoint, packed decoder, host token
gather and selection, four mel workers and the pinned v79 runtime.
Timing arms disabled placement and DSP profiling. A separate run
enabled profiling. No cooldowns were inserted.

| Audio and trial | Child wall | RTF | Speed | Transcript comparison |
| --- | ---: | ---: | ---: | --- |
| 44 s, untiled before | 20.22 s | 0.459 | 2.18x | Reference |
| 44 s, 768-position projections | 14.67 s | 0.333 | 3.00x | Same text and speaker labels, up to 30 ms timestamp difference |
| 44 s, untiled after | 23.76 s | 0.540 | 1.85x | Byte-identical to before |
| 60 s, untiled | 29.34 s | 0.489 | 2.04x | Reference |
| 60 s, 768-position projections | 20.23 s | 0.337 | 2.97x | Byte-identical to untiled |
| 60 s, projections plus 512-channel convolution tiles | 18.73 s | 0.312 | 3.20x | Byte-identical to untiled |

The 44 s and 60 s rows use foreground samples throughout. The 60 s
rows are single observations per arm. On 11 s audio, F32 convolution
tiling produced the same words and speakers as the projection-only
path, with a maximum timestamp shift of 70 ms. The 512-channel
configuration in that run matched untiled JSON byte for byte.

`MTD_HTP_CONV_TILE=512` splits the second F32 convolution's projected
output channels. A 1,024-channel weight operand holds 12 MiB of F32 data.
Two 512-channel slices halve each operand working set. The DSP profile
recorded 910 ms for the untiled multiplication and 68 ms summed across
the two slices. The diagnostic estimates an active DSP clock of about
2,129 MHz for the tiled run. The profile is an observation of this
kernel and runtime. Exact weights and F32 operand types are preserved.
The schedule and reduction implementation can change, so the
convolution control also defaults off.

For 44 s audio with 768-position tiles, batch sizes 1,024 and 256 each
took about 14.7 s in foreground. A 2,304 MiB DSP mapping budget gave
the same JSON and similar time. A 1,280 MiB budget also completed with
the same JSON during a foreground-to-background transition. One
fully backgrounded 44 s run completed in 17.23 s at 2.55x with CPUs
0–1 and 4–5 allowed, matching the tiled foreground JSON exactly.
This validates continued execution on that observed scheduling group.
The foreground CPU thread comparison varied in clock and temperature,
so it leaves the worker default open.

A separate one-thread 96 MiB copy loop reported 22.45 GB/s payload
and 44.90 GB/s counting reads and writes. That measures CPU copy
throughput under the observed device conditions. The diagnostic
HTP run dispatched 99 batches and recorded 1.44 GB logical sets and
0.63 GB logical gets, including model loading. Keep the copy result,
logical tensor traffic and published interface capability distinct
when assessing bandwidth limits.

## Sustained audio and output quality

The stacked profile processed an 11 min 24 s recording in 237.60 s of
summed child wall time at RTF 0.348 and 2.88x. All 12 chunks completed.
Foreground was observed in all 469 samples. The run logged full battery
status, 41.6 C mean battery temperature, and hottest mean CPU and NPU
sensor temperatures of 70.4 C and 71.3 C. Mean policy frequencies were
1,285 MHz for CPUs 0–5 and 1,487 MHz for CPUs 6–7.

Compared with the saved transcription, six chunks matched byte for
byte. Case-folding and selecting word characters produced the same
2,361 words with identical speaker labels at word level. Punctuation,
segmentation and some timestamps differed. The saved transcript had
156 segments and the stacked output had 154. Matched segment boundaries
within equal-count chunks shifted by up to 40 ms. This compares two
outputs on one English recording. The default projection path remains
the reference for byte-level comparisons.

## Removing the Whisper GELU fallback

Whisper normally applies `GELU_ERF` in both convolutions and each
transformer block. The matched Hexagon runtime sends that operator to
CPU. An isolated 4,096-by-1,500 F32 graph with accelerator work on both
sides took 37.85 and 38.52 ms in the two reference arms. Replacing it
with the supported approximate `GELU` kept the graph in one HTP split
and took 5.94 ms. The sampled maximum absolute error at the graph
output was 0.000237. That error describes the isolated activation graph.

Set `MTD_HTP_FAST_GELU=1` with `--encoder htp` to select the approximate
kernel. This switch is opt-in, isolates the audio cache key, and is
retained in link batches for resume. A short placement run measured
two remaining CPU encoder operations, four scheduler splits, and all
291 matrix multiplications plus 24 attention operations on HTP.

| Audio | Reference Whisper time | Approximate Whisper time | Reference wall | Approximate wall |
| --- | ---: | ---: | ---: | ---: |
| 44 s bundled fixture | 3.74 / 4.01 s | 2.45 s | 11.63 / 11.63 s | 10.62 s |
| 60 s recording segment | 4.02 s | 2.47 s | 16.69 s | 15.68 s |

The two fixtures produced byte-identical JSON with and without the
switch. Those arms disabled placement and DSP profiling. Every sample
was foreground with CPUs 0–7 allowed. They used four CPU threads, four
mel workers, four HVX workers, both encoder tiles, packed decoder
projections, decoder flash attention, and host gather and selection.
The 60 s timed pair has one observation per arm.

A component check used 32,768 real Q8 vocabulary rows and deterministic
hidden inputs. Median projection and selection time was 0.72 / 0.76 ms
for the four-thread CPU bracket and 0.635 ms in the CPU repacked arm,
with all 180 top-token selections matching. The two sharded HTP arms
took 0.65–0.68 ms and each differed on one top-token selection. The
OpenCL arm took 0.78 ms. A follow-up using the full 151,936-row
vocabulary measured 3.22 / 3.21 ms for the four-thread CPU bracket and
2.81 ms for CPU repack, with all 180 top-token selections matching.
On the 60 s recording segment, decode steps took 9.1 s and the CPU
head took 2.2 s with the GELU switch.

The fast GELU stack processed all 12 chunks of the 683.53 s recording
in 182.21 s of summed child wall time at RTF 0.267 and 3.75x. All 360
samples were foreground. Compared with the earlier tiled transcript,
seven chunks were byte-identical and all 2,361 normalized words and
speaker labels matched at word level. Segment count went from 154 to
160. Matched boundaries within equal-count chunks shifted by up to
10 ms. This is a sustained functional comparison. The two runs used
different operating conditions.

## Decoder bandwidth and thermal investigation

See the [S25 Ultra continuous replay](S25_THERMALS.md) for fixed-input
CPU and HTP temperatures, throughput drift and frequency limits.

A 60-second sample from the recording produced 464 tokens. With the
tiled encoder and fast GELU enabled, the foreground run took 15.67 s.
Whisper took 2.42 s, decoder steps took 8.97 s, and CPU vocabulary
projection and selection took 1.91 s. A separate DSP profile logged
9.46 s of DSP work across prefill and decode. Flash attention accounted
for 4.57 s of that profile and matrix multiplications accounted for
4.39 s. The instrumented and uninstrumented runs have distinct timing
conditions.

The Q8 checkpoint's decoder blocks contain 468 MB of weights. Scanning
the F16 KV tensors across all 28 layers at roughly 1,090 positions
represents another 125 MB of logical data per token. These sizes explain
why both projection reuse and KV access deserve attention. Cache hits,
DMA and tiling determine physical traffic. Qualcomm's public SM8750
brief specifies up to 5,300 MHz LPDDR5X, and its HTP guide identifies
memory bandwidth as a constraint for single-token decode.
[SM8750 product brief](https://docs.qualcomm.com/doc/87-83196-1/87-83196-1_REV_D_Snapdragon_8_Elite_Mobile_Platform_Product_Brief.pdf#page=3) · [Qualcomm HTP documentation](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html)

### Foreground decoder experiments

All rows use the same 60-second PCM input, pinned runtime and HTP
profile. Each change varies one factor except the combined KV and
attention row. Brackets show the relevant surrounding control runs.

| Change | Reference wall | Candidate wall | Token result |
| --- | ---: | ---: | --- |
| Contiguous history per KV head | 15.18 / 16.71 s | 16.22 s | Exact IDs |
| Requantize decoder FFN from Q8 to Q4_0 | 15.18 / 16.71 s | 15.68 s | Wording changed |
| Select HVX for single-query flash attention | 14.69 / 16.72 s | 15.72 s | Exact IDs |
| Combine contiguous KV and HVX decode attention | 15.68 / 16.71 s | 15.70 s | Exact IDs |
| Disable host completion polling | 15.68 / 16.71 s | 19.29 s | Exact IDs |
| Increase HVX workers from four to six | 15.68 / 16.71 s | 14.17 s | 377 tokens versus 464 |

The Q4 experiment saved 126 MiB across 84 feed-forward tensors, with
Q8 kept for vocabulary, attention projections and the encoder. It
changed words and moved matched timestamps by up to 280 ms. Six HVX
workers changed the amount of decoded content. Neither result
qualifies as a quality-preserving speed improvement.

In the polling arm, blocking lowered CPU use from about 130% to 91%
and the mean Prime frequency from 2,206 MHz to 1,018 MHz relative to
the first control. The head took 4.60 s with blocking versus 2.01 s
in that control. In the prior continuous run, the first and last
three full chunks showed median decoder step times of 19.70 and
20.19 ms, Prime frequencies of 2,124 and 1,690 MHz, and battery
temperatures of 34.0 and 37.3 C. These are observed changes during
warming. Audio content, KV span, clock policy and device load also vary.

### DSP counters and work sharing

A separate 16-token diagnostic collected v79 PMU counters for prefill
and decode using the runtime's event list override. Flash attention
recorded L2 load-outstanding stalls, VTCM outstanding stalls and
power-budget events. Matrix multiplication also recorded millions of
HVX L2 load misses. The counters describe DSP events, including cache
and VTCM activity. They provide no direct byte count for external DDR
traffic or device-wide throttle attribution.
[Qualcomm v79 PMU events](https://docs.qualcomm.com/doc/80-N2040-60/topic/pmu-events.html) · [Qualcomm HVX PMU events](https://docs.qualcomm.com/doc/80-N2040-61/topic/hvx-pmu-events.html)

A separate model-weight probe projected one input row against Q8
weights in 0.664 / 0.681 ms and two input rows in 0.845 ms. The probe uses
32,768 real weight rows split into two legal HTP shards. Four and eight
input rows took 1.558 and 2.777 ms. The full CPU vocabulary took
3.183 / 3.199 ms for one row and 4.581 ms for two. Both probes include
input upload and output readback.

These isolated kernel ratios suggested about 2.2 s of projection
savings per 60 s input if they carried over to every relevant graph.
The paired implementation packs projection rows together for the
runtime's flat 2D matrix path and keeps each chunk's attention and KV
isolated. See the end-to-end results below.

An offline n-gram lookup replay over two real token streams skipped at
most 102 of 463 and 102 of 522 decoder calls, under a zero-cost
verification assumption and up to eight guesses. That bounds what
this particular draft strategy could contribute. A larger gain needs
better acceptance or reuse across independent inputs.
[llama.cpp prompt lookup example](https://github.com/ggml-org/llama.cpp/tree/master/examples/lookup)

### Oryon host tuning

The SM8750 handset exposes six Performance cores on CPUs 0–5 and two
Prime cores on CPUs 6–7. The matched CPU library was already built
with Clang's native target, FP16, FP16 FML, DOTPROD, I8MM and CPU
repacking support. On this device, the installed compiler resolves
both `-mcpu=native` and `-mcpu=oryon-1` to `oryon-1`.
[Qualcomm CPU and memory specifications](https://docs.qualcomm.com/doc/87-83196-1/87-83196-1_REV_C_S_Snapdragon_8_Elite_Mobile_Platform_Product_Brief.pdf#page=3) · [LLVM Oryon target support](https://github.com/llvm/llvm-project/commit/6b9753a0ecf7fdea203c6faf23c3ad4bf432273c)

| Full Q8 vocabulary projection | Median |
| --- | ---: |
| Four threads, all eight CPUs allowed | 3.180 / 3.199 ms |
| Two threads, all eight CPUs allowed | 3.599 ms |
| Two threads, Performance CPUs 0–1 | 4.200 ms |
| Two threads, Prime CPUs 6–7 | 3.074 / 3.069 ms |

In a separate foreground end-to-end 44 s bracket, two Prime-only
threads took 10.65 s, between 10.11 s and 11.14 s for the four-thread
wide controls. The three JSON outputs were byte-identical. The
launcher's four-thread setting remains the default. Treat Core IDs as
device-specific and avoid Prime-only affinity where Android excludes
those cores from the application's scheduling group.

## Paired chunk results

Two consecutive 60 s chunks and an 11 s tail ran in the same foreground
profile with decoder Flash Attention, both encoder tiles, fast GELU,
packed projections and host token selection. All samples had CPUs
0–7 allowed. Encoder caching was disabled.

| Mode | 131 s total child wall | Speed |
| --- | ---: | ---: |
| Serial before | 34.42 s | 3.81x |
| Two-chunk decode and single tail | 30.36 s | 4.31x |
| Serial after | 36.93 s | 3.55x |

All three chunks kept the same words and speaker labels. The paired
run changed timestamp boundaries by up to 10 ms on the second chunk.
The other two chunks had identical JSON values. A mixed 11 s and
44 s pair shared 70 steps before the longer clip continued singly.
The short result matched serial JSON values and the long result kept
words and speaker labels with up to 30 ms timestamp drift. The paired
decoder uses an independent KV cache for each clip.

## Q4_0 checkpoint control

The published Q4_0 checkpoint is a separate download. The optimized
loader packs compatible Q4_0 projections and tiles Q4_0 Whisper
matrices. On the 11-second fixture, the Q4_0 run took 3.05 s versus
4.05 s for the adjacent Q8_0 run. The three texts and speaker labels
matched, with timestamp changes up to 70 ms. A separate Q4_0 run also
completed paired HTP decode on the 11 s and 44 s clips. This is a
short control and a compatibility check for the optional checkpoint.
[Checkpoint options](TERMUX_HTP.md#checkpoint-and-audio)

## Adreno OpenCL vocabulary check

The pinned Adreno backend ran the full 151,936-row Q8 table. The
probe includes input upload, projection and output readback.

| Input rows | Four CPU threads | Adreno OpenCL |
| --- | ---: | ---: |
| One | 3.223 / 3.225 ms | 3.954 ms |
| Two | 5.046 ms | 7.753 ms |

The single-row Adreno result selected a different top token on two of
112 deterministic probe inputs. The tested heterogeneous profile keeps
the vocabulary projection on CPU and the decoder on Hexagon. A
different matrix shape, larger batch or independent GPU workload needs
its own comparison and a measurement of transfer and memory contention.
A separate full-OpenCL run initialized Adreno and encoded the short
fixture, then reached its 50 s timeout without emitting a transcript.
[Upstream OpenCL backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md)

## Where further work can transfer

- Profile the vocabulary projection on each backend. As encoder time
  falls, decoder work takes a larger share. On the 60 s stacked run,
  decoder iterations took about 9.6 s and CPU vocabulary selection
  about 2.4 s. Try sharding or residency changes behind an exact
  greedy-output comparison before allocating a second vocabulary copy.
- Apply independent-column or independent-channel tiling to other
  backends through capability checks. Use placement and per-op timings
  to confirm which kernel the new shape selected. Keep tensor tiling
  and operation-batch sizing independently tunable. The shared
  `mul_mat_tiled_rhs` graph helper in `src/ggml_extend.hpp` leaves
  device shape selection to the caller.
- For older or newer Snapdragon generations, record the chipset, HTP
  architecture and matched runtime before testing. Recheck projection
  shape limits, the DSP mapping budget and worker counts on the S24
  Ultra or S26 Ultra. Those devices need their own validation record.

## Reuse contiguous HTP Flash Attention output (2026-12-13)

Whisper and Qwen now reshape the contiguous Flash Attention result in
place of a copy. The paired decoder can also reshape its contiguous
concatenation. A noncontiguous result still takes the copy path. No
weight, KV precision, context length, worker count or backend changed.

On the S25 Ultra with ggml 717597a2 and the Q8_0 checkpoint, placement
on short.wav showed 877 → 853 HTP operations per Whisper window,
674 → 646 at prefill and 590 → 562 per serial step. Decoder graphs
retained 112 HTP matrix products, 28 HTP flash operations and zero CPU
operations. The vocabulary head runs separately on CPU.

One separate diagnostic per binary on short.wav recorded 74 dispatches
each. CONT fell from 2,098 to 86 operations and from 30.70 to 12.86 ms
summed across those operations. Total profiled DSP operation time was
2.611 versus 2.587 s at an estimated 1,952 versus 1,951 MHz. Matrix
multiplication and attention still accounted for about 2.2 s together.

Three alternating cold pairs on long.wav (44 s, 293 output tokens)
had placement and DSP profiling off. Child wall times in seconds were
10.56 / 11.07, 12.08 / 12.08 and 12.08 / 12.08 (original / updated).
Both medians were 12.08 s, RTF 0.274. The launcher still sampled exit
at 500 ms intervals in these trials. The updated launcher waits for
exit between watchdog checks. All 139 watchdog observations showed
foreground and CPUs 0–7. Minimum available RAM was 2,583 MiB and free
swap 1,395 MiB. Peak sampled child RSS was 279 MiB. Mean policy6
frequency fell from 3,618 to 1,594 MHz across runs. Battery temperature
rose from 38.7 to 39.6 °C while discharging. Telemetry went to logs
with no terminal dashboard. These trials show less DSP work with no
established end-to-end speedup.

Before and after JSON matched byte for byte on Q8 short, long and the
short/long pair, and Q4 short. The pair shared 70 steps before the
long clip continued alone. In both builds paired versus serial Q8
changed six timestamp endpoints on the long clip by 10–30 ms. The Q8
CPU control on short.wav ended two segments 40 and 70 ms earlier than
both HTP builds. Text and speaker labels matched across those controls.
These checks cover parsed outputs on bundled WAVs only.

Run from the checkout root with the same launcher for both binaries.
Save the executable from the parent revision in a separate build folder
and pass that directory with `--build` for the control.

```sh
export MTD_TIMING=1 MTD_HTP_TILE=768 MTD_HTP_CONV_TILE=512 MTD_HTP_FAST_GELU=1
export MTD_HTP_PACKED_PROJECTIONS=1 MTD_HTP_FUSED_SWIGLU=1 MTD_MEL_THREADS=4
export MTD_HTP_HOST_ARGMAX=1 MTD_HTP_HOST_GATHER=1
unset MTD_AUDIO_CACHE_DIR
python tools/termux/run.py tests/fixtures/long.wav --model ../models/moss-transcribe-q8_0.gguf \
  --encoder htp --encoder-flash-attn --flash-attn --format json --max-new 384 \
  --no-placement --telemetry log
```

Use short.wav for the placement check (omit `--no-placement`), the
separate DSP diagnostic (keep `--no-placement` and add `--htp-profile`)
and the paired check (add `--pair-with tests/fixtures/long.wav`).

With the updated launcher and tracing off, a short.wav check in
original / updated / updated / original order took 4.204 / 4.152 /
4.103 / 4.035 s. All 35 samples showed foreground with CPUs 0–7.
Available RAM stayed above 3,020 MiB and free swap near 880 MiB.
The variation exceeds the difference between the two means.
