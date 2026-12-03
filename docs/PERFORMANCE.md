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
The experimental tile is 256–1,024 positions per eligible Q8 projection.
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
