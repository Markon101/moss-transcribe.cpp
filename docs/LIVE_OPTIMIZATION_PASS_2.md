# MOSS Termux HTP live transcription, second optimization pass

## Results

On the SM-S938U running Android 17, the optimized Q4 HTP worker preserved the
original transcript on the matched foreground replay and all six regression
fixtures. With nine windows in the matched replay, median inference fell
from **1.734 s to 1.637 s** and the median mel stage fell from **65.8 ms to
16.4 ms**. The worker stays resident between independent windows. The main
remaining cost is the full Whisper encoder graph, about 1.15–1.17 s per
window in that replay.

An optional timestamp check suppressed one reproduced music hallucination
and preserved the complete quiet, multilingual and boundary-control
transcripts. The check uses voice activity and timestamps. It applies to
every language and remains opt-in while real-world coverage grows.

Ephemeral sessions can display transcriptions with no application-written
audio, transcript, embedding cache or inference log. An optional telemetry
directory holds aggregate metrics. See [the operator guide](LIVE_MICROPHONE.md).

## Baseline and timing

The original binary and launcher were copied before implementation from the
live checkout at `f315924`. The native build used the same private v79 ggml
runtime, Q4_0 checkpoint, HTP Flash Attention and four mel workers. The WAV
replay repeated a 20-second public audio pattern three times, paced in 20 ms
blocks with natural silences. Both timing arms ran with 0–7 allowed and all
reported samples in `/top-app`. The screen, temperature and device workload
were uncontrolled between arms. Battery temperature at the first sample
was 33.8 °C before and 37.6 °C after. The table describes this paired input
comparison. There were nine requests in each arm, so tail percentiles are
descriptive.

| Metric | Original | Optimized |
| --- | ---: | ---: |
| Loaded audio / VAD-voiced audio | 60.00 / 37.88 s | 60.00 / 37.88 s |
| Inference p50 / p95 / p99 | 1.734 / 2.091 / 2.094 s | 1.637 / 1.988 / 1.996 s |
| Queue entry to worker response p50 / p95 / p99 | 1.734 / 2.091 / 2.094 s | 1.638 / 1.989 / 1.997 s |
| Last VAD-positive frame at the launcher to flushed result p50 / p95 / p99 | unavailable | 2.399 / 2.750 / 2.758 s |
| Mean inference | 1.816 s | 1.701 s |
| Engine RTF, compute wall / audio sent to successful requests | 0.339 | 0.317 |
| Worker CPU, mean percentage of one core | 30.69% | 28.95% |
| Peak sampled worker RSS | 202.3 MiB | 206.8 MiB |
| Peak sampled HMX / HVX temperature | 72.9 / 78.7 °C | 73.7 / 73.3 °C |
| Transcript segments / peak waiting queue | 11 / 1 | 11 / 1 |
| Dropped or unprocessed audio | 0 s | 0 s |
| Worst pipe read gap for replay | 30.54 ms | 26.72 ms |

Workspace telemetry records wall time from queue entry and from delivery of
the last VAD-positive PCM frame. Delivery includes the endpoint wait,
queuing, inference and the terminal write. It excludes unmeasured acoustic,
driver and display delays. For the optimized run, the p50 endpoint wait
was 760.8 ms, queuing 0.57 ms, PCM write 0.38 ms and result delivery 0.21 ms.
Capture ingestion took 263 ms total over the 60-second run, including 118 ms
VAD and 92 ms segmentation. The replay bypasses AAudio and performs no
sample-rate conversion.

| Inference stage, p50 in ms | Original | Optimized |
| --- | ---: | ---: |
| Mel | 65.8 | 16.4 |
| Whisper | 1,168.9 | 1,153.7 |
| Adaptor | 0.9 | 0.9 |
| Prefill | 116.0 | 118.0 |
| Token-step decoder, summed per window | 225.6 | 226.9 |
| Vocabulary projection and selection, summed per window | 88.4 | 100.3 |
| Prompt interval | 40.7 | 0.47 |

The original prompt interval includes tokenizer and decoder setup. The
optimized prompt interval isolates input IDs and fusion, with decoder setup
logged separately. The table's rows overlap where one stage includes another.
Median warm decoder setup rounded to zero in this arm.

The historical 562.92-second microphone run had 67 decoded windows, 59
finalized segments, peak queue 2, zero drops and overruns, 118.1 ms to first
PCM, 36.8 ms maximum native read gap and 39.1 ms maximum launcher pipe gap.
The historical mean inference/result latencies were 1.77/1.97 s as supplied.
That private run supplies a reference for continuity and capture, without a
matched audio source or a percentile comparison here.

## Residency, transfers and remaining work

- The model maps and uploads weights once, and the ggml Hexagon FastRPC
  session remains resident. This build uses ggml operator dispatch to the
  Hexagon skeleton. There is no QNN graph compilation in this path. Model
  and backend startup was 296 ms in the final endurance replay.
- The old stream rebuilt the tokenizer's 151,672 token entries and 151,387
  merges on every request. The instrumented reconstruction arm put this at
  tens of milliseconds per request. Live now loads it once. It also retains
  the mel filterbank and DFT tables, Whisper weight lookups, adaptor lookups
  and reusable frontend and graph metadata buffers. One final worker
  measured 1.447 ms for mel tables, 0.062 ms to read/reorder filters,
  0.048 ms for Whisper weight lookup and 0.001 ms for adaptor lookup.
  Repeated Whisper log lines in the old worker announced graph settings.
- The old stream allocated a KV buffer per window. Live allocates based on a
  high-water mark rounded to 128 positions. One 512-position allocation
  occupied 58,724,352 backend bytes and took 5.22 ms excluding 0.65 ms CPU
  scratch setup. Prefill resets `past_len` to zero, creates a causal mask
  for the new prompt, and fills the current K/V prefix before attention reads
  it. Generation attends only to that prefix. A shorter window replayed
  after longer windows matched its first output, including parsed segment
  boundaries. An unsuccessful prefill cannot advance the cache used by the
  next request.
- Zero-only STFT frames use the same `log10(1e-10)` floor as the full DFT,
  with the original normalization and 3,000 mel frames. The encoder runs
  full context. Reading only the leading F32 encoder frames used by the
  adaptor avoids reading up to several MiB of unused output per request.
  PCM conversion is in a reused host buffer and took roughly 0.03–0.15 ms
  on the replay. Standard AAudio and pipe replay supply 16 kHz samples.
- The scheduler and gallocr retain workspace buffers. Shapes and views
  across prefill and token steps still require new GGML graph metadata,
  placement and allocation planning. In the interrupted 63-window replay,
  HTP scheduler workspace stayed at 61,444,096 bytes and sampled CPU
  workspace was 43,302,912 bytes. These are GGML buffer capacities. DSP
  physical pages, mapping lifetimes and bus traffic are separate limits.
  The graph timing logs distinguish build, placement, allocator calls,
  logical tensor uploads and reads, and synchronized execution. The latter
  includes both CPU and HTP work and transfers inserted by the scheduler.
- Encoder and decoder Flash Attention are on HTP in the tested profile. The
  scheduler rejects requests that place requested HTP flash on CPU. The
  vocabulary projection remains on CPU. Each token depends on the previous
  vocabulary result, so it has a genuine data dependency across execution
  and selection. The Python capture and inference threads already overlap.
  The mel workers still start per nonzero mel request, and existing backend
  CPU/HTP execution settings remain in use. No direct HTP busy counter was
  accessible. HTP operator counts and thermal sensors track activity
  indirectly.
- The launcher schedules waits from results, signals, guard checks and
  telemetry deadlines. It releases dequeued PCM after sending it and keeps
  one undelivered transcript result. Queue overflows retain gap metadata.
  The VAD preserves its preroll on silence and releases prior windows.
  Session telemetry aggregates live totals online with per-window rows on
  disk in persistent mode.

### Independent performance controls

A seven-request Q4 sequence included 1, 5, 11 and 21 seconds, an isolated
silence, repeated short inputs and state growth. All Q4 output objects
matched the original in each arm. Cold load and varying thermal conditions
make the absolute differences between these sequential arms descriptive.

| Worker arm | Mean inference |
| --- | ---: |
| Original binary | 2.289 s |
| Current binary, reuse and exact fast-audio disabled | 2.481 s |
| Reuse only | 2.362 s |
| Exact fast-audio only | 2.421 s |
| Both enabled | 2.313 s |
| Both enabled, Q8_0 checkpoint | 2.559 s |

Compared to the current binary control, reuse removed 119 ms on average,
exact audio removed 60 ms and the combination removed 168 ms. The older
binary was slightly faster than the combination in this unpaced sequence.
The foreground replay above is a second comparison on a paced live path.

Q8 differed on five of seven full output objects in this sequence. That
count combines text, punctuation, segmentation and timestamps and is not a
ranking of accuracy. It took about 11% longer than Q4 in this sequence.
The default live model remains Q4. Select Q8 explicitly with `--model`.

A CPU control on the same 4-second PCM, Q4 checkpoint and 128-token cap
produced matching JSON segment objects between the original and current
workers. Their process wall times were 14.44 s and 15.37 s with one
observed run each, which is a parity check with no CPU speed claim.

## Hallucination controls

The default mode and thresholds preserve the original segmentation and
language handling. The generator uses seeded environmental noise,
instrumental passages, zero PCM, a public English speech sample at
20.9 dB attenuation, cuts and overlaps, and eSpeak NG Spanish and Mandarin.
The original and optimized workers produced byte-identical display and JSONL
output on all six fixtures at the default settings.

| Fixture | Default windows | Original / optimized output | Timestamp margin 0.20 s |
| --- | ---: | --- | --- |
| Digital silence | 0 | 0 segments | No decoder request |
| Environmental noise | 0 | 0 segments | No decoder request |
| Instrumental music | 1 | 1 fabricated line near the end | Suppressed the one line |
| Quiet speech | 3 | 3 identical segments | All 3 byte-identical |
| Difficult boundaries | 2 | 4 identical segments | All 4 byte-identical |
| Spanish and Mandarin | 2 | 2 identical segments | Both byte-identical |

Music crossed WebRTC VAD and the same incorrect text appeared after its
last VAD-positive frame on the original and reset/reused worker. This rules
out the introduced reuse as the source of that reproduction. It implicates
the VAD admission and model output together. It does not establish a single
cause for all user-reported filler. With VAD disabled, model-only controls
returned no parsed segments from either complete silence or the complete
music file. The VAD-selected music window gave a different result, so
window boundaries are part of this reproduction. The Spanish sentence
was recognizable. The Mandarin control had reference word errors in the
default configuration, which remain in the optimized output.

Use `--timestamp-vad-margin 0.20` to try the measured option. A row must
overlap VAD-positive audio within its specified margin. This catches
unsupported trailing text and can also suppress real speech missed by VAD
or assigned an inaccurate timestamp. `--min-voiced-seconds` and
`--speech-tail-seconds` expose independent controls. Raising the voiced
minimum to 0.24 s and cropping the tail to 0.24 s left the music
hallucination and shifted some speech timing. Those settings remain optional.
The unit suite covers timestamp support, interruption and queue gaps.

## Reliability and the Termux signal 9 finding

A 60-second native AAudio run during the interactive device test delivered
all 60 seconds, reached 131.0 ms to first PCM and a 23.0 ms maximum launcher
pipe gap. Twelve windows yielded six displayed lines, peak queue was two,
and sampled drops and unprocessed audio were zero. The output consumer
counted lines without saving their text. The application wrote only the
explicit performance telemetry. The participant confirmed speaking with the
screen locked and with another app open during the same run. The native
worker exited cleanly. Ephemeral data contains no individual speech content.
The worker's protected `/proc` data and native xrun diagnostics were
unavailable. The latency percentiles therefore cover the whole run,
without a breakdown by screen state. Overall inference p50/p95/p99 was
1.721/5.625/5.742 s and queue-to-response p50/p95/p99 was
2.671/8.620/8.657 s. Earlier short lock/unlock operation is documented in
[the microphone guide](LIVE_MICROPHONE.md).

A planned 600-second paced replay ended externally after 424.14 captured
seconds. It had delivered 63 requests, with zero observed gap events,
206.5 MiB peak worker RSS, about 205–206 MiB after warmup, and 25 open worker
FDs after startup. Initial versus final ten-window median inference was
1.678 versus 1.616 s. The last sample before the externally interrupted run
showed 2,375 MiB `MemAvailable`, 205.4 MiB worker RSS and a waiting queue of
zero. The native engine log contains no internal error at that endpoint.
The same Android Termux application PID appears in activity events across
reported terminal exits.

After the telemetry fix, a fresh public PCM replay finished all **600.00 s**
with 90 successful windows, 101 displayed segments, no dropped or
unprocessed audio, zero capture gaps and a peak queue of one. All 90 windows
ended through EOS. Three hundred of 301 samples were foreground, with a
2-second hardware interval. Both the launcher and resident worker shut
down cleanly. No `BatteryStatus` clients remained.

| Post-fix endurance metric | Result |
| --- | ---: |
| Inference p50 / p95 / p99 | 1.700 / 2.063 / 2.098 s |
| Queue entry to worker response p50 / p95 / p99 | 1.700 / 2.063 / 2.098 s |
| Last VAD activity to flushed result p50 / p95 / p99 | 2.461 / 2.824 / 2.862 s |
| First / last ten-window median inference | 1.634 / 1.667 s |
| Engine RTF | 0.327 |
| Worker / launcher mean CPU as a percentage of one core | 30.94% / 1.57% |
| Worker CPU during confirmed idle sample intervals | 0.00% across 120 intervals |
| Worker RSS after 20 s / worker FD count after startup | 204.9–206.6 MiB / 25 |
| Peak battery / HMX / HVX temperature | 37.5 / 71.4 / 76.8 °C |
| Worst PCM replay pipe gap | 27.0 ms |

Per-window graph timing in that replay was roughly 5 ms to build, 1 ms
for placement checks, 5 ms for allocation and planning, less than 0.3 ms
for combined explicit host upload/read at the median, and about 1.64 s
in synchronized execution. The allocation and transfer counters cover
the scheduler scopes described above.

The confirmed leak was in the telemetry provider. The old code repeatedly
invoked `termux-battery-status` on a phone where its Binder client hangs.
The subprocess timeout killed the wrapper shell. Its native `BatteryStatus`
client stayed alive with PPID 1. Twenty-seven stranded clients matched this
checkout and our replay/fixture start times. They were removed by exact
command, checkout, parent and process-start identity. The direct Android SDK
37 BatteryProperties path now takes priority and each call has a bound.
The Termux:API fallback cleans up its entire process group and unavailable
telemetry backs off. Three direct samples succeeded and an intentionally
forced fallback timed out after 2.004 s with zero surviving clients. The
same cleanup now applies to persistent Termux:API recorder calls. Its
read-only status query timed out in 4.005 s on this device.
Termux and AOSP document process-count trimming separately from the
low-memory killer. The leak is confirmed and makes process-count pressure
the leading explanation for the SIGKILLs. Android denied the ActivityManager
exit dump and the restricted log contained no kill record for these PIDs,
so the exact Android subsystem is unconfirmed.
[Termux process-limit notes](https://github.com/termux/termux-app)
[AOSP phantom process controller](https://github.com/aosp-mirror/platform_frameworks_base/blob/main/services/core/java/com/android/server/am/PhantomProcessList.java)
[Termux:API hang report](https://github.com/termux/termux-api/issues/861)
[Android low-memory killer](https://source.android.com/docs/core/perf/lmkd)

The launcher keeps the same model loaded across AAudio reconnects. It resets
VAD, breaks overlap across interruptions, reports the wall gap, and retries
the same explicit mic route or Android default. A failed request becomes an
explicit gap and a later well-formed response succeeds on the same worker.
Fatal disconnects and deadlines terminate the worker and account for queued
audio at shutdown. The native worker and AAudio helper are tied to the
launcher's Linux process lifetime, independent of Android activity focus.

### Power measurements

The interrupted replay reported a net gauge-charge drop of 142.825 mAh.
The 600-second post-fix replay reported 172.375 mAh between its first and
last available gauge readings, with 372.58 seconds of VAD-positive PCM.
These are whole-device charge observations. The Android energy property
reported unsupported and voltage and power were unavailable
through accessible sysfs, Android service or the Termux:API provider. Thus
joules per minute of captured audio or VAD-positive speech and an energy
comparison between Q4 and Q8 are unavailable. The measured gauge charge
cannot isolate MOSS, display power or other apps.
[Android battery properties](https://developer.android.com/reference/android/os/BatteryManager)

## Rejected changes and remaining bottlenecks

- A compact encoder experiment kept 2.56 seconds of additional context and
  rounded the active shape to 64 mel frames. Mean encoder times fell to
  161–277 ms across four fixture classes, versus 1.18–1.21 s with full
  context. It added a fabricated word after quiet speech and split a
  boundary utterance into overlapping text. It also changed multilingual
  wording and eliminated this one music false positive. The quality changes
  rule out replacing the full-context default. The probe stayed outside
  the shipped path.
- Building and placing the graph only account for a small fraction of
  measured request time. A dedicated cached scheduler for fixed Whisper
  shapes could reduce rebuilding but would pin extra buffers and require
  clear graph/buffer ownership. Decoder graphs vary by KV positions and
  sequence shape. Keep investigating the expensive kernels and phase
  boundaries before committing to separate allocator lifetimes.
- Paired offline decode can share projections, but still prefills each
  request and its two encoder passes are serial. Pairing only queued windows
  could improve service rate under sustained pressure. Ordinary live
  replay had at most one waiting window, and withholding its first result
  for a second encoder pass would hurt responsiveness. A 2-second plus
  4-second offline control matched both serial JSON outputs. Pairing
  took 4.04 s versus 4.63 s for two standalone processes. The paired path
  also avoided one model load, so this is a check of the offline entry
  point and a throughput observation with no live batching speed claim.
  An independent encoder/decoder pipeline would need its own resource
  and quality control for genuine overlap.
- A burst-versus-sustained frequency or thread policy requires matched
  handset state with enough energy samples. This pass leaves frequency and
  affinity to Android and removed work from each burst while keeping
  existing HTP execution settings. The worker reported zero CPU ticks in
  85 sampled idle intervals of the interrupted replay. This establishes
  event-driven idle behavior at that resolution, with no energy claim.

## Reproduce

Run from the nested fork. The trace-disabled launcher leaves per-graph
placement output disabled unless explicitly requested. Local evidence and
generated fixture audio are under ignored `.cache/live-pass2/`.

~~~sh
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
python tests/python/test_live.py -v

python tools/termux/benchmark_live.py fixtures .cache/live-pass2/fixtures \
  --espeak espeak-ng

python tools/termux/benchmark_live.py replay --repeat 3 |
  ./transcribe-live.sh --input-pcm - --profile-stages --telemetry log \
    --output-dir .cache/live-pass2/repro

python tools/termux/benchmark_live.py report .cache/live-pass2/repro/live-*

python tools/termux/benchmark_live.py compare-workers .cache/live-pass2/compare \
  --baseline .cache/live-pass2/baseline-bin/moss-transcribe \
  --model ../models/moss-transcribe-q4_0.gguf \
  --second-model ../models/moss-transcribe-q8_0.gguf

python tools/termux/benchmark_live.py replay --repeat 30 |
  ./transcribe-live.sh --input-pcm - --allow-background --profile-stages \
    --telemetry log --output-dir .cache/live-pass2/repro-endurance
~~~

Add `--timestamp-vad-margin 0.20` to the launcher to reproduce the check.
Pass a specific fixture WAV to the replay tool to reproduce a single
condition. eSpeak NG 1.52.0 generated the multilingual commands. The fixture
tool generates the remaining controls if the synthesizer is unavailable.
To audit HTP placement separately, set `MTD_PLACEMENT_TRACE` to a local
JSONL path and enable `--profile-stages`. Trace timing has additional
file overhead. Use the same model hash, inputs and cap across comparisons.

Both the Termux HTP and portable builds passed seven CTests and skipped nine
reference-model tests whose external golden fixtures were unavailable.
Nine Python controls exercised ephemeral output and failure privacy,
AAudio interruption simulation, malformed worker responses, bounded
queue pressure, worker timeouts, timestamp support, shutdown with
a partial window and process-group cleanup. A standalone native probe
also verified that a detached worker with the shared parent guard exits
when its own launcher receives SIGKILL.
