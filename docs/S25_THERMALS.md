# Galaxy S25 Ultra sustained transcription · 2026-12-16

![Measured CPU and HTP temperature, frequency limits and request RTF](s25-thermal.png)

[Per-request results](../benchmarks/s25-thermal.csv) · [Reproduction](#reproduce)

## Standalone CPU

**Plan for roughly real-time throughput on this workload after warm-up.**
The first 44 s request took 32.21 s (RTF 0.732). The median of requests
5–15 took 44.84 s (RTF 1.019). A queue receiving continuous speech
at that later rate could grow even though the whole run averaged 0.969.

| CPU observation | Result |
|---|---|
| Process load / measured inference | 0.302 s / 639.76 s for 660 s audio |
| First three / last three median wall | 38.19 / 44.91 s, 17.6% longer |
| Requests slower than real time | 9 of 15 |
| Battery sensor | 34.0 → 39.4 °C |
| Highest cluster sensor, cores 0–5 / 6–7 | 103.8 / 105.4 °C |
| Median hottest sensor in each cluster | 76.8 / 78.0 °C |
| Peak sampled worker RSS | 966 MiB |
| Graph counters per request | 330,923 CPU ops, zero HTP ops |
| Output | 293 tokens to EOS, identical 12 segments every time |

### Frequency limits and recovery

Android exposed two CPU frequency policies. Columns show `scaling_max_freq`
in GHz. Each row describes the first sample in a new phase. The intervening
values include brief rebounds.

| Seconds from launch | Cores 0–5 | Cores 6–7 | Observation |
|---:|---:|---:|---|
| 0.3 | 3.533 | 4.474 | Full advertised maxima |
| 10.4 | 1.997 | 1.958 | First reduction, oscillated through 50 s |
| 50.7 | 1.997 | 1.958 | Held for about 100 s |
| 150.2 | 1.786 | 1.690 | First deeper reduction, two brief rebounds |
| 230.6 | 1.786 | 1.690 | Held for all remaining 409 samples |

The requested frequency (`scaling_cur_freq`) equalled the ceiling in
639/639 and 630/639 samples respectively. The phone demonstrably imposed
lower frequency limits under sustained CPU load. The timing and cooling
pattern is consistent with thermal or power management. The exact cause
is unresolved. Kernel cpufreq cooling histories advanced only in state 0
and no sampled cooling device reported a positive state. These interfaces
cannot identify the controlling service or establish a trip temperature.
The CPU hotspot peaked early, then fell as the ceilings came down while
the battery continued warming. These are different sensors.

In the CPU recovery log the first higher ceiling appeared about 25 s
after shutdown. Both advertised maxima were back by the 65 s sample,
with battery still at 38.8 °C. At 241 s the battery was 35.4 °C.
The sensor and policy recovery times differ. Whisper time rose from
18.28 to 22.12 s and decode from 12.49 to 14.29 s (first versus last
three medians). Both stages contributed to the slowdown.

## HTP0 with CPU support

The earlier [paced live replay](LIVE_OPTIMIZATION_PASS_2.md) measured
90 windows with idle gaps and peak battery/HMX/HVX readings of
37.5/71.4/76.8 °C. The [prior decoder investigation](PERFORMANCE.md#decoder-bandwidth-and-thermal-investigation)
also reported warming on changing content. Here the same 44 s WAV runs
back to back using the live HTP settings. The CPU comparison uses a
different runtime and thread configuration. These are deployment profiles,
not a controlled change to one kernel.

**Partial run.** Android moved Termux out of top-app during request 26.
The foreground guard stopped the worker about 226 s into a planned 300 s.
The chart and CSV exclude the interrupted request. All 231 samples in
the first 25 requests were foreground, as were all 639 CPU samples.
Every sampled worker thread had CPUs 0–7 available in both runs.

| HTP observation | Result |
|---|---|
| Process load / completed inference | 0.373 s / 222.31 s for 1,100 s audio |
| First three / last three median wall | 8.334 / 9.305 s, 11.7% longer |
| Overall RTF / requests slower than real time | 0.202 / zero |
| Battery sensor during completed requests | 35.4 °C at launch, 39.1 °C at end |
| Peak HMX / HVX / CPU cluster 0 / CPU cluster 6 | 86.1 / 92.6 / 77.2 / 103.1 °C |
| Graph counters per request | 166,465 HTP ops and 297 CPU ops |
| Output | 293 tokens to EOS, identical 12 segments within the HTP run |

The CDSP subsystem cooling device `cdsp_ss` reported state 1 in 60 of
231 samples. It was first active at 156.3–165.2 s, returned to 0,
then stayed at 1 from 176.2 s through the last completed request.
Requests 8–17 with state 0 took a median 8.856 s. Requests 21–25
entirely in state 1 took 9.307 s (+5.1%). The cores 0–5 ceiling also
dropped from 1.786 to 1.555 GHz at 176.2 s. Cores 6–7 remained limited
to 1.690 GHz. Mitigation is directly observed, but the timing difference
cannot be assigned solely to DSP throttling. No direct DSP clock reading
was available. State 0 returned by the 10 s post-stop sample, after
foreground loss.

Text and speaker order agreed across backends. All 12 segments had
timestamp differences, at most 140 ms. The HTP run began after CPU
cooldown with a 1.4 °C warmer battery. The two runs cover different
durations and audio volumes. They do not establish relative energy
efficiency or an hour-long thermal plateau.

## Conditions and scope

* Galaxy S25 Ultra SM-S938U, Android 17 API 37, build S938USQSEDZL3,
  Termux arm64. The owner cleared other apps in the regular app switcher.
  Background services and activity were uncontrolled. About 3 GiB was
  available at preflight. Charging, ambient temperature, power and energy
  were unavailable. No attempt to disable thermal controls or lock clocks.
* Branch termux-htp, source edb7a08. One resident stream worker per run,
  unpinned. The bundled 44 s long.wav is four exact copies of short.wav.
  Greedy cap 384, Q4_0, embedding cache disabled. No microphone, VAD,
  replay pacing, file conversion, network inference or inter-request sleep.
  Every request starts a fresh decoder context. Continuous computation
  differs from a real meeting with pauses or one long growing context.
* RTF = Python frame submission through JSON response divided by 44 s.
  Includes pipe and logging overhead, excludes model startup. The loop
  finishes the request in flight at the duration target. Fresh process
  load does not imply cold OS page cache.
* CPU uses six ggml threads and one mel thread. HTP uses four host,
  four mel and four HVX workers, HTP-scheduled Whisper, encoder and decoder
  flash attention, optimized tiles, fast GELU and packed projections.
  The CPU head remains involved. Host worker RSS cannot measure DSP RAM.
* Worker foreground, per-thread allowed CPUs, RAM, sensor readings and
  mitigation sampled about once per second with the repository's
  [telemetry monitor](OBSERVATORY.md). Peak RSS covers the worker only.
  CPU hotspot is the hottest exposed CPU or CPU subsystem zone grouped
  by cluster ID. HMX and HVX use the hottest corresponding NSP sensor.
  They can warm during CPU-only runs. Placement comes from graph logs.
* One sequence on one phone. Battery temperature lags chip temperature.
  Neither frequency ceilings nor requested frequencies measure actual
  core cycles. Keep strong causality, device comparisons and estimates
  of battery life out of claims based on these runs.

## Reproduce

Run from the checkout root in foreground Termux with Python 3.11+.
Use the [standalone build and verified checkpoint](ANDROID_CPU_AUDIT.md#reproduction-and-controls)
for CPU. For HTP use the [separate matched runtime build](TERMUX_HTP.md#build)
and the same model. Do not run both workers at once. Keep stock Android
thermal policy, leave the screen on and record charging and ambient
conditions if available. Let the phone return to its starting conditions
between runs where practical.

```sh
# Set these to the standalone build and checkpoint from the CPU guide.
model="$PWD/models/moss-transcribe-q4_0.gguf"
python tools/termux/thermal_replay.py cpu "$native" "$model" --seconds 600 --cooldown
# Only with the matching .cache/npu-runtime and external build in build/
python tools/termux/thermal_replay.py htp build "$model" --seconds 300 --cooldown
```

Each invocation prints a fresh ignored directory. Supply those two paths
as arguments to `python tools/termux/thermal_summary.py` to emit the
[per-request CSV](../benchmarks/s25-thermal.csv) on stdout.
Use the request index to align the stage timings in worker.log.
The CSV includes completed requests only. Confirm the process exited
successfully, check end.json and account for interrupted tails before
interpreting a run. Blank cooling entries mean no sampled positive
state. Missing metrics are not imputed. Output IDs are SHA-256 prefixes
of sorted-key result JSON.

Raw start.json records executable, input and checkpoint hashes, monitor
inventory, runtime settings and initial kernel history. events.jsonl
contains the preflight and loading samples (indices −1 and 0), worker
samples, transcription responses and timestamps. end.json captures
final kernel history. Optional rest.jsonl logs recovery at 5 s intervals
for up to four minutes, ending after one minute if battery is at or below
35 °C. This run used a separate sampler immediately after each worker.
The replay stops on foreground loss, available RAM below 512 MiB,
missing battery telemetry, battery at or above 42 °C or a 180 s response
timeout. These are experiment stop conditions, not vendor trip points.

The standalone binary came from .cache/native.AASByRpC, SHA-256 prefix
4ca780ae7213ab41. The existing build/ HTP binary had prefix
96e79a2bdd440874 and matched runtime manifest digest prefix
bd65b3223cfdd93c. Runtime files passed the launcher's checksum validation.
Q4_0 hash prefix 571dc83e4dd4567b, WAV 72029470eb862337.
