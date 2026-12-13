# Hexagon Observatory

The Termux launchers show a color dashboard on an interactive terminal and
automatically record a session. Transcription output stays on stdout. Exported
TXT and JSON retain the same format. A session covers the inference batches
executed in that invocation, including failed batches with available records.
Cached chunks can be re-exported without creating new measurements.

```sh
python tools/termux/transcribe_local.py
python tools/termux/transcribe_links.py --optimized 'https://youtu.be/VIDEO_ID'
python tools/termux/transcribe_local.py --telemetry log --telemetry-interval 2
python tools/termux/run.py --telemetry-check
```

`--telemetry auto` is the default. Use `log` for files and batch summaries,
`live` for live samples on redirected stderr, or `off` for the watchdog
without hardware telemetry. `--live-stats` is still accepted. The default
sample interval is two seconds, with a half-second minimum. The display honors
`NO_COLOR`. Both batch launchers retain their existing background and RAM
settings. Temperature warnings describe observed conditions and never change
the phone's thermal policy.

## Reports

Local and link launchers put a timestamped `moss-observatory-…` directory
beside their transcript exports. For links with no export directory, the
reports go inside the saved link batch. `--telemetry-dir` selects another
parent directory. Direct `npu.sh` runs keep the telemetry in the printed
run-record directory by default and accept the same override.

| File | Contents |
| --- | --- |
| `telemetry.jsonl` | Versioned session start, per-batch inventory, UTC and monotonic samples, thermal transitions, start/end kernel histories, worker status and session end. Samples include recording and batch identifiers, sensor values, foreground state, allowed CPUs and power coverage. |
| `telemetry.csv` | One numeric observation per row with batch, recording, elapsed time, unit, measurement basis and source. Use the inventory in JSONL to identify unavailable series. |
| `session-summary.txt` | Sample means and peaks, batch and audio totals, real-time factor, power and energy coverage, thermal mitigation changes, and diagnostic results. |
| `batch-*/` | Optional operator, DSP dispatch, and FastRPC CSVs and raw logs. A direct run stores these at the top level. |

Sample peaks are the highest recorded values. HMX and HVX averages use the
available sensors, and the hotspot records the hottest channel in each
sample. Throughput is successful audio time divided by total inference-batch
wall time, including failed batch time. The watchdog observes exit with
up to a half-second sampling delay. Session elapsed time also includes
launcher work between batches. Readable kernel cooling histories are
preserved as raw start/end snapshots. Sampled histories can miss transitions
between observations. Active-state dwell is estimated from sampled intervals
and kernel state residency deltas are shown separately.

## What this SM8750 exposes without root

| Area | Evidence and interpretation |
| --- | --- |
| HMX, HVX, CPU, DDR, GPU and battery temperatures | Thermal zones are discovered by `type`. The S25 Ultra exposed `nsphmx-0`–`3`, `nsphvx-0`–`2`, CPU and GPU sensors, DDR and battery. CPU sensors are grouped by topology cluster ID. Warnings appear within 5°C of a readable passive, hot or critical trip, or on a nonzero mitigation state. |
| CPU frequency and load | The two cpufreq policies cover CPUs 0–5 and 6–7. The hardware clock file `cpuinfo_cur_freq` was denied, so `scaling_cur_freq` is labeled **requested**. With `/proc/stat` denied, cluster busy percentage is **estimated** from idle-residency deltas. The MOSS child's own CPU ticks and RSS are separate. [CPUFreq](https://docs.kernel.org/admin-guide/pm/cpufreq.html) · [CPUIdle](https://docs.kernel.org/admin-guide/pm/cpuidle.html) |
| Thermal mitigation | Discovered by cooling device type. `cdsp_ss`, `cdsp_hw`, `cdsp`, `cdsp_sw_hvx`, `cdsp_sw_hmx`, CPU cluster/frequency/offline controls, GPU/KGSL and DDR states were readable. Kernel statistics were readable for the two CPU frequency cooling devices. CDSP, GPU and DDR histories come from session samples on this build. [Linux thermal sysfs](https://www.kernel.org/doc/html/latest/driver-api/thermal/sysfs-api.html) |
| Battery | The battery thermal zone and Android BatteryProperties current were readable. On this phone, voltage sysfs and the power gauge were denied and the optional Termux:API app path timed out, so power and energy were unavailable in live validation. When usable, the monitor takes the reported battery gauge power or estimates watts from current × voltage during discharging. Android IPC readings include their age in JSONL. Energy uses trapezoidal integration of consecutive valid same-source samples. J/audio min requires at least 80% inference-wall coverage and successful batches. The estimate includes the whole device's battery draw during sampling, including other activity. Charging power and chip-level energy are unavailable. [Termux:API battery fields](https://github.com/termux/termux-api/blob/master/app/src/main/java/com/termux/api/apis/BatteryStatusAPI.java) |
| HTP clock, utilization and bandwidth | Android denied `/sys/class/devfreq` and `devfreq-event`. Clock and interconnect debugfs nodes were absent and tracing was denied. KGSL reported GPU frequency and load through its own class path. No direct HTP frequency, utilization or DDR bandwidth source was validated. On systems exposing an identifiable HTP devfreq node, the display labels its frequency and load as **driver-reported**. Clock votes and bandwidth requests are excluded from measured metrics. [Linux devfreq](https://www.kernel.org/doc/html/latest/driver-api/devfreq.html) |
| QNN and DSP heap | Readable Samsung `libsnap_qnn.so` exports runtime profiling and HTP performance methods. The Samsung profiler library was denied. QNN basic, detailed and optrace data describe QNN graph execution, and the SDK DSP heap hooks require a QNN context. MOSS uses ggml Hexagon with no QNN graph. Per-operator cycles and timing come from ggml's separate DSP trace. [Qualcomm QNN HTP profiling](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-10/htp_backend.html) |

## Deeper profiling

These switches are opt-in. They may materially change measured timing and
produce large logs. They keep the existing model, batching and decode settings.

```sh
python tools/termux/transcribe_local.py --htp-profile
python tools/termux/transcribe_links.py --optimized --htp-pmu 'https://youtu.be/VIDEO_ID'
python tools/termux/transcribe_local.py --fastrpc-profile --fastrpc-freq 100 --htp-mappings
```

- `--htp-profile` collects ggml operator microseconds and cycles plus dispatch
  wall and DSP times. `--htp-pmu` also records the eight raw PMU slots and
  the event order the runtime reports. The weighted cycles/µs figure estimates the DSP clock during profiled
  operator execution. Continuous HTP frequency and separate HMX and HVX
  clocks remain unavailable on this phone.
- `--htp-mappings` records the peak total of successful map/unmap registrations
  observed in the ggml log, plus the reported virtual mapping budget. These
  values describe registered buffers and address-space limits. VTCM capacity
  is recorded only when the runtime explicitly reports it. DSP heap and
  physical memory use remain unavailable.
- `--fastrpc-profile` requests `FASTRPC_PERF_KERNEL=1` and
  `FASTRPC_PERF_ADSP=1`. `--fastrpc-freq` selects `FASTRPC_PERF_FREQ`, an
  invocation interval, defaulting to 1 when requested explicitly. The monitor
  parses the child's stderr and a bounded, PID-filtered logcat read. Interface
  requests, raw counter records and source are retained separately. Log
  visibility and completeness depend on Android and the vendor build.
  [FastRPC configuration](https://github.com/qualcomm/fastrpc/blob/development/README.md) · [FastRPC counter implementation](https://github.com/qualcomm/fastrpc/blob/development/src/fastrpc_perf.c)

## Validation and overhead

Reproduce the host-side measurement in Termux without loading a model or
running the DSP.

```sh
python tools/termux/benchmark_telemetry.py --iterations 160 --repeats 3
```

On the S25 Ultra, all samples in three rotated rounds were taken in the
background with CPUs 0–1 and 4–5 allowed. The table reports the median
of the three rounds in milliseconds per sample.

| Host path | Wall median | Wall p95 | Mean CPU time |
| --- | ---: | ---: | ---: |
| Existing watchdog reads | 0.216 | 0.301 | 0.201 |
| Watchdog, hardware sampling, JSONL and CSV | 6.365 | 7.272 | 5.746 |
| Same with ANSI rendering to a sink | 7.119 | 8.750 | 6.708 |

At the default two-second interval, sampling and log serialization add
about 0.28% of one CPU core over the watchdog. The rendering path adds
about 0.33% including sampling and serialization, before emulator redraw.
Android battery IPC, terminal transport, optional profiling and inference
contention are outside this measurement.

The existing model-free HTP probe passed three numerical graphs on HTP0
with maximum absolute error 0.00029104. The instrumented run exposed three
DSP dispatches, six operator records, eight PMU slots, map/unmap evidence,
and six kernel plus six DSP FastRPC snapshots from the owned process.
The estimated active DSP clock was about 2,292 MHz across 54 µs of
profiled operator time. The numerical probe produced byte-identical
output with hardware telemetry on and off. A longer profile would
characterize clock variation.

Validation exercised both normal launchers with synthetic inference
output, real FFmpeg and sysfs, a pseudoterminal, link resume/export, local
two-chunk decoding arguments, and a report destination failure. Controlled
sensor fixtures checked energy integration and mitigation transitions.
No full-model transcription performance or accuracy comparison was run.
