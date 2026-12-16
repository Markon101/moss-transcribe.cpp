# Standalone Android CPU audit · 2026-12-16

**Grant fit is plausible.** A phone owner can keep interviews local and recover work after interruption. The useful grant outcome is a reproducible, dependable way to do that on ordinary Android CPUs. Scope this as an early-stage Android contribution to an existing project. A Termux CLI still requires setup, and no FUTO app dependency or integration is proposed.

[FUTO grants](https://futo.tech/grants) says applications are open and lists grantapps@futo.org for applications generally. Microgrants are one-time $1,000–$5,000 awards for small or early-stage projects. Many are unsolicited staff recommendations. The page gives no separate microgrant form, deadline, geographic or entity restrictions, fork eligibility decision, mandatory license, reporting conditions, IP terms or payment schedule. Treat these as unknown. Fellows rules do not establish microgrant terms.

| Evidence | Scope |
|---|---|
| [OpenMOSS](https://github.com/OpenMOSS/MOSS-Transcribe-Diarize) | Original model for transcription, speaker labels and timing. |
| [LocalAI](https://github.com/localai-org/moss-transcribe.cpp) | C++17 ggml port, GGUF inference, CLI and formats. Upstream x86 F32 parity and speed comparisons have a different baseline. |
| [Markon101 Android fork](https://github.com/Markon101/moss-transcribe.cpp/tree/4f851c7) | Termux launchers, HTP scheduling, AAudio capture, local scanning, resumable chunk exports and telemetry. [Device record](HTP_VALIDATION.md) includes v79 Q8 CPU/HTP controls on 11 and 44 s WAVs with up to 70 and 30 ms boundary differences respectively. |
| Owner observations | Screen-off live operation and roughly 4× real time on S25 Ultra, backend unspecified. Occasional duplicates reported. |
| Open evidence | Sustained meeting-length accuracy, cross-chunk speaker continuity, duplicate incident capture, low-memory behavior and a second, non-Snapdragon handset. |

## Which path runs

The original audit began clean on termux-htp at 4f851c7bf81308ba0d17038169686505539f5236.
At follow-up the same HEAD had only the unstaged GGML_NATIVE fix
and this untracked audit, with an empty index diff. Prior raw controls
were still present. Commit 81b67be isolates the one-line fix.

Local paths below describe the research workspace, including two parent
wrappers outside Git. Use the reproduction section for a clean checkout.
 Standalone CMake with MT_GGML_RUNTIME_DIR empty uses third_party/ggml eced84c86f8b012c752c016f7fe789adea168e1e (0.15.3). The existing build/ instead imports .cache/npu-runtime, manifest ggml 717597a2aa208a78b773a146544f4d28825ff08b (0.15.2), matching the ggml gitlink in the local Qwen3-TTS 4025104 checkout. All snapshot file hashes matched. The manifest does not identify its parent Qwen commit.

* Standalone transcribe takes an explicit model and WAV. Set MTD_DEVICE=cpu for direct CPU initialization in src/backend.cpp. The default permits accelerator discovery. MTD_THREADS otherwise uses hardware concurrency then four. Without an explicit cap src/cli.cpp uses model config then 5120. Unset MTD_AUDIO_CACHE_DIR to bypass embedding storage.
* ../npu.sh supplies parent Q8_0 to tools/termux/run.py (256 tokens, text). Its default CPU Whisper still allows HTP0 adaptor and decoder. --device cpu selects CPU but still validates the custom runtime. The runner's own fork/models default directory is absent here.
* ../local-transcribe selects parent Q4_0, optimized HTP, JSON, paired 60 s chunks, background allowed, RAM guard off and 640 tokens by default. The optimized batch path enables embedding caching. Live AAudio is separate.
* Native Termux here is aarch64, Android API 37, Clang 21.1.8, Ninja, OpenMP enabled, BLAS off. OpenSSL enables optional cache support. File inference needs neither AAudio nor Python nor FFmpeg for prepared WAVs. Python orchestrates batches and FFmpeg converts inputs. Only the external runtime branch adds the arm64 AAudio helper targeting API 28 on native Termux. Disabling host tuning does not certify other ABIs, Android releases or an APK.

## Reproduction and controls

Use a foreground arm64 Termux shell with Git, Clang, CMake, Ninja, Python
3.11+, curl, coreutils and OpenMP support. OpenSSL is optional. No Qwen
runtime, microphone permission or media converter is needed. Start with
a clean checkout **containing this guide**. Until published, clone the
local branch containing these changes. The [README](../README.md#build)
gives the remote clone command. Run from the repository root.

```sh
set -eu
git submodule update --init --recursive
git submodule status
mkdir -p .cache models
model="$PWD/models/moss-transcribe-q4_0.gguf"
# Skip the download if you already have this 535,272,448-byte checkpoint.
if [ ! -f "$model" ]; then
  curl -fL https://huggingface.co/mudler/moss-transcribe.cpp-gguf/resolve/54e4bbd17da3f84adf1c1bcf7791b9b9266f741e/moss-transcribe-q4_0.gguf -o "$model"
fi
echo "571dc83e4dd4567bcf2070151d209454be4f6396d98b590ab92dfb49cddde178  $model" | sha256sum -c -
native=$(mktemp -d "$PWD/.cache/native.XXXXXXXX")
cmake -S . -B "$native" -G Ninja -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
grep -x GGML_NATIVE:BOOL=ON "$native/CMakeCache.txt"
cmake --build "$native" --target moss-transcribe-cli -j2
unset MTD_AUDIO_CACHE_DIR
cpu_wav() {
  LD_LIBRARY_PATH="$1/third_party/ggml/src" MTD_DEVICE=cpu MTD_THREADS=2 \
    MTD_MEL_THREADS=1 MTD_TIMING=1 "$1/moss-transcribe" transcribe \
    "$model" tests/fixtures/short.wav --max-new 384 --format json \
    >"$1/result.json" 2>"$1/run.log"
  grep 'backend: CPU' "$1/run.log"
  python -c 'import json,sys; assert len(json.load(open(sys.argv[1]))) == 3' "$1/result.json"
}
cpu_wav "$native"
```

Keep the shell variables for the following blocks. The fixture combines
the bundled 11 s JFK sample, 500 ms silence and [Google FLEURS en_us
test 1904](https://github.com/handy-computer/transcribe.cpp/blob/5700f127e38dd53c4735ea23ef743b4b538eacd4/samples/README.md)
(CC BY 4.0, concatenated). This is a controlled sequential turn.
Omit `--second "$second"` for a bundled-only short test. Verify topology
before choosing CPU IDs. Keep Termux visible and avoid concurrent loads.

```sh
second="$native/fleurs-en.wav"
curl -fL https://raw.githubusercontent.com/handy-computer/transcribe.cpp/5700f127e38dd53c4735ea23ef743b4b538eacd4/samples/fleurs-en.wav -o "$second"
echo "7835bd6ffb54ce38a2a9bcde3905ba424faed94d50a474f21a9cbe9209b869df  $second" | sha256sum -c -
grep Cpus_allowed_list /proc/self/status
for core in /sys/devices/system/cpu/cpu[0-9]*; do
  echo "$core" "$(cat "$core/cpufreq/cpuinfo_max_freq" "$core/cpu_capacity")"
done
bench_cpu() {
  python tools/termux/benchmark_cpu.py "$native" "$model" --second "$second" "$@"
}
bench_cpu --threads 2
bench_cpu --threads 2 --pin 0,1
bench_cpu --threads 6 --long
```

Each run prints a new ignored directory. Inspect summary.json, worker.log,
samples.jsonl and the individual JSON responses. Compare output_sha256
for identical PCM, then inspect segment differences if hashes differ.
Require controlled=true and EOS in the log. The harness checks the CPU
backend, requested thread count and zero HTP ops. Each fresh stream worker
gets a short warm-up, two timed trials, then optionally three bundled
long.wav requests. MTD variables are cleared before applying CPU settings.
Load is the worker's model/backend timer with uncontrolled OS page cache.
RTF is elapsed Python pipe request through response divided by audio
duration, excluding process startup. Timing logs and sampling are enabled.
Peak is the largest simultaneous sum of launcher and worker RSS sampled
about every 100 ms. Shared pages may count twice and brief peaks can escape
sampling. CPU sets indicate allowed execution, not residency or frequency.

### Compiler and dispatch check

```sh
portable=$(mktemp -d "$PWD/.cache/portable.XXXXXXXX")
cmake -S . -B "$portable" -G Ninja -DGGML_NATIVE=OFF
grep -x GGML_NATIVE:BOOL=OFF "$portable/CMakeCache.txt"
if grep -Eq -- '-m(cpu|arch)=native' "$portable/build.ninja"; then exit 1; fi
cmake --build "$portable" --target moss-transcribe-cli -j2
cpu_wav "$portable"
cmp "$native/result.json" "$portable/result.json"
```

A fresh local clone with the pinned submodule and existing Q4 file passed
both cache checks and both two-thread WAV commands. The three-segment
JSON files matched byte for byte. The FLEURS download and digest were
checked. The checkpoint URL was checked by HEAD without redownloading it.

Before 81b67be the parent forced ON even with OFF requested. With the
fix the default remains ON. In this Termux Clang 21.1.8 build, the
ggml CPU ARM quants compilation lost `-U__ARM_FEATURE_SVE`,
`-U__ARM_FEATURE_SME` and `-mcpu=native+dotprod+i8mm+nosve+nosme`
under OFF. GGML_CPU_ARM_ARCH was empty. An explicit value can still add
`-march`. Inspect build.ninja for your toolchain.

At ggml eced84c, see src/ggml-cpu/ in the submodule. Both builds compile
arch/arm/quants.c with NEON, OpenMP, llamafile and CPU repack enabled.
ggml-cpu.c reports DOTPROD and MATMUL_INT8 from compile-time macros
(both present only in ON here). ggml-cpu-impl.h supplies the widening
NEON fallback for ggml_vdotq_s32. repack.cpp checks type, shape and
available features for Q4_0 4x8 i8mm or 4x4 dot-product layouts.
MOSS allocates ordinary CPU weight buffers. Compiled support alone
does not establish which kernel ran. Dynamic backend variant loading
and KleidiAI were off. OFF makes no general ARMv8 or Android ABI guarantee.

### Optional older ARM instruction smoke

On this phone QEMU was absent. Termux already had glibc 2.44 and most
host libraries. The following downloads about 1.4 MB of compressed packages and extracts them
locally without installing them. Other installations may need additional
QEMU host libraries. Use the OFF build above. Run separately from timing.

```sh
smoke=$(mktemp -d "$PWD/.cache/arm.XXXXXXXX")
(
  cd "$smoke"
  apt download qemu-user-aarch64 libdw libelf argp
  for deb in ./*.deb; do dpkg-deb -x "$deb" .; done
)
lib="$portable/third_party/ggml/src"
clang -Ithird_party/ggml/include tools/termux/cpu_smoke.c -L"$lib" \
  -lggml-cpu -lggml-base -o "$smoke/probe"
guest_a55() {
  LD_LIBRARY_PATH="$smoke$PREFIX/lib:$PREFIX/lib" \
    timeout -k 5 90 "$smoke$PREFIX/bin/qemu-aarch64" -cpu cortex-a55 \
    -U LD_PRELOAD -E LD_LIBRARY_PATH="$lib:$PREFIX/lib" "$@"
}
guest_a55 "$smoke/probe"
(
  unset MTD_AUDIO_CACHE_DIR
  export MTD_DEVICE=cpu MTD_THREADS=1 MTD_MEL_THREADS=1 MTD_TIMING=1
  guest_a55 "$portable/moss-transcribe" info "$model"
  guest_a55 "$portable/moss-transcribe" transcribe "$model" \
    tests/fixtures/short.wav --format json --max-new 128 >"$smoke/result.json"
)
```

QEMU Linux user mode 11.1.4 on the S25 executed the **Android/Bionic**
probe against the portable ggml libraries. A separate glibc loader
diagnostic agreed on HWCAP. The guest reported 0x119ffb / HWCAP2 0
(ASIMD, FP16 vector and dot product, no SVE or i8mm). The compiled ggml
reported NEON=1, DOT=0, I8MM=0. Four Q4_0 rows of 128 ones multiplied
by an all-ones vector yielded 127.992188 each (expected 128 ±0.2).
This covers the exercised instruction paths. User mode uses the host
kernel. It cannot validate another handset's throughput, memory pressure,
thermal behavior, battery, Android scheduling, vendor drivers or HTP.

The portable MOSS info command loaded all 684 tensors on CPU. The final
optional transcribe command reached audio initialization but the 90 s
guard returned 124 with no transcript. Expect that last command to stop
a shell using `set -e` on timeout. Full inference on the older CPU model
remains unverified. Emulated time is never a handset speed estimate.

## Native constrained run on Galaxy S25 Ultra

SM-S938U, API 37, arm64 Termux. Default native build at the CMake
fix, ggml eced84c, Q4_0 hash as above, greedy cap 384, one mel thread.
Foreground worker cpuset top-app. CPUs 0–5 reported capacity 765 and
max 3,532,800 kHz versus 1024 and 4,473,600 for 6–7. Each task under
/proc/PID/task was checked with sched_getaffinity. No unobserved
frequency or charging state is inferred. The Termux battery query
timed out. Swap was nearly full at preflight.

| Threads / allowed CPUs | Model load s | First 11 s wall | Warm 22.06 s wall | Warm RTF | Peak KiB |
|---|---:|---:|---:|---:|---:|
| 2 / 0–7 | .392 | 14.636 | 21.389, 20.543 | .970, .931 | 902240 |
| 2 / 0–1 | .653 | 28.533 | 33.607, 34.286 | 1.523, 1.554 | 907252 |
| 6 / 0–7 reference | .361 | 9.543 | 15.772, 15.749 | .715, .714 | 1018604 |

All 564, 963 and 1588 samples respectively had the expected worker masks
and foreground group. All requests reached EOS with CPU backend and
zero reported HTP ops. All six mix outputs matched the prior Q4 JSON
byte for byte, including timestamps, S01 then S02 at 12.46 s
(SHA-256 f9ebc14902fde5b7c8b6fe9676bb4a53b8c445b2a34c8f85ade728cbf15a4f15).
Short responses matched the prior three segments too.

The slower pair took 62% more mean warm time than the two-thread
unpinned control. This is a scheduling constraint on the same SoC.
Trials ran in table order without randomized cooldowns. Setup, filesystem
and link checks overlapped parts of this sequence. Battery sensor readings
rose from 28.3 to 34.7 °C. CPU zones 1 and 16 peaked at 103.1 and 102.7 °C.
Small differences are inconclusive.

The six-thread peak includes three additional 44 s requests. Through
the mix it was about 910692 KiB. long.wav contains exactly four copies
of short.wav. Consecutive requests took 39.094, 39.877 and 40.497 s
(RTF .888, .906, .920). Last wall time was 3.6% higher than first.
All three returned identical 12-segment single-speaker JSON. This is
a short drift signal, insufficient to diagnose throttling or predict
meeting-length accuracy.

### S25 Ultra SM-S938U · native pre-fix baseline

This earlier table used the forced-ON build and a second short request before the two mix requests. RelWithDebInfo, stream defaults for live audio and reuse, greedy cap 384, one mel thread, no inherited MTD settings, timing enabled. Every measured graph summary had zero HTP ops and the backend log identified CPU. Q4_0 and Q8_0 are quantizations of one model. Q5_0 absent locally and no download attempted.

Seconds. Load measures model/backend in a fresh process, OS page cache uncontrolled. First short includes lazy initialization. Warm wall includes Python pipe exchange through JSON receipt, excludes process startup. RTF = wall/audio. Peak is sampled summed RSS of Python launcher and worker every ~100 ms in KiB, possibly missing spikes or double-counting shared pages.

| Quant / threads | Load | First short | Warm short (RTF) | Mix (RTF) | Mix repeat (RTF) | Peak |
|---|---:|---:|---:|---:|---:|---:|
| Q4_0 / 2 | .444 | 14.394 | 15.044 (1.368) | 20.092 (.911) | 20.357 (.923) | 900080 |
| Q4_0 / 4 | .391 | 12.768 | 13.459 (1.224) | 18.805 (.852) | 17.776 (.806) | 897532 |
| Q4_0 / 6 | .432 | 11.048 | 10.780 (.980) | 15.805 (.716) | excluded | 896276 |
| Q4_0 / 6 retry | .554 | 12.007 | 10.545 (.959) | 16.556 (.751) | 17.195 (.779) | 900184 |
| Q8_0 / 6 | 1.034 | 12.474 | 12.289 (1.117) | 16.956 (.769) | 16.892 (.766) | 1340728 |

Top-app CPUs 0–7 except the excluded 18.684 s repeat (foreground then moderate 0–1,4–5 at 40.3–46.6 s into process). CPU zones 1/16 reached ~103 °C during the sweep, sampled starting partway through two threads. Battery zone 60 rose from 32.8 to ~34 °C during retry/Q8. Charging unavailable (Termux API timeout and sysfs denied). Swap nearly full. These sequential trials confound heat and ordering. Six was the best practical Q4 candidate. Mix timings overlap across quants.

Warm short / first mix stages, seconds, rounded. Remaining time includes mel, adaptor, gather, vocabulary and IPC.

| Quant / threads | Whisper | Prefill | Decode |
|---|---:|---:|---:|
| Q4 / 2 | 11.42 / 11.71 | 1.94 / 3.47 | 1.34 / 4.20 |
| Q4 / 4 | 10.45 / 12.24 | 1.49 / 2.58 | 1.13 / 3.29 |
| Q4 / 6 retry | 7.30 / 9.38 | 1.59 / 2.45 | 1.29 / 3.91 |
| Q8 / 6 | 9.05 / 9.26 | 1.31 / 2.30 | 1.46 / 4.42 |

Q4 segments identical across threads. Q8 kept words and speaker order, with short end times up to 70 ms earlier. Both switched to S02 at 12.46 s. Q8 split “However,” from the next phrase (seven vs six segments) and moved the final start from 15.81 to 15.74 s.

Local evidence under ignored .cache/cpu.85P8Cje5/ includes test.py, results, results2, analyze.py, temps*, raw responses, stage logs and process samples. These scratch helpers were specific to the original workspace. Use the tracked harness above for new measurements.

SHA-256 prefixes for Q4, Q8 and mix are 571dc83e4dd4567b, ed6c35d0d527c5d0 and 2e0a77c11281b14f.

### Duplicate investigation

Used transcribe_links.transcribe_audio with a scratch adapter replacing the launcher command with standalone CPU transcribe, six threads, Q4_0, serial chunks. The progress string hardcodes HTP. All four actual worker logs say CPU. Injected KeyboardInterrupt before the second chunk after the first checkpoint, then re-entered the joiner. On mix.wav at 12.000 s (sample 192000), both raw chunk JSONs and joined JSON, timestamped text and plain text were byte-identical across clean and resumed runs. No repetition inside either raw result or across the join. Last first-chunk end 10.59 s, next local start 0.48 s became 12.48 s once. Splitting changed numeral formatting (“twenty five” vs “25”) and reset local speaker IDs.

chunks() slices disjoint frames. transcribe_chunks() reuses list-shaped JSON. transcribe_audio() reconstructs segments from scratch and replaces exports. No evidence to blame resume here. A mid-write kill, paired HTP scanner, live windowing and the original incident remain untested. Preserve raw chunks, WAV hashes, settings and join offsets on recurrence before considering a targeted fix.

The [sustained replay](S25_THERMALS.md) extends this short test with
continuous CPU and HTP runs, frequency ceilings and temperature logs.

## Remaining evidence gaps

* Sustained meeting-length runs with thermal, accuracy and memory controls.
* Independent lower-RAM, non-Snapdragon Android validation with permission.
* Reproduce the reported live or HTP duplicate with raw boundary evidence.

### Provisional microgrant milestones

1. **$1,500 for portable CPU delivery.** Document a file-to-transcript Termux workflow with an explicit CPU-only batch option, test Q5_0 when supplied and publish matched timing, memory and output comparisons on the S25 and a consenting non-Snapdragon device. Record failures and usable thread ranges.
2. **$2,000 for long-form reliability.** Build a releasable, annotated meeting-length two-speaker test with legitimate repetitions and boundary turns. Compare uninterrupted and interrupted runs, quantify omissions, repeats, speaker changes and timestamp drift, and add regression tests for reproduced defects. Prioritize Whisper cost if quality holds.

These are planning estimates for engineering and validation. No hardware purchase, external submission or app integration assumed.
