# Live microphone transcription on a U.S. Galaxy S25 Ultra

Validated on Samsung **SM-S938U**, Snapdragon 8 Elite / SM8750 with Hexagon
v79, and Android 17 (SDK 37), in unrooted Termux. Direct AAudio is the
recommended capture path on this phone. The native helper opens one microphone
stream and sends 16 kHz mono signed 16-bit PCM to MOSS over pipes. The model
and the HTP session stay resident for the entire run.

## Run

From this checkout, after the existing [Termux HTP setup](TERMUX_HTP.md):

~~~sh
cmake --build build --target moss-transcribe-cli moss-live-aaudio --parallel 1
./transcribe-live.sh --mic-check
./transcribe-live.sh
./transcribe-live.sh --allow-background
./transcribe-live.sh --ephemeral --allow-background
~~~

Grant Android microphone access to Termux and enable the system microphone
privacy switch. Live defaults to `moss-transcribe-q4_0.gguf` and searches
this checkout's `models/` directory before the parent workspace's
`models/`. To select Q8_0, use
`./transcribe-live.sh --model /path/to/moss-transcribe-q8_0.gguf`.

The launcher uses the compiled helper and MOSS executable in `build/`
and the runtime in `.cache/npu-runtime/` by default. Use `--build` and
`--runtime` for other locations. Persistent sessions create a dated
`live-…` directory under `/sdcard/STT`. Use `--output-dir` to place it
elsewhere. `--mic-check` prints aggregate sample statistics and skips model
load. The native and PulseAudio paths do not save raw audio.

Use `--allow-background` if you plan to switch apps or lock the screen.
AAudio capture during both transitions was exercised on this device.
Android can restrict or mute background microphone access. Watch the
dashboard for digital silence if audio stops reaching MOSS.

A separate thread reads the microphone while the resident worker transcribes.
The default window is 12 seconds, with 1.4 seconds of context overlap and a
speech endpoint after approximately 0.75 seconds of silence. WebRTC VAD gates
inference on 20 ms frames and keeps 240 ms of speech pre-roll. Set
`--chunk-seconds`, `--overlap-seconds`, `--silence-seconds`, `--vad-mode`,
and `--queue-chunks` to tune latency and backlog. The queue holds 12 pending
windows by default. If it fills, capture continues and the oldest waiting
window becomes an explicit gap in JSONL. Use `--vad energy` for RMS gating
or `--vad off` to decode every window.

`--min-voiced-seconds` sets how much newly captured voiced audio qualifies a
window. The default is 0.12 seconds. `--speech-tail-seconds` optionally crops
trailing VAD silence from endpoint windows after the endpoint has been
decided. The default keeps the full endpoint tail. A higher minimum can
discard quiet or short utterances. Tail cropping can change text and timing.
`--timestamp-vad-margin 0.20` can suppress output timed away from
VAD-positive frames. A larger margin accommodates more timestamp error.
Keep it unset for the original delivery policy, or test it on the speech
you expect to capture. The VAD does not classify music or language.

Speech is printed on stdout as windows finalize. Matching word prefixes near
an overlapping boundary are removed conservatively using the previous
window's tail. Changed wording and repeats can remain. Pass `--diarize` to
include MOSS speaker labels scoped to each window. The window prefix prevents
a local speaker label from implying a stable identity across the session.

| File | Contents |
| --- | --- |
| `transcript.txt` | Finalized words, one segment per line |
| `transcript.md` | Finalized text with recording-relative timestamps and optional labels |
| `transcript.jsonl` | Timestamped segments and explicit gaps |
| `telemetry.jsonl`, `telemetry.csv`, `session-summary.txt` | Hexagon Observatory readings, capture duration, queue depth, window compute time and result latency |
| `live-status.json`, `capture.log`, `engine.log` | Capture and HTP diagnostics, totals, drops, and shutdown state |

The interactive dashboard runs on stderr. `--telemetry log` saves readings
without repainting. `--telemetry off` disables hardware sampling and telemetry reports.
The result latency starts at queue entry and ends at the worker response.
The speech-to-delivery metric starts at the last VAD-positive PCM frame at
the launcher and includes the endpoint wait and stdout delivery. Recording
time follows PCM frame count, and inference totals include any overlap sent
through the decoder.
Press Ctrl+C once to release the microphone and finish buffered speech. Press
it twice to abort the worker. Interruption gaps are logged. `--duration`
sets an optional cap in captured seconds. After an AAudio stream error or a
PCM stall, the launcher flushes the interrupted window, resets VAD and reopens
the same microphone configuration up to `--capture-retries` times per session
(default two). The resident decoder stays loaded. Gap rows record the estimated
wall-clock outage. Transcript times follow the captured sample clock.

`--profile-stages` measures capture ingestion, VAD, segmentation and worker
stages. In persistent mode, `engine.log` includes model and backend startup,
mel tables and filter reads, Whisper and adaptor setup, KV allocation, graph
placement and allocation, logical buffer transfers, synchronized execution,
and decoder stages. The report adds endpoint and delivery timing. Read
[the engineering report](LIVE_OPTIMIZATION_PASS_2.md) for measurement definitions,
fixtures and reproducible commands.

### Ephemeral sessions

`--ephemeral` prints the same text to stdout. The launcher keeps PCM, decoder
state, and overlap text in memory as needed, then releases its references. It
creates no transcript files, audio recordings, engine or capture logs, status
file, session directory or audio embedding cache. It disables core dumps for
its native worker, AAudio helper and Python launcher on Linux/Android. Use
AAudio or a streaming backend. Automatic selection excludes the file-backed
Termux:API recorder, and an explicit `--capture termux-api` is rejected.

For content-free metrics, pass `--telemetry log --telemetry-dir /your/path`.
Redirecting or piping stdout, terminal scrollback, screen recording, external
capture servers, operating-system diagnostics, swap, and privileged access
remain outside the application's control. Ephemeral mode is a storage policy,
with no guarantee of forensic memory erasure.

## Capture backends

Use `--capture aaudio|pulse|sox|termux-api` to select a path explicitly.
Automatic selection tries AAudio, `parec` on PulseAudio/OpenSL ES, SoX on the
same source, then the Termux:API fallback. It tests for incoming nonzero PCM
before loading MOSS. A requested AAudio route or preset restricts selection to
AAudio. A requested Pulse source restricts selection to Pulse clients.

| Mechanism | What ran on SM-S938U |
| --- | --- |
| Native AAudio | Nonzero mono PCM at 8, 16, 22.05, 32, 44.1, 48 and 96 kHz. Stereo 16, 44.1 and 48 kHz also delivered PCM. These are negotiated stream rates. The default voice-recognition route was Android device ID 22, identified by AudioRecord as the bottom built-in mic. An explicit ID 22 request also worked. At 16 kHz mono, the driver reported 32 frames per burst, 256 frames current buffer size and 512 frames capacity. [AAudio API](https://developer.android.com/ndk/guides/audio/aaudio/aaudio) |
| PulseAudio / `parec` | Termux PulseAudio 17.0-5 loaded `module-sles-source` and exposed `OpenSL_ES_source` at 44.1 kHz stereo. `parec` accepted a 16 kHz mono PCM request and streamed real mic samples. The launcher starts a private Unix-socket server when no explicit local `PULSE_SERVER` is set. It excludes playback monitor sources. [Termux PulseAudio package](https://github.com/termux/termux-packages/tree/master/packages/pulseaudio) |
| SoX | Termux SoX 14.9.0.1 captured nonzero PCM using `-t pulseaudio` and converted it to 16 kHz mono signed little-endian PCM. This used the same OpenSL ES source. SoX was tested from an extracted package, with its dependencies, in a scratch directory. [Termux SoX package](https://github.com/termux/termux-packages/tree/master/packages/sox) |
| FFmpeg | This installed build rejected direct `-f pulse` and `-f alsa` capture. Its raw PCM input and output were exercised with fixture conversion and MOSS piping. The API fallback uses FFmpeg to decode Ogg Opus. |
| AudioRecord | A DEX probe via Android `app_process` recorded 16,000 mono frames with 15,178 nonzero samples. It reported a 1,280-byte minimum buffer and the bottom mic route. The standalone ART process needed explicit termination after the capture with that probe. A companion APK is unnecessary for ordinary mic capture here. [AudioRecord](https://developer.android.com/reference/android/media/AudioRecord.Builder) |
| OpenSL ES / Oboe | PulseAudio verified the OpenSL ES path. A separate unrooted Oboe executable at revision `8ebd388` delivered one second of 16 kHz mono PCM in each forced mode, AAudio and OpenSL ES, with 15,151 and 15,128 nonzero samples respectively. Oboe offers a portable wrapper when building for multiple Android versions. [Oboe](https://github.com/google/oboe) |
| Termux:API | Both the recorder status call and a two-second 48 kHz mono Opus request timed out and produced no file on this installation. The official recorder offers AAC/M4A, AMR-NB, AMR-WB and Opus/Ogg, with rate, channel and duration requests subject to Android encoder support. The service accepts a duration of zero for unlimited capture. The implemented fallback requests one Ogg Opus file for up to 15 minutes and feeds its growing pages to FFmpeg, with buffering delay and lossy encoding. It fails when recorder ownership, status or PCM cannot be verified. This fallback remains unverified end to end on this phone. [Termux recorder source](https://github.com/termux/termux-api/blob/master/app/src/main/java/com/termux/api/apis/MicRecorderAPI.java) |
| ALSA / TinyALSA | The installed Android `tinycap` attempted `/dev/snd/pcmC0D0c`, got permission denied and captured zero frames. Listing `/dev/snd` and reading `/proc/asound/cards` were also denied. Native Android audio services are the working route here. |

To check a different native format without inference, pass the rate, channel
count, preset ID and route ID to the diagnostic helper. This command reads
one second into FFmpeg's null sink instead of writing a recording.

~~~sh
timeout 1 ./build/moss-live-aaudio 48000 2 1 0 | ffmpeg -v error -f s16le -ar 48000 -ac 2 -i pipe:0 -f null -
timeout 5 termux-microphone-record -i
~~~

### Routing and speech processing

`--preset recognition` is the AAudio default. `mic`, `unprocessed` and
`communication` are selectable. Each delivered samples in at least one
test. The unprocessed request was accepted as preset 9. Driver effect bypass
was unverified. The communication preset exhibited quieter output in one
test and uses a different buffer configuration. Android recommends
`VOICE_RECOGNITION` when a genuinely unprocessed source is unavailable.
Noise suppression and AGC are subject to the Android route and effect
chain. The launcher leaves those effects under Android control.
[Android audio source guidance](https://developer.android.com/media/platform/mediarecorder)

`--device-id` accepts an Android AAudio input ID and verifies the returned
route. Device IDs depend on the current hardware configuration. The stereo
mic preset negotiated ID 24 in this test. USB-C audio and Bluetooth
microphone routing were outside the controlled tests because external capture
devices were unavailable. Android may change the routed source when a
headset connects or another app claims the mic. [Android input routing](https://developer.android.com/media/platform/sharing-audio-input)

For internal playback transcription, a companion app could use
`AudioPlaybackCaptureConfiguration` with an `AudioRecord`, a
`mediaProjection` foreground service and the system's consent prompt.
Eligible source apps must be in the same profile and allow capture for that
audio usage. Such a companion can pass signed PCM to
`./transcribe-live.sh --input-pcm -` through a local pipe. This work covers
microphone capture and has no MediaProjection implementation. A companion
microphone foreground service would also be a path for broader long-running
Android coverage. [Android playback capture](https://developer.android.com/media/platform/av-capture) · [Foreground service types](https://developer.android.com/reference/android/content/pm/ServiceInfo)

### VAD

The existing Termux `libwebrtc-audio-processing-2.so` exports the native
WebRTC VAD API. The launcher verified silence rejection and segmented real
room speech with it. Energy gating is the dependency-free fallback and is
more sensitive to steady noise and gain changes. Silero is a local
ONNX/PyTorch option if this installation later needs a neural VAD. It would
add a second model and runtime, so the validated launcher uses WebRTC.
[WebRTC API](https://webrtc.googlesource.com/src/+/refs/heads/main/common_audio/vad/include/webrtc_vad.h) · [Silero VAD](https://github.com/snakers4/silero-vad)

## Benchmarks and device validation

Recording-only comparison, three rotated four-second rounds on the U.S.
S25 Ultra in foreground with CPUs 0–7 allowed. The table reports medians.
CPU percentages include startup, Python sample checks, and any helper or
PulseAudio server processes. The maximum pipe gap is a PCM delivery
observation. It includes buffering and scheduling.

| Backend | Time to first PCM | Maximum pipe gap | CPU % of one core |
| --- | ---: | ---: | ---: |
| AAudio | 141 ms | 22 ms | 7.77% |
| PulseAudio / `parec` | 317 ms | 142 ms | 9.46% |
| PulseAudio / SoX | 314 ms | 142 ms | 12.11% |

AAudio's timestamps estimated 7.18 ms median age for the last consumed
sample during that short benchmark. This estimates driver-to-client capture
age. No calibrated acoustic latency measurement was performed.

~~~sh
./transcribe-live.sh --mic-check --capture aaudio --duration 4
./transcribe-live.sh --mic-check --capture pulse --duration 4
./transcribe-live.sh --mic-check --capture sox --duration 4
python tools/termux/benchmark_mic.py --seconds 4 --repeats 3
~~~

- Acoustic fixture control. Low-volume playback of the bundled public speech
  fixture reached the bottom microphone and MOSS returned recognizable words
  from it. AAudio recorded 16.00 seconds while Q4_0 transcribed four windows in
  one HTP session. There were zero AAudio overruns and zero dropped windows.
  Capture reached 6.62, 8.22, 12.68 and 14.78 seconds at successive inference
  results.
- Quiet-speaker live-room control. The participant spoke directly into the
  phone. AAudio recorded all 32 seconds, and MOSS produced six finalized
  segments from eight inference windows with zero overruns and zero dropped
  audio.
- Screen-off control. With `--allow-background`, the participant locked the
  handset, spoke, and unlocked it during a single 30-second session. The
  transcript captured speech across the transition. Worker samples were
  outside `/top-app` from 6.3 to 14.7 seconds and returned to foreground by
  16.8 seconds. AAudio had zero overruns and the inference queue dropped no
  audio. This validates the tested short lock/unlock interval. Longer
  screen-off recording, battery optimization and simultaneous mic use remain
  subject to Android policy and were outside this check.
- Resource and accuracy controls. The resident protocol runs the ordinary PCM
  transcription core with independent decoder state per window. Per-window
  DSP work follows the same optimized HTP encoder, flash attention and
  packing profile. Two requests on the resident HTP worker matched standalone JSON for the
  bundled public WAV. The paced PCM test verified Ctrl+C, final buffer
  flushing and finalized output files. The basic CTest suite had
  seven passes and nine skips for missing external model-test fixtures.
