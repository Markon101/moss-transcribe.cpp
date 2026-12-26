# S25 Ultra microphone and motion probes

2026-12-25, SM-S938U, Android 17 SDK 37, foreground unrooted Termux.
These are opt-in research tools. The installed Astra Voice 1.0.2-astra.3
(version 27) APK matched the local release SHA-256
`60b31424a9eca6fc15508ca932046f32d74d89b2e86695fcfbbd37914d8be5ce`.
Its AudioInput.kt requests 16 kHz mono voice recognition with MIC fallback.
No APK, application permission or default was changed.

## What the phone exposed

AudioRecord read 0.5 s for each combination. ID numbers are local observations.
Unequal counts compare simultaneous PCM16 samples, including startup silence.
AAudio route IDs came from separate streams, not the Java recorder.

| Source | Hz × channels | AudioRecord device | Active microphones | Unequal frames | AAudio device |
| --- | --- | --- | --- | ---: | --- |
| VOICE_RECOGNITION (6) | 16000 × 1 | 22 | built_in_mic | n/a | see [earlier test](LIVE_MICROPHONE.md) |
| VOICE_RECOGNITION (6) | 48000 × 2 | 22 | built_in_mic | 0/24000 | 22 |
| MIC (1) | 48000 × 2 | unavailable | built_in_mic, back_mic | 22024/24000 | 24 |
| CAMCORDER (5) | 48000 × 2 | unavailable | built_in_mic, back_mic | 21936/24000 | 24 |
| UNPROCESSED (9) | 48000 × 2 | 22 | built_in_mic | 20818/24000 | 22 |
| UNPROCESSED (9) | 96000 × 2 | 22 | built_in_mic | 41918/48000 | 22 |

AudioRecord.getRoutedDevice returned null on MIC and CAMCORDER. The initial
probe dereferenced it and failed on those routes. The corrected probe handles
null and still queries [getActiveMicrophones](https://developer.android.com/reference/android/media/AudioRecord#getActiveMicrophones()).
Android reported built_in_mic ID 22 at (0.0269, 0.0058, 0.0079) m and back_mic
ID 23 at (0.0546, 0.1456, 0.00415) m, about 14.3 cm apart. Every reported
[channel mapping](https://developer.android.com/reference/android/media/MicrophoneInfo#getChannelMapping())
was (0, 2), meaning channel zero, processed. Channel one's mapping was absent.
Do not assign a physical mic to each channel from these data. Even
UNPROCESSED reported processed mapping. The 96 kHz stream proves API delivery.
It does not establish ADC rate, ultrasonic response or bypass of resampling.
A calibrated source and reference recorder would be needed for bandwidth claims.

### Concurrent speech and motion

One cued MIC stereo AAudio session delivered 2,156,160 frames at 48 kHz
(44.92 s), zero reported xruns, 21.6 ms maximum read gap. Channels differed
on 99.46% of samples. The first two spoken repetitions used opposite ends
of the phone as instructed, with physical placement inferred from the cue.
The later utterance was different according to the decoders. It is excluded
from quiet-speech accuracy claims. No playback or external upload.

| Window s | Channel RMS counts 0 / 1 | Modal lag | Peak votes | Correlation before / after |
| --- | --- | ---: | ---: | --- |
| 7–15 | 529 / 319 | −11 samples, −229 µs | 78/160 | 0.539 / 0.592 |
| 16–24 | 351 / 630 | +13 samples, +271 µs | 26/160 | 0.107 / 0.446 |
| 29–36 | 226 / 189 | −8 samples, −167 µs | 29/140 | 0.408 / 0.532 |

The first two windows show a reversal of both level advantage and apparent
delay. MIC is worth testing as a spatial input. The second vote is diffuse.
These are processed signals with reflections, not a direction calibration.
The analyzer uses 20 ms Hann windows, GCC-PHAT, absolute peak within ±24
samples, and the modal lag on the loudest 40% of frames. Negative means
channel zero leads. Positive correlation after alignment is not a WER result.
A fixed integer shift and average before downsampling did not change the
normalized words on either repeated phrase. See [dictation tests](DICTATION_EXPERIMENTS.md).

## Motion and high-rate access

Both default sensors identified as STMicro lsm6dsv_0 non-wakeup, advertised
minimum period 2084 µs. The Termux:API sensor list timed out at four seconds.
The native [NDK event queue](https://developer.android.com/ndk/reference/group/sensor)
worked directly. Registration returned zero for each sensor on every trial.
No permission change was needed for this Termux process.

| Requested period µs | Accelerometer Hz | Gyroscope Hz |
| ---: | ---: | ---: |
| 10000 | 118.92 | 118.92 |
| 5000 | 237.84 | 237.84 |
| 2500 | 475.68 | 475.68 |
| 2084 | 475.68 | 475.68 |
| 0 (fastest) | 475.68 | 475.68 |

Three seconds per request. Rates use (N−1) divided by the first-to-last
sensor timestamp interval. During the 45 s concurrent trial, 21,406 acceleration
and 21,403 gyro events arrived at 475.69 Hz each. Median period 2.102 ms,
maximum 2.106 ms rounded up. Median event-to-read time was 2.62 ms for
acceleration and 2.95 ms for gyro. P99 was 3.37 and 3.61 ms respectively.
The samples represent acceleration including gravity in m/s² and angular
velocity in rad/s. Event cadence cannot establish independent signal bandwidth.

The NDK probe uses CLOCK_BOOTTIME at read time. The existing AAudio
helper logs aggregate CLOCK_MONOTONIC timing. The streams overlapped
but the saved recordings lack a common frame-level timestamp series.
Before fusing, record frame position and
[AudioTimestamp.TIMEBASE_BOOTTIME](https://developer.android.com/reference/android/media/AudioTimestamp#TIMEBASE_BOOTTIME)
periodically and align to [SensorEvent.timestamp](https://developer.android.com/reference/android/hardware/SensorEvent#timestamp).
Estimate drift and reject discontinuities. Rotation may help track steering,
and high acceleration may flag handling noise. Test with shuffled motion
timestamps to detect spurious gains.

### Permissions for an app build

The installed Termux targets SDK 28. Termux:API shares its UID and declares
RECORD_AUDIO. Neither installed manifest declares HIGH_SAMPLING_RATE_SENSORS.
Astra targets 36 and already declares RECORD_AUDIO. Termux observations do
not establish Astra's rate limit. For ordinary foreground accelerometer and
gyroscope listeners, start without additional runtime permissions.
For rates above 200 Hz in a modern app, put this under manifest,
outside application, in a future build

```xml
<uses-permission android:name="android.permission.HIGH_SAMPLING_RATE_SENSORS" />
```

This is a [normal install-time permission](https://developer.android.com/reference/android/Manifest.permission#HIGH_SAMPLING_RATE_SENSORS).
Rebuild and install a signed update. No runtime grant dialog or ADB grant
is required. The existing microphone permission is separate and needs
runtime consent for recording. If denied, use Settings → Apps → Astra Voice
→ Permissions → Microphone and allow while using. Keep the system microphone
privacy toggle enabled for the high-rate experiment. Android documents a
200 Hz listener limit and normally about 50 Hz for direct channels without
the declaration on apps targeting API 31+, and limits when microphone access
is globally disabled. See [Android rate limits](https://developer.android.com/develop/sensors-and-location/sensors/sensors_overview#sensors-rate-limiting).
Request 2084 µs with zero batching in a foreground test and measure actual
timestamps. The app-specific test remains pending. No direct-channel,
screen-off or background capability is claimed.

## Reproduction from fork/

Use private storage. Run on a foreground phone. The motion-only commands
do not open the microphone.

```sh
umask 077
mkdir -p .cache/s25
d=$(mktemp -d .cache/s25/probe.XXXXXX)
clang --target=aarch64-linux-android28 -O2 -Wall tools/termux/s25_motion.c -landroid -o "$d/motion"
for period in 10000 5000 2500 2084 0; do
  "$d/motion" "$period" 3 > "$d/$period.csv"
done
python - "$d" <<'PY'
from pathlib import Path
import numpy as np, sys
for path in sorted(Path(sys.argv[1]).glob('*.csv')):
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    for kind in (1, 4):
        v = data[data[:,0] == kind]
        if len(v) >= 2:
            print(path.name, kind, len(v), 1e9/np.diff(v[:,1]).mean(),
                  np.percentile((v[:,2]-v[:,1])/1e6, [50,99]))
PY
```

The following probe briefly opens each microphone route and prints metadata
and counts. It saves no audio. Use a fresh output directory for D8.

```sh
sdk="$HOME/android-sdk"
jar="$sdk/platforms/android-36/android.jar"
javac --release 11 -cp "$jar" -d "$d" tools/termux/S25Routes.java
java -Xmx384m -cp "$sdk/build-tools/36.0.0/lib/d8.jar" com.android.tools.r8.D8 --lib "$jar" --min-api 30 --output "$d" "$d/S25Routes.class"
chmod 400 "$d/classes.dex"
CLASSPATH="$PWD/$d/classes.dex" timeout 14 /system/bin/app_process /system/bin S25Routes
```

Only for a consented recording, the following saves both streams. Confirm
the input header and growing nonzero samples before cueing the speaker.
The timed audio helper normally exits via timeout status 124. Inspect
audio.log for final frame count and overruns. Adjust analysis windows
to the new recording.

```sh
"$d/motion" 2084 45 > "$d/imu.csv" 2> "$d/imu.log" &
imu=$!
timeout -s TERM 45 build/moss-live-aaudio 48000 2 1 0 > "$d/audio.raw" 2> "$d/audio.log" &
mic=$!
sleep 1
head -1 "$d/audio.log"
python -c 'import array,sys; a=array.array("h",open(sys.argv[1],"rb").read(96000)); print(len(a), max(map(abs,a[::2])), max(map(abs,a[1::2])))' "$d/audio.raw"
wait "$mic" || test "$?" = 124
wait "$imu"
python tools/termux/s25_channels.py "$d/audio.raw" 7,15 16,24 29,36 --export "$d/variants"
```
