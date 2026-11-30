# Snapdragon v79 validation

The initial validation used Termux on Snapdragon v79 with four CPU threads,
four HVX workers, and the Q8_0 model pinned in the [setup guide](TERMUX_HTP.md).
The HTP host library and DSP skeleton matched the Qwen3-TTS build byte for
byte. The table uses raw JSON segments before subtitle postprocessing.

## End-to-end controls

| Input | CPU | HTP with CPU Whisper | HTP-scheduled Whisper |
| --- | --- | --- | --- |
| Bundled 11-second WAV, 128-token cap | 3 segments | Same text and labels. Maximum boundary drift 70 ms. | Byte-identical to HTP with CPU Whisper. |
| Second local 17.86-second WAV, 256-token cap | 4 segments | Byte-identical JSON. | |
| Bundled 44-second WAV, 384-token cap | 12 segments | Same text and labels. Maximum boundary drift 30 ms. | |

The initial 44-second F32-KV HTP run finished and returned twelve
segments. Its final telemetry sample reported a foreground transition
during teardown. A later foreground retry returned the same result. These fixtures establish single-speaker
parity within the observed timestamp differences. Multi-speaker labeling,
longer recordings, other devices and quantizations require their own controls.

The updated numerical probe exercises CPU GELU_ERF, a CPU-backed view
consumed by HTP, Q8 matrix multiplication, and a second CPU GELU_ERF.
Three graphs passed on each path with maximum absolute error 0.000292
or lower against the scalar oracle. This is independent of the model.

## Placement evidence

The following rows are from the same 11-second, 128-token fixture and
the F32-KV path. These counts describe assigned ggml operations.

| Graph | CPU Whisper profile | HTP matrix products | CPU matrix products | Splits |
| --- | --- | ---: | ---: | ---: |
| Whisper | CPU directly | 0 | 194 | 1 |
| Audio adaptor | Scheduled | 2 | 0 | 1 |
| Qwen prefill, 227 positions | Scheduled | 196 | 56 | 113 |
| Qwen decode step | Scheduled | 252 | 0 | 1 |

HTP-scheduled Whisper completed with 2 HTP and 192 CPU matrix products
across 342 splits. The verbose trace read a logical 144,000,000-byte
attention tensor 24 times on that route. Keeping this stage on CPU
avoids those scheduler copies. Token gather, the tied vocabulary
projection, and greedy sampling still run on CPU in both HTP profiles.

## Timing

The following short-clip runs disabled placement logging. All listed
samples had `/top-app` foreground and allowed CPUs `0-7`. Timings are
seconds. Stage timings omit checkpoint load. Wall time includes it and
is measured by the monitored process.

| Mode | Audio | Prompt | Generation | Wall |
| --- | ---: | ---: | ---: | ---: |
| CPU | 11.06 | 0.06 | 3.36 | 15.53 |
| HTP scheduled Whisper, first | 13.63 | 0.08 | 4.20 | 19.03 |
| HTP scheduled Whisper, second | 14.92 | 0.10 | 4.37 | 20.54 |
| HTP with CPU Whisper, valid retry | 9.62 | 0.06 | 4.19 | 15.02 |

A CPU-Whisper run between the two scheduled-Whisper runs transitioned
out of foreground and was excluded. The valid retry had the same
output as both scheduled-Whisper runs. These observations motivate
the CPU-Whisper default. More repeated trials are needed to establish
a speed difference versus CPU-only. The allocator also now loads CPU
weights directly. The 157.65 MiB tied table no longer needs a second
temporary staging copy during loading.

## Flash attention

The opt-in path uses F16 KV. With placement logging enabled, both bundled
fixtures matched CPU JSON byte for byte. The second local WAV
retained its four segment texts and speaker labels, with a maximum
boundary drift of 90 ms. Each prefill and decode graph placed 28 flash operations and 196 matrix products on HTP, with one
scheduler split and zero CPU operations inside those graphs.
The tied vocabulary projection remained on CPU.

The 44-second fixture was rerun back to back with placement logging
disabled and with the child in `/top-app` throughout both runs. Both
arms generated 293 tokens. The flash arm's raw JSON matched the CPU
reference byte for byte.

| Decoder | Audio stage | Generation stage | Process wall |
| --- | ---: | ---: | ---: |
| F32 KV and explicit attention | 28.02 s | 41.42 s | 70.63 s |
| F16 KV and HTP flash attention | 21.50 s | 7.50 s | 30.05 s |

That is an observed 5.5× generation-stage gain on this fixture.
Audio-stage time also varied across the pair. The flash change is
restricted to the decoder, so the stage gain is the relevant
optimization result. One pair establishes a device-specific
observation and leaves broader prompt and speaker coverage open.

## Qwen3-TTS decoder transfers

The independent switches in the [Termux guide](TERMUX_HTP.md) port
Qwen3-TTS's fused SwiGLU and the idea of gathering token rows directly
from CPU storage. Here the tied table already resides on CPU and
retains its native Q8 layout. The direct path uses the existing ggml
row dequantizer.

Both fixtures matched the corresponding flash baseline and the saved
CPU JSON byte for byte. With F32 KV and explicit attention, both
switches also matched the saved 11-second HTP baseline byte for byte.
Timing runs used CPU Whisper, flash attention,
and placement logging disabled. The handset stayed in foreground with
allowed CPUs `0-7` in all listed runs.

| Fixture | Switches | Generation stage |
| --- | --- | ---: |
| 11 s | Baseline before | 1.620 s |
| 11 s | Fused SwiGLU | 1.613 s |
| 11 s | Direct host gather | 1.696 s |
| 11 s | Both | 1.699 s |
| 11 s | Baseline after | 1.701 s |
| 44 s | Baseline before | 7.318 s |
| 44 s | Both | 7.307 s |
| 44 s | Baseline after | 7.297 s |

The separate placement run with both switches reduced scheduled HTP
operations from 702 to 674 per decoder graph. Each graph still placed
196 matrix products and 28 flash operations on HTP in one split,
with zero CPU operations inside the decoder graph. The observed
generation times remain within run-to-run variation. Both switches
remain off by default.

## Combined encoder and decoder experiments

The 11-second fixture compared explicit and fused attention in the
same mixed HTP Whisper profile. All arms used the packed decoder,
host gather and selection, four mel workers, and decoder flash
attention. Placement logging was disabled during timing. The child
remained in foreground with allowed CPUs `0-7`.

| Arm | Whisper stage | Process wall |
| --- | ---: | ---: |
| Explicit before | 11.15 s | 13.56 s |
| Fused F16 | 7.84 s | 11.02 s |
| Explicit after | 14.05 s | 17.03 s |

The three transcripts were byte-identical. A separate placement run
recorded all 24 Whisper flash operations on HTP. The graph retained
144 CPU matrix products from the large projections. The CPU F32
fused variant was slower in its sampled 44-second comparison.
Its text and labels matched, with timestamp offsets up to 40 ms on
that fixture and 70 ms on the short CPU-Whisper comparison.

The packed decoder replaced 140 original uploads with 56 packed
uploads at model load. The flash decode trace went from 196 to 112
matrix products per token, with all 28 flash operations still on HTP
in one split and zero CPU operations inside the transformer graph.
For the 44-second warm-cache fixture, generation took 6.92 s before,
7.08 s with packing, host gather and host selection, and 7.22 s after.
The output matched byte for byte. The measured CPU vocabulary
projection and selection took 1.31 to 1.49 s across those three runs.

A separate local 60-second recording segment used the complete mixed
HTP encoder and decoder stack. The cold and warm transcripts matched
the saved baseline byte for byte. The audio stage took 16.17 s cold
and 9.2 ms warm. Process wall was 29.56 s cold and 13.53 s warm. Cold
placement verified 24 HTP flash operations in each Whisper window and
112 matrix products per decoder step. Flipping a byte in a separate
short cache entry caused a miss and rebuilt the original bytes.
The repaired transcript matched its cold control.

These tests use one handset and the pinned Q8_0 checkpoint. Fused
encoder attention, packed projections, host selection and the cache
remain opt-in. Greedy prefill returns the last row while the standalone
full-prefill interface remains available for parity tests.

## Other checks

Both the Termux HTP build and the build using upstream's pinned ggml
compiled successfully. Each CTest run passed five model-independent
tests. Nine optional reference-parity tests skipped because their tensor
dumps were unavailable. The separate CLI runs above used the real Q8_0
checkpoint. A probe requesting an unavailable HTP99 device exited
without falling back to CPU.

## Reproduce

Use your locally verified model and runtime. Repeat each valid arm and
retain its own stderr and run directory.

```sh
mkdir -p .cache/validation
MTD_TIMING=1 python tools/termux/run.py tests/fixtures/short.wav --device cpu --max-new 128 --format json --no-placement > .cache/validation/cpu.json
MTD_TIMING=1 python tools/termux/run.py tests/fixtures/short.wav --max-new 128 --format json --no-placement > .cache/validation/hybrid.json
MTD_TIMING=1 python tools/termux/run.py tests/fixtures/short.wav --encoder htp --max-new 128 --format json --no-placement > .cache/validation/encoder-htp.json
python tools/termux/run.py tests/fixtures/long.wav --max-new 384 --format json > .cache/validation/hybrid-long.json
MTD_TIMING=1 python tools/termux/run.py tests/fixtures/long.wav --flash-attn --max-new 384 --format json --no-placement > .cache/validation/flash-long.json
python tools/termux/run.py --probe
```

Run once with placement enabled before making an offload claim. Inspect
`status.json` and `memory.jsonl` for stops and foreground transitions.
Compare segment count, texts, labels and both timestamp endpoints.
