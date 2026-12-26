# Developer and operator documentation

| Task | Where to start |
| --- | --- |
| Test names, medication spellings, projection deltas and stereo steering | [Terminology trials](TERMINOLOGY_TRIALS.md) |
| Compare ASR models, formats and evaluation controls | [ASR survey and offline scoring](ASR_SURVEY.md) |
| Reproduce the CC0 phone pilot and two-channel simulation | [English ASR pilot](ASR_PILOT.md) |
| Check S25 stereo, motion sensors and Android permissions | [S25 sensor probes](S25_SENSORS.md) |
| Evaluate terminology hints, routing and model combinations | [Dictation experiments](DICTATION_EXPERIMENTS.md) |
| Choose quality and performance goals | [Project constitution](../CONSTITUTION.md) |
| Build standalone Android CPU and reproduce constrained runs | [CPU audit and commands](ANDROID_CPU_AUDIT.md#reproduction-and-controls) |
| Inspect sustained CPU and HTP temperatures and frequency limits | [S25 Ultra thermal replay](S25_THERMALS.md) |
| Install, transcribe and resume link batches | [Termux and Snapdragon guide](TERMUX_HTP.md) and the [main README](../README.md) |
| Find source and validation conventions | [Agent and contributor guide](../AGENTS.md) |
| Follow tensor placement, encoder fusion, decoder packing and cache ownership | [HTP backend implementation](HTP_BACKEND.md) |
| Find the latest performance experiments, device telemetry and Snapdragon references | [Performance experiments](PERFORMANCE.md) |
| Monitor hardware and collect HTP or FastRPC profiles | [Hexagon Observatory](OBSERVATORY.md) |
| Inspect Flash Attention and matrix profiles or build isolated kernel trials | [Hexagon kernels](HTP_KERNELS.md) |
| Review transcript parity, benchmark brackets and controls | [Device validation](HTP_VALIDATION.md) |
| Run and validate low-latency or ephemeral microphone transcription | [Live microphone guide](LIVE_MICROPHONE.md) and [second engineering pass](LIVE_OPTIMIZATION_PASS_2.md) |
| Convert or inspect checkpoints | [Model conversion](conversion.md) |

## Where to implement changes

- `src/whisper_encoder.cpp` and `src/audio_encoder.cpp` handle encoder
  shapes, tiling and audio embedding generation.
- `src/qwen3_decoder.cpp`, `src/model_loader.cpp` and `src/backend.cpp`
  handle decoding, weight residency and graph dispatch.
- `tools/termux/run.py` and `tools/termux/telemetry.py` record execution
  conditions. `tools/termux/transcribe_links.py` runs resumable link batches.
- `docs/superpowers/` contains the original port design and implementation
  plans. Use the guides above for the current fork.
