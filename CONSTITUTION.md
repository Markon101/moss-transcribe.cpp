# MOSS Transcribe project constitution

## Mission

Make local transcription with timestamps and speaker labels as fast and
reliable as the hardware allows. Preserve the reference model's behavior and
make useful optimizations easy to transfer across devices, backends and projects.

## Correctness and quality

- Prefer byte-identical transcripts on the same inputs. Compare token IDs or
  raw decoder output when available, plus text, segment boundaries and
  speaker labels in the delivered transcript.
- Keep numerical policy changes, including precision and reduction changes,
  selectable until their effects are measured. Report timestamp shifts and
  speaker changes alongside text parity. Add multilingual, multi-speaker,
  noisy and long-form fixtures before generalizing a quality result.
- Preserve a runnable reference path. Keep partial output and failure evidence
  attributable to the input, build, model, backend and profile.

## Performance and portability

- Start with measured stage costs. Prioritize improvements that remove work,
  copies or allocations across backends. Keep SoC tuning behind explicit,
  capability-checked controls. Record the chipset and runtime used for claims.
- Compare cold and cached execution separately. Report wall time, real-time
  factor, memory, placement and device state. Keep instrumented device
  counters distinct from trace-disabled timing.
- Use available RAM when the gain warrants it. Report host footprint and
  DSP mapping budgets separately. Use measured allocation and pressure
  evidence to tune budgets on each device.
- Observe charging, temperature, clocks and scheduling during testing.
  Measure Android foreground and background behavior where possible.
  Record the operating conditions as observed, with no imposed cooldowns.

## Development and promotion

- Start with the [documentation index](docs/README.md). Keep the README and
  agent guide linked to the current implementation, controls and validation.
- Keep experiments discoverable and reversible. Promote a profile when its
  output, performance and stability meet the goal on representative inputs.
  Retire experiments that add complexity without a useful result and retain
  their evidence. Device-specific defaults require device-specific evidence.
- Preserve attribution and portability. Keep inputs, transcripts,
  checkpoints, runtime binaries and device run records local unless their
  publication is explicitly intended.
