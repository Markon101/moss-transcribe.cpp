# Specialist dictation and model experiments

2026-12-25. Research notes for Astra Voice. No production change. Preserve
original audio and verbatim hypotheses under the user's retention settings.
Do not persist ephemeral dictation for later training.

## What was tested

The [S25 stereo trial](S25_SENSORS.md) used the local [AISpeech 1206 Q8
conversion](ASR_PILOT.md), strict CPU in the sibling transcribe.cpp CLI,
four threads, English, context 512. Two repetitions of a cued phrase
contained four targets, metformin, amoxicillin, Hexagon and double data
rate. Each raw channel, the unaligned mean and the time-aligned mean all
recovered the four targets on both repetitions without hints. A later
utterance was excluded from the phrase comparison. No real patient records
were used. Two repetitions by one person do not validate drug dictation.

The sibling Qwen3-ASR backend advertises vocabulary and context prompt
support in src/arch/qwen3_asr/capabilities.cpp. Both share a system message.
The CLI already accepts --vocabulary. This says nothing about whether the
released app forwards that option. Using the unaligned means for the two
repetitions, the noisy public [array probe](ASR_PILOT.md) and zeros gave

| Condition | Both cued phrases | Public -5 dB input, 38504667 | Three seconds of zeros |
| --- | --- | --- | --- |
| No vocabulary | All targets | “refresh clock” | Empty |
| Matching vocabulary | All targets | “request bus” (correct) | All five hints |
| Misleading vocabulary | All targets | “refresh clock” | All five misleading hints |

**Prompted words appeared without acoustic evidence.** The WAV had 48000
mono frames, 96000 PCM bytes all zero. Three fresh, single-file processes
reproduced the silence results, excluding carryover from earlier clips.
The public clip's incorrect unprompted result informed the decoy list,
so this is exploratory. No hint benefit was measurable on the easy live
repetitions. The failure is specific to this deployment and recipe.
The model was never asked to prescribe or infer a treatment.

Reproduce the independent negative control after the pilot setup, with
Termux foreground and memory headroom. Each command invocation below starts
one CPU process. Results stay local.

```sh
d="$PWD/.cache/asr"
printf '%s\n' "$d/pilot/control-silence.wav" > "$d/zero.list"
for terms in '' 'metformin,amoxicillin,Hexagon,double data rate,request bus' 'metoprolol,ampicillin,octagon,single data rate,refresh clock'; do
  set --
  if test -n "$terms"; then set -- --vocabulary "$terms"; fi
  ../../transcribe.cpp/build/bin/transcribe-cli -m "$d/aispeech.gguf" --backend cpu --threads 4 --n-ctx 512 -l en --batch "$d/zero.list" --batch-jsonl "$@"
done
```

## Ideas in order of testing cost

1. **Field-specific suggestions.** Keep a verbatim first pass. Retrieve
   a few candidate spellings from the active field's local vocabulary using
   phonetic similarity and character distance. Include a no-match option.
   Show a difference with the original and a short replay on request.
   Require explicit confirmation for medication names, strengths, units,
   decimals, negations and identifiers. Never silently fill a missing field.
   A local technical glossary can preserve casing, punctuation and acronyms.
   For US drug names evaluate the [NLM RxNorm Current Prescribable Content
   subset](https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html),
   which NLM lists separately from the licensed full release. Record version,
   provenance and terms separately from CC0 speech. Do not infer medication
   identity from a similar spelling alone.
2. **Acoustically supported rescoring.** Reject digital silence before
   decoding. Compare quiet speech, background-only and room-tone negatives
   to avoid throwing away whispers. Generate a hinted candidate only for
   a contested span with evidence of speech. Compare candidate against the
   original and a blank using an independently calibrated acoustic scorer.
   Mask or mute the span as a control. Downrank suggestions that survive
   removal of the supporting audio. Two decoders agreeing can still be wrong.
3. **Route difficult spans.** Use the current low-latency MOSS path for
   boundaries and a first pass. Send a short overlapping window to a
   specialist only for uncertain words or a requested field. Align by time
   and words while retaining the original speaker labels. Keep model loads
   sequential on the phone and record fallback, memory and retries. Compare
   against always using one model, including missed routing opportunities
   and added latency. Do not compare raw confidence scores across models.
4. **Combine compatible weights offline.** AISpeech descends from Musci,
   which descends from Qwen3-ASR-1.7B-hf. Pin the exact ancestry, tokenizer,
   positional encoding, frontend and parameter correspondence. Start with
   full-precision parent and child, evaluate the endpoints, then interpolate
   a small fraction of the fine-tuning delta. Separately test encoder,
   projector and decoder groups. Keep tied input/output embeddings coherent.
   Quantize only after merging and compare Q8 and Q4 to the same unmerged
   controls. Check for regression in general speech, languages, silence
   and unprompted terms. Matching tensor sizes alone do not establish
   functional compatibility.
5. **Cross-family experiments.** MOSS and Qwen3-ASR differ in encoder,
   audio adapter, hidden width, token timing and output task. Start with
   transcript-level routing. A learned projection or distillation into a
   small specialist is a later training experiment. Test fixed alignment,
   timestamp and speaker controls before replacing a decoder. Never splice
   incompatible GGUF bytes or change a production checkpoint in place.

## Evaluation before enabling a feature

Partition by speaker, session and unseen term family. Keep distinct test
lists for newly encountered words and for new speakers saying known words.
Include look-alike and sound-alike names, abbreviations, false starts,
corrections, similar numbers, unit changes, accents, unrelated conversation
and silence. Use consented or appropriately licensed speech and fictional
entries. Freeze references before tuning. Never leak the answer by assembling
a list from the evaluation transcript except as an explicitly labeled
oracle control. Compare absent, relevant, decoy and shuffled vocabularies.

Report exact field match, incorrect substitutions, unsupported insertions,
term precision and recall, missed speech, review burden, latency and energy
where measured. Count overwriting a correct first pass separately.
A reduction in WER can hide a critical single-field mistake. Require
human review for high-consequence entries. Abstention and replay are valid
outcomes.
