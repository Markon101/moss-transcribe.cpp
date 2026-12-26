# Terminology and stereo trials, 2026-12-25

Astra Voice r4 remains unchanged on the [Android fork](https://github.com/Markon101/android_transcribe_app/commit/0eb7783d68f02040898bf0134822e58ff7495b6a).
This research uses separate CLIs on the S25, without measuring app behavior.
Keep manual review for any consequential field. No automatic medication
replacement or vocabulary injection. See [silence controls](DICTATION_EXPERIMENTS.md).

## Frozen challenges

* **Names** uses 14 speakers in the [Common Voice English development
  partition](ASR_PILOT.md), including 12 literal targets, two unrelated
  sentences and a separate three-second silence control. Human read speech,
  CC0 per the Trelis card. Chosen by prompt before decoding. None of the
  100 held-out speaker IDs were used. The references are written prompts.
* **Drugs** uses the [Trelis Medical Terms 2025](https://huggingface.co/datasets/Trelis/medical-terms-2025/tree/f9e8754350d54ad9c7ad037a2c61328bba3b0ce2)
  synthetic Kokoro audio, MIT per its card. Take every fourth drug row in
  difficulty order starting at index zero, then run the remaining 34 as a
  separate replication. The dataset was preselected for ASR difficulty.
  The Parquet field is term. Each row counts one target, including compounds.
  Names and phrases in this corpus are arbitrary test strings, not medical
  guidance. Synthetic pronunciation, prompt normalization and training overlap
  remain potential confounders.

Use the [pilot controls](ASR_PILOT.md) for source files, binary identities,
runtime and CLI flags. Four threads, English hint on Qwen family, no domain
hints. MOSS uses the same HTP request as the pilot with packed projections.
The runner checks backend logs, samples foreground and memory and fails on
loss of foreground. These are accuracy trials. Background maintenance and
fixed execution order preclude speed comparisons. Exact hit means the
reference term occurs in the transcript with word boundaries, ignoring
case. WER is separately normalized. Silence is excluded from word totals.

## Weight delta

The [Musci checkpoint](https://huggingface.co/Musci-research/Musci-ASR-qwen-1019)
is the stated parent of [AISpeech 1206](https://huggingface.co/AISpeech/aispeech-ASR-1206-hf).
Musci uses thinker.* names, AISpeech uses model.*. Renaming, including
the multimodal projector, gave 707 unique name, shape and BF16 matches.
Both tokenizer files have SHA-256 bd2a97b55c8f7f9c328c73ee9b9178771037e9f566dfca8e238a063d41cbac92.
The published Musci revision may differ from the exact training starting point.

Only proj1 and proj2 weights and biases change, 3,148,800 values total.
L2 difference relative to Musci for the matrices was 8.71% and 14.19%.
Read the original BF16 values, interpolate in FP32, then use the same
Q8_0 encoder as for the AISpeech GGUF, keeping biases F32. Re-encoding
the AISpeech endpoint must reproduce all four original tensor payloads
byte for byte. The parent variant still uses the AISpeech encoder and
language model. These are local experiments, with inherited deployment
metadata and a distinct temporary model name.

| Deployment | Human target hits /12 | Human word errors /135 | Synthetic target hits /12 | Synthetic word errors /192 |
| --- | ---: | ---: | ---: | ---: |
| MOSS Q4_0 HTP | 3 | 19 | 1 | 32 |
| AISpeech Q8_0 CPU | 7 | 7 | 1 | 27 |
| Halfway toward Musci | 7 | 7 | 1 | 26 |
| Musci projector on AISpeech | 7 | 7 | 1 | 28 |

The halfway model returned identical strings to AISpeech on every human
clip and silence. Three synthetic strings changed. The one fewer word
error did not improve the exact target count. The full Musci projector
changed one human string with equal word errors, changed nine synthetic strings and increased synthetic word errors by one. No evidence
to replace either base model with this modification. The Qwen family
correctly spelled a different single drug target from MOSS on the 12 rows.

## Glossary spelling review

The offline scorer proposes at most one span per sentence, only if it
finds no exact glossary entry. It compares normalized character strings
across spans of up to six words. Require six characters in the glossary
entry, similarity at least 0.72 (one minus Levenshtein distance divided
by the longer length) and a lead of at least 0.10 over the next entry.
These thresholds are experimental. The similarity is not a confidence
probability. No hypothesis is edited.

The 46-name list contains all targets, an optimistic closed-list condition.
The 247-name list adds five closest non-targets per term by character bigram
overlap, deduplicated. Both lists were assembled from the test vocabulary,
so these results **cannot** establish open-world accuracy. The replication
used the same method without adjusting cutoffs. For each row also test
with its target omitted. The negative set is the 14 unrelated human
recordings plus digital silence.

| MOSS Q4 condition | Already exact | Correct suggestion | Wrong suggestion | Abstain on miss | Suggestions when target omitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 12, 46 names | 1 | 8 | 0 | 3 | 0 |
| Next 34, 46 names | 2 | 25 | 0 | 7 | 1 |
| First 12, 247 names | 1 | 6 | 0 | 5 | 0 |
| Next 34, 247 names | 2 | 22 | 0 | 10 | 2 |
| First 12, 10056 names | 1 | 5 | 1 | 5 | 1 |

Across 46 rows, 3 exact and 33 additional possible reviews with the
small list. 95 normalized word errors out of 738. The first two lists
suggested nothing on the 15 unrelated inputs. With a target withheld,
a near spelling of sevabertinib incorrectly suggested sunvozertinib.
The full list includes 10056 distinct case-folded active English
RXNORM IN and BN names from [NLM Current Prescribable Content](https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html)
dated 2026-12-07. Only 10 of the first 12 targets occur verbatim in
that list. It matched “standard” to “stangard” and triggered on 3/15
unrelated MOSS controls. False suggestions remain possible even when
the intended name exists in the dictionary.

On the first 12, AISpeech had one exact hit and 5, 4 and 0 additional
correct suggestions respectively with those lists. An exploratory
12-name glossary built from the human reference targets suggested 4
additional correct names for MOSS and 3 for AISpeech. A field-specific
user glossary with a visible original, candidate and dismiss option
is a better next test than a universal replacement rule.

## Speech with no parsed segments

One synthetic input (difficulty rank 9, 6.368 s) yielded an empty segment
array in the MOSS Q4 condition. The empty output counts against all scores.
Both Q4 and Q8 produced words between valid timestamps in raw CLI text but
omitted the [S01] field. The strict parser requires a speaker token and
drops the entire segment. A fresh repeat confirmed the empty array. With
400 ms of zeros added at each end, both generated the label and a readable
segment. Neither spelled the medication correctly. Padding changes the
decoder input, including timestamps, and is not a general fix.

Separately invoked astra_run_v2 from CPU and HTP libraries extracted from
the verified r4 APK, under Termux, four threads, Q4, normalized 16 kHz
PCM and plain-text offset −1. Both returned null for the unpadded clip,
text after padding and null for digital silence. HTP reported 20054 ops
for the original and 21178 for the padded version. CPU reported zero HTP
ops. Early harness attempts failed to stage all libraries and load the
vendor driver. The verified run used the APK libraries plus v79.bin named
libggml-htp-v79.so, the plugin directory before system and vendor libraries,
Termux libraries last and LD_PRELOAD unset. No installed keyboard session
or claim of identical VAD trimming. The speech input is synthetic.

An opt-in C++ helper recovers **one** untagged, fully time-bounded
utterance with a blank speaker. It rejects malformed or multiple segments,
nonfinite audio duration, empty text and invalid boundaries. It recovered
both raw unpadded lines offline. It does not certify the words or make
the estimated speaker identity known. The r4 app, upstream
strict parser, original run logs and accuracy scores are unchanged.

```sh
python scripts/moss_dropout_probe.py .cache/asr/raw-retry
clang++ -std=c++17 -Isrc -Itools/termux tests/test_untagged_replay.cpp src/transcript_parser.cpp -o .cache/asr/test-untagged
.cache/asr/test-untagged .cache/asr/raw-retry/moss*-0.out
```

## Stereo steering

A separate NumPy experiment estimates delay from phase-normalized cross
spectra, smoothing over 20 ms blocks and optionally freezing changes when
level drops below twice an estimated noise power. This differs from r4's
first-difference correlation. A known fixed processing delay is compensated
in the offline evaluation. Only synthetic target errors can be measured.
For the six public pilot recordings with independent Gaussian noise at
−5 dB SNR, try both signs of four samples and a zero-delay control at 16 kHz.
These floating-point simulations precede clipping or quantization.

| Delay | Average dB | Estimated dB | Gated dB | Known delay dB |
| --- | ---: | ---: | ---: | ---: |
| +4 | −2.505 | −2.086 | −2.065 | −1.994 |
| −4 | −2.509 | −2.101 | −2.100 | −1.983 |
| 0 | −1.994 | −2.096 | −2.044 | −1.994 |

Values are mean per-utterance signal-to-error ratio. On repeated speech
with one direction reversal, the gate reduced average delay changes from
36.3 to 5.0 per recording. Mean advantage over plain averaging fell from
0.404 to 0.347 dB. One gated case regressed. On the earlier private S25
replay, changes fell from 18 to 15 and 36 to 19 in two eight-second
windows. Positive here means the second channel arrives later, the
opposite convention to the old channel analyzer. The first window still
showed conflicting directions. Zero-delay degradation, dependence on
initial noise and lack of listening or word-error evidence argue against
shipping this estimator yet.

## Reproduce

Run from fork/ after [pilot setup](ASR_PILOT.md). Hyparquet, FFmpeg,
NumPy, the existing MOSS runtime and the sibling transcribe.cpp CLI are
required. Use fresh run folders. The model runs below are explicit
foreground-only operations, separate from data preparation.

```sh
d="$PWD/.cache/asr"
mkdir -p .cache/delta .cache/rx
curl -fsSL https://huggingface.co/datasets/Trelis/medical-terms-2025/resolve/f9e8754350d54ad9c7ad037a2c61328bba3b0ce2/data/test-00000-of-00001.parquet -o "$d/medical.parquet"
node scripts/prepare_cv.mjs "$d" names
node scripts/prepare_drugs.mjs "$d" drugs
node scripts/prepare_drugs.mjs "$d" replicate
curl -fsSL https://download.nlm.nih.gov/rxnorm/RxNorm_full_prescribe_12072026.zip -o .cache/rx/source.zip
python scripts/glossary_distractors.py
url=https://huggingface.co/Musci-research/Musci-ASR-qwen-1019/resolve/c376e9c4faa9e01a6b54752080448f617847ffe1/model-00000-of-00001.safetensors
curl -fsSL --range 0-199999 --max-filesize 200000 "$url" -o .cache/delta/musci.header
curl -fsSL --range 628744056-635041655 --max-filesize 6297600 "$url" -o .cache/delta/projector.bf16
python scripts/projector_delta.py half
python scripts/stereo_replay.py
python scripts/stereo_replay.py --moving --gated
python tests/python/test_experiments.py
```

Each temporary variant takes 2.19 GB. Prepare one at a time. The delta
tool refuses to overwrite an existing variant. Use a different output
folder when repeating a run.

```sh
python scripts/run_asr_pilot.py moss4 "$d/names-m4" --suite names
python scripts/run_asr_pilot.py moss4 "$d/drugs-m4" --suite drugs
python scripts/run_asr_pilot.py moss4 "$d/replicate-m4" --suite replicate
python scripts/run_asr_pilot.py aispeech "$d/names-ai" --suite names
python scripts/run_asr_pilot.py aispeech "$d/drugs-ai" --suite drugs
variant=half  # repeat separately with parent
python scripts/projector_delta.py "$variant" --write
python scripts/run_asr_pilot.py "$variant" "$d/names-$variant" --suite names
python scripts/run_asr_pilot.py "$variant" "$d/drugs-$variant" --suite drugs
python scripts/glossary_probe.py "$d/replicate/manifest.jsonl" "$d/replicate-m4/results.jsonl" "$d/drugs/glossary.json" --negative-results "$d/names-m4/results.jsonl"
```

For other lists replace the glossary path with .cache/rx/expanded.json
or .cache/rx/full.json. Keep reference-based suggestion tests separate
from acoustic inference. Full-list retrieval is an offline diagnostic.
No acoustic model sees the list. All transcripts and checkpoints stay
in ignored storage. Hashes of the temporary variants on this device

* half `287c8a6bf4124ca62a6170a141c8febec75ea4744ea52c678fbccfeb96f00bbf`
* parent `b1a29df419f6bd58c75bb33ff4ba41426e1468401db93d813fc4896af6d27136`

## Integration boundary for Astra Voice r5

The Android plugins use the optional entry point in
[src/recover_untagged.hpp](../src/recover_untagged.hpp). Existing CLI,
C API and streaming parser defaults stay strict. The caller first runs
the reference parser. Only a completely empty result permits the single
untagged recovery. Untagged output has an empty speaker string. Do not use
a fabricated S01 or add the leading and trailing padding to file timestamps.

From a standalone build with MT_BUILD_TESTS enabled

```sh
cmake --build build --target test_transcript_parser test_untagged_replay -j2
ctest --test-dir build -R 'test_(transcript_parser|untagged_replay)' --output-on-failure
python -m unittest discover -s tests/python -p 'test_*.py'
```

Eight non-model CTest cases and 25 Python cases passed on the research
checkout with the local pilot fixtures. No upstream Python tensor fixtures
were required for those eight tests. The [Android fork](https://github.com/Markon101/android_transcribe_app)
keeps its own opt-in glossary UI, retry policy and device validation notes.
Its production matcher has additional ambiguity, punctuation and span
constraints. Do not present the Python retrieval numbers as app results.
