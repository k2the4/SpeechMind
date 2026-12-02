# SpeechMind — Product and Architecture Specification

**Status:** Fixed product direction. Technical implementations may evolve without changing the objective.
**Canonical reference:** This document governs product scope, user experience, component responsibilities, and processing order.

## 1. Product objective

SpeechMind is a standalone multilingual **speech and emotion analysis** product. It analyzes both the words spoken and the original voice, with Hindi, English, Hinglish, and code-switching as core use cases. Customer-support conversation intelligence is an optional application layer, not the product's primary workflow.

The default product must:
1. Transcribe speech while preserving the original transcript.
2. Identify supported languages and code-switching, and disclose uncertainty.
3. Estimate emotion from the transcript and original voice as separate signals.
4. Compare the two branches, show disagreement, and abstain when evidence is insufficient.
5. Provide an English meaning separately where supported; translation never replaces the transcript.
6. Show confidence limits, unsupported languages, model details, and processing information at an appropriate level.
7. Export a reviewable result for the recording.

Users must be able to upload a recording or use the existing recorder, inspect audio details and processing status, review the transcript prominently, inspect language spans and each emotion branch, see a cautious combined interpretation, and export results. Support topics, case briefs, and follow-up suggestions remain optional and disabled by default. Automatic CRM updates, customer identity resolution, and autonomous case closure are out of scope.

SpeechMind distinguishes transcript evidence from model interpretation. Emotion outputs are estimates of linguistic or vocal cues, not definitive statements about a person's internal state. Vocal emotion is experimental and must not be presented as a psychological diagnosis, lie detector, or validated measure of spontaneous Indian speech unless supported by appropriate evaluation.

SpeechMind is not a medical, psychological, lie-detection, personality, or intent-diagnosis product.

## 2. Intended language scope

Core:
- English
- Hindi
- Hinglish (Hindi-English code-switching, including Romanized Hindi and mixed scripts)

Planned regional-language expansion is deliberately limited. Initial candidates are Bengali, Marathi, Tamil, Telugu, and Punjabi. A language must be evaluated before it is advertised as supported.

Language selection is not a required input. The system should detect language and language switching from audio. If detection is uncertain, it should preserve uncertainty rather than silently force a language.

## 3. User-facing experience

1. Upload an audio recording or record speech in the app.
2. Review audio details and processing status.
3. Review the original transcript, detected language, and language spans.
4. Inspect text-based and voice-based emotion signals separately.
5. Review branch agreement/disagreement and the combined interpretation only when available.
6. Expand model limitations, uncertainty, and technical diagnostics when needed.
7. Copy the transcript or export the structured analysis (JSON).
8. Optionally request a separate customer-support review; it is off by default.

The original transcript must never be overwritten by translation, transliteration, cleanup, or summarization. Preserve it as a first-class result, and keep English meaning and each emotion branch distinct. Support-review findings and recommendations belong to the optional application layer.

## 4. Target processing architecture

Audio input
-> Decode once; measure audio quality; prepare independent ASR and voice waveforms
-> Automatic ASR and language/code-switch identification
-> Immutable original transcript + language spans + ASR diagnostics
-> Separate English meaning generation where supported
-> Parallel text emotion, original-audio voice emotion, and translation
-> Reliability-aware comparison/fusion with uncertainty and abstention
-> Human-reviewable speech-analysis result + JSON export
-> (Optional) separate customer-support review using transcript evidence

The core speech-analysis path must remain useful if translation or either emotion branch is unavailable. Optional support findings must cite transcript evidence and remain separate from the core model outputs.

## 5. Component responsibilities

### 5.1 Audio input and preparation
- Accept common audio uploads and in-app recording.
- Decode to consistent mono, 16 kHz audio for model compatibility.
- Preserve meaningful pauses and low-volume speech where possible.
- Compute quality indicators such as clipping, silence, duration, and noise where feasible.
- Do not apply destructive trimming or denoising without validating its effect on emotion recognition.

### 5.2 ASR and language identification
- Recognize speech automatically without a required language selector.
- Support code-switching within one utterance, especially Hindi-English/Hinglish.
- Preserve English and Indian-language words as spoken.
- Prefer segment/span-level language identification over assigning one language to an entire recording.
- Retain timestamps, decoder metadata, and honest quality indicators.
- Never describe an uncalibrated heuristic as probability that a transcript is correct.
- Use language-appropriate specialist candidates behind one automatic interface: IndicConformer is the current Hindi baseline; Whisper remains an English candidate; Srota is the leading Hinglish candidate identified for validation. Do not treat a single primary-language guess as sufficient for code-switched speech.
- Do not require a language selector in the user interface.
- Benchmark candidates on held-out data before production routing; do not repeatedly re-run a completed benchmark without a new model or hypothesis.

### 5.3 Original transcript
- Preserve actual spoken content and natural language mixture.
- Make script rendering a recognition/presentation decision, not a forced language selection.
- Keep transcript, language spans, timestamps, and ASR diagnostics as structured data.

### 5.4 English meaning
- Produce a natural English rendering of the complete meaning, including code-mixed input.
- Do not merely copy an English-heavy transcript and call it translation.
- Preserve names, numbers, intent, tense, negation, and important nuance.
- If translation is unavailable or uncertain, disclose that and retain the original transcript.
- Evaluate meaning preservation separately from ASR word error.

### 5.5 Text/semantic analysis
- Analyze the original transcript, including code-mixed and Romanized Hindi.
- Estimate linguistic/semantic emotion from words and phrasing.
- Use a shared, documented emotion taxonomy across branches.
- Treat MuRIL and XLM-R as candidates to evaluate; fine-tune with suitable human-labelled code-mixed data.
- Do not run an English-only model on Hindi/Hinglish and present it as multilingual.

### 5.6 Vocal/acoustic analysis
- Analyze audio independently of the transcript.
- Estimate vocal emotional expression using prosody, pitch, energy, rhythm, voice quality, and learned speech representations.
- Keep vocal emotion separate from semantic emotion.
- Estimate arousal from validated acoustic evidence or a separately validated model, not simply from the emotion label.
- WavLM remains the current baseline; emotion2vec is a candidate for controlled comparison.
- CREMA-D/RAVDESS results are baseline evidence only; they do not establish performance on spontaneous Indian speech.

### 5.7 Reliability-aware fusion
- Combine text and voice distributions only when each branch is available and valid.
- Account for ASR quality when weighting text analysis, but do not treat heuristic ASR scores as calibrated probabilities.
- Validate or learn fusion weights using validation data rather than assuming fixed 60/40 weights are universally correct.
- Preserve and display branch-level outputs.
- Detect and explain disagreement (for example, positive wording with subdued or distressed vocal delivery).
- Allow uncertainty or insufficient evidence; do not force a confident single label.
- Never claim that the output reveals the speaker's true internal emotional state.

## 6. Emotion taxonomy and output

Current shared taxonomy:
- joy
- sadness
- anger
- fear
- surprise
- disgust
- neutral

The taxonomy changes only through an explicit product decision and corresponding dataset/model migration. Keep these concepts distinct:
- Semantic/text emotion: what the words communicate.
- Vocal emotion: how the voice sounds.
- Valence: positive/negative/neutral dimension, where validated.
- Arousal: activation/intensity dimension, where validated.
- Combined interpretation: cautious synthesis of available evidence.

A top classifier score is not automatically a probability of correctness. Calibrated confidence is shown only after calibration is measured on representative held-out data.

## 7. Evaluation requirements

- ASR: WER, CER, language-span/code-switch handling, per-language and per-condition breakdowns.
- Translation: human-rated meaning preservation, adequacy, and critical error checks.
- Text emotion: macro-F1, per-class precision/recall/F1, confusion matrix, language/script breakdown.
- Voice emotion: speaker-independent macro-F1, per-class metrics, recording-condition breakdown.
- Fusion: held-out macro-F1, calibration, branch disagreement analysis, and abstention/uncertainty quality.

Avoid data leakage by keeping speakers disjoint across train/validation/test wherever identities are available. Keep natural, human-recorded test data separate from synthetic augmentation. Do not claim real-world Hinglish performance based only on acted English corpora.

## 8. Hardware and deployment constraints

The current development machine is Windows with 16 GB RAM and an NVIDIA GT 730. Treat modern model inference/training as CPU-first unless a compatible runtime is demonstrated. Large ASR/translation models may require hosted endpoints or remote GPU for benchmarking. Any hosted audio service requires explicit privacy, cost, retention, and consent review before adoption.

Training and evaluation must be reproducible through documented scripts and Windows batch launchers. Dataset downloads must be separate from training, include source/license/access notes, verify files, and never silently download huge datasets during application startup.

## 9. Current implementation status (baseline, not product contract)

The repository currently contains:
- Librosa-based audio decoding/resampling/normalization.
- Whisper Small language detection and transcription, with IndicConformer routing for a detected Indic language.
- IndicTrans2 distilled translation for supported Indic-language transcripts, isolated in a Linux/WSL worker on Windows.
- MuRIL text-emotion loading only when a fine-tuned checkpoint exists; an English-only fallback exists.
- WavLM Base Plus frozen embeddings and an SVM voice-emotion classifier trained on CREMA-D + RAVDESS.
- Rule-based late fusion with fixed heuristic weights.
- Streamlit upload/record interface.

These are implementation details that may change. They do not override the product objective. The language selector is not part of the intended product experience and must not return as a required step.

## 10. Development principles

1. Preserve the product objective and user journey.
2. Prefer evidence and controlled benchmarks over model popularity or assumptions.
3. Do not replace a working model until the replacement has been evaluated on comparable data.
4. Keep original transcript, English meaning, text analysis, voice analysis, and combined interpretation as distinct outputs.
5. Be transparent about unsupported languages, limitations, uncertainty, and external service use.
6. Keep training, data preparation, inference, and UI concerns modular.
7. Do not claim local execution, training, or testing unless it was actually performed.
8. Explain product-level changes before implementing them; routine engineering improvements can proceed within this specification.


## 11. Translation runtime on Windows

Windows SpeechMind keeps ASR and emotion inference in its existing environments.
IndicTrans2 runs in a separate WSL Linux virtual environment because the
IndicTransToolkit maintainers state that their package is not built or tested for
native Windows. The Windows application connects to a persistent JSONL worker;
the original transcript remains immutable and English meaning is a separate
result. Translation runs concurrently with semantic and vocal analysis after
ASR, so model loading/inference overlaps the other branches. See
`docs/TRANSLATION_WSL_SETUP.md`.


## Stage 1 implementation guardrail

The existing SpeechMind speech pipeline is retained as the foundation: ASR routing, original transcript, language/code-switch detection, IndicTrans2 English meaning, MuRIL text emotion, WavLM voice emotion, fusion, audio diagnostics, and timing metadata remain available. The support case extractor is an additive downstream layer. Fast case intake is opt-in at the pipeline API and is selectable in the UI; the default pipeline API continues to run all existing branches unless callers explicitly disable translation or emotion inference. The Srota/Hinglish routing and model checkpoints must not be changed as part of case-dashboard work without regression tests against the existing recordings.
