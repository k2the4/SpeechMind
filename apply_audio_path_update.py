from pathlib import Path

# 1. Add a dedicated dual-path preprocessing function.
path = Path("utils/audio_utils.py")
source = path.read_text(encoding="utf-8")

anchor = '''def preprocess(path: str) -> np.ndarray:
    """Backward-compatible model input helper."""
    audio, _ = preprocess_with_quality(path)
    return audio
'''

replacement = '''def prepare_audio_paths(path: str):
    """
    Prepare independent ASR and voice-emotion waveforms.

    Quality is measured on the decoded original. Voice emotion receives the
    original normalized waveform. ASR receives a separate copy with its DC
    offset removed and peak normalization applied.
    """
    original = load_audio(path)
    quality = analyze_audio_quality(original, sample_rate=TARGET_SAMPLE_RATE)

    original = normalize_audio(original)

    # Remove only the constant waveform offset. Do not denoise, trim pauses,
    # compress dynamics, or alter the original voice-emotion input.
    asr_audio = original.copy()
    if asr_audio.size:
        asr_audio = asr_audio - np.float32(np.mean(asr_audio, dtype=np.float64))
    asr_audio = normalize_audio(asr_audio)

    return original, asr_audio, quality


def preprocess(path: str) -> np.ndarray:
    """Backward-compatible model input helper."""
    _, asr_audio, _ = prepare_audio_paths(path)
    return asr_audio
'''

if anchor not in source:
    raise SystemExit("STOP: Expected audio_utils.py section not found. No changes made.")

path.write_text(source.replace(anchor, replacement), encoding="utf-8")

# 2. Wire the ASR copy into pipeline preparation.
path = Path("pipeline.py")
source = path.read_text(encoding="utf-8")

old_import = "from utils.audio_utils import preprocess_with_quality"
new_import = "from utils.audio_utils import prepare_audio_paths"

if old_import not in source:
    raise SystemExit("STOP: Expected pipeline audio import not found.")

source = source.replace(old_import, new_import, 1)

old_prepare = '''        audio, quality = preprocess_with_quality(audio_path)
        timings["preprocessing"] = round(time.perf_counter() - started, 3)
        started = time.perf_counter()
        error = None
        if self.asr is None:
'''

new_prepare = '''        audio, asr_audio, quality = prepare_audio_paths(audio_path)
        timings["preprocessing"] = round(time.perf_counter() - started, 3)
        started = time.perf_counter()
        error = None
        if self.asr is None:
'''

if old_prepare not in source:
    raise SystemExit("STOP: Expected pipeline prepare section not found.")

source = source.replace(old_prepare, new_prepare, 1)

# ASR receives the enhanced copy; prepared["audio"] remains original for WavLM.
old_asr_call = '''                    result = self.asr.transcribe(audio, language_hint=language_hint,
                                                 context=asr_context)
                else:
                    result = self.asr.transcribe(audio, language_hint=language_hint)
'''

new_asr_call = '''                    result = self.asr.transcribe(asr_audio, language_hint=language_hint,
                                                 context=asr_context)
                else:
                    result = self.asr.transcribe(asr_audio, language_hint=language_hint)
'''

if old_asr_call not in source:
    raise SystemExit("STOP: Expected ASR invocation not found.")

source = source.replace(old_asr_call, new_asr_call, 1)

old_return = '''        return {"audio": audio, "audio_quality": quality, "asr_result": result,
                "asr_error": error, "timings_sec": timings}
'''

new_return = '''        return {"audio": audio, "asr_audio": asr_audio,
                "audio_quality": quality, "asr_result": result,
                "asr_error": error, "timings_sec": timings}
'''

if old_return not in source:
    raise SystemExit("STOP: Expected prepared-result return not found.")

source = source.replace(old_return, new_return, 1)
path.write_text(source, encoding="utf-8")

print("PASS: Separate ASR and voice-emotion audio paths implemented.")
print("ASR: DC-offset-corrected copy.")
print("Voice emotion: Original normalized waveform.")
print("Quality: Measured before waveform modification.")
