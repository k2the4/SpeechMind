from utils.audio_utils import load_audio
from models.voice_emotion import VoiceEmotionRecognizer
import json

audio = load_audio(r"hinglish male 2.wav")
model = VoiceEmotionRecognizer()

try:
    result = model.predict(audio)
    print("\nVOICE EMOTION RESULT:")
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
finally:
    close = getattr(model, "close", None)
    if callable(close):
        close()