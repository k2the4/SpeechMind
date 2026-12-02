from models.srota_provider import SrotaASRProvider
from utils.audio_utils import load_audio

audio = load_audio(r"hinglish male 2.wav")

provider = SrotaASRProvider(
    model_name=SrotaASRProvider.CONVERSATIONAL_MODEL_NAME
)

try:
    result = provider.transcribe_audio(audio, sample_rate=16000)
    print("MODEL:", result.get("asr_model"))
    print("CHUNKS:", result.get("chunk_count"))
    print("TRANSCRIPT:\n", result.get("transcript"))
finally:
    provider.close()