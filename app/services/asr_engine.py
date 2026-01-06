import whisper
import os

class ASREngine:
    def __init__(self):
        print("Loading Whisper Model (Base)...")
        self.model = whisper.load_model("base")

    def transcribe(self, audio_path: str):
        result = self.model.transcribe(audio_path, fp16=False)
        return result["text"].strip(), result["language"]

asr_engine = ASREngine()