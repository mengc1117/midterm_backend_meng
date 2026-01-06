import edge_tts
import uuid
import os
from app.core.config import settings

class TTSEngine:
    async def generate(self, text: str, lang: str) -> str:
        if "zh" in lang or "Chinese" in lang:
            voice = "zh-CN-XiaoxiaoNeural"
        else:
            voice = "en-US-AnaNeural"
            
        filename = f"reply_{uuid.uuid4()}.mp3"
        path = os.path.join(settings.STATIC_DIR, filename)
        
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(path)
        
        return f"{settings.HOST_URL}/static/{filename}"

tts_engine = TTSEngine()