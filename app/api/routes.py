from fastapi import APIRouter, UploadFile, File, HTTPException
import shutil
import os
from app.core.config import settings
from app.services.audio_cleaner import cleaner
from app.services.asr_engine import asr_engine
from app.services.emotion_bert import emotion_engine
from app.services.llm_brain import brain
from app.services.tts_engine import tts_engine

router = APIRouter()

@router.post("/interact")
async def interact(file: UploadFile = File(...)):
    raw_path = os.path.join(settings.STATIC_DIR, f"raw_{file.filename}")
    with open(raw_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    try:
        clean_path = cleaner.process(raw_path)
        
        user_text, lang = asr_engine.transcribe(clean_path)
        print(f"User ({lang}): {user_text}")
        
        if not user_text:
            return {"error": "No speech detected"}
        
        bert_emotion = emotion_engine.analyze(user_text)
        
        decision_json = brain.process(user_text, lang, bert_emotion)
        
        audio_url = await tts_engine.generate(decision_json['reply_text'], lang)
     
        decision_json['audio_url'] = audio_url
        decision_json['user_text'] = user_text
        
        return decision_json

    except Exception as e:
        print(f"Pipeline Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))