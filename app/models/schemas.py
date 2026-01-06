from pydantic import BaseModel, Field
from typing import Optional

class RobotResponse(BaseModel):
    user_text: str = Field(description="Recognized user speech")
    reply_text: str = Field(description="Text to be spoken by robot")
    
    action: str = Field(description="Physical action: none, nod, shake, lean_forward, dance")
    
    emotion_code: str = Field(description="Screen expression: neutral, happy, sad, listening, surprise")
    
    audio_url: str = Field(description="URL for ESP32 to download MP3")
    
    cbt_stage: str = Field(description="Current therapy stage", default="general")