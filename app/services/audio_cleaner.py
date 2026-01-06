import os
import numpy as np
import noisereduce as nr
from scipy.io import wavfile
import uuid
from app.core.config import settings

class AudioCleaner:
    def __init__(self):
        os.makedirs(settings.STATIC_DIR, exist_ok=True)

    def process(self, input_path: str) -> str:
       
        try:
            rate, data = wavfile.read(input_path)
            
            if len(data.shape) > 1:
                data = data.mean(axis=1)

            cleaned_data = nr.reduce_noise(y=data, sr=rate, prop_decrease=0.8)

            max_val = np.max(np.abs(cleaned_data))
            if max_val > 0:
                cleaned_data = cleaned_data / max_val

            filename = f"clean_{uuid.uuid4()}.wav"
            output_path = os.path.join(settings.STATIC_DIR, filename)
            wavfile.write(output_path, rate, cleaned_data.astype(np.float32))
            
            return output_path
        except Exception as e:
            print(f"Audio Processing Failed: {e}")
            return input_path 

cleaner = AudioCleaner()