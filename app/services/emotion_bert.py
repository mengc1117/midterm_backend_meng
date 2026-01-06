from transformers import pipeline
import torch

class EmotionBERT:
    def __init__(self):
        print("Loading multilingual BERT sentiment model (XLM-RoBERTa)...")

        try:
            self.classifier = pipeline(
                "text-classification", 
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                top_k=1,
                use_fast=False  
            )
        except Exception as e:
            print(f"Model loading failed — falling back to default logic: {e}")
            self.classifier = None

    def analyze(self, text: str) -> str:

        if not self.classifier:
            return "neutral"

        safe_text = text[:512]
        try:
            result = self.classifier(safe_text)
            label = result[0][0]['label'] # output: 'positive', 'negative', 'neutral'
            score = result[0][0]['score']
            
            mapping = {
                "positive": "happy",
                "negative": "sad",
                "neutral": "neutral"
            }
            mapped_label = mapping.get(label, "neutral")
            
            print(f"[Local BERT] Detected: {label} -> {mapped_label} ({score:.2f})")
            return mapped_label
        except Exception as e:
            print(f"BERT Error: {e}")
            return "neutral"

emotion_engine = EmotionBERT()