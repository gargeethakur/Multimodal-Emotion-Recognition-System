import sys
import importlib.util

# Load text model directly from file path to avoid conflicts
spec = importlib.util.spec_from_file_location(
    "text_model",
    "D:/emotion-detection-app/ml_models/text_model/model.py"
)
text_model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(text_model_module)
TextEmotionModel = text_model_module.TextEmotionModel

import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizer
from config import TEXT_MODEL_PATH, TEXT_EMOTIONS, MAX_TEXT_LENGTH

class TextSentimentService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.emotions = TEXT_EMOTIONS
        self.model = TextEmotionModel(num_classes=len(TEXT_EMOTIONS)).to(self.device)
        self.tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model_loaded = False
        self._load_model()

    def _load_model(self):
        try:
            checkpoint = torch.load(TEXT_MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model_loaded = True
            print("Text model loaded successfully")
        except Exception as e:
            print(f"Text model not loaded yet: {e}")

    def predict(self, text):
        if not self.model_loaded:
            self._load_model()

        encoding = self.tokenizer(
            text,
            max_length=MAX_TEXT_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
            probabilities = torch.sigmoid(outputs)[0]

        scores = {emotion: round(float(prob) * 100, 2)
                  for emotion, prob in zip(self.emotions, probabilities)}
        
        # Lower threshold for better detection
        threshold = 0.3
        detected_emotions = {k: v for k, v in scores.items() if v > threshold}
        if not detected_emotions:  # fallback if nothing detected
            detected_emotions = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3])

        # Get top 3 emotions
        top_emotions = sorted(detected_emotions.items(), key=lambda x: x[1], reverse=True)[:3]

        # Determine sentiment
        positive = ['joy', 'love', 'admiration', 'gratitude', 'optimism',
                    'amusement', 'excitement', 'pride', 'relief', 'approval']
        negative = ['anger', 'sadness', 'fear', 'disgust', 'grief',
                    'disappointment', 'remorse', 'nervousness', 'annoyance']

        top_emotion = top_emotions[0][0]
        if top_emotion in positive:
            sentiment = 'positive'
        elif top_emotion in negative:
            sentiment = 'negative'
        else:
            sentiment = 'neutral'

        return {
            'emotion': top_emotion,
            'sentiment': sentiment,
            'confidence': top_emotions[0][1],
            'top_emotions': dict(top_emotions),
            'scores': scores
        }