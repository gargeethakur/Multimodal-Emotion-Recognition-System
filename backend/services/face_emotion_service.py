import sys
sys.path.insert(0, "D:/emotion-detection-app/ml_models/face_model")
sys.path.insert(0, "D:/emotion-detection-app")

import torch
import torch.nn.functional as F
import numpy as np
import base64
import cv2
from model import EmotionCNN
from config import FACE_MODEL_PATH, FACE_EMOTIONS, IMG_SIZE

class FaceEmotionService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = EmotionCNN(num_classes=len(FACE_EMOTIONS)).to(self.device)
        self.emotions = FACE_EMOTIONS
        self.model_loaded = False
        self._load_model()

    def _load_model(self):
        try:
            checkpoint = torch.load(FACE_MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model_loaded = True
            print("Face model loaded successfully")
        except Exception as e:
            print(f"Face model not loaded yet: {e}")

    def preprocess_image(self, base64_image):
        # Decode base64 image
        if ',' in base64_image:
            base64_image = base64_image.split(',')[1]
        img_bytes = base64.b64decode(base64_image)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)

        # Detect face using OpenCV
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        faces = face_cascade.detectMultiScale(img, 1.3, 5)

        if len(faces) > 0:
            x, y, w, h = faces[0]
            img = img[y:y+h, x:x+w]

        # Resize and normalize
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img_tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0).to(self.device)
        return img_tensor

    def predict(self, base64_image):
        if not self.model_loaded:
            self._load_model()

        img_tensor = self.preprocess_image(base64_image)

        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]

        scores = {emotion: round(float(prob) * 100, 2)
                  for emotion, prob in zip(self.emotions, probabilities)}

        top_emotion = max(scores, key=scores.get)
        confidence = scores[top_emotion]

        return {
            'emotion': top_emotion,
            'confidence': confidence,
            'scores': scores
        }