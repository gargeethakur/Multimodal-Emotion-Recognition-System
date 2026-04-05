import os

BASE_DIR = "D:/emotion-detection-app"

FACE_MODEL_PATH = os.path.join(BASE_DIR, "ml_models/saved_models/face_emotion_model.pth")
TEXT_MODEL_PATH = os.path.join(BASE_DIR, "ml_models/saved_models/text_emotion_model.pth")

FACE_EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

TEXT_EMOTIONS = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval',
    'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
    'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
    'gratitude', 'grief', 'joy', 'love', 'nervousness',
    'optimism', 'pride', 'realization', 'relief', 'remorse',
    'sadness', 'surprise', 'neutral'
]

IMG_SIZE = 48
MAX_TEXT_LENGTH = 128