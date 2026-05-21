# EmotionAI 🎭

**Multimodal Emotion Detection System**

A full-stack ML web app that detects human emotions through **live webcam facial analysis** and **natural language text input**, powered by a custom CNN and fine-tuned DistilBERT.

---

## Features

- 📷 **Face Emotion Detection** — real-time webcam capture → CNN inference → 7 emotions
- 💬 **Text Sentiment Analysis** — type any sentence → DistilBERT → 28 emotion classes
- 🌐 **React frontend** with live camera feed, bar charts, and sentiment badges
- ⚡ **Flask REST API** backend serving both models

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Training | Python + PyTorch |
| Backend API | Python + Flask |
| Frontend UI | React + Vite |
| Face Detection | OpenCV (Haar Cascade) |
| Text Tokenization | HuggingFace Transformers (DistilBERT) |

---

## Models

### Face Emotion CNN
- **Dataset:** FER-2013 (35,887 images, 48×48 grayscale)
- **Classes (7):** angry, disgust, fear, happy, neutral, sad, surprise
- **Architecture:** 3× Conv blocks (Conv2d → BatchNorm → ReLU → MaxPool → Dropout) + 2 FC layers
- **Accuracy:** 65% on FER-2013 test set
- **Training:** 50 epochs, Adam optimizer, CrossEntropyLoss, ReduceLROnPlateau

### Text Emotion DistilBERT
- **Dataset:** GoEmotions by Google (58,000 Reddit comments)
- **Classes (28):** admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral
- **Architecture:** Pretrained DistilBERT (66M params) + custom 3-layer classifier head
- **Accuracy:** 42.78% subset accuracy (multi-label, 28 classes)
- **Training:** 10 epochs, AdamW, BCEWithLogitsLoss, best model at epoch 7

---

## Project Structure

```
emotion-detection-app/
├── backend/
│   ├── app.py                      # Flask entry point (port 5000)
│   ├── config.py                   # Paths, labels, constants
│   ├── routes/
│   │   ├── face_routes.py          # POST /api/face/predict
│   │   └── text_routes.py          # POST /api/text/predict
│   └── services/
│       ├── face_emotion_service.py # CNN inference + face preprocessing
│       └── text_sentiment_service.py # DistilBERT inference
│
├── ml_models/
│   ├── datasets/
│   │   ├── raw/fer2013/            # FER-2013 images (from Kaggle)
│   │   ├── processed/text/         # GoEmotions CSVs
│   │   └── download_text_data.py   # Downloads GoEmotions from HuggingFace
│   ├── face_model/
│   │   ├── model.py                # EmotionCNN architecture
│   │   ├── data_loader.py          # Augmentation + DataLoaders
│   │   ├── train.py                # Training script
│   │   └── evaluate.py             # Evaluation + classification report
│   ├── text_model/
│   │   ├── model.py                # TextEmotionModel (DistilBERT + head)
│   │   ├── tokenizer_utils.py      # GoEmotionsDataset + DataLoaders
│   │   ├── train.py                # Training script
│   │   └── evaluate.py             # Evaluation script
│   └── saved_models/
│       ├── face_emotion_model.pth  # Trained CNN weights
│       └── text_emotion_model.pth  # Trained DistilBERT weights
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # Root component, tab switcher
│   │   ├── main.jsx                # React entry point
│   │   ├── api/emotionApi.js       # axios calls to Flask
│   │   ├── components/
│   │   │   ├── FaceAnalysis.jsx    # Webcam capture + face API
│   │   │   ├── TextAnalysis.jsx    # Text input + text API
│   │   │   └── EmotionResult.jsx   # Emotion bars + sentiment badge
│   │   └── styles/globals.css      # Dark theme styles
│   └── package.json
│
└── emotion_env/                    # Python virtual environment
```

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- Node.js 18+
- A CUDA-capable GPU (optional, CPU works too)

### 1. Clone & create virtual environment

```bash
git clone https://github.com/your-username/emotion-detection-app.git
cd emotion-detection-app

python -m venv emotion_env
# Windows
emotion_env\Scripts\Activate.ps1
# macOS/Linux
source emotion_env/bin/activate
```

### 2. Install Python dependencies

```bash
pip install torch torchvision transformers datasets tokenizers
pip install opencv-python albumentations Pillow
pip install numpy pandas scikit-learn matplotlib seaborn tqdm
pip install flask flask-cors python-dotenv gunicorn
```

### 3. Install frontend dependencies

```bash
cd frontend
npm install
```

---

## Download Datasets

### FER-2013 (Face)
Download from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and place in:
```
ml_models/datasets/raw/fer2013/
    train/
        angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
    test/
        angry/ disgust/ fear/ happy/ neutral/ sad/ surprise/
```

### GoEmotions (Text)
```bash
cd ml_models/datasets
python download_text_data.py
```

---

## Training the Models

### Face CNN
```bash
cd ml_models/face_model
python train.py
# Saves best model to: ml_models/saved_models/face_emotion_model.pth
```

### Text DistilBERT
```bash
cd ml_models/text_model
python train.py
# Saves best model to: ml_models/saved_models/text_emotion_model.pth
```

### Evaluate
```bash
python ml_models/face_model/evaluate.py
python ml_models/text_model/evaluate.py
```

---

## Running the App

### Start the backend (Flask)
```bash
cd backend
python app.py
# Running at: http://127.0.0.1:5000
```

### Start the frontend (React)
```bash
cd frontend
npm run dev
# Running at: http://localhost:5173
```

Open **http://localhost:5173** in your browser.

---

## API Endpoints

| Method | Endpoint | Input | Output |
|---|---|---|---|
| POST | `/api/face/predict` | `{ "image": "<base64 JPEG>" }` | `{ "emotion": "happy", "scores": {...} }` |
| POST | `/api/text/predict` | `{ "text": "I feel great!" }` | `{ "emotions": [...], "sentiment": "positive", "scores": {...} }` |
| GET | `/api/health` | — | `{ "status": "ok" }` |

---

## Data Flow

**Face:**
`Webcam → capture JPEG → base64 → Flask → OpenCV face crop → resize 48×48 → CNN → softmax → emotion scores`

**Text:**
`User input → Flask → DistilBERT tokenize → forward pass → sigmoid @ 0.3 threshold → top emotions + sentiment`

---

## Model Performance

### Face (FER-2013 test set — 7,178 images)

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| happy | 0.85 | 0.87 | **0.86** |
| surprise | 0.69 | 0.86 | **0.76** |
| neutral | 0.56 | 0.70 | 0.62 |
| angry | 0.60 | 0.57 | 0.59 |
| sad | 0.52 | 0.55 | 0.54 |
| disgust | 0.57 | 0.44 | 0.50 |
| fear | 0.59 | 0.26 | 0.36 |
| **Overall** | **0.65** | **0.65** | **0.64** |

### Text (GoEmotions — 28 classes)
- Subset accuracy: **42.78%**
- Best emotion F1s: amusement (0.80), admiration (0.68)
- Best model saved at epoch 7/10 (val loss: 0.0918)

---

## Dependencies Summary

```
# Deep Learning
torch, torchvision, transformers, datasets, tokenizers

# Computer Vision
opencv-python, albumentations, Pillow, mediapipe

# Data & ML Utils
numpy, pandas, scikit-learn, matplotlib, seaborn, tqdm

# Backend
flask, flask-cors, gunicorn, python-dotenv

# Frontend
react, react-dom, vite, axios, react-webcam, recharts
```

---

## Notes

- The `disgust` class in FER-2013 has only 111 samples vs 7,215 for `happy` — class imbalance is handled with weighted loss during training.
- Text model uses a 0.3 sigmoid threshold for multi-label detection (one sentence can trigger multiple emotions).
- If no face is detected by Haar Cascade, the full image is passed to the CNN as a fallback.
- `mediapipe` and `wandb` are installed and available for future enhancements.
