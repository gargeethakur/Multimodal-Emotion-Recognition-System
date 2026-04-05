import sys
import importlib.util
import torch
import pandas as pd
import ast
from sklearn.metrics import classification_report, accuracy_score
from transformers import DistilBertTokenizer
from torch.utils.data import DataLoader

sys.path.insert(0, "D:/emotion-detection-app/ml_models/text_model")
sys.path.insert(0, "D:/emotion-detection-app")

spec = importlib.util.spec_from_file_location(
    "text_model",
    "D:/emotion-detection-app/ml_models/text_model/model.py"
)
text_model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(text_model_module)
TextEmotionModel = text_model_module.TextEmotionModel

from tokenizer_utils import GoEmotionsDataset

MODEL_PATH = "D:/emotion-detection-app/ml_models/saved_models/text_emotion_model.pth"

EMOTION_LABELS = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval',
    'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
    'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
    'gratitude', 'grief', 'joy', 'love', 'nervousness',
    'optimism', 'pride', 'realization', 'relief', 'remorse',
    'sadness', 'surprise', 'neutral'
]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate():
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    test_dataset = GoEmotionsDataset(
        "D:/emotion-detection-app/ml_models/datasets/processed/text/test.csv",
        tokenizer
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = TextEmotionModel(num_classes=28).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model saved at epoch: {checkpoint['epoch']+1}")
    print(f"Best val loss: {checkpoint['val_loss']:.4f}")

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels         = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask)
            preds = (torch.sigmoid(outputs) > 0.3).float()

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    import numpy as np
    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Overall subset accuracy
    subset_acc = accuracy_score(all_labels, all_preds)
    print(f"\nSubset Accuracy: {subset_acc*100:.2f}%")
    print("\nPer-emotion Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=EMOTION_LABELS, zero_division=0))

if __name__ == "__main__":
    evaluate()