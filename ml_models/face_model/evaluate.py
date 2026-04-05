import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from model import EmotionCNN
from data_loader import get_dataloaders

MODEL_PATH = "D:/emotion-detection-app/ml_models/saved_models/face_emotion_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def evaluate():
    _, test_loader, classes = get_dataloaders()

    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model = EmotionCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Model was saved at epoch: {checkpoint['epoch']+1}")
    print(f"Best val accuracy during training: {checkpoint['val_acc']:.2f}%")

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=classes))

if __name__ == "__main__":
    evaluate()