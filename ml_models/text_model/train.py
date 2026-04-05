import os
from pyexpat import model
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.append("D:/emotion-detection-app/ml_models/text_model")
from model import TextEmotionModel
from tokenizer_utils import get_dataloaders

EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
SAVE_PATH = "D:/emotion-detection-app/ml_models/saved_models/text_emotion_model.pth"
RESUME = True
PLOT_PATH = "D:/emotion-detection-app/ml_models/saved_models/text_training_curve.png"

os.makedirs("D:/emotion-detection-app/ml_models/saved_models", exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Training on: {device}")

def train():
    train_loader, val_loader, test_loader, tokenizer = get_dataloaders(BATCH_SIZE)

    model = TextEmotionModel(num_classes=28).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    start_epoch = 0
    
    if RESUME and os.path.exists(SAVE_PATH):
        print("Resuming from checkpoint...")
        checkpoint = torch.load(SAVE_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint['val_loss']
        print(f"Resumed from epoch {start_epoch}, best val loss: {best_val_loss:.4f}")

    for epoch in range(start_epoch,EPOCHS):
        # Training phase
        model.train()
        running_loss = 0.0

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for batch in loop:
            input_ids     = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels        = batch['labels'].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            running_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)

        # Validation phase
        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in val_loader:
                input_ids      = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels         = batch['labels'].to(device)

                outputs = model(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                val_loss += loss.item()

                # Accuracy — check if top predicted label matches any true label
                preds = torch.sigmoid(outputs) > 0.5
                correct += (preds == labels.bool()).all(dim=1).sum().item()
                total += labels.size(0)

        val_loss = val_loss / len(val_loader)
        val_acc = 100. * correct / total
        val_losses.append(val_loss)
        scheduler.step()

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f} | Val Loss={val_loss:.4f} | Val Acc={val_acc:.2f}%")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, SAVE_PATH)
            print(f"  ✓ Best model saved! Val Loss: {val_loss:.4f}")

    # Plot training curves
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Text Model Loss Curve")
    plt.tight_layout()
    plt.savefig(PLOT_PATH)

    print(f"\nTraining complete! Best Val Loss: {best_val_loss:.4f}")
    print(f"Model saved to: {SAVE_PATH}")

if __name__ == "__main__":
    train()