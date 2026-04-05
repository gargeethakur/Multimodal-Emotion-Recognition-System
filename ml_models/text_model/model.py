import torch
import torch.nn as nn
from transformers import DistilBertModel

class TextEmotionModel(nn.Module):
    def __init__(self, num_classes=28, dropout=0.3):
        super(TextEmotionModel, self).__init__()

        self.distilbert = DistilBertModel.from_pretrained('distilbert-base-uncased')

        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # Take [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_output)
        return logits


if __name__ == "__main__":
    model = TextEmotionModel(num_classes=28)
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")