import torch
import pandas as pd
import ast
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer

MAX_LENGTH = 128
BATCH_SIZE = 32

class GoEmotionsDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length=MAX_LENGTH):
        self.data = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_classes = 28

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        text = str(row['text'])

        # Parse labels column safely
        labels_raw = row['labels']
        if isinstance(labels_raw, str):
            try:
                label_indices = ast.literal_eval(labels_raw)
            except:
                label_indices = [int(x) for x in labels_raw.strip('[]').split(',') if x.strip()]
        else:
            label_indices = [int(labels_raw)]

        # Multi-hot encoding
        label_tensor = torch.zeros(self.num_classes)
        for idx_l in label_indices:
            if 0 <= idx_l < self.num_classes:
                label_tensor[idx_l] = 1.0

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': label_tensor
        }


def get_dataloaders(batch_size=BATCH_SIZE):
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    base = "D:/emotion-detection-app/ml_models/datasets/processed/text"
    train_dataset = GoEmotionsDataset(f"{base}/train.csv", tokenizer)
    val_dataset   = GoEmotionsDataset(f"{base}/validation.csv", tokenizer)
    test_dataset  = GoEmotionsDataset(f"{base}/test.csv", tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Train samples:      {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples:       {len(test_dataset)}")

    return train_loader, val_loader, test_loader, tokenizer


if __name__ == "__main__":
    train_loader, val_loader, test_loader, tokenizer = get_dataloaders()
    batch = next(iter(train_loader))
    print(f"Input IDs shape:      {batch['input_ids'].shape}")
    print(f"Attention mask shape: {batch['attention_mask'].shape}")
    print(f"Labels shape:         {batch['labels'].shape}")