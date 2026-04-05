from datasets import load_dataset
import pandas as pd
import os

os.makedirs("ml_models/datasets/processed/text", exist_ok=True)

print("Downloading GoEmotions dataset...")
dataset = load_dataset("go_emotions", "simplified")

for split in ["train", "validation", "test"]:
    df = pd.DataFrame(dataset[split])
    df.to_csv(f"ml_models/datasets/processed/text/{split}.csv", index=False)
    print(f"Saved {split}.csv — {len(df)} rows")

print("Done!")