"""Ingest step: pull AG News if internet available, else bundled sample."""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw.csv")
AG_NEWS_URL = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv"
SAMPLE = Path("data/sample_data.csv")


def ingest(sample_size: int = 2000) -> Path:
    try:
        df = pd.read_csv(AG_NEWS_URL, names=["label", "title", "description"], nrows=sample_size * 2)
        df["text"] = df["title"] + " " + df["description"]
        df["label"] = df["label"] - 1  # 1-4 -> 0-3
        df = df[["text", "label"]].sample(n=min(sample_size, len(df)), random_state=42)
        source = "ag_news"
    except Exception:
        df = pd.read_csv(SAMPLE)
        source = "bundled_sample"
    RAW.parent.mkdir(exist_ok=True)
    df.to_csv(RAW, index=False)
    print(f"Ingested {len(df)} rows from {source} -> {RAW}")
    return RAW


if __name__ == "__main__":
    ingest()
