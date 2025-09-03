# src/ingestion/data_ingest.py

import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def ingest_csv(input_file: str, output_file: str = "reviews_ingested.csv"):
    """Read raw CSV and save a standardized version into processed/"""
    print(f"Loading raw file: {input_file}")
    df = pd.read_csv(input_file)

    print(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
    print("Columns:", df.columns.tolist()[:10], "...")

    out_path = PROCESSED_DIR / output_file
    df.to_csv(out_path, index=False)
    print(f"📂 Saved ingested file to: {out_path}")

    return df


if __name__ == "__main__":
    # Example usage
    input_path = RAW_DIR / "reviews.csv"   
    ingest_csv(str(input_path))