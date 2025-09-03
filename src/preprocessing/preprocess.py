
import pandas as pd
import re
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

def clean_text(text: str) -> str:
    """Basic text cleaning"""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove URLs
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # remove punctuation/symbols
    text = re.sub(r"\s+", " ", text).strip()  # normalize spaces
    return text

def preprocess(input_file: str, output_file: str = "reviews_clean.csv"): 
    """Preprocess dataset: clean text, create sentiment labels"""
    print(f"🔄 Preprocessing {input_file}")
    df = pd.read_csv(input_file)
    
    # DEBUG: Print actual columns
    print(f"📋 Original columns: {df.columns.tolist()}")
    print(f"📊 Dataset shape: {df.shape}")
    
    # Show first few rows to understand structure
    print("\n📄 First few rows:")
    print(df.head(2))

    # Normalize column names to lowercase
    df.columns = [col.lower().strip() for col in df.columns]
    print(f"📋 Normalized columns: {df.columns.tolist()}")

    # Drop duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    print(f"🧹 Removed {initial_rows - len(df)} duplicates")

    # Detect text column - expanded list
    possible_text_cols = [
        "reviewtext", "text", "review", "review_text", "content", 
        "comment", "feedback", "description", "body", "message"
    ]
    
    text_col = None
    for col in possible_text_cols:
        if col in df.columns:
            text_col = col
            break
    
    if text_col is None:
        print("❌ Available columns:", df.columns.tolist())
        print("❌ Expected one of:", possible_text_cols)
        # Let's try to find any column that contains text data
        print("\n🔍 Checking column contents for text data:")
        for col in df.columns:
            if df[col].dtype == 'object':  # likely text
                sample_val = str(df[col].dropna().iloc[0]) if not df[col].dropna().empty else "N/A"
                print(f"   {col}: {sample_val[:50]}...")
        
        raise ValueError(f"No text column found. Available columns: {df.columns.tolist()}")

    print(f"✅ Using text column: '{text_col}'")

    # Clean text
    df["clean_text"] = df[text_col].apply(clean_text)

    # Detect rating column - expanded list
    possible_rating_cols = [
        "overall", "score", "rating", "stars", "star", "rate", 
        "sentiment", "label", "polarity"
    ]
    
    rating_col = None
    for col in possible_rating_cols:
        if col in df.columns:
            rating_col = col
            break

    # Map rating → sentiment if available
    if rating_col:
        print(f"✅ Using rating column: '{rating_col}'")
        print(f"📊 Rating distribution: {df[rating_col].value_counts().sort_index()}")
        
        # Handle different rating scales
        if df[rating_col].max() <= 1:  # 0-1 scale or binary
            df["label"] = df[rating_col].apply(
                lambda x: "positive" if x > 0.5 else "negative"
            )
        else:  # 1-5 scale or similar
            df["label"] = df[rating_col].apply(
                lambda x: "positive" if x >= 4 else ("negative" if x <= 2 else "neutral")
            )
    else:
        print("⚠️ No rating column found. Available columns:", df.columns.tolist())
        print("⚠️ Skipping label creation - you'll need to add labels manually")

    # Remove rows with empty text
    df = df[df["clean_text"].str.len() > 0]
    
    out_path = PROCESSED_DIR / output_file
    df.to_csv(out_path, index=False)
    print(f"✅ Saved cleaned dataset to {out_path} ({len(df)} rows)")
    
    # Show final summary
    if "label" in df.columns:
        print(f"📊 Final label distribution:")
        print(df["label"].value_counts())

    return df


if __name__ == "__main__":
    input_path = PROCESSED_DIR / "reviews_ingested.csv"
    preprocess(str(input_path))