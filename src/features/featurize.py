# src/features/featurize.py

import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from sklearn.model_selection import train_test_split

PROCESSED_DIR = Path("data/processed")
FEATURES_DIR = Path("data/features")
FEATURES_DIR.mkdir(parents=True, exist_ok=True)

def featurize_tfidf(input_file: str, text_col="clean_text", label_col="label", max_features=10000):
    """Convert text to TF-IDF features and save train/test sets"""
    df = pd.read_csv(input_file)
    df = df.dropna(subset=[text_col, label_col])
    
    # Split train/test
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df[text_col], df[label_col], test_size=0.2, random_state=42, stratify=df[label_col]
    )

    # Fit TF-IDF vectorizer
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1,2))
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # Save vectorizer
    joblib.dump(vectorizer, FEATURES_DIR / "tfidf_vectorizer.pkl")
    print(f"✅ Saved TF-IDF vectorizer to {FEATURES_DIR / 'tfidf_vectorizer.pkl'}")

    # Save features and labels
    joblib.dump((X_train, y_train), FEATURES_DIR / "train.pkl")
    joblib.dump((X_test, y_test), FEATURES_DIR / "test.pkl")
    print(f"✅ Saved train/test features to {FEATURES_DIR}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    input_path = PROCESSED_DIR / "reviews_clean.csv"
    featurize_tfidf(str(input_path))
