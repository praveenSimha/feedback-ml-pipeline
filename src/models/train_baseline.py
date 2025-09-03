
import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

FEATURES_DIR = Path("data/features")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def train_baseline():
    # Load train/test features
    X_train, y_train = joblib.load(FEATURES_DIR / "train.pkl")
    X_test, y_test = joblib.load(FEATURES_DIR / "test.pkl")

    print(f"📊 Training Logistic Regression on {X_train.shape[0]} samples with {X_train.shape[1]} features")

    # Train Logistic Regression with class_weight='balanced'
    clf = LogisticRegression(max_iter=1000, class_weight='balanced')
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Test Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    # Save model
    model_file = MODELS_DIR / "baseline_model.joblib"
    joblib.dump(clf, model_file)
    print(f"📂 Saved trained model to {model_file}")

    return clf


if __name__ == "__main__":
    train_baseline()
