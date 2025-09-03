# Customer Feedback ML Pipeline

A simple, end-to-end Machine Learning pipeline to classify customer feedback into **Positive**, **Negative**, or **Neutral** sentiments. Includes **data ingestion, preprocessing, feature extraction, model training, API deployment, logging, and monitoring**.

---

## **Project Overview**

This project allows you to:

* Ingest customer feedback from CSV files.
* Preprocess and clean textual data.
* Train a baseline TF-IDF + Logistic Regression model (optional BERT for better accuracy).
* Deploy a FastAPI service for real-time predictions.
* Log predictions for monitoring and feedback loops.

---

## **Folder Structure**

```
customer-feedback-ml/
├─ data/
│  ├─ raw/                # Raw CSV files
│  ├─ processed/          # Cleaned/processed CSV files
│  └─ features/           # Saved vectorizers or embeddings
├─ logs/                  # Structured logs for predictions
├─ models/                # Saved model artifacts
├─ src/
│  ├─ api/                # FastAPI code
│  │  └─ app.py
│  ├─ ingestion/          # CSV ingestion scripts
│  ├─ preprocessing/      # Text cleaning & preprocessing
│  ├─ features/           # Feature extraction (TF-IDF, embeddings)
│  ├─ models/             # Training scripts (baseline & BERT)
│  └─ monitoring/         # Scripts to analyze logs / compute metrics
├─ notebooks/             # Optional EDA and experiments
├─ requirements.txt       # Python dependencies
└─ README.md
```

---

## **Setup Instructions**

1. **Clone repository & create virtual environment**

```bash
git clone https://github.com/praveenSimha/feedback-ml-pipeline.git
cd customer-feedback-ml
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows
pip install --upgrade pip
pip install -r requirements.txt
```

2. **Add raw data**

* Place CSVs into `data/raw/` (example: `reviews.csv`).
* Minimal sample dataset already available: `data/raw/sample_reviews.csv`.

3. **Run ingestion & preprocessing**

```bash
python src/ingestion/data_ingest.py data/raw/sample_reviews.csv
python src/preprocessing/preprocess.py
```

* Output: `data/processed/reviews_clean.csv`

4. **Generate features & train baseline model**

```bash
python src/models/train_baseline.py
```

* Saves:

  * Model: `models/baseline_model.joblib`
  * Vectorizer: `data/features/tfidf_vectorizer.pkl`

5. **Optional: train BERT model**

```bash
python src/models/train_bert.py --input data/processed/reviews_clean.csv --output_dir models/bert_sentiment --epochs 3 --batch_size 16
```

---

## **Running the API**

Start FastAPI service:

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

* API endpoints:

  * **POST `/predict`** – classify customer feedback

    ```json
    {
      "texts": ["Great product!", "Terrible service."]
    }
    ```
  * **GET `/health`** – check API status
    Response: `{ "status": "ok" }`

* **Logs**:

  * Stored in `logs/predictions.log`
  * Tracks text length, prediction, probability, and latency.

---

## **Monitoring**

Run `src/monitoring/monitor.py` to analyze logs:

```bash
python src/monitoring/monitor.py
```

Outputs:

* Total requests
* Prediction distribution
* Average latency

---

## **Project Notes**

* **Modular Design:** Each component (ingest / preprocess / features / train / API) is independent.
* **Handling Imbalance:** Logistic Regression uses `class_weight='balanced'`. For deep learning, weighted loss or oversampling is suggested.
* **Retraining:** Periodically add new labeled data to `data/raw/` and rerun training scripts.
* **Docker-ready:** `Dockerfile` available to containerize API for production.

---

## **Dependencies**

```text
fastapi
uvicorn[standard]
scikit-learn
pandas
numpy
joblib
transformers
datasets
torch
sentencepiece
python-multipart
pydantic
prometheus-client
psutil
```

---

## **Next Steps / Improvements**

* Add **BERT model** into API with dynamic `model_version`.
* Integrate **Prometheus + Grafana** for live monitoring dashboards.
* Add **unit tests** for ingestion, preprocessing, and features.
* Implement **automated retraining** using cron jobs or GitHub Actions.
* Handle **high concurrency** and optimize latency in API.
