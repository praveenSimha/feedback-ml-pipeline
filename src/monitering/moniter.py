# src/monitoring/monitor.py

import pandas as pd
from pathlib import Path
import ast

LOG_FILE = Path("logs/predictions.log")

def analyze_logs():
    if not LOG_FILE.exists():
        print("❌ No logs found. Make sure API is running and logs folder exists.")
        return

    records = []
    with open(LOG_FILE) as f:
        for line in f:
            try:
                # Split by "|" and skip the timestamp
                parts = line.strip().split("|")[1:]  
                rec = {}
                for p in parts:
                    if "=" not in p:
                        continue
                    k, v = p.strip().split("=", 1)
                    # safely evaluate lists, numbers
                    try:
                        rec[k] = ast.literal_eval(v)
                    except:
                        rec[k] = v
                records.append(rec)
            except Exception as e:
                print("⚠️ Failed to parse line:", line)
                print("   Error:", e)

    if not records:
        print("❌ No valid log records found.")
        return

    df = pd.DataFrame(records)

    print(f"✅ Total requests: {len(df)}")
    
    # Check if pred exists
    if "pred" in df.columns:
        print("📊 Prediction distribution:")
        print(df["pred"].value_counts())
    else:
        print("⚠️ 'pred' column not found in logs. Columns:", df.columns.tolist())

    if "latency_ms" in df.columns:
        df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors='coerce')
        print("⏱ Average latency (ms):", df["latency_ms"].mean())

if __name__ == "__main__":
    analyze_logs()
