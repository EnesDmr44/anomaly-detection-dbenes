"""Steps 2-6 - Query data from PostgreSQL, preprocess, train/test the model,
measure performance and WRITE THE RESULTS BACK to the database.

Data flow:  PostgreSQL --(SQL features.sql)--> pandas --> scikit-learn model
            --> anomaly_predictions + model_runs tables in PostgreSQL

Usage:
    python src/train_detect.py                       # Isolation Forest (default)
    python src/train_detect.py --model random_forest
    python src/train_detect.py --model both
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from db import SQL_DIR, get_connection, query_df

FEATURE_SQL = (SQL_DIR / "features.sql").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Step 2: retrieve data from the database
# ---------------------------------------------------------------------------
def load_features(conn):
    t0 = time.perf_counter()
    df = query_df(conn, FEATURE_SQL)
    return df, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Step 3: preprocessing (cleaning, transformation, encoding, normalization)
# ---------------------------------------------------------------------------
def preprocess(df):
    df = df.copy()
    # Cleaning: first transaction of a customer has no previous one -> 7 days
    df["secs_since_prev"] = df["secs_since_prev"].fillna(7 * 24 * 3600)
    df["amount_zscore"] = df["amount_zscore"].fillna(0)
    df = df.dropna(subset=["amount", "amount_ratio"])

    # Skewed variables -> log transform
    df["log_amount"] = np.log1p(df["amount"])
    df["log_secs_since_prev"] = np.log1p(df["secs_since_prev"].clip(lower=0))
    df["log_device_usage"] = np.log1p(df["device_usage"])

    # Cyclical encoding of hour (23:00 and 01:00 are close)
    df["hour_sin"] = np.sin(2 * np.pi * df["tx_hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["tx_hour"] / 24)

    # One-hot encoding of categorical columns
    df = pd.get_dummies(df, columns=["channel", "category"], dtype=int)

    feature_cols = [c for c in df.columns
                    if c not in ("transaction_id", "label", "amount", "secs_since_prev",
                                 "device_usage", "tx_hour")]
    return df, feature_cols


def metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    return {
        "accuracy": acc,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "error_rate": 1 - acc,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


# ---------------------------------------------------------------------------
# Steps 4-5: algorithms, training and testing
# ---------------------------------------------------------------------------
def run_isolation_forest(X_train, X_test, y_train, X_all):
    contamination = float(max(y_train.mean(), 0.001))
    params = {"n_estimators": 300, "contamination": round(contamination, 4),
              "max_samples": 256, "random_state": 42}
    model = IsolationForest(**params)
    t0 = time.perf_counter()
    model.fit(X_train)                      # unsupervised: labels are NOT used
    train_s = time.perf_counter() - t0
    pred_test = (model.predict(X_test) == -1).astype(int)
    scores_all = -model.decision_function(X_all)   # higher = more anomalous
    pred_all = (model.predict(X_all) == -1).astype(int)
    return params, train_s, pred_test, scores_all, pred_all


def run_random_forest(X_train, X_test, y_train, X_all):
    params = {"n_estimators": 200, "max_depth": 12, "class_weight": "balanced",
              "random_state": 42, "n_jobs": -1}
    model = RandomForestClassifier(**params)
    t0 = time.perf_counter()
    model.fit(X_train, y_train)             # supervised: uses labels
    train_s = time.perf_counter() - t0
    pred_test = model.predict(X_test)
    scores_all = model.predict_proba(X_all)[:, 1]
    pred_all = (scores_all >= 0.5).astype(int)
    return params, train_s, pred_test, scores_all, pred_all


MODELS = {"isolation_forest": run_isolation_forest, "random_forest": run_random_forest}


# ---------------------------------------------------------------------------
# Step 6: write model outputs back to the database
# ---------------------------------------------------------------------------
def save_results(conn, name, params, m, train_n, test_n, query_s, train_s,
                 tx_ids, scores, preds, split):
    params = {**params, "confusion_matrix_test": m["confusion_matrix"]}
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO model_runs (model_name, params, train_size, test_size, accuracy,
                   precision_, recall, f1, error_rate, query_seconds, train_seconds)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING run_id""",
            (name, json.dumps(params), train_n, test_n, m["accuracy"], m["precision"],
             m["recall"], m["f1"], m["error_rate"], query_s, train_s))
        run_id = cur.fetchone()[0]
        rows = [(run_id, int(t), float(s), bool(p), sp)
                for t, s, p, sp in zip(tx_ids, scores, preds, split)]
        execute_values(cur,
                       """INSERT INTO anomaly_predictions
                          (run_id, transaction_id, anomaly_score, is_anomaly, data_split) VALUES %s""",
                       rows, page_size=5000)
    conn.commit()
    return run_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["isolation_forest", "random_forest", "both"],
                    default="isolation_forest")
    args = ap.parse_args()

    conn = get_connection()
    print("Querying features from PostgreSQL (sql/features.sql) ...")
    raw, query_s = load_features(conn)
    print(f"  {len(raw):,} rows in {query_s:.2f}s")

    df, feature_cols = preprocess(raw)
    y = df["label"].to_numpy()
    idx_train, idx_test = train_test_split(np.arange(len(df)), test_size=0.3,
                                           stratify=y, random_state=42)
    scaler = StandardScaler().fit(df.iloc[idx_train][feature_cols])   # fit on train only
    X_all = scaler.transform(df[feature_cols])
    X_train, X_test = X_all[idx_train], X_all[idx_test]
    y_train, y_test = y[idx_train], y[idx_test]
    split = np.full(len(df), "train", dtype=object)
    split[idx_test] = "test"

    print(f"Features ({len(feature_cols)}): {', '.join(feature_cols)}")
    print(f"Train={len(idx_train):,}  Test={len(idx_test):,}  anomaly rate={y.mean():.2%}\n")

    names = list(MODELS) if args.model == "both" else [args.model]
    for name in names:
        params, train_s, pred_test, scores_all, pred_all = MODELS[name](X_train, X_test, y_train, X_all)
        m = metrics(y_test, pred_test)
        run_id = save_results(conn, name, params, m, len(idx_train), len(idx_test), query_s,
                              train_s, df["transaction_id"], scores_all, pred_all, split)
        cm = m["confusion_matrix"]
        print(f"== {name}  (run_id={run_id}, trained in {train_s:.2f}s)")
        print(f"   accuracy={m['accuracy']:.4f}  precision={m['precision']:.4f}  "
              f"recall={m['recall']:.4f}  f1={m['f1']:.4f}  error_rate={m['error_rate']:.4f}")
        print(f"   confusion matrix (test) [[TN FP] [FN TP]] = {cm}")
        print(f"   -> {int(pred_all.sum()):,} transactions flagged and saved to anomaly_predictions\n")
    conn.close()


if __name__ == "__main__":
    main()
