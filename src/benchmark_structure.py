"""Relational tables vs JSONB documents: effect of the data structure on
data-processing time, storage size and model performance.

1. Copies every transaction into transactions_json as one JSON document
   (customer and merchant embedded, like a MongoDB document).
2. Runs the same feature query on both structures several times and
   records the median time.
3. Trains the same Isolation Forest on both feature sets and compares F1.
4. Saves the results to the structure_benchmark table.

Usage:
    python src/benchmark_structure.py
"""
import statistics
import time

from db import SQL_DIR, get_connection, query_df
from train_detect import preprocess, run_isolation_forest, metrics

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

REPEATS = 5

BUILD_JSON_SQL = """
TRUNCATE transactions_json;
INSERT INTO transactions_json (transaction_id, doc)
SELECT t.transaction_id,
       jsonb_build_object(
           'customer_id', t.customer_id,
           'amount',      t.amount,
           'tx_time',     t.tx_time,
           'country',     t.country,
           'channel',     t.channel,
           'device_id',   t.device_id,
           'is_fraud',    t.is_fraud,
           'customer', jsonb_build_object('name', c.full_name, 'city', c.city,
                                          'home_country', c.home_country),
           'merchant', jsonb_build_object('name', m.name, 'category', m.category))
FROM transactions t
JOIN customers c ON c.customer_id = t.customer_id
JOIN merchants m ON m.merchant_id = t.merchant_id;
ANALYZE transactions_json;
"""

SIZE_SQL = """
SELECT
  (pg_total_relation_size('transactions') + pg_total_relation_size('customers')
   + pg_total_relation_size('merchants')) / 1024.0 / 1024.0  AS relational_mb,
  pg_total_relation_size('transactions_json') / 1024.0 / 1024.0 AS jsonb_mb
"""


def timed_query(conn, sql):
    times, df = [], None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        df = query_df(conn, sql)
        times.append(time.perf_counter() - t0)
    return df, statistics.median(times)


def f1_for(df_raw):
    df, cols = preprocess(df_raw)
    y = df["label"].to_numpy()
    tr, te = train_test_split(np.arange(len(df)), test_size=0.3, stratify=y, random_state=42)
    sc = StandardScaler().fit(df.iloc[tr][cols])
    X = sc.transform(df[cols])
    _, _, pred_test, _, _ = run_isolation_forest(X[tr], X[te], y[tr], X)
    return metrics(y[te], pred_test)["f1"]


def main():
    conn = get_connection()
    print("Building JSONB document table ...")
    with conn.cursor() as cur:
        cur.execute(BUILD_JSON_SQL)
    conn.commit()

    sizes = query_df(conn, SIZE_SQL).iloc[0]
    rel_sql = (SQL_DIR / "features.sql").read_text(encoding="utf-8")
    json_sql = (SQL_DIR / "features_json.sql").read_text(encoding="utf-8")

    results = []
    for name, sql, size in [("relational", rel_sql, float(sizes["relational_mb"])),
                            ("jsonb", json_sql, float(sizes["jsonb_mb"]))]:
        print(f"Timing feature query on {name} ({REPEATS} runs) ...")
        df, med = timed_query(conn, sql)
        f1 = f1_for(df)
        results.append((name, len(df), med, size, f1))

    with conn.cursor() as cur:
        cur.executemany(
            """INSERT INTO structure_benchmark (structure, rows_returned, median_seconds, storage_mb, f1)
               VALUES (%s, %s, %s, %s, %s)""", results)
    conn.commit()

    print(f"\n{'structure':<12}{'rows':>10}{'median query (s)':>20}{'storage (MB)':>15}{'F1':>8}")
    for name, n, med, size, f1 in results:
        print(f"{name:<12}{n:>10,}{med:>20.3f}{size:>15.2f}{f1:>8.4f}")
    rel, js = results
    print(f"\nJSONB query is {js[2] / rel[2]:.2f}x the relational time; "
          f"storage is {js[3] / rel[3]:.2f}x. Same features -> same F1.")
    conn.close()


if __name__ == "__main__":
    main()
