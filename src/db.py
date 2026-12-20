"""Database connection helper.

Connection settings come from environment variables. The defaults match
docker-compose.yml, so with Docker you don't need to set anything.
"""
import os
from pathlib import Path

import pandas as pd
import psycopg2

DB_CONFIG = {
    "host": os.getenv("PGHOST", "localhost"),
    "port": int(os.getenv("PGPORT", "5432")),
    "user": os.getenv("PGUSER", "postgres"),
    "password": os.getenv("PGPASSWORD", "postgres"),
    "dbname": os.getenv("PGDATABASE", "anomaly_db"),
}

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def get_connection():
    return psycopg2.connect(**DB_CONFIG)


def query_df(conn, sql, params=None):
    """Run a SELECT and return a pandas DataFrame (data comes straight from the DB, no CSV)."""
    with conn.cursor() as cur:
        cur.execute(sql, params)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)


def run_sql_file(conn, filename):
    sql = (SQL_DIR / filename).read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
