"""Step 1 - Create the data source and load it into PostgreSQL.

Generates a realistic card-transaction dataset (customers, merchants,
transactions) and inserts it directly into the database. About 1.5% of
transactions are injected anomalies of four kinds:

  * amount_spike   - amount many times larger than the customer's normal spend
  * foreign_night  - online purchase from a foreign country at night
  * burst          - many transactions within a few minutes
  * new_device_atm - large ATM withdrawal from a never-seen device

Usage:
    python src/generate_data.py                 # default: 600 customers, 90 days
    python src/generate_data.py --customers 1000 --days 120
"""
import argparse
import random
from datetime import datetime, timedelta

import numpy as np
from psycopg2.extras import execute_values

from db import get_connection, run_sql_file

FIRST = ["Ahmet", "Mehmet", "Ayse", "Fatma", "Ali", "Zeynep", "Emre", "Elif", "Can", "Deniz",
         "Burak", "Selin", "Mert", "Ece", "Kerem", "Irem", "Onur", "Derya", "Cem", "Buse"]
LAST = ["Yilmaz", "Kaya", "Demir", "Sahin", "Celik", "Yildiz", "Aydin", "Ozturk", "Arslan", "Dogan"]
CITIES = ["Istanbul", "Ankara", "Izmir", "Bursa", "Antalya", "Eskisehir", "Konya", "Adana"]
FOREIGN = ["DE", "NL", "GB", "US", "RU", "NG", "BR", "CN"]
CATEGORIES = {
    "grocery": 35, "restaurant": 45, "fuel": 60, "clothing": 120,
    "electronics": 400, "pharmacy": 30, "travel": 300, "entertainment": 50,
}


def build_merchants(n=60):
    rows = []
    cats = list(CATEGORIES)
    for i in range(1, n + 1):
        cat = cats[i % len(cats)]
        rows.append((f"{cat.title()} Store {i:02d}", cat))
    rows.append(("Bank ATM Network", "cash"))     # last merchant = ATM withdrawals
    return rows


def build_customers(n, start):
    rows = []
    for _ in range(n):
        name = f"{random.choice(FIRST)} {random.choice(LAST)}"
        signup = start - timedelta(days=random.randint(30, 1500))
        rows.append((name, random.choice(CITIES), "TR", signup.date()))
    return rows


def normal_transactions(cust_id, merchants, start, days, rng):
    """Everyday behaviour of one customer."""
    tx = []
    spend_level = rng.lognormal(mean=0.0, sigma=0.5)       # personal spending habit
    tx_per_day = rng.uniform(0.6, 2.5)
    devices = [f"D{cust_id:04d}{k}" for k in range(rng.integers(1, 3))]
    n_shops = len(merchants) - 1                           # exclude the ATM merchant
    atm_id = len(merchants)
    fav_merchants = rng.choice(n_shops, size=8, replace=False)
    online_ratio = rng.uniform(0.1, 0.5)

    n = rng.poisson(tx_per_day * days)
    for _ in range(n):
        day = rng.integers(0, days)
        hour = int(np.clip(rng.normal(15, 3.5), 7, 23))
        t = start + timedelta(days=int(day), hours=hour, minutes=int(rng.integers(0, 60)),
                              seconds=int(rng.integers(0, 60)))
        m_idx = int(rng.choice(fav_merchants)) if rng.random() < 0.85 else int(rng.integers(n_shops))
        cat = merchants[m_idx][1]
        amount = round(float(CATEGORIES[cat] * spend_level * rng.lognormal(0, 0.35)), 2)
        r = rng.random()
        channel = "online" if r < online_ratio else ("atm" if r < online_ratio + 0.08 else "pos")
        if channel == "atm":
            amount = float(rng.choice([100, 200, 300, 500, 1000])) * max(1, round(spend_level))
            m_idx = atm_id - 1
        # ~1% legitimate travel abroad keeps the problem from being trivial
        country = str(rng.choice(FOREIGN)) if rng.random() < 0.01 else "TR"
        tx.append([cust_id, m_idx + 1, max(amount, 1.0), t, country, channel,
                   str(rng.choice(devices)), False])
    return tx, spend_level, devices


def inject_anomalies(cust_id, merchants, start, days, spend_level, devices, rng):
    kind = rng.choice(["amount_spike", "foreign_night", "burst", "new_device_atm"])
    day = int(rng.integers(0, days))
    base = start + timedelta(days=day)
    out = []
    n_shops = len(merchants) - 1
    if kind == "amount_spike":
        m_idx = int(rng.integers(n_shops))
        amt = CATEGORIES[merchants[m_idx][1]] * spend_level * rng.uniform(8, 25)
        t = base + timedelta(hours=int(rng.integers(9, 22)))
        out.append([cust_id, m_idx + 1, round(amt, 2), t, "TR", "pos", devices[0], True])
    elif kind == "foreign_night":
        for _ in range(rng.integers(1, 4)):
            m_idx = int(rng.integers(n_shops))
            t = base + timedelta(hours=int(rng.integers(1, 5)), minutes=int(rng.integers(0, 60)))
            amt = CATEGORIES[merchants[m_idx][1]] * spend_level * rng.uniform(2, 6)
            out.append([cust_id, m_idx + 1, round(amt, 2), t, str(rng.choice(FOREIGN)), "online",
                        f"X{rng.integers(10**6)}", True])
    elif kind == "burst":
        t = base + timedelta(hours=int(rng.integers(0, 24)))
        dev = f"X{rng.integers(10**6)}"
        for _ in range(rng.integers(5, 9)):
            t += timedelta(seconds=int(rng.integers(20, 120)))
            m_idx = int(rng.integers(n_shops))
            amt = CATEGORIES[merchants[m_idx][1]] * spend_level * rng.uniform(0.5, 2)
            out.append([cust_id, m_idx + 1, round(amt, 2), t, "TR", "online", dev, True])
    else:  # new_device_atm
        t = base + timedelta(hours=int(rng.integers(0, 6)), minutes=int(rng.integers(0, 60)))
        amt = float(rng.choice([3000, 4000, 5000])) * max(1, round(spend_level))
        out.append([cust_id, len(merchants), amt, t, "TR", "atm", f"X{rng.integers(10**6)}", True])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--customers", type=int, default=600)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--anomaly-customers", type=float, default=0.25,
                    help="share of customers who get at least one anomaly event")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = datetime(2026, 9, 1)

    conn = get_connection()
    print("Creating schema (sql/schema.sql) ...")
    run_sql_file(conn, "schema.sql")

    merchants = build_merchants()
    customers = build_customers(args.customers, start)
    with conn.cursor() as cur:
        execute_values(cur, "INSERT INTO merchants (name, category) VALUES %s", merchants)
        execute_values(cur, "INSERT INTO customers (full_name, city, home_country, signup_date) VALUES %s",
                       customers)
    conn.commit()

    all_tx = []
    for cust_id in range(1, args.customers + 1):
        tx, level, devices = normal_transactions(cust_id, merchants, start, args.days, rng)
        all_tx.extend(tx)
        if rng.random() < args.anomaly_customers:
            for _ in range(rng.integers(1, 3)):
                all_tx.extend(inject_anomalies(cust_id, merchants, start, args.days, level, devices, rng))

    all_tx.sort(key=lambda r: r[3])
    print(f"Inserting {len(all_tx):,} transactions ...")
    with conn.cursor() as cur:
        execute_values(
            cur,
            """INSERT INTO transactions
               (customer_id, merchant_id, amount, tx_time, country, channel, device_id, is_fraud)
               VALUES %s""",
            all_tx, page_size=2000)
        cur.execute("ANALYZE transactions;")
    conn.commit()

    n_fraud = sum(1 for r in all_tx if r[7])
    print(f"Done. customers={args.customers}, merchants={len(merchants)}, "
          f"transactions={len(all_tx):,}, anomalies={n_fraud} ({n_fraud / len(all_tx):.2%})")
    conn.close()


if __name__ == "__main__":
    main()
