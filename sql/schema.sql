-- =====================================================================
-- Anomaly Detection on Transaction Records - PostgreSQL schema
-- =====================================================================
-- Source tables  : customers, merchants, transactions
-- Model tables   : model_runs, anomaly_predictions   (ML output written back)
-- Benchmark table: transactions_json (same data as JSONB documents)
-- =====================================================================

DROP VIEW  IF EXISTS v_flagged_transactions;
DROP TABLE IF EXISTS anomaly_predictions;
DROP TABLE IF EXISTS model_runs;
DROP TABLE IF EXISTS structure_benchmark;
DROP TABLE IF EXISTS transactions_json;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS merchants;
DROP TABLE IF EXISTS customers;

-- ---------------------------------------------------------------------
-- 1) Source data (3NF relational design)
-- ---------------------------------------------------------------------
CREATE TABLE customers (
    customer_id   SERIAL PRIMARY KEY,
    full_name     VARCHAR(100) NOT NULL,
    city          VARCHAR(60)  NOT NULL,
    home_country  CHAR(2)      NOT NULL,          -- ISO country code
    signup_date   DATE         NOT NULL
);

CREATE TABLE merchants (
    merchant_id   SERIAL PRIMARY KEY,
    name          VARCHAR(100) NOT NULL,
    category      VARCHAR(40)  NOT NULL           -- grocery, electronics, ...
);

CREATE TABLE transactions (
    transaction_id BIGSERIAL PRIMARY KEY,
    customer_id    INT           NOT NULL REFERENCES customers(customer_id),
    merchant_id    INT           NOT NULL REFERENCES merchants(merchant_id),
    amount         NUMERIC(12,2) NOT NULL CHECK (amount > 0),
    tx_time        TIMESTAMP     NOT NULL,
    country        CHAR(2)       NOT NULL,
    channel        VARCHAR(10)   NOT NULL CHECK (channel IN ('pos','online','atm')),
    device_id      VARCHAR(20)   NOT NULL,
    -- Ground-truth label. NEVER used as a model feature for Isolation Forest;
    -- only used to measure precision / recall / F1.
    is_fraud       BOOLEAN       NOT NULL DEFAULT FALSE
);

-- The feature query partitions by customer and orders by time
-- (window functions), so this composite index is the important one.
CREATE INDEX idx_tx_customer_time ON transactions (customer_id, tx_time);
CREATE INDEX idx_tx_time          ON transactions (tx_time);

-- ---------------------------------------------------------------------
-- 2) Model output tables (results are saved back to the database)
-- ---------------------------------------------------------------------
CREATE TABLE model_runs (
    run_id         SERIAL PRIMARY KEY,
    model_name     VARCHAR(40)  NOT NULL,
    params         JSONB        NOT NULL,
    train_size     INT          NOT NULL,
    test_size      INT          NOT NULL,
    accuracy       DOUBLE PRECISION,
    precision_     DOUBLE PRECISION,
    recall         DOUBLE PRECISION,
    f1             DOUBLE PRECISION,
    error_rate     DOUBLE PRECISION,
    query_seconds  DOUBLE PRECISION,              -- time to pull features from DB
    train_seconds  DOUBLE PRECISION,
    created_at     TIMESTAMP    NOT NULL DEFAULT now()
);

CREATE TABLE anomaly_predictions (
    run_id          INT     NOT NULL REFERENCES model_runs(run_id) ON DELETE CASCADE,
    transaction_id  BIGINT  NOT NULL REFERENCES transactions(transaction_id),
    anomaly_score   DOUBLE PRECISION NOT NULL,    -- higher = more suspicious
    is_anomaly      BOOLEAN NOT NULL,
    data_split      VARCHAR(5) NOT NULL CHECK (data_split IN ('train','test')),
    PRIMARY KEY (run_id, transaction_id)
);

CREATE INDEX idx_pred_flagged ON anomaly_predictions (run_id, is_anomaly, anomaly_score DESC);

-- ---------------------------------------------------------------------
-- 3) Same transactions stored as JSON documents (for the
--    "relational vs document structure" comparison)
-- ---------------------------------------------------------------------
CREATE TABLE transactions_json (
    transaction_id BIGINT PRIMARY KEY,
    doc            JSONB  NOT NULL
);

CREATE TABLE structure_benchmark (
    bench_id        SERIAL PRIMARY KEY,
    structure       VARCHAR(20) NOT NULL,        -- 'relational' or 'jsonb'
    rows_returned   INT,
    median_seconds  DOUBLE PRECISION,
    storage_mb      DOUBLE PRECISION,
    f1              DOUBLE PRECISION,
    created_at      TIMESTAMP NOT NULL DEFAULT now()
);

-- ---------------------------------------------------------------------
-- 4) Convenience view used by the dashboard
-- ---------------------------------------------------------------------
CREATE VIEW v_flagged_transactions AS
SELECT p.run_id,
       t.transaction_id,
       c.full_name,
       c.home_country,
       m.name      AS merchant,
       m.category,
       t.amount,
       t.tx_time,
       t.country,
       t.channel,
       p.anomaly_score,
       p.is_anomaly,
       t.is_fraud
FROM anomaly_predictions p
JOIN transactions t ON t.transaction_id = p.transaction_id
JOIN customers    c ON c.customer_id    = t.customer_id
JOIN merchants    m ON m.merchant_id    = t.merchant_id;
