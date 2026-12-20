-- =====================================================================
-- Feature extraction query: the model reads its input DIRECTLY from
-- PostgreSQL with this query (no CSV export). Feature engineering is
-- done inside the database with JOINs and window functions.
-- =====================================================================
SELECT
    t.transaction_id,
    t.amount::float8                                              AS amount,
    -- how unusual is this amount for THIS customer?
    (t.amount / AVG(t.amount) OVER w_cust)::float8                AS amount_ratio,
    ((t.amount - AVG(t.amount) OVER w_cust)
        / NULLIF(STDDEV_POP(t.amount) OVER w_cust, 0))::float8    AS amount_zscore,
    EXTRACT(HOUR FROM t.tx_time)::int                             AS tx_hour,
    (EXTRACT(HOUR FROM t.tx_time) < 6)::int                       AS is_night,
    (t.country <> c.home_country)::int                            AS is_foreign,
    t.channel,
    -- seconds since the same customer's previous transaction
    EXTRACT(EPOCH FROM t.tx_time - LAG(t.tx_time) OVER w_time)::float8
                                                                  AS secs_since_prev,
    -- number of transactions by the customer in the last 10 minutes
    COUNT(*) OVER (PARTITION BY t.customer_id ORDER BY t.tx_time
                   RANGE BETWEEN INTERVAL '10 minutes' PRECEDING AND CURRENT ROW)::int
                                                                  AS tx_last_10min,
    -- how often this customer has used this device (new device => small)
    COUNT(*) OVER (PARTITION BY t.customer_id, t.device_id)::int  AS device_usage,
    m.category,
    t.is_fraud::int                                               AS label   -- evaluation only
FROM transactions t
JOIN customers c ON c.customer_id = t.customer_id
JOIN merchants m ON m.merchant_id = t.merchant_id
WINDOW w_cust AS (PARTITION BY t.customer_id),
       w_time AS (PARTITION BY t.customer_id ORDER BY t.tx_time)
ORDER BY t.transaction_id;
