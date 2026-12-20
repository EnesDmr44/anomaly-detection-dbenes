-- Same features as features.sql, but read from the JSONB document table.
-- Each document embeds the customer and merchant (denormalized, MongoDB-style),
-- so no JOINs are needed, but every field must be extracted and cast from JSON.
WITH t AS (
    SELECT transaction_id,
           (doc->>'customer_id')::int            AS customer_id,
           (doc->>'amount')::numeric             AS amount,
           (doc->>'tx_time')::timestamp          AS tx_time,
           doc->>'country'                       AS country,
           doc->'customer'->>'home_country'      AS home_country,
           doc->>'channel'                       AS channel,
           doc->>'device_id'                     AS device_id,
           doc->'merchant'->>'category'          AS category,
           (doc->>'is_fraud')::boolean           AS is_fraud
    FROM transactions_json
)
SELECT
    transaction_id,
    amount::float8                                                AS amount,
    (amount / AVG(amount) OVER w_cust)::float8                    AS amount_ratio,
    ((amount - AVG(amount) OVER w_cust)
        / NULLIF(STDDEV_POP(amount) OVER w_cust, 0))::float8      AS amount_zscore,
    EXTRACT(HOUR FROM tx_time)::int                               AS tx_hour,
    (EXTRACT(HOUR FROM tx_time) < 6)::int                         AS is_night,
    (country <> home_country)::int                                AS is_foreign,
    channel,
    EXTRACT(EPOCH FROM tx_time - LAG(tx_time) OVER w_time)::float8 AS secs_since_prev,
    COUNT(*) OVER (PARTITION BY customer_id ORDER BY tx_time
                   RANGE BETWEEN INTERVAL '10 minutes' PRECEDING AND CURRENT ROW)::int
                                                                  AS tx_last_10min,
    COUNT(*) OVER (PARTITION BY customer_id, device_id)::int      AS device_usage,
    category,
    is_fraud::int                                                 AS label
FROM t
WINDOW w_cust AS (PARTITION BY customer_id),
       w_time AS (PARTITION BY customer_id ORDER BY tx_time)
ORDER BY transaction_id;
