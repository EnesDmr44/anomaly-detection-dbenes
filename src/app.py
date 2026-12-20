"""Web dashboard - re-displays the model outputs stored in PostgreSQL.

Everything on the page is read from the model_runs, anomaly_predictions and
v_flagged_transactions tables (the results the model saved back to the DB).
A reviewer can also confirm or dismiss an alert; that feedback is written
to the database too.

Usage:
    python src/app.py        then open http://localhost:5050
"""
from flask import Flask, redirect, render_template_string, request, url_for

from db import get_connection, query_df

app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Anomaly Detection Dashboard</title>
<style>
 body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;margin:32px;color:#1d2433;background:#f6f7fb}
 h1{margin:0 0 4px} .sub{color:#667;margin-bottom:24px}
 .cards{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:24px}
 .card{background:#fff;border-radius:10px;padding:14px 18px;min-width:120px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
 .card b{display:block;font-size:24px} .card span{color:#667;font-size:13px}
 table{border-collapse:collapse;width:100%;background:#fff;border-radius:10px;overflow:hidden;
       box-shadow:0 1px 3px rgba(0,0,0,.08);margin-bottom:28px;font-size:14px}
 th,td{padding:8px 10px;border-bottom:1px solid #eceef3;text-align:left}
 th{background:#eef1f7} tr.sel{background:#fff7e0}
 .yes{color:#b42318;font-weight:600} .no{color:#067647}
 form.inline{display:inline} select,button{padding:5px 8px}
</style></head><body>
<h1>Transaction Anomaly Detection</h1>
<div class="sub">All numbers below are read from PostgreSQL (model_runs, anomaly_predictions).</div>

<form method="get">
 Model run:
 <select name="run" onchange="this.form.submit()">
 {% for r in runs.itertuples() %}
   <option value="{{r.run_id}}" {% if r.run_id==run.run_id %}selected{% endif %}>
     #{{r.run_id}} {{r.model_name}} ({{r.created}})</option>
 {% endfor %}
 </select>
</form><br>

<div class="cards">
 <div class="card"><b>{{ '%.3f'|format(run.accuracy) }}</b><span>Accuracy</span></div>
 <div class="card"><b>{{ '%.3f'|format(run.precision_) }}</b><span>Precision</span></div>
 <div class="card"><b>{{ '%.3f'|format(run.recall) }}</b><span>Recall</span></div>
 <div class="card"><b>{{ '%.3f'|format(run.f1) }}</b><span>F1-score</span></div>
 <div class="card"><b>{{ '%.3f'|format(run.error_rate) }}</b><span>Error rate</span></div>
 <div class="card"><b>{{ stats.flagged }}</b><span>Flagged transactions</span></div>
 <div class="card"><b>{{ '%.2f'|format(run.query_seconds) }}s</b><span>DB query time</span></div>
</div>

<h2>Most suspicious transactions (run #{{run.run_id}})</h2>
<table>
<tr><th>Tx ID</th><th>Customer</th><th>Merchant</th><th>Category</th><th>Amount</th><th>Time</th>
<th>Country</th><th>Channel</th><th>Score</th><th>True label</th><th>Review</th></tr>
{% for t in top.itertuples() %}
<tr>
 <td>{{t.transaction_id}}</td><td>{{t.full_name}}</td><td>{{t.merchant}}</td><td>{{t.category}}</td>
 <td>{{ '%.2f'|format(t.amount) }}</td><td>{{t.tx_time}}</td><td>{{t.country}}</td><td>{{t.channel}}</td>
 <td>{{ '%.3f'|format(t.anomaly_score) }}</td>
 <td class="{{ 'yes' if t.is_fraud else 'no' }}">{{ 'fraud' if t.is_fraud else 'normal' }}</td>
 <td>{% if t.review %}{{t.review}}{% else %}
   <form class="inline" method="post" action="{{ url_for('review') }}">
     <input type="hidden" name="run" value="{{run.run_id}}">
     <input type="hidden" name="tx" value="{{t.transaction_id}}">
     <button name="decision" value="confirmed">Confirm</button>
     <button name="decision" value="dismissed">Dismiss</button>
   </form>{% endif %}</td>
</tr>
{% endfor %}
</table>

<h2>All model runs</h2>
<table>
<tr><th>Run</th><th>Model</th><th>Train/Test</th><th>Accuracy</th><th>Precision</th><th>Recall</th>
<th>F1</th><th>Query (s)</th><th>Train (s)</th><th>Created</th></tr>
{% for r in runs.itertuples() %}
<tr class="{{ 'sel' if r.run_id==run.run_id else '' }}">
 <td>#{{r.run_id}}</td><td>{{r.model_name}}</td><td>{{r.train_size}}/{{r.test_size}}</td>
 <td>{{ '%.3f'|format(r.accuracy) }}</td><td>{{ '%.3f'|format(r.precision_) }}</td>
 <td>{{ '%.3f'|format(r.recall) }}</td><td>{{ '%.3f'|format(r.f1) }}</td>
 <td>{{ '%.2f'|format(r.query_seconds) }}</td><td>{{ '%.2f'|format(r.train_seconds) }}</td>
 <td>{{r.created}}</td>
</tr>
{% endfor %}
</table>

{% if bench is not none and len(bench) %}
<h2>Relational vs JSONB structure</h2>
<table>
<tr><th>Structure</th><th>Rows</th><th>Median query (s)</th><th>Storage (MB)</th><th>F1</th></tr>
{% for b in bench.itertuples() %}
<tr><td>{{b.structure}}</td><td>{{b.rows_returned}}</td><td>{{ '%.3f'|format(b.median_seconds) }}</td>
<td>{{ '%.2f'|format(b.storage_mb) }}</td><td>{{ '%.3f'|format(b.f1) }}</td></tr>
{% endfor %}
</table>
{% endif %}
</body></html>
"""


def ensure_review_table(conn):
    with conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS alert_reviews (
                           run_id INT, transaction_id BIGINT, decision VARCHAR(10),
                           reviewed_at TIMESTAMP DEFAULT now(),
                           PRIMARY KEY (run_id, transaction_id))""")
    conn.commit()


@app.route("/")
def index():
    conn = get_connection()
    ensure_review_table(conn)
    runs = query_df(conn, "SELECT *, to_char(created_at, 'YYYY-MM-DD HH24:MI') AS created "
                           "FROM model_runs ORDER BY run_id DESC")
    if runs.empty:
        conn.close()
        return "No model runs yet. Run: python src/train_detect.py"
    run_id = int(request.args.get("run", runs.iloc[0]["run_id"]))
    run = runs[runs["run_id"] == run_id].iloc[0]
    top = query_df(conn, """
        SELECT f.transaction_id, f.full_name, f.merchant, f.category, f.amount::float8 AS amount,
               to_char(f.tx_time, 'YYYY-MM-DD HH24:MI') AS tx_time, f.country, f.channel,
               f.anomaly_score, f.is_fraud, r.decision AS review
        FROM v_flagged_transactions f
        LEFT JOIN alert_reviews r ON r.run_id = f.run_id AND r.transaction_id = f.transaction_id
        WHERE f.run_id = %s AND f.is_anomaly
        ORDER BY f.anomaly_score DESC LIMIT 50""", (run_id,))
    stats = query_df(conn, "SELECT COUNT(*) FILTER (WHERE is_anomaly) AS flagged "
                           "FROM anomaly_predictions WHERE run_id = %s", (run_id,)).iloc[0]
    bench = query_df(conn, """SELECT DISTINCT ON (structure) * FROM structure_benchmark
                              ORDER BY structure, bench_id DESC""")
    conn.close()
    return render_template_string(PAGE, runs=runs, run=run, top=top, stats=stats, bench=bench, len=len)


@app.route("/review", methods=["POST"])
def review():
    conn = get_connection()
    ensure_review_table(conn)
    with conn.cursor() as cur:
        cur.execute("""INSERT INTO alert_reviews (run_id, transaction_id, decision) VALUES (%s, %s, %s)
                       ON CONFLICT (run_id, transaction_id) DO UPDATE SET decision = EXCLUDED.decision""",
                    (request.form["run"], request.form["tx"], request.form["decision"]))
    conn.commit()
    conn.close()
    return redirect(url_for("index", run=request.form["run"]))


if __name__ == "__main__":
    app.run(debug=True, port=5050)
