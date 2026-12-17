import json
import math
import pickle
import traceback
import pandas as pd
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse

app = FastAPI(title="Credit Risk Intelligence")

# Load human-readable customer details
customers_df = pd.read_csv("models/customer.csv.gz")
customers_df["Customer"] = customers_df["Customer"].astype(str).str.strip()
customers_df = customers_df.drop_duplicates(subset=["Customer"], keep="first").set_index("Customer")

# Load exact notebook-encoded features
encoded_df = pd.read_csv("models/customer_encoded.csv.gz")
encoded_df["Customer"] = encoded_df["Customer"].astype(str).str.strip()
encoded_df = encoded_df.drop_duplicates(subset=["Customer"], keep="first").set_index("Customer")

with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/model_columns.json", "r") as f:
    raw_columns = json.load(f)

FEATURE_COLUMNS = [col for col in raw_columns if col != "Customer"]

# Class 0 = Good, Class 1 = Bad
BAD_CLASS_IDX = 1
THRESHOLD = 0.10
N_SAMPLES = len(customers_df)

BASE_STYLES = """
<style>
  :root {
    --bg: #f1f5f9;
    --surface: #ffffff;
    --text: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --primary: #2563eb;
    --primary-hover: #1d4ed8;
    --good-bg: #ecfdf5;
    --good-border: #a7f3d0;
    --good-text: #065f46;
    --good-accent: #10b981;
    --bad-bg: #fef2f2;
    --bad-border: #fecaca;
    --bad-text: #991b1b;
    --bad-accent: #ef4444;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    padding: 36px 16px;
  }
  .container { max-width: 860px; margin: 0 auto; }
  .header { margin-bottom: 24px; }
  .header h1 { font-size: 26px; font-weight: 700; letter-spacing: -0.02em; }
  .header p { color: var(--muted); font-size: 14px; margin-top: 4px; }
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 24px;
    box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
    margin-bottom: 20px;
  }
  .search-row { display: flex; gap: 12px; flex-wrap: wrap; }
  .search-row input {
    flex: 1;
    min-width: 220px;
    padding: 12px 16px;
    font-size: 15px;
    border: 1px solid var(--border);
    border-radius: 10px;
    outline: none;
    transition: border-color 0.2s, box-shadow 0.2s;
  }
  .search-row input:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
  }
  .btn {
    background: var(--primary);
    color: #fff;
    border: none;
    padding: 12px 24px;
    font-size: 15px;
    font-weight: 600;
    border-radius: 10px;
    cursor: pointer;
    transition: background 0.2s;
  }
  .btn:hover { background: var(--primary-hover); }
  .chips { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-top: 14px; }
  .chips span { font-size: 13px; color: var(--muted); }
  .chip {
    background: #f8fafc;
    border: 1px solid var(--border);
    color: var(--text);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    cursor: pointer;
    transition: all 0.15s;
  }
  .chip:hover { background: #eff6ff; border-color: #93c5fd; color: var(--primary); }
  .verdict-banner {
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 20px;
    border: 1px solid;
  }
  .verdict-good { background: var(--good-bg); border-color: var(--good-border); color: var(--good-text); }
  .verdict-bad { background: var(--bad-bg); border-color: var(--bad-border); color: var(--bad-text); }
  .verdict-top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  .badge {
    display: inline-block;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #fff;
  }
  .badge-good { background: var(--good-accent); }
  .badge-bad { background: var(--bad-accent); }
  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin-top: 18px;
  }
  .metric-box {
    background: rgba(255, 255, 255, 0.78);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .metric-label { font-size: 12px; font-weight: 600; text-transform: uppercase; opacity: 0.75; }
  .metric-value { font-size: 22px; font-weight: 700; margin-top: 4px; }
  .metric-sub { font-size: 12px; opacity: 0.8; margin-top: 2px; }
  .gauge-wrap { margin-top: 18px; }
  .gauge-labels { display: flex; justify-content: space-between; font-size: 12px; font-weight: 600; margin-bottom: 6px; }
  .gauge-track {
    position: relative;
    height: 12px;
    background: rgba(15, 23, 42, 0.1);
    border-radius: 999px;
    overflow: visible;
  }
  .gauge-fill { height: 100%; border-radius: 999px; transition: width 0.4s ease; }
  .gauge-marker {
    position: absolute;
    top: -4px;
    width: 3px;
    height: 20px;
    background: #0f172a;
    border-radius: 2px;
  }
  .table-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; }
  .table-header h3 { font-size: 17px; font-weight: 700; }
  .table-scroll {
    max-height: 420px;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 10px;
  }
  table { width: 100%; border-collapse: collapse; font-size: 14px; }
  thead th {
    position: sticky;
    top: 0;
    background: #f8fafc;
    text-align: left;
    padding: 12px 16px;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
  }
  tbody td { padding: 10px 16px; border-bottom: 1px solid var(--border); }
  tbody tr:nth-child(even) { background: #fafbfc; }
  tbody tr:hover { background: #f1f5f9; }
  .col-name { font-weight: 600; color: #334155; width: 45%; }
  .col-val { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: #0f172a; }
  .back-link {
    display: inline-block;
    margin-top: 8px;
    color: var(--primary);
    text-decoration: none;
    font-weight: 600;
    font-size: 14px;
  }
  .back-link:hover { text-decoration: underline; }
</style>
"""


def render_search_card(current_id: str = "") -> str:
    sample_ids = encoded_df.index[:6].tolist()
    chips_html = "".join(
        f"<button type='button' class='chip' onclick=\"document.getElementById('customer_id').value='{sid}'\">{sid}</button>"
        for sid in sample_ids
    )
    return f"""
    <div class="card">
      <form method="post" action="/predict">
        <div class="search-row">
          <input type="text" id="customer_id" name="customer_id" value="{current_id}"
                 placeholder="Enter Customer ID (e.g. {sample_ids[0]})" required />
          <button type="submit" class="btn">Evaluate Risk</button>
        </div>
        <div class="chips">
          <span>Quick fill:</span>
          {chips_html}
        </div>
      </form>
    </div>
    """


@app.get("/", response_class=HTMLResponse)
def home():
    return f"""
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>Credit Risk Assessment</title>
        {BASE_STYLES}
      </head>
      <body>
        <div class="container">
          <div class="header">
            <h1>Credit Risk Assessment</h1>
            <p>Enter a Customer ID to inspect account records, default probability, and risk classification.</p>
          </div>
          {render_search_card()}
        </div>
      </body>
    </html>
    """


@app.post("/predict", response_class=HTMLResponse)
def predict(customer_id: str = Form(...)):
    try:
        cid = customer_id.strip()

        if cid not in encoded_df.index:
            return f"""
            <!DOCTYPE html>
            <html>
              <head>
                <meta charset="utf-8" />
                <title>Customer Not Found</title>
                {BASE_STYLES}
              </head>
              <body>
                <div class="container">
                  <div class="header">
                    <h1>Credit Risk Assessment</h1>
                  </div>
                  {render_search_card(cid)}
                  <div class="verdict-banner verdict-bad">
                    <h3>Customer ID '{cid}' Not Found</h3>
                    <p style="margin-top: 6px; font-size: 14px;">Please verify the ID or select one of the sample IDs above.</p>
                  </div>
                </div>
              </body>
            </html>
            """

        if hasattr(model, "feature_names_") and model.feature_names_ is not None:
            expected_cols = list(model.feature_names_)
        else:
            expected_cols = FEATURE_COLUMNS

        row_features = encoded_df.loc[[cid]].copy()
        if "Customer" in expected_cols and "Customer" not in row_features.columns:
            row_features["Customer"] = cid

        encoded_row = row_features.reindex(columns=expected_cols, fill_value=0)

        probs = model.predict_proba(encoded_row)[0]
        raw_risk = float(probs[BAD_CLASS_IDX])

        z = 1.96
        se = math.sqrt((raw_risk * (1 - raw_risk)) / max(N_SAMPLES, 1))
        ci_low = max(0.0, raw_risk - z * se)
        ci_high = min(1.0, raw_risk + z * se)

        if raw_risk < THRESHOLD:
            verdict = "Good Profile"
            banner_cls = "verdict-good"
            badge_cls = "badge-good"
            bar_color = "var(--good-accent)"
        else:
            verdict = "Bad Profile"
            banner_cls = "verdict-bad"
            badge_cls = "badge-bad"
            bar_color = "var(--bad-accent)"

        fill_pct = min(max(raw_risk * 100, 1.5), 100.0)
        thresh_pct = THRESHOLD * 100

        display_row = customers_df.loc[[cid]] if cid in customers_df.index else encoded_row
        feature_count = display_row.shape[1]
        details_rows = "".join(
            f"<tr><td class='col-name'>{col}</td><td class='col-val'>{val}</td></tr>"
            for col, val in display_row.iloc[0].items()
        )

        return f"""
        <!DOCTYPE html>
        <html>
          <head>
            <meta charset="utf-8" />
            <meta name="viewport" content="width=device-width, initial-scale=1" />
            <title>Customer {cid} — Risk Report</title>
            {BASE_STYLES}
          </head>
          <body>
            <div class="container">
              <div class="header">
                <h1>Credit Risk Assessment</h1>
                <p>Evaluating Customer ID <b>{cid}</b> against CatBoost Credit Scoring Model</p>
              </div>

              {render_search_card(cid)}

              <div class="verdict-banner {banner_cls}">
                <div class="verdict-top">
                  <div>
                    <div style="font-size: 13px; font-weight: 600; opacity: 0.8;">FINAL VERDICT</div>
                    <h2 style="font-size: 28px; margin-top: 2px;">{verdict}</h2>
                  </div>
                  <span class="badge {badge_cls}">{verdict}</span>
                </div>

                <div class="metrics-grid">
                  <div class="metric-box">
                    <div class="metric-label">Raw Risk Score</div>
                    <div class="metric-value">{raw_risk * 100:.2f}%</div>
                    <div class="metric-sub">Probability: {raw_risk:.4f}</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">95% Confidence Interval</div>
                    <div class="metric-value">{ci_low * 100:.2f}% – {ci_high * 100:.2f}%</div>
                    <div class="metric-sub">[{ci_low:.4f}, {ci_high:.4f}]</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">Decision Threshold</div>
                    <div class="metric-value">{thresh_pct:.1f}%</div>
                    <div class="metric-sub">{"Below cutoff (Approved)" if raw_risk < THRESHOLD else "At/Above cutoff (Flagged)"}</div>
                  </div>
                </div>

                <div class="gauge-wrap">
                  <div class="gauge-labels">
                    <span>0% Risk</span>
                    <span>Cutoff: {thresh_pct:.0f}%</span>
                    <span>100% Risk</span>
                  </div>
                  <div class="gauge-track">
                    <div class="gauge-fill" style="width: {fill_pct:.1f}%; background: {bar_color};"></div>
                    <div class="gauge-marker" style="left: {thresh_pct:.1f}%;" title="Threshold {thresh_pct:.1f}%"></div>
                  </div>
                </div>
              </div>

              <div class="card">
                <div class="table-header">
                  <h3>Customer Record Details</h3>
                  <span style="font-size: 13px; color: var(--muted);">{feature_count} attributes</span>
                </div>
                <div class="table-scroll">
                  <table>
                    <thead>
                      <tr>
                        <th>Attribute</th>
                        <th>Recorded Value</th>
                      </tr>
                    </thead>
                    <tbody>
                      {details_rows}
                    </tbody>
                  </table>
                </div>
              </div>

              <a href="/" class="back-link">← Clear and return to home</a>
            </div>
          </body>
        </html>
        """
    except Exception:
        err_trace = traceback.format_exc()
        return f"""
        <html>
          <body style="font-family: sans-serif; max-width: 720px; margin: 40px auto;">
            <h3 style="color: #b00020;">Prediction Error Details</h3>
            <pre style="background: #f4f4f4; padding: 16px; border-radius: 6px; overflow-x: auto;">{err_trace}</pre>
            <a href="/">Back</a>
          </body>
        </html>
        """
