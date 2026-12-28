"""
Stage 4A: Pull Live Telemetry From Supabase -> Local Parquet + JSONL
--------------------------------------------------------------------
What you learn here:
  1. Never hardcode API keys in Python — load from environment variable
  2. Paginate REST API responses cleanly (PostgREST defaults to 1,000 rows/page)
  3. Archive to Parquet (columnar, ~10x smaller than Postgres/CSV, super fast in pandas)
  4. Write data/events.jsonl so Stage 3 ML automatically runs on LIVE data

Usage (PowerShell):
    $env:SUPABASE_KEY="YOUR_SECRET_OR_SERVICE_ROLE_KEY"
    python stage4_pull_from_supabase.py
"""

import json
import os
from pathlib import Path

import pandas as pd
import requests

SUPABASE_URL = "https://wmgdltbfmofpxmbeeqlw.supabase.co"
TABLE_NAME = "telemetry_events"
PAGE_SIZE = 1000

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
JSONL_PATH = DATA_DIR / "events.jsonl"
PARQUET_PATH = DATA_DIR / "telemetry_archive.parquet"


def fetch_all_rows(api_key: str) -> list[dict]:
    url = f"{SUPABASE_URL}/rest/v1/{TABLE_NAME}"
    headers = {
        "apikey": api_key,
        "Authorization": f"Bearer {api_key}",
    }
    all_rows = []
    offset = 0

    while True:
        params = {
            "select": "*",
            "order": "id.asc",
            "limit": PAGE_SIZE,
            "offset": offset,
        }
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break

        all_rows.extend(batch)
        print(f"Fetched {len(batch)} rows (total: {len(all_rows)})")
        if len(batch) < PAGE_SIZE:
            break
        offset += PAGE_SIZE

    return all_rows


def main():
    api_key = os.environ.get("SUPABASE_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "Missing SUPABASE_KEY environment variable.\n"
            'In PowerShell run:\n  $env:SUPABASE_KEY="your_key"\n  python stage4_pull_from_supabase.py'
        )

    rows = fetch_all_rows(api_key)
    if not rows:
        print("No rows found in telemetry_events yet.")
        return

    # 1. Save JSONL (picked up automatically by stage3_ml_hangouts_and_churn.py)
    with JSONL_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    # 2. Save compressed Parquet archive (columnar analytics format)
    df = pd.DataFrame(rows)
    df.to_parquet(PARQUET_PATH, index=False)

    print("\n--- Pull Complete ---")
    print(f"Rows saved:   {len(df)}")
    print(f"Sessions:     {df['session_id'].nunique()}")
    print(f"Players:      {df['player_hash'].nunique()}")
    print(f"Events:\n{df['event_type'].value_counts().to_string()}")
    print(f"\nSaved JSONL:   {JSONL_PATH}")
    print(f"Saved Parquet: {PARQUET_PATH} ({PARQUET_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
