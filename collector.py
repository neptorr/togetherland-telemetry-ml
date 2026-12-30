"""
Togetherland Live Telemetry Collector (FastAPI)
-----------------------------------------------
Receives batched JSON rows from ServerScriptService.SpatialTelemetryLogger
and appends them to data/events.jsonl (JSON Lines format).

Run locally:
    pip install -r requirements.txt
    uvicorn collector:app --host 0.0.0.0 --port 8000

Then (when testing with a public tunnel like ngrok/cloudflared or deployed host):
    1. In Roblox Studio -> Game Settings -> Security -> Enable HTTP Requests
    2. In SpatialTelemetryLogger:
         HTTP_ENABLED = true
         HTTP_ENDPOINT = "https://<your-url>/events"
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
EVENTS_FILE = DATA_DIR / "events.jsonl"

# Required shared secret token loaded from environment (fail closed if unset).
INGEST_TOKEN = os.environ.get("INGEST_TOKEN", "").strip()

app = FastAPI(title="Togetherland Telemetry Collector", version="1.0")


class EventBatch(BaseModel):
    rows: List[Dict[str, Any]]


@app.get("/health")
def health():
    return {"status": "ok", "events_file": str(EVENTS_FILE)}


@app.get("/stats")
def stats():
    if not EVENTS_FILE.exists():
        return {"total_rows": 0}
    with EVENTS_FILE.open("r", encoding="utf-8") as f:
        count = sum(1 for _ in f)
    return {"total_rows": count}


@app.post("/events")
def ingest_events(batch: EventBatch, x_ingest_token: str = Header(default="")):
    token = os.environ.get("INGEST_TOKEN", INGEST_TOKEN).strip()
    if not token:
        raise HTTPException(
            status_code=503,
            detail="Collector authentication is not configured (set INGEST_TOKEN env var).",
        )
    if x_ingest_token != token:
        raise HTTPException(status_code=401, detail="Invalid ingest token")

    # Append each row as one JSON line (safe, fast, streaming-friendly)
    with EVENTS_FILE.open("a", encoding="utf-8") as f:
        for row in batch.rows:
            f.write(json.dumps(row) + "\n")

    return {"accepted": len(batch.rows)}
