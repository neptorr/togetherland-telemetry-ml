# Togetherland — Telemetry & ML Pipeline

End-to-end **Data Engineering, Machine Learning & Experimentation** pipeline built on real telemetry from the Roblox experience **`[ RELAPSE ] Togetherland | CH 1`**.

## Architecture

```text
Roblox Studio / Live Servers (Luau)
  └── SpatialTelemetryLogger (0.2 Hz sampling + discrete event listeners + 30s batched POST)
        │  Events: session_start/end, pos_sample, realm_change, story_step,
        │          shooter_match_start/end, fish_caught, music_play,
        │          theme_change, gamepass_purchase, guide_hint, guide_chat,
        │          photo_sent_ai, place_invite_sent/accepted/rejected
        ▼
Supabase PostgreSQL (`public.telemetry_events`, RLS enabled, JSONB `meta`)
        │
        ▼
Python DS/AI Pipeline
  ├── stage2_eda_spatial.py            — float cleaning, teleport/speed anomaly detection, dwell-time maps
  ├── stage3_ml_hangouts_and_churn.py  — DBSCAN hangout discovery + GroupShuffleSplit RandomForest churn model
  ├── stage4_pull_from_supabase.py     — paginated REST pull -> JSONL + compressed Parquet (~7.5x smaller)
  ├── stage4_explain_and_abtest.py     — global/local SHAP explainability + A/B test z-test & power analysis
  └── collector.py                     — optional FastAPI ingestion collector
```

## Key Data Science & Engineering Practices
- **Privacy by design:** Anonymized player IDs using a salted **FNV-1a** hash (`player_hash`) — no raw `UserId`s stored or committed.
- **No target leakage:** Churn model trains strictly on early-session features (`ts <= 16s`) and uses **player-level `GroupShuffleSplit`**.
- **Columnar storage efficiency:** Weekly archive to `.parquet` achieved **7.5× smaller** footprint than raw JSONL.
- **Safe secrets handling:** All API credentials are passed via `$env:SUPABASE_KEY` environment variable, never hardcoded in Python.

## Quickstart

```powershell
pip install -r requirements.txt

# 1. Pull live data from Supabase
$env:SUPABASE_KEY="YOUR_SUPABASE_SERVICE_ROLE_OR_SECRET_KEY"
python stage4_pull_from_supabase.py

# 2. Run EDA, ML, Explainability & A/B testing
python stage2_eda_spatial.py
python stage3_ml_hangouts_and_churn.py
python stage4_explain_and_abtest.py
```

## Related Project
- Separate **Recommendation System** repository: `togetherland-recommender` (Implicit-Feedback Item-CF + `TruncatedSVD` + `HitRate@3`).

## Author
**Aryan Kumar** (`@neptorr`)
