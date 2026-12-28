# Togetherland Telemetry & ML Pipeline

A student Data Science & AI project where I built an end-to-end telemetry and ML pipeline using real gameplay data from my Roblox game **`[ RELAPSE ] Togetherland | CH 1`**.

I built this to practice data engineering, exploratory spatial analysis, clustering, churn modeling, explainability, and A/B testing on a real dataset instead of only toy CSVs.

## How It Works

```text
Roblox Studio / Live Servers (Luau)
  └── SpatialTelemetryLogger (samples every 5s + event listeners, batches every 30s)
        ▼
Supabase PostgreSQL (`public.telemetry_events`, RLS enabled, JSONB `meta`)
        ▼
Python Scripts
  ├── stage2_eda_spatial.py            — cleans float noise, flags teleports/speed spikes, plots dwell-time maps
  ├── stage3_ml_hangouts_and_churn.py  — DBSCAN hangout clustering + player-split RandomForest churn baseline
  ├── stage4_pull_from_supabase.py     — pulls live rows via REST into JSONL + compressed Parquet (~7.5x smaller)
  ├── stage4_explain_and_abtest.py     — SHAP feature explanations + two-proportion z-test & power analysis
  └── collector.py                     — optional FastAPI collector if self-hosting
```

## What I Learned Building This
- Designing a flat, tidy event schema and combining polling (`pos_sample`) with discrete event logging (`story_step`, `realm_change`, `fish_caught`, `shooter_match`, `music_play`, `theme_change`, `gamepass_purchase`, `guide_hint`, `guide_chat`, `photo_sent_ai`, `place_invite_*`).
- Anonymizing `UserId`s with a salted FNV-1a hash (`player_hash`) so datasets never expose real player IDs.
- Avoiding target leakage by predicting early drop-off only from early-session features (`ts <= 16s`) and splitting by `player_hash` with `GroupShuffleSplit`.
- Using Parquet for local archiving (~7.5× smaller than JSONL on the first capture).
- Passing API keys via environment variables (`$env:SUPABASE_KEY`) instead of hardcoding them.

## Running Locally

```powershell
pip install -r requirements.txt

# Pull live data from Supabase
$env:SUPABASE_KEY="YOUR_SUPABASE_KEY"
python stage4_pull_from_supabase.py

# Run EDA, ML, Explainability & A/B test scripts
python stage2_eda_spatial.py
python stage3_ml_hangouts_and_churn.py
python stage4_explain_and_abtest.py
```

## Related Repo
- Recommendation System (separate project): https://github.com/neptorr/togetherland-recommender

## License
Licensed under the [MIT License](LICENSE).
