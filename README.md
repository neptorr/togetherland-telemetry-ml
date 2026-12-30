# Togetherland Telemetry & ML Pipeline

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![CI](https://github.com/neptorr/togetherland-telemetry-ml/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Data](https://img.shields.io/badge/Live%20Events-87%2C092-0ea5e9)

An end-to-end **game telemetry, spatial analytics, and machine learning pipeline** built on real live gameplay data from **`[ RELAPSE ] Togetherland | CH 1`** (Roblox).

I built this as a hands-on Data Science & AI project to practice real data engineering, clustering, churn modeling, explainability (`SHAP`), and A/B testing on live player behavior instead of only toy CSV datasets.

> **Privacy note:** Raw player telemetry (`events.jsonl`, `*.parquet`) and API keys are excluded via `.gitignore`. All charts below use anonymized aggregates (`player_hash` is a salted FNV-1a hash — no real Roblox `UserId`s are ever stored).

---

## Live Dataset Snapshot

| Metric | Value |
| :--- | :--- |
| **Total rows captured** | **87,092** |
| **Unique sessions** | **293** |
| **Unique anonymized players** | **81** |
| **Capture window** | ~49.5 hours (`2026-12-28` → `2026-12-30 UTC`) |
| **JSONL → Parquet compression** | `30.4 MB` → **`1.79 MB`** (**16.9× smaller**) |
| **Social proximity (`nearby_players > 0`)** | **75.7%** of all position samples (`62,918 / 83,134`) |
| **Main Hub share** | **97.3%** (`84,741` rows), followed by `CozyIsland` (`1,127`) |

![Togetherland Live Telemetry Overview](assets/telemetry_overview.png)

---

## Key Findings & Real ML Results

### 1. Spatial Hangout Discovery (`DBSCAN`)
Running `DBSCAN` (`eps=22 studs, min_samples=25`) on live Main Island coordinates automatically discovers **57 dense hangout clusters** (`3,056` wanderer/noise points), revealing the top organic gathering spots without needing to hard-code `K` like K-Means.

### 2. Early Drop-Off Model & Target Leakage Catch (`RandomForest` + `SHAP`)
Splitting by `player_hash` (`GroupShuffleSplit`) to prevent player leakage, my first churn model achieved a suspicious **`ROC-AUC = 1.000`**. Inspecting `SHAP` immediately caught why:
- **`early_step`** dominated with mean `|SHAP| = 0.475` (every other feature was `≤ 0.011`) — a classic **target-leakage proxy**, because returning players *already* have `StoryStep >= 5` saved at `ts = 0`!
- After removing `early_step` to train a **leakage-free behavioral model**, honest performance dropped to **`ROC-AUC = 0.674`**, and real behavioral signals emerged:
  - `avg_nearby` (`0.054` mean `|SHAP|`) — social players stay longer
  - `x_spread` (`0.047`) & `z_spread` (`0.017`) — early movement/exploration
  - `early_samples` (`0.042`) — early session engagement

![Stage 3 ML — DBSCAN Hangout Discovery & Churn Leakage Audit](assets/stage3_ml_summary.png)

![Stage 4 — SHAP Explainability: Diagnosing Target Leakage](assets/stage4_shap_importance.png)

### 3. Product Insights from the Live Logs
- **Storyline Step 1 bottleneck:** Step 1 accounts for the bulk of position dwell time (`60,247` rows across all samples) and triggered **626 `stuck` hints** from *Rain* (56.7% of all `1,104` hints).
- **Power analysis for A/B test:** Detecting a `+10 pp` lift (`40% → 50%` Step 1 completion, `α = 0.05`, `80%` power) requires **~388 players per variant (`776` total)**.
- **Guitar dominates live music:** `347 / 372` plays (`Guitar / Hindi`: 180, `Guitar / English`: 136 vs. `DJZone`: 25).
- **Top themes:** `Night` (163), `Aurora Borealis` (69), `Aurora Nights` (30), `Sakura` (18), `Sunset` (13).

### 4. Data-Quality Notes (Caught in Audit)
- `AFK` samples logged `0 (0.0%)` — `AFKHandler` likely uses a different attribute name than `IsAFK`.
- Story steps `4` and `5` have `0` rows in this window (jumps from Step `3 → 6`), worth auditing in the storyline script.

---

## Architecture

```text
Roblox Studio / Live Servers (Luau)
  └── SpatialTelemetryLogger (5s poll + discrete event hooks, 30s batch flush)
        ▼
Supabase PostgreSQL (`public.telemetry_events`, RLS enabled, JSONB `meta`)
        ▼
Python Pipeline
  ├── stage4_pull_from_supabase.py     — paginated REST pull → JSONL + Parquet (16.9× smaller)
  ├── stage2_eda_spatial.py            — float cleaning, speed/teleport anomaly check, dwell-time map
  ├── stage3_ml_hangouts_and_churn.py  — DBSCAN hangout clustering + player-split RandomForest churn
  ├── stage4_explain_and_abtest.py     — SHAP global/local explanations + z-test & power analysis
  ├── generate_assets.py               — generates anonymized aggregate charts in assets/
  └── collector.py                     — optional FastAPI collector if self-hosting
```

---

## Running Locally

```powershell
pip install -r requirements.txt

# 1. Pull live telemetry from Supabase (optional — requires your own key)
$env:SUPABASE_KEY="YOUR_SUPABASE_KEY"
python stage4_pull_from_supabase.py

# 2. Run EDA, ML, Explainability & A/B test scripts
python stage2_eda_spatial.py
python stage3_ml_hangouts_and_churn.py
python stage4_explain_and_abtest.py

# 3. Regenerate README charts (requires data/events.jsonl)
python generate_assets.py
```

---

## Related Repo
- **Recommendation System (separate project):** https://github.com/neptorr/togetherland-recommender

## License
Licensed under the [MIT License](LICENSE).
