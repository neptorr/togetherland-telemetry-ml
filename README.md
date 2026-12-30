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

## What the Data Actually Showed

- **It’s a social hangout first:** 75.7% of playtime happened near another player, and being around others was the strongest honest predictor of sticking past Step 5.
- **Step 1 is where players get stuck:** Most dwell time sat on Step 1, and Rain fired 626 `stuck` hints there (over half of all hints). Making Step 1 clearer is the easiest win to test next.
- **Players rarely leave the Main Hub:** 97.3% of rows were on `Main`, with `CozyIsland` leading the side islands. Better signposts or quick nudges could drive more exploration.
- **Guitar carries the music:** 347 of 372 music plays (93%) came from Guitar (Hindi and English), while `DJZone` had 25 and `PavilionPiano` had 0.
- **Two quick bugs caught for free:** `is_afk` stayed at 0% (likely a mismatched attribute name in `AFKHandler`), and Story Steps 4–5 had 0 rows in this window.

---

## Key Findings & Real ML Results

### 1. Spatial Hangout Discovery (`DBSCAN`)
Running `DBSCAN` (`eps=22 studs, min_samples=25`) on live Main Island coordinates automatically discovers **57 dense hangout clusters** (`3,056` wanderer/noise points), revealing the top organic gathering spots without needing to hard-code `K` like K-Means.

### 2. Early Drop-Off Model & Target Leakage Catch (`RandomForest` + `LogisticRegression` + `SHAP`)
Splitting by `player_hash` to prevent player leakage, my first model achieved a suspicious **`ROC-AUC = 1.000`**. Inspecting `SHAP` immediately caught why:
- **`early_step`** dominated with mean `|SHAP| = 0.475` (every other feature was `≤ 0.011`) — a classic **target-leakage proxy**, because returning players *already* have `StoryStep >= 5` saved at `ts = 0`!
- After removing `early_step`, a single `GroupShuffleSplit` gave **`ROC-AUC = 0.674`**, showing `avg_nearby` (`0.054`), `x_spread` (`0.047`), and `early_samples` (`0.042`) as the top behavioral signals.
- **Checking variance with 5-fold `StratifiedGroupKFold` (`n_sessions=292, n_players=81`):**
  - `LogisticRegression` baseline: **`0.541 ± 0.112`** (player-cluster 95% CI: `[0.295, 0.638]`)
  - `RandomForest`: **`0.568 ± 0.120`** (player-cluster 95% CI: `[0.323, 0.723]`)
  - Player-level cluster bootstrap keeps each player’s sessions together, giving a much wider — and more honest — CI than resampling sessions independently. Both intervals span `0.50`, so **neither model is ready to deploy** and the `+0.027` gap isn't convincing.
- **Aligned OOF `SHAP` (`explain_and_abtest.py`, same 5-fold CV):** `avg_nearby` (`0.040`), `z_spread` (`0.040`), `max_nearby` (`0.038`), `early_samples` (`0.037`), `x_spread` (`0.034`), `unique_realms` (`0.000`).

![DBSCAN Hangout Discovery & Churn Leakage Audit](assets/ml_hangouts_churn.png)

![SHAP Explainability: Diagnosing Target Leakage](assets/shap_leakage_audit.png)

### 3. Product Insights & Experiment Design
- **Storyline Step 1 bottleneck:** Step 1 accounts for the bulk of position dwell time (`57,709` `pos_sample` rows) and triggered **626 `stuck` hints** from *Rain* (56.7% of all `1,104` hints).
- **Power analysis for planned A/B test (not yet run):** Detecting a `+10 pp` lift (`40% → 50%` Step 1 completion, `α = 0.05`, `80%` power) requires **~388 players per variant (`776` total)**. The counts in `explain_and_abtest.py` (`n=400/variant`) are **illustrative example numbers**, not live experiment results.
- **Guitar dominates live music:** `347 / 372` plays (`Guitar / Hindi`: 180, `Guitar / English`: 136 vs. `DJZone`: 25).
- **Top themes:** `Night` (163), `Aurora Borealis` (69), `Aurora Nights` (30), `Sakura` (18), `Sunset` (13).

### 4. Limitations & Next Steps
- **Small effective sample size:** 87,092 events come from only **81 unique players** — player-level generalization is limited until far more players are collected.
- **Target proxy vs. true churn:** `final_step < 5` measures **storyline drop-off**, not true retention. A social player who never touches the storyline is labeled as dropped. Next step: redefine churn with a real inactivity window (e.g., 7-day no-return) once multi-week data accumulates.
- **A/B test is design-only:** Live randomization needs persistent player-level assignment (`player_hash % 2`) to prevent cross-variant contamination.
- **Data-quality catches:** `is_afk` logged `0 (0.0%)` (check `AFKHandler` attribute name), and Story Steps `4–5` have `0` rows in this window.
- **Collector security:** `collector.py` fails closed (`503` if `INGEST_TOKEN` is unset, `401` on invalid token).

---

## Architecture

```text
Roblox Studio / Live Servers (Luau)
  └── SpatialTelemetryLogger (5s poll + discrete event hooks, 30s batch flush)
        ▼
Supabase PostgreSQL (`public.telemetry_events`, RLS enabled, JSONB `meta`)
        ▼
Python Pipeline
  ├── pull_supabase.py         — paginated REST pull → JSONL + Parquet (16.9× smaller)
  ├── eda_spatial.py           — float cleaning, speed/teleport anomaly check, dwell-time map
  ├── train_hangouts_churn.py  — DBSCAN hangout clustering + player-split RandomForest churn
  ├── explain_and_abtest.py    — SHAP global/local explanations + z-test & power analysis
  ├── generate_assets.py       — generates anonymized aggregate charts in assets/
  └── collector.py             — optional FastAPI collector if self-hosting
```

---

## Running Locally

```powershell
pip install -r requirements.txt

# 1. Pull live telemetry from Supabase (optional — requires your own URL & key)
$env:SUPABASE_URL="https://<your-project>.supabase.co"
$env:SUPABASE_KEY="YOUR_SUPABASE_KEY"
python pull_supabase.py

# 2. Run EDA, ML, Explainability & A/B test scripts
python eda_spatial.py
python train_hangouts_churn.py
python explain_and_abtest.py

# 3. Regenerate README charts (requires data/events.jsonl)
python generate_assets.py
```

---

## Related Repo
- **Recommendation System (separate project):** https://github.com/neptorr/togetherland-recommender

## License
Licensed under the [MIT License](LICENSE).
