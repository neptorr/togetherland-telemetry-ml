# Togetherland — Data Science & AI Project Summary

**Last updated:** 2026-12-28
**Goal:** Learn MSc-level Data Science & AI hands-on using real live telemetry from **`[ RELAPSE ] Togetherland | CH 1`** (placeId: `90056001719766`, universeId: `10748703406`).

> **Security rule:** Never store Supabase secret / `service_role` keys in this file or in Git. Keys live only in `ServerScriptService.SpatialTelemetryLogger` (server-side) or the `$env:SUPABASE_KEY` environment variable when pulling data.

---

## 1. Architecture Overview

```text
Togetherland (Roblox Studio / Live Servers, Luau)
  ├── ServerScriptService.SpatialTelemetryLogger  (0.2 Hz / 5s poll + event listeners + 30s batch flush)
  ├── ServerScriptService.SpatialTelemetryEvent   (BindableEvent for rich JSONB events)
  ├── StorylineServer   -> StoryStep / StoryChapter attributes
  ├── FishingServer     -> FishCaughtSession attribute
  ├── MusicServer       -> music_play (DJZone)
  ├── PavilionPianoServer -> music_play (PavilionPiano)
  └── StarterPack.Gitar.ServerGitar -> music_play (Guitar + playlist)
          │
          ▼  HTTPS POST (batched every 30s, Prefer: return=minimal, ?columns=... for NULL safety)
Supabase PostgreSQL (`togetherland-telemetry`, ref: `wmgdltbfmofpxmbeeqlw`, Free tier 500 MB)
  └── public.telemetry_events (RLS enabled, service_role granted USAGE/INSERT/SELECT + sequence)
          │
          ▼  stage4_pull_from_supabase.py ($env:SUPABASE_KEY)
Local Python DS/AI Pipeline (`C:\Users\aryan\.gemini\antigravity\scratch\togetherland-ds\`)
  ├── data/events.jsonl              (streaming JSON Lines; auto-used by Stage 3 & Stage 4B)
  ├── data/telemetry_archive.parquet (compressed columnar archive — ~7.5x smaller than JSONL)
  ├── stage2_eda_spatial.py          (float cleaning, speed/teleport anomaly check, dwell-time map)
  ├── stage3_ml_hangouts_and_churn.py (DBSCAN hangout clustering + GroupShuffleSplit RandomForest)
  ├── stage4_pull_from_supabase.py   (paginated Supabase REST pull -> JSONL + Parquet)
  ├── stage4_explain_and_abtest.py   (SHAP global/local explainability + A/B test z-test & power)
  ├── stage5_recommender.py          (Hybrid Item-CF + TruncatedSVD implicit recommender + HitRate@3)
  └── collector.py                   (optional FastAPI receiver; not needed while using direct Supabase)
```

---

## 2. Islands / Realms Tracked (`classifyRealm`)

| Realm | Bounding Condition | Notes |
| :--- | :--- | :--- |
| **`Main`** | Default fallback | Spawn plaza, train platform, snow lanterns, café |
| **`Sakura`** | `X < -5000` and `Y > 1500` | Matches `LiveMapPositionServer` |
| **`CozyIsland`** | `X > 15000` and `Z > 15000` | Matches `LiveMapPositionServer` |
| **`RacingIsland`** | `7000 < X < 12000` and `8000 < Z < 12000` | `Racetrack`, `DesertRace`, `Race`, `Garage` |
| **`ShooterIsland`** | `-12000 < X < -8000` and `8000 < Z < 12000` | `SHOOTER_ISLAND_POS (-9934.5, 5, 10166.9)` |

---

## 3. Event Types Tracked (9 Total)

| `event_type` | Source | Key Details |
| :--- | :--- | :--- |
| `session_start` | `SpatialTelemetryLogger` | Emitted on `PlayerAdded` (`x/y/z/yaw` = SQL `NULL`) |
| `session_end` | `SpatialTelemetryLogger` | Emitted on `PlayerRemoving` |
| `pos_sample` | `SpatialTelemetryLogger` | 0.5 Hz (every 2s): `x, y, z, yaw, realm, nearby_players, story_step, story_chapter, is_afk` |
| `realm_change` | `SpatialTelemetryLogger` | Exact island-transition event |
| `story_step` | `StorylineServer` (`StoryStep` attr) | Exact progression timestamp in *"The Last Train to Nowhere"* |
| `shooter_match_start` | `CollectionService` (`InShooterMatch`) | Shooter match entry |
| `shooter_match_end` | `CollectionService` (`InShooterMatch`) | Shooter match exit |
| `fish_caught` | `FishingServer` (`FishCaughtSession` attr) | Exact catch location & time (hotspots + bot detection) |
| `music_play` | `MusicServer`, `PavilionPianoServer`, `ServerGitar` | Uses `meta` JSONB (`source`, `playlist`, `song`, `by`, `length`, `listeners`) |
| `theme_change` | `ThemeSaveServer` (`SavedTheme` attr) | Uses `meta` JSONB (`theme`) on join & whenever player switches theme |
| `gamepass_purchase` | `MarketplaceService.PromptGamePassPurchaseFinished` | Uses `meta` JSONB (`gamepass_id`) when `wasPurchased == true` |

*Deliberately excluded:* `block_placed` (removed from `VoxelBlockBuilderServer` & `SpatialTelemetryLogger` to save Supabase storage).

---

## 4. Supabase Schema (`public.telemetry_events`)

Columns: `id` (`BIGSERIAL PK`), `ingested_at` (`TIMESTAMPTZ`), `server_id`, `server_ts`, `session_id`, `player_hash` (salted FNV-1a anonymized ID), `ts`, `event_type`, `realm`, `x`, `y`, `z`, `yaw`, `nearby_players`, `story_step`, `story_chapter`, `is_afk`, **`meta` (`JSONB`)**.

Indexes: `idx_events_session`, `idx_events_player`, `idx_events_type`, `idx_events_realm`, `idx_events_time`.

Capacity (500 MB free tier, ~473 MB usable ≈ ~1.1–1.2M rows):
- At `SAMPLE_INTERVAL = 2.0s`: ~600–650 player-hours (~2,400–2,700 15-min sessions)
- At `SAMPLE_INTERVAL = 5.0s`: ~1,500–1,650 player-hours (~6,000–6,600 15-min sessions)
- Export weekly to `.parquet` and prune old rows in Supabase to stay free indefinitely.

---

## 5. Current Status & Verified Milestones
- [x] `SpatialTelemetryLogger` created & `PRINT_BATCH_IN_STUDIO = false` (clean for publishing)
- [x] Verified live `HTTP 201` ingestion into Supabase (`telemetry_events`)
- [x] Verified `StorylineServer`, `FishingServer`, `InShooterMatch`, `MusicServer`, `PavilionPianoServer`, `ServerGitar` hooks
- [x] Verified `RacingIsland` & `ShooterIsland` added to `classifyRealm`
- [x] Verified first live pull: **349 rows** (1 test session) → `events.jsonl` (**120.7 KB**) / `telemetry_archive.parquet` (**16.1 KB**, 7.5x smaller)
- [x] Safety guards added to Stage 3 & Stage 4B when `< 10` unique real players exist (runs `DBSCAN` live, skips supervised churn/`SHAP` cleanly)
- [x] Built **For You** auto-mix recommender playlist inside `StarterGui.MusicPlayer` (online implicit-feedback + keyword/artist affinity + exploration jitter, cloned from `Favorites`, **persisted** in `MusicFavoritesServer` / `MusicPlayerFavorites` DataStore via `SaveTasteProfile` & `GetTasteProfile`, sanitized & capped)
- [x] Built **`ServerScriptService.SmartGuideAgent`** + **`StarterPlayer.StarterPlayerScripts.SmartGuideAIClient`** (sleek `AI` button right above `InGame.Menus.Sprint`, horizontal suggestion bubble, unread dot, chat history panel, 6 quick-ask buttons + free-text input, knows player's `StoryStep`, distance, `CurrentTheme`, top music playlist, fish caught & visited islands; logs `guide_hint` and `guide_chat` to Supabase)
- [ ] **Next:** Publish Togetherland → collect real multi-player sessions → pull via `stage4_pull_from_supabase.py`
- [ ] **Next:** Run Stage 3 (`DBSCAN` + `RandomForest` churn) & Stage 4B (`SHAP` + real A/B test) on real players
- [ ] **Optional later:** Move `SUPABASE_KEY` into Roblox Creator Hub **Secrets** (`HttpService:GetSecret`), add music skip / economy / fish rarity metadata, and create GitHub README case study once analysis is complete.

---

## 6. Useful Commands

```powershell
# Pull latest live data from Supabase
cd C:\Users\aryan\.gemini\antigravity\scratch\togetherland-ds
$env:SUPABASE_KEY="YOUR_SECRET_OR_SERVICE_ROLE_KEY"
python stage4_pull_from_supabase.py

# Run EDA, ML, Explainability & A/B testing
python stage2_eda_spatial.py
python stage3_ml_hangouts_and_churn.py
python stage4_explain_and_abtest.py
```

```sql
-- Quick music playlist check
SELECT meta->>'source' AS source, meta->>'playlist' AS playlist, meta->>'song' AS song, COUNT(*) AS plays
FROM telemetry_events
WHERE event_type = 'music_play'
GROUP BY 1, 2, 3
ORDER BY plays DESC;
```
