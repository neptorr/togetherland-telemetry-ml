"""
Stage 3: Machine Learning on Togetherland Spatial + Storyline Data
------------------------------------------------------------------
Covers two core MSc Data Science workflows:
  Part A — Unsupervised Learning (DBSCAN):
           Automatically discover organic hangout zones from (x, z) coordinates.
           Why DBSCAN > K-Means for maps?
             - Doesn't force you to guess K (number of hangout spots)
             - Finds arbitrary shapes (paths, plazas, cafés)
             - Labels lone wanderers / outliers as noise (-1)

  Part B — Supervised Learning (Churn / Chapter Drop-off Prediction):
           Engineer one feature row per session, split by PLAYER (GroupShuffleSplit)
           to prevent data leakage, train a RandomForest classifier, and inspect
           ROC-AUC + feature importance.

Data source priority:
  1. data/events.jsonl  (live data from collector.py)
  2. If fewer than 100 rows exist yet, generates a clearly labeled SYNTHETIC
     demo dataset matching Togetherland's exact schema so you can run & learn now.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)
LIVE_FILE = DATA_DIR / "events.jsonl"


def load_or_simulate() -> tuple[pd.DataFrame, bool]:
    if LIVE_FILE.exists():
        rows = [json.loads(line) for line in LIVE_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) >= 100:
            return pd.DataFrame(rows), False

    # Synthetic demo matching Togetherland's real Main Island coordinates
    print("[INFO] Less than 100 live rows found — generating SYNTHETIC demo dataset for learning.")
    rng = np.random.default_rng(42)
    records = []

    # Three realistic Main Island hotspots (platform, spawn plaza, cafe/tower)
    hotspots = {
        "spawn": (171.0, 302.0, -1.9),
        "platform": (338.0, 221.6, 8.3),
        "snow_lantern": (248.0, -34.0, -1.0),
    }

    for p_idx in range(120):
        player_hash = f"p_sim{p_idx:03d}"
        social_player = rng.random() < 0.45
        completed_ch1 = rng.random() < (0.68 if social_player else 0.22)
        n_samples = int(rng.integers(12, 35) if completed_ch1 else rng.integers(5, 18))
        session_id = f"s_{p_idx:04d}"

        for i in range(n_samples):
            ts = float(i * 2.0)
            if i < 4:
                spot = hotspots["spawn"]
                step = 1
            elif completed_ch1 or i < int(n_samples * 0.7):
                spot = hotspots["platform"] if rng.random() < 0.65 else hotspots["snow_lantern"]
                step = min(8, 1 + int((i / n_samples) * 8))
            else:
                spot = hotspots["platform"]
                step = int(rng.integers(1, 5))

            x = round(spot[0] + rng.normal(0, 8.0), 1)
            z = round(spot[1] + rng.normal(0, 8.0), 1)
            y = round(spot[2] + rng.normal(0, 0.5), 1)
            nearby = int(rng.poisson(3.2 if social_player else 0.4))

            records.append({
                "ts": ts,
                "session_id": session_id,
                "player_hash": player_hash,
                "event_type": "pos_sample",
                "realm": "Main",
                "x": x,
                "y": y,
                "z": z,
                "nearby_players": nearby,
                "story_step": step,
                "story_chapter": 1 if step <= 8 else 2,
                "is_afk": False,
                # Ground-truth label used only for demo evaluation
                "churned_early": int(not completed_ch1),
            })

    return pd.DataFrame(records), True


def run_dbscan(pos: pd.DataFrame, ax) -> pd.DataFrame:
    coords = pos[["x", "z"]].to_numpy()
    # eps = neighborhood radius in studs; min_samples = min points to form a dense hangout zone
    model = DBSCAN(eps=22.0, min_samples=12)
    pos = pos.copy()
    pos["cluster"] = model.fit_predict(coords)

    unique_clusters = sorted(pos["cluster"].unique())
    n_zones = sum(1 for c in unique_clusters if c != -1)
    n_noise = int((pos["cluster"] == -1).sum())
    print(f"\n[Part A — DBSCAN] Found {n_zones} hangout zones, {n_noise} noise points.")

    for cid in unique_clusters:
        sub = pos[pos["cluster"] == cid]
        if cid == -1:
            ax.scatter(sub["x"], sub["z"], c="#9ca3af", s=12, alpha=0.5, label="Noise / wanderer (-1)")
        else:
            cx, cz = sub["x"].mean(), sub["z"].mean()
            ax.scatter(sub["x"], sub["z"], s=18, alpha=0.65, label=f"Zone {cid} (n={len(sub)})")
            ax.annotate(f"Zone {cid}\n({cx:.0f},{cz:.0f})", (cx, cz), ha="center", fontweight="bold", fontsize=8)

    ax.set_title(f"Part A: DBSCAN Hangout Discovery ({n_zones} zones)")
    ax.set_xlabel("X (studs)")
    ax.set_ylabel("Z (studs)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    return pos


def run_churn_model(pos: pd.DataFrame, ax):
    # Engineer ONE row per session (tabular ML format)
    # Note: we intentionally EXCLUDE final story_step to avoid target leakage!
    # In a real churn model, you predict future drop-off using only EARLY session features.
    early = pos[pos["ts"] <= 16.0].copy()
    sess = early.groupby(["session_id", "player_hash"], as_index=False).agg(
        early_samples=("ts", "count"),
        avg_nearby=("nearby_players", "mean"),
        max_nearby=("nearby_players", "max"),
        x_spread=("x", "std"),
        z_spread=("z", "std"),
        unique_realms=("realm", "nunique"),
        early_step=("story_step", "max"),
    )
    sess["x_spread"] = sess["x_spread"].fillna(0.0)
    sess["z_spread"] = sess["z_spread"].fillna(0.0)

    if "churned_early" not in pos.columns:
        # Derive target from live data: did player leave before reaching Step 5?
        max_steps = pos.groupby("session_id")["story_step"].max().reset_index(name="final_step")
        sess = sess.merge(max_steps, on="session_id", how="left")
        sess["churned_early"] = (sess["final_step"] < 5).astype(int)
    else:
        targets = pos.groupby("session_id")["churned_early"].first().reset_index()
        sess = sess.merge(targets, on="session_id", how="left")

    n_players = sess["player_hash"].nunique()
    n_classes = sess["churned_early"].nunique()
    if n_players < 10 or n_classes < 2:
        msg = (
            f"Waiting for more live data:\n"
            f"• Unique players: {n_players} (need ≥10)\n"
            f"• Label classes: {n_classes} (need 2: Completed & Dropped)\n\n"
            f"Publish Togetherland to collect real multi-player sessions!"
        )
        print(f"\n[Part B — Churn Model] Skipped safely — {msg.replace(chr(10), ' ')}")
        ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=10, transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f3f4f6", edgecolor="#9ca3af"))
        ax.set_title("Part B: Early Churn Predictors (Waiting for Data)")
        ax.axis("off")
        return

    feature_cols = ["early_samples", "avg_nearby", "max_nearby", "x_spread", "z_spread", "unique_realms", "early_step"]
    X = sess[feature_cols]
    y = sess["churned_early"]
    groups = sess["player_hash"]

    # CRITICAL MSc concept: GroupShuffleSplit by player_hash (never split rows randomly across the same player!)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)[:, 1]
    preds = clf.predict(X_test)
    auc = roc_auc_score(y_test, probs)

    print(f"\n[Part B — Churn Model] Test ROC-AUC: {auc:.3f}")
    print(classification_report(y_test, preds, target_names=["Completed", "Dropped"]))

    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values()
    importances.plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title(f"Part B: Early Churn Predictors (ROC-AUC={auc:.2f})")
    ax.set_xlabel("Random Forest Feature Importance")
    ax.grid(True, axis="x", alpha=0.3)


def main():
    df, is_synthetic = load_or_simulate()
    pos = df[df["event_type"] == "pos_sample"].copy()
    main_pos = pos[pos["realm"] == "Main"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    tag = "SYNTHETIC DEMO" if is_synthetic else "LIVE TOGETHERLAND DATA"
    fig.suptitle(f"Togetherland — Stage 3 ML Pipeline ({tag})", fontsize=13, fontweight="bold")

    run_dbscan(main_pos, ax1)
    run_churn_model(pos, ax2)

    plt.tight_layout()
    out_path = OUT_DIR / "stage3_ml_summary.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved ML summary figure to: {out_path}")


if __name__ == "__main__":
    main()
