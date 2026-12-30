"""
Hangout zone clustering (DBSCAN) and early drop-off modeling (RandomForest).

Reads live rows from data/events.jsonl when >= 100 rows are present, otherwise
generates a synthetic fallback matching the Togetherland schema so the script
remains runnable offline.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    # eps = neighborhood radius in studs; min_samples=25 matches README & generate_assets.py
    model = DBSCAN(eps=22.0, min_samples=25)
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


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """95% bootstrap confidence interval for ROC-AUC.

    When `groups` (e.g., player_hash) is provided, performs a cluster bootstrap
    by resampling unique players with replacement and keeping each player's
    sessions together so correlated sessions don't artificially narrow the CI.
    """
    rng = np.random.default_rng(seed)
    scores = []
    if groups is None:
        n = len(y_true)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            if len(np.unique(y_true[idx])) < 2:
                continue
            scores.append(roc_auc_score(y_true[idx], y_prob[idx]))
    else:
        groups_arr = np.asarray(groups)
        unique_groups = np.unique(groups_arr)
        group_to_idx = {g: np.where(groups_arr == g)[0] for g in unique_groups}
        for _ in range(n_boot):
            sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            idx = np.concatenate([group_to_idx[g] for g in sampled])
            if len(np.unique(y_true[idx])) < 2:
                continue
            scores.append(roc_auc_score(y_true[idx], y_prob[idx]))
    if not scores:
        return (float("nan"), float("nan"))
    return (float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5)))


def build_session_features(pos: pd.DataFrame) -> pd.DataFrame:
    """Build one early-session feature row per session (ts <= 16s).

    Note: `final_step < 5` is a storyline drop-off proxy, NOT true player churn.
    Social players who never do the storyline can be labeled as dropped here.
    """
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
        max_steps = pos.groupby("session_id")["story_step"].max().reset_index(name="final_step")
        sess = sess.merge(max_steps, on="session_id", how="left")
        sess["churned_early"] = (sess["final_step"] < 5).astype(int)
    else:
        targets = pos.groupby("session_id")["churned_early"].first().reset_index()
        sess = sess.merge(targets, on="session_id", how="left")
    return sess


def run_churn_model(pos: pd.DataFrame, ax):
    sess = build_session_features(pos)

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
        ax.set_title("Part B: Storyline Drop-off Proxy (Waiting for Data)")
        ax.axis("off")
        return

    # Exclude early_step by default to avoid target leakage from returning players' saved progress.
    feature_cols = ["early_samples", "avg_nearby", "max_nearby", "x_spread", "z_spread", "unique_realms"]
    X = sess[feature_cols]
    y = sess["churned_early"].to_numpy()
    groups = sess["player_hash"]

    n_splits = min(5, n_players)
    cv = StratifiedGroupKFold(n_splits=n_splits)

    models = {
        "LogisticRegression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        ),
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"
        ),
    }

    print(f"\n[Part B — Storyline Drop-off Proxy] {n_splits}-fold StratifiedGroupKFold (n_sessions={len(sess)}, n_players={n_players})")
    print("  NOTE: Behavioral-only features (early_step excluded to prevent leakage).")

    rf_importances = []
    rf_oof_prob = np.zeros(len(sess))
    rf_valid = np.zeros(len(sess), dtype=bool)
    for name, builder in models.items():
        fold_aucs = []
        oof_prob = np.zeros(len(sess))
        oof_pred = np.zeros(len(sess), dtype=int)
        valid_mask = np.zeros(len(sess), dtype=bool)
        for tr_idx, te_idx in cv.split(X, y, groups):
            if len(np.unique(y[te_idx])) < 2 or len(np.unique(y[tr_idx])) < 2:
                continue
            model = builder()
            model.fit(X.iloc[tr_idx], y[tr_idx])
            probs = model.predict_proba(X.iloc[te_idx])[:, 1]
            oof_prob[te_idx] = probs
            oof_pred[te_idx] = (probs >= 0.5).astype(int)
            valid_mask[te_idx] = True
            fold_aucs.append(roc_auc_score(y[te_idx], probs))
            if name == "RandomForest":
                rf_importances.append(model.feature_importances_)

        ci_lo, ci_hi = bootstrap_auc_ci(y[valid_mask], oof_prob[valid_mask], groups=groups.to_numpy()[valid_mask])
        print(f"  {name:20s}: ROC-AUC = {np.mean(fold_aucs):.3f} ± {np.std(fold_aucs):.3f} (Player-cluster 95% CI: [{ci_lo:.3f}, {ci_hi:.3f}])")
        if name == "RandomForest":
            rf_oof_prob = oof_prob
            rf_valid = valid_mask
            print(classification_report(y[valid_mask], oof_pred[valid_mask], target_names=["Step>=5", "Step<5"]))

    mean_auc = roc_auc_score(y[rf_valid], rf_oof_prob[rf_valid])
    importances = pd.Series(np.mean(rf_importances, axis=0), index=feature_cols).sort_values()
    importances.plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title(f"Part B: Behavioral Drop-off Proxy (OOF AUC={mean_auc:.2f})")
    ax.set_xlabel("Mean Random Forest Feature Importance (5-fold CV)")
    ax.grid(True, axis="x", alpha=0.3)


def main():
    df, is_synthetic = load_or_simulate()
    pos = df[df["event_type"] == "pos_sample"].copy()
    main_pos = pos[pos["realm"] == "Main"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    tag = "SYNTHETIC DEMO" if is_synthetic else "LIVE TOGETHERLAND DATA"
    fig.suptitle(f"Togetherland — Hangouts & Churn Pipeline ({tag})", fontsize=13, fontweight="bold")

    run_dbscan(main_pos, ax1)
    run_churn_model(pos, ax2)

    plt.tight_layout()
    out_path = OUT_DIR / "ml_hangouts_churn.png"
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved ML summary figure to: {out_path}")


if __name__ == "__main__":
    main()
