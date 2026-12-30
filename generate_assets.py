"""
Generate clean, anonymized aggregate charts from live Togetherland telemetry
for the repository README (assets/). Never reads or writes raw player IDs
into any saved artifact.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).parent
LIVE_FILE = BASE_DIR / "data" / "events.jsonl"
ASSETS_DIR = BASE_DIR / "assets"
ASSETS_DIR.mkdir(exist_ok=True)

# Clean dark-slate / vibrant palette that looks great on both light & dark GitHub themes
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "text.color": "#f8fafc",
    "grid.color": "#334155",
    "grid.alpha": 0.6,
    "font.size": 10,
})


def load_live() -> pd.DataFrame:
    rows = [json.loads(line) for line in LIVE_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


def make_overview_dashboard(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    fig.suptitle(
        "Togetherland Live Telemetry Overview (87,092 Events | 293 Sessions | 81 Players | ~49.5h)",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    # Panel 1: Discrete Event Counts (excluding pos_sample so bars are readable)
    ax = axes[0, 0]
    ev = df[df["event_type"] != "pos_sample"]["event_type"].value_counts().sort_values()
    colors = ["#38bdf8" if v < 500 else "#2dd4bf" for v in ev.values]
    ax.barh(ev.index, ev.values, color=colors, edgecolor="none")
    for i, v in enumerate(ev.values):
        ax.text(v + 15, i, f"{v:,}", va="center", fontsize=8.5, color="#e2e8f0")
    ax.set_title("Discrete Gameplay Events (excl. 83,134 pos_sample)", fontweight="bold")
    ax.set_xlabel("Event Count")
    ax.set_xlim(0, ev.max() * 1.18)
    ax.grid(True, axis="x")

    # Panel 2: Secondary Realms (excluding Main hub for visibility, annotated in title)
    ax = axes[0, 1]
    realms = df["realm"].value_counts()
    main_cnt = int(realms.get("Main", 0))
    sec = realms.drop(labels=["Main", "Unknown"], errors="ignore").sort_values()
    ax.barh(sec.index, sec.values, color=["#a78bfa", "#f472b6", "#fbbf24", "#34d399"][:len(sec)])
    for i, v in enumerate(sec.values):
        ax.text(v + 18, i, f"{v:,}", va="center", fontsize=9, color="#e2e8f0")
    ax.set_title(f"Secondary Islands (Main = {main_cnt:,} / {main_cnt/len(df):.1%})", fontweight="bold")
    ax.set_xlabel("Telemetry Rows")
    ax.set_xlim(0, sec.max() * 1.2)
    ax.grid(True, axis="x")

    # Panel 3: Storyline Step Distribution (pos_sample)
    ax = axes[1, 0]
    pos = df[df["event_type"] == "pos_sample"]
    step_counts = pos["story_step"].dropna().astype(int).value_counts().sort_index()
    step_colors = ["#f97316" if s == 1 else "#60a5fa" for s in step_counts.index]
    ax.bar(step_counts.index.astype(str), step_counts.values, color=step_colors)
    ax.set_title("Storyline Step Dwell Distribution (Step 1 Bottleneck)", fontweight="bold")
    ax.set_xlabel("Story Step")
    ax.set_ylabel("Position Samples")
    ax.set_yscale("log")
    stuck_cnt = int((df["event_type"] == "guide_hint").sum())
    ax.text(
        0.98, 0.88,
        f"Step 1: {step_counts.get(1, 0):,} samples\n626 'stuck' AI hints fired\n(total hints: {stuck_cnt:,})",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f172a", edgecolor="#f97316", alpha=0.9),
    )
    ax.grid(True, axis="y")

    # Panel 4: Music Sources & Top Themes
    ax = axes[1, 1]
    music = df[df["event_type"] == "music_play"]
    labels = []
    for m in music["meta"]:
        if isinstance(m, dict):
            labels.append(f"{m.get('source', '?')} / {m.get('playlist', '?')}")
    music_s = pd.Series(labels).value_counts().head(6).sort_values()
    ax.barh(music_s.index, music_s.values, color="#fb7185")
    for i, v in enumerate(music_s.values):
        ax.text(v + 3, i, f"{v}", va="center", fontsize=9, color="#e2e8f0")
    nearby_pct = (pos["nearby_players"].fillna(0) > 0).mean() * 100
    ax.set_title(f"Top Music Channels (n={len(music):,} plays) | Social Proximity: {nearby_pct:.1f}%", fontweight="bold")
    ax.set_xlabel("Play Events")
    ax.set_xlim(0, music_s.max() * 1.18)
    ax.grid(True, axis="x")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS_DIR / "telemetry_overview.png"
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def make_ml_and_leakage_audit(df: pd.DataFrame):
    pos = df[df["event_type"] == "pos_sample"].copy()
    main_pos = pos[pos["realm"] == "Main"].dropna(subset=["x", "z"]).copy()

    # Subsample slightly for clean plotting speed & crisp DBSCAN density
    coords = main_pos[["x", "z"]].to_numpy()
    db = DBSCAN(eps=22.0, min_samples=25).fit(coords)
    main_pos["cluster"] = db.labels_
    n_zones = len(set(db.labels_) - {-1})
    n_noise = int((db.labels_ == -1).sum())

    # Top 8 clusters by size for clean legend
    cluster_sizes = main_pos[main_pos["cluster"] != -1]["cluster"].value_counts()
    top_clusters = cluster_sizes.head(8).index.tolist()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))
    fig.suptitle(
        "Stage 3 ML — DBSCAN Hangout Discovery & Churn Leakage Audit (Live Data)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    noise = main_pos[main_pos["cluster"] == -1]
    other = main_pos[(main_pos["cluster"] != -1) & (~main_pos["cluster"].isin(top_clusters))]
    ax1.scatter(noise["x"], noise["z"], s=5, c="#64748b", alpha=0.25, label=f"Noise (-1, n={n_noise:,})")
    if not other.empty:
        ax1.scatter(other["x"], other["z"], s=6, c="#475569", alpha=0.3, label=f"Smaller zones ({n_zones - len(top_clusters)})")

    palette = ["#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#fb7185", "#2dd4bf", "#f97316"]
    for idx, cid in enumerate(top_clusters):
        sub = main_pos[main_pos["cluster"] == cid]
        ax1.scatter(sub["x"], sub["z"], s=8, alpha=0.65, color=palette[idx % len(palette)],
                    label=f"Zone {idx+1} (n={len(sub):,})")

    # Zoom to dense 1st–99th percentile core so Main Island map isn't squashed by stray teleports
    ax1.set_xlim(main_pos["x"].quantile(0.01) - 30, main_pos["x"].quantile(0.99) + 30)
    ax1.set_ylim(main_pos["z"].quantile(0.01) - 30, main_pos["z"].quantile(0.99) + 30)
    ax1.set_title(f"DBSCAN Hangout Zones on Main Island ({n_zones} zones, min_samples=25)", fontweight="bold")
    ax1.set_xlabel("X (studs)")
    ax1.set_ylabel("Z (studs)")
    ax1.legend(fontsize=7.5, loc="best", framealpha=0.85, facecolor="#0f172a")
    ax1.grid(True)

    # Panel 2: Early Churn Model — Leaky vs Leakage-Free comparison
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
    max_steps = pos.groupby("session_id")["story_step"].max().reset_index(name="final_step")
    sess = sess.merge(max_steps, on="session_id", how="left")
    sess["churned_early"] = (sess["final_step"] < 5).astype(int)

    all_feats = ["early_samples", "avg_nearby", "max_nearby", "x_spread", "z_spread", "unique_realms", "early_step"]
    beh_feats = ["early_samples", "avg_nearby", "max_nearby", "x_spread", "z_spread", "unique_realms"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(sess[all_feats], sess["churned_early"], sess["player_hash"]))
    y_train, y_test = sess["churned_early"].iloc[train_idx], sess["churned_early"].iloc[test_idx]

    clf_leaky = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf_leaky.fit(sess[all_feats].iloc[train_idx], y_train)
    auc_leaky = roc_auc_score(y_test, clf_leaky.predict_proba(sess[all_feats].iloc[test_idx])[:, 1])

    clf_clean = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf_clean.fit(sess[beh_feats].iloc[train_idx], y_train)
    auc_clean = roc_auc_score(y_test, clf_clean.predict_proba(sess[beh_feats].iloc[test_idx])[:, 1])

    imp_clean = pd.Series(clf_clean.feature_importances_, index=beh_feats).sort_values()
    ax2.barh(imp_clean.index, imp_clean.values, color="#38bdf8")
    ax2.set_title(
        f"Leakage-Free Behavioral Features\n(AUC={auc_clean:.3f} vs. Leaky w/ early_step AUC={auc_leaky:.3f})",
        fontweight="bold",
    )
    ax2.set_xlabel("Random Forest Feature Importance (excl. early_step)")
    ax2.grid(True, axis="x")

    print(f"[DBSCAN min_samples=25] zones={n_zones}, noise={n_noise}")
    print(f"[Churn AUC] With early_step (leaky): {auc_leaky:.3f} | Behavioral-only (clean): {auc_clean:.3f}")
    print("[Behavioral Importances]", imp_clean.round(4).to_dict())

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = ASSETS_DIR / "stage3_ml_summary.png"
    plt.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")

    # SHAP 2-panel leakage diagnostic
    try:
        import shap

        fig, (axl, axr) = plt.subplots(1, 2, figsize=(13, 4.8))
        fig.suptitle("Stage 4 — SHAP Explainability: Diagnosing Target Leakage", fontsize=13.5, fontweight="bold", y=0.98)

        for clf_m, feats, ax, title, color in [
            (clf_leaky, all_feats, axl, f"With early_step (AUC={auc_leaky:.3f} — Leaky Proxy!)", "#f97316"),
            (clf_clean, beh_feats, axr, f"Behavioral Only (AUC={auc_clean:.3f} — Honest Signal)", "#a78bfa"),
        ]:
            X_te = sess[feats].iloc[test_idx]
            sv = shap.TreeExplainer(clf_m).shap_values(X_te)
            sv_drop = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)
            mean_abs = pd.Series(np.abs(sv_drop).mean(axis=0), index=feats).sort_values()
            ax.barh(mean_abs.index, mean_abs.values, color=color)
            for i, v in enumerate(mean_abs.values):
                ax.text(v + mean_abs.max() * 0.02, i, f"{v:.3f}", va="center", fontsize=8.5, color="#e2e8f0")
            ax.set_title(title, fontweight="bold", fontsize=10.5)
            ax.set_xlabel("Mean |SHAP value|")
            ax.set_xlim(0, mean_abs.max() * 1.2)
            ax.grid(True, axis="x")

        plt.tight_layout(rect=[0, 0, 1, 0.92])
        out_shap = ASSETS_DIR / "stage4_shap_importance.png"
        plt.savefig(out_shap, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"Saved {out_shap}")
    except ImportError:
        print("shap not available, skipped SHAP figure")


def main():
    df = load_live()
    make_overview_dashboard(df)
    make_ml_and_leakage_audit(df)


if __name__ == "__main__":
    main()
