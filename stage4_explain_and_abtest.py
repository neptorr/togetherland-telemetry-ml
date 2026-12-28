"""
Stage 4B: Model Explainability (SHAP) + A/B Test Evaluation for Togetherland
----------------------------------------------------------------------------
What you learn here:
  1. Global vs. Local Explainability:
     - Global: which features matter most across all players?
     - Local: WHY did the model predict high drop-off risk for THIS player?
     Uses SHAP TreeExplainer when installed (with clean fallback to permutation
     importance if shap isn't installed).

  2. A/B Testing (Causal Decision-Making):
     - Suppose you change Chapter 1 Step 1 (e.g., clearer lantern trail / hint).
     - Split NEW players 50/50 (deterministic hash of player_hash % 2 -> A or B).
     - Compute required sample size (power analysis), conversion uplift,
       95% confidence interval, and two-proportion z-test p-value.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

# Reuse Stage 3 loader so this works on LIVE data or synthetic demo seamlessly
from stage3_ml_hangouts_and_churn import load_or_simulate

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def build_session_table(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    pos = df[df["event_type"] == "pos_sample"].copy()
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

    feature_cols = [
        "early_samples",
        "avg_nearby",
        "max_nearby",
        "x_spread",
        "z_spread",
        "unique_realms",
        "early_step",
    ]
    return sess, feature_cols


def explain_model(sess: pd.DataFrame, feature_cols: list[str]):
    print("=== Part 1: Model Explainability ===")
    n_players = sess["player_hash"].nunique()
    n_classes = sess["churned_early"].nunique()
    if n_players < 10 or n_classes < 2:
        print(
            f"[INFO] Skipped safely: found {n_players} unique player(s) and {n_classes} label class(es).\n"
            "       Supervised churn + SHAP needs ≥10 unique players and both outcomes (Completed & Dropped).\n"
            "       Keep collecting live sessions from Togetherland, then re-run!"
        )
        return

    X = sess[feature_cols]
    y = sess["churned_early"]
    groups = sess["player_hash"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    print("=== Part 1: Model Explainability ===")
    try:
        import shap

        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_test)
        # Handle both shap output shapes across versions (list vs 3D ndarray)
        if isinstance(shap_vals, list):
            sv_dropped = shap_vals[1]
        elif shap_vals.ndim == 3:
            sv_dropped = shap_vals[:, :, 1]
        else:
            sv_dropped = shap_vals

        mean_abs = np.abs(sv_dropped).mean(axis=0)
        imp = pd.Series(mean_abs, index=feature_cols).sort_values()
        print("Mean |SHAP| impact on Early Drop-off probability:")
        print(imp.round(4).to_string())

        plt.figure(figsize=(8, 4.5))
        imp.plot(kind="barh", color="#7c3aed")
        plt.title("SHAP Global Feature Impact — Early Drop-Off Risk")
        plt.xlabel("Mean |SHAP value| (impact on predicted probability)")
        plt.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        out_path = OUT_DIR / "stage4_shap_importance.png"
        plt.savefig(out_path, dpi=150)
        print(f"Saved SHAP chart to: {out_path}")

        # Local explanation for the highest-risk player in test set
        probs = clf.predict_proba(X_test)[:, 1]
        worst_i = int(np.argmax(probs))
        print(f"\nLocal explanation for highest-risk test session (p_drop={probs[worst_i]:.2f}):")
        contrib = pd.Series(sv_dropped[worst_i], index=feature_cols).sort_values(ascending=False)
        for feat, val in contrib.items():
            direction = "INCREASES risk" if val > 0 else "REDUCES risk"
            print(f"  {feat:15s} = {X_test.iloc[worst_i][feat]:6.2f} -> {val:+.3f} ({direction})")
    except ImportError:
        print("[INFO] 'shap' not installed; falling back to Permutation Importance.")
        perm = permutation_importance(clf, X_test, y_test, n_repeats=15, random_state=42, scoring="roc_auc")
        imp = pd.Series(perm.importances_mean, index=feature_cols).sort_values()
        print(imp.round(4).to_string())


def two_proportion_z_test(n_a: int, conv_a: int, n_b: int, conv_b: int):
    p_a = conv_a / n_a
    p_b = conv_b / n_b
    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se
    p_val = 2 * (1 - stats.norm.cdf(abs(z)))

    se_diff = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    ci_low = (p_b - p_a) - 1.96 * se_diff
    ci_high = (p_b - p_a) + 1.96 * se_diff

    return p_a, p_b, z, p_val, (ci_low, ci_high)


def required_sample_size_per_variant(baseline_p: float, mde: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Minimum players per variant (A and B) to reliably detect an absolute lift of `mde`."""
    p1 = baseline_p
    p2 = baseline_p + mde
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    num = (z_alpha * np.sqrt(2 * ((p1 + p2) / 2) * (1 - (p1 + p2) / 2)) + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / (mde ** 2)))


def run_ab_test_demo():
    print("\n=== Part 2: A/B Testing Design (Togetherland Ch 1 Step 1) ===")
    baseline = 0.40  # suppose 40% currently complete Step 1 -> Step 2
    mde = 0.10       # want to detect at least +10 percentage points (40% -> 50%)
    n_needed = required_sample_size_per_variant(baseline, mde)
    print(f"Power Analysis (alpha=0.05, power=80%): need ~{n_needed} players per variant ({n_needed*2} total)")

    # Example live evaluation numbers (replace with your real Supabase counts after running an experiment!)
    n_a, conv_a = 400, 162  # Control (current Ch 1 intro)
    n_b, conv_b = 400, 204  # Treatment (improved waypoint/hint)
    p_a, p_b, z, p_val, (ci_lo, ci_hi) = two_proportion_z_test(n_a, conv_a, n_b, conv_b)

    print(f"\nExample Experiment Result (replace with real counts):")
    print(f"  Variant A (Control):   {conv_a}/{n_a} = {p_a:.1%}")
    print(f"  Variant B (Treatment): {conv_b}/{n_b} = {p_b:.1%}")
    print(f"  Absolute lift:         {(p_b - p_a):+.1%}  (95% CI: [{ci_lo:+.1%}, {ci_hi:+.1%}])")
    print(f"  z = {z:.2f}, p-value = {p_val:.4f} -> {'SIGNIFICANT (ship B!)' if p_val < 0.05 else 'Not significant yet'}")


def main():
    df, is_synthetic = load_or_simulate()
    print(f"Dataset mode: {'SYNTHETIC DEMO' if is_synthetic else 'LIVE TOGETHERLAND DATA'} ({len(df)} rows)")
    sess, feature_cols = build_session_table(df)
    explain_model(sess, feature_cols)
    run_ab_test_demo()


if __name__ == "__main__":
    main()
