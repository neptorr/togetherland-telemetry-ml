"""
SHAP explainability for the early drop-off model plus two-proportion z-test
and power analysis helpers for Chapter 1 Step 1 A/B testing.

Uses SHAP TreeExplainer when installed and falls back to permutation importance.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold

# Reuse shared data loader and feature builder from train_hangouts_churn.py
from train_hangouts_churn import build_session_features, load_or_simulate

OUT_DIR = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def build_session_table(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    pos = df[df["event_type"] == "pos_sample"].copy()
    sess = build_session_features(pos)
    # Behavioral-only features match train_hangouts_churn.py (early_step excluded to prevent leakage).
    feature_cols = [
        "early_samples",
        "avg_nearby",
        "max_nearby",
        "x_spread",
        "z_spread",
        "unique_realms",
    ]
    return sess, feature_cols


def explain_model(sess: pd.DataFrame, feature_cols: list[str]):
    print("=== Part 1: Model Explainability (5-fold StratifiedGroupKFold OOF SHAP) ===")
    n_players = sess["player_hash"].nunique()
    n_classes = sess["churned_early"].nunique()
    if n_players < 10 or n_classes < 2:
        print(
            f"[INFO] Skipped safely: found {n_players} unique player(s) and {n_classes} label class(es).\n"
            "       Supervised churn + SHAP needs ≥10 unique players and both outcomes.\n"
            "       Keep collecting live sessions from Togetherland, then re-run!"
        )
        return

    X = sess[feature_cols]
    y = sess["churned_early"].to_numpy()
    groups = sess["player_hash"]

    n_splits = min(5, n_players)
    cv = StratifiedGroupKFold(n_splits=n_splits)

    try:
        import shap

        oof_shap = np.zeros((len(sess), len(feature_cols)))
        oof_probs = np.zeros(len(sess))
        valid_mask = np.zeros(len(sess), dtype=bool)

        for tr_idx, te_idx in cv.split(X, y, groups):
            if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
                continue
            clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
            clf.fit(X.iloc[tr_idx], y[tr_idx])
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(X.iloc[te_idx])
            sv_dropped = shap_vals[1] if isinstance(shap_vals, list) else (shap_vals[:, :, 1] if shap_vals.ndim == 3 else shap_vals)
            oof_shap[te_idx] = sv_dropped
            oof_probs[te_idx] = clf.predict_proba(X.iloc[te_idx])[:, 1]
            valid_mask[te_idx] = True

        mean_abs = np.abs(oof_shap[valid_mask]).mean(axis=0)
        imp = pd.Series(mean_abs, index=feature_cols).sort_values()
        print("Mean |OOF SHAP| impact on Storyline Drop-off Proxy probability:")
        print(imp.round(4).to_string())

        plt.figure(figsize=(8, 4.5))
        imp.plot(kind="barh", color="#7c3aed")
        plt.title("OOF SHAP Global Feature Impact (5-fold StratifiedGroupKFold)")
        plt.xlabel("Mean |SHAP value| (impact on predicted probability)")
        plt.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        out_path = OUT_DIR / "shap_importance.png"
        plt.savefig(out_path, dpi=150)
        print(f"Saved SHAP chart to: {out_path}")

        valid_indices = np.where(valid_mask)[0]
        worst_i = int(valid_indices[np.argmax(oof_probs[valid_mask])])
        print(f"\nLocal OOF explanation for highest-risk session (p_drop={oof_probs[worst_i]:.2f}):")
        contrib = pd.Series(oof_shap[worst_i], index=feature_cols).sort_values(ascending=False)
        for feat, val in contrib.items():
            direction = "INCREASES risk" if val > 0 else "REDUCES risk"
            print(f"  {feat:15s} = {X.iloc[worst_i][feat]:6.2f} -> {val:+.3f} ({direction})")
    except ImportError:
        print("[INFO] 'shap' not installed; falling back to Permutation Importance.")
        fold_imps = []
        for tr_idx, te_idx in cv.split(X, y, groups):
            if len(np.unique(y[tr_idx])) < 2 or len(np.unique(y[te_idx])) < 2:
                continue
            clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
            clf.fit(X.iloc[tr_idx], y[tr_idx])
            perm = permutation_importance(clf, X.iloc[te_idx], y[te_idx], n_repeats=10, random_state=42, scoring="roc_auc")
            fold_imps.append(perm.importances_mean)
        imp = pd.Series(np.mean(fold_imps, axis=0), index=feature_cols).sort_values()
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
