"""Unit tests for stats helpers, feature builder, and collector auth."""

import os
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

import collector
from explain_and_abtest import required_sample_size_per_variant, two_proportion_z_test
from train_hangouts_churn import bootstrap_auc_ci, build_session_features, load_or_simulate


class TestABHelpers(unittest.TestCase):
    def test_sample_size_reasonable(self):
        n = required_sample_size_per_variant(0.40, 0.10, alpha=0.05, power=0.80)
        self.assertTrue(350 <= n <= 420, f"Unexpected sample size: {n}")

    def test_z_test_detects_clear_lift(self):
        p_a, p_b, z, p_val, (lo, hi) = two_proportion_z_test(400, 160, 400, 220)
        self.assertAlmostEqual(p_a, 0.40, places=3)
        self.assertAlmostEqual(p_b, 0.55, places=3)
        self.assertGreater(z, 4.0)
        self.assertLess(p_val, 0.001)
        self.assertGreater(lo, 0.0)
        self.assertGreater(hi, lo)

    def test_z_test_no_difference(self):
        _, _, z, p_val, _ = two_proportion_z_test(200, 80, 200, 80)
        self.assertAlmostEqual(z, 0.0, places=5)
        self.assertAlmostEqual(p_val, 1.0, places=5)


class TestFeaturesAndCI(unittest.TestCase):
    def test_session_features_no_nulls(self):
        df, _ = load_or_simulate()
        pos = df[df["event_type"] == "pos_sample"].copy()
        sess = build_session_features(pos)
        self.assertGreater(len(sess), 0)
        for col in ["early_samples", "avg_nearby", "max_nearby", "x_spread", "z_spread", "unique_realms"]:
            self.assertFalse(sess[col].isna().any(), f"NaN found in {col}")

    def test_bootstrap_auc_ci_bounds(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        lo, hi = bootstrap_auc_ci(y, p, n_boot=200)
        self.assertAlmostEqual(lo, 1.0, places=3)
        self.assertAlmostEqual(hi, 1.0, places=3)

    def test_cluster_bootstrap_auc_ci_groups(self):
        y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        groups = np.array(["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4"])
        lo, hi = bootstrap_auc_ci(y, p, groups=groups, n_boot=200)
        self.assertAlmostEqual(lo, 1.0, places=3)
        self.assertAlmostEqual(hi, 1.0, places=3)

    def test_grouped_cv_no_player_overlap(self):
        from sklearn.model_selection import StratifiedGroupKFold
        df, _ = load_or_simulate()
        pos = df[df["event_type"] == "pos_sample"].copy()
        sess = build_session_features(pos)
        cv = StratifiedGroupKFold(n_splits=5)
        for tr_idx, te_idx in cv.split(sess[["early_samples"]], sess["churned_early"], sess["player_hash"]):
            train_players = set(sess["player_hash"].iloc[tr_idx])
            test_players = set(sess["player_hash"].iloc[te_idx])
            self.assertEqual(len(train_players & test_players), 0)


class TestCollectorAuth(unittest.TestCase):
    def test_collector_fails_closed_without_token(self):
        batch = collector.EventBatch(rows=[{"event_type": "ping"}])
        with patch.dict(os.environ, {"INGEST_TOKEN": ""}, clear=False):
            with self.assertRaises(HTTPException) as ctx:
                collector.ingest_events(batch, x_ingest_token="")
            self.assertEqual(ctx.exception.status_code, 503)

    def test_collector_rejects_wrong_token(self):
        batch = collector.EventBatch(rows=[{"event_type": "ping"}])
        with patch.dict(os.environ, {"INGEST_TOKEN": "secret123"}, clear=False):
            with self.assertRaises(HTTPException) as ctx:
                collector.ingest_events(batch, x_ingest_token="wrong")
            self.assertEqual(ctx.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
