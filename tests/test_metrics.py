"""算子 ⑥（AUC / GAUC / PCOC 与分群评估）单元测试脚手架。"""

import unittest

try:
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from src.metrics.ranking import (
        compute_auc,
        compute_gauc,
        compute_logloss,
        compute_pcoc,
        evaluate_binary_predictions,
    )
    HAS_SCIENTIFIC = True
except ImportError:
    HAS_SCIENTIFIC = False


@unittest.skipUnless(HAS_SCIENTIFIC, "numpy and scikit-learn required")
class RankingMetricsTests(unittest.TestCase):
    def test_auc_matches_sklearn_without_ties(self):
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=500)
        y_score = rng.random(size=500)
        self.assertAlmostEqual(compute_auc(y_true, y_score), roc_auc_score(y_true, y_score), places=12)

    def test_auc_handles_partial_and_full_ties_exactly(self):
        # 局部并列分数（面试必考边界！）
        y_true = [0, 1, 0, 1, 1, 0, 1]
        y_score = [0.1, 0.4, 0.4, 0.4, 0.8, 0.8, 0.9]
        self.assertAlmostEqual(compute_auc(y_true, y_score), roc_auc_score(y_true, y_score), places=12)

        # 全并列分数必须严格返回 0.5
        self.assertAlmostEqual(compute_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5, places=12)

    def test_auc_returns_none_for_single_class_or_empty(self):
        self.assertIsNone(compute_auc([], []))
        self.assertIsNone(compute_auc([0, 0, 0], [0.1, 0.2, 0.3]))
        self.assertIsNone(compute_auc([1, 1], [0.8, 0.9]))

    def test_gauc_exposure_weighted_and_coverage_stats(self):
        # u1: 4 条曝光，全对 -> AUC=1.0
        # u2: 2 条曝光，分数并列 -> AUC=0.5
        # u3: 2 条曝光，全负 -> 剔除
        # None: 1 条曝光，缺 101 域 -> 剔除
        y_true = [0, 0, 1, 1, 0, 1, 0, 0, 1]
        y_score = [0.1, 0.2, 0.8, 0.9, 0.5, 0.5, 0.2, 0.3, 0.7]
        users = ["u1", "u1", "u1", "u1", "u2", "u2", "u3", "u3", None]

        res = compute_gauc(y_true, y_score, users)
        self.assertAlmostEqual(res["gauc"], (4 * 1.0 + 2 * 0.5) / 6.0, places=12)
        self.assertEqual(res["valid_users"], 2)
        self.assertEqual(res["total_users"], 3)
        self.assertAlmostEqual(res["valid_user_ratio"], 2.0 / 3.0, places=12)
        self.assertEqual(res["valid_samples"], 6)
        self.assertEqual(res["total_samples"], 9)
        self.assertAlmostEqual(res["valid_sample_ratio"], 6.0 / 9.0, places=12)

    def test_pcoc_and_logloss(self):
        self.assertAlmostEqual(compute_pcoc([1, 0, 1, 0], [0.8, 0.2, 0.6, 0.4]), 1.0, places=12)
        self.assertAlmostEqual(compute_pcoc([1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5]), 2.0, places=12)
        self.assertIsNone(compute_pcoc([0, 0, 0], [0.1, 0.2, 0.3]))
        self.assertIsNone(compute_pcoc([], []))
        self.assertIsNotNone(compute_logloss([1, 0], [0.9, 0.1]))

    def test_evaluate_binary_predictions_subgroups(self):
        y_true = [0, 1, 0, 1, 0, 1]
        y_score = [0.1, 0.9, 0.2, 0.8, 0.4, 0.6]
        users = ["u_cold", "u_cold", "u_low", "u_low", "u_high", "u_high"]
        user_train_stats = {
            "u_low": {"exposures": 10, "clicks": 1},
            "u_high": {"exposures": 100, "clicks": 8},
        }
        report = evaluate_binary_predictions(
            y_true,
            y_score,
            user_ids=users,
            user_train_stats=user_train_stats,
            high_activity_threshold=50,
        )
        self.assertAlmostEqual(report["overall"]["auc"], 1.0, places=12)
        self.assertAlmostEqual(report["overall"]["gauc"], 1.0, places=12)
        self.assertEqual(report["subgroups"]["cold_start"]["samples"], 2)
        self.assertEqual(report["subgroups"]["low_active"]["samples"], 2)
        self.assertEqual(report["subgroups"]["high_active"]["samples"], 2)


if __name__ == "__main__":
    unittest.main()
