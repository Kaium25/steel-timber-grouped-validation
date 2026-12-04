"""Regression checks for the fixed-seed synthetic demo."""

import math
import unittest

from demo import run_validation


class ValidationTests(unittest.TestCase):
    def test_out_of_fold_evaluation(self):
        # The run checks fold isolation and exactly one prediction per sample.
        metrics, figure_data = run_validation()
        self.assertEqual(metrics["dataset"], "synthetic")
        observed, predicted = figure_data
        self.assertEqual(metrics["specimens"], 120)
        self.assertEqual(metrics["connection_groups"], 30)
        self.assertEqual(len(observed), len(predicted))
        self.assertTrue(all(map(math.isfinite, predicted)))
        self.assertLess(metrics["grouped_oof_rmse_kn"], metrics["reference_rmse_kn"])
