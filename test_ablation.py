import unittest
from ablation import evaluate
class TestAblation(unittest.TestCase):
    def test_disjoint_and_complete(self):
        r=evaluate(5)
        self.assertEqual(len(r["train_devices"]),30)
        self.assertEqual(len(r["test_devices"]),10)
        self.assertFalse(set(r["train_devices"])&set(r["test_devices"]))
        self.assertEqual(set(r["metrics"]),{"constant","age_baseline","age_only_rf","sensors_only_rf","all_features_rf"})
        for m in r["metrics"].values():
            self.assertEqual(len(m["per_device_mae"]),10)
            self.assertGreaterEqual(m["worst_device_mae"],m["mean_device_mae"])
