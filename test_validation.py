import unittest,math
from validation import evaluate
class TestFleetEvaluation(unittest.TestCase):
    def test_disjoint_devices(self):
        r=evaluate();self.assertEqual(len(r['runs']),3)
        for case in r['runs']:
            self.assertFalse(set(case['train_devices'])&set(case['test_devices']))
            self.assertEqual(len(case['per_device']),12)
            self.assertTrue(math.isfinite(case['rmse_steps']))
            self.assertAlmostEqual(sum(case['feature_importance'].values()),1)
