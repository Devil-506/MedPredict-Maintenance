import unittest,numpy as np
from main import fleet,experiment
class TestMaintenance(unittest.TestCase):
    def test_shape(self):
        x,y,g=fleet();self.assertEqual(len(x),len(y));self.assertEqual(len(y),len(g));self.assertTrue((y>0).all())
    def test_model(self):
        r=experiment();self.assertEqual(r['held_out_devices'],10);self.assertLess(r['rul_mae_steps'],r['constant_baseline_mae_steps'])
