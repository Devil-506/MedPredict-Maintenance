import unittest
import numpy as np
from public_benchmark import feature_matrix
class TestBenchmark(unittest.TestCase):
    def test_features(self):
        x=feature_matrix(np.array([[1.,2.,3.],[4.,5.,6.]]));self.assertEqual(x.shape,(2,6));np.testing.assert_allclose(x[:,0],[2,5])
