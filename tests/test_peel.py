import unittest
import numpy as np
from deepft8.decoder import deep
from deepft8.decoder import peel


class PeelTests(unittest.TestCase):
    def test_subtraction(self):
        msg='CQ WA4TED EM75'
        x=deep.simulate(msg,966.37,.71,8,763)
        y,accepted=peel.subtract(x,[(966,.7,msg)])
        self.assertEqual(len(accepted),1)
        self.assertLess(y.std(),1.1)
        self.assertGreater(x.std(),1.6)

    def test_combination(self):
        a=(975,.52,'CQ NF3R FN20')
        b=(1850,.71,'CQ CO8LY FL20')
        self.assertEqual(peel.combine([a],[(976,.60,a[2]),b],[b]),[a,b])

    def test_no_image_or_band_edge_credit(self):
        base=[(1796,.7,'CQ WY0V EN12')]
        extras=[(1917,.7,'CQ WY0V EN12'),(149,.8,'K8ZI AI0Y RRR')]
        self.assertEqual(peel.increment(base,extras,[]),[])

    def test_wrong_message(self):
        x=np.random.default_rng(3).normal(size=180000)
        y,accepted=peel.subtract(x,[(1300,.8,'CQ WA4TED EM75')])
        self.assertFalse(accepted)
        np.testing.assert_allclose(y,x,atol=1e-8)
