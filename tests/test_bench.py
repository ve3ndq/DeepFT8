import unittest
import numpy as np
from deepft8.decoder import bench


class BenchTests(unittest.TestCase):
    def test_parser(self):
        line='175415 -19 -0.0  259 ~  CQ W4VPK FM02                         a1'
        self.assertEqual(bench.rows(line),[(259, .5, 'CQ W4VPK FM02')])
        self.assertEqual(bench.rows('<DecodeFinished>   0  36        0'),[])
        self.assertEqual(bench.rows('000000 -21  0.2 1246 ~  K1ABC W9XYZ EN37                    ?'),
                         [(1246,.7,'K1ABC W9XYZ EN37')])

    def test_match(self):
        known = [(1100,.4,'CQ N0BTN EM28')]
        self.assertFalse(bench.match((1130,.4,'CQ N0BTN EM28'),known))
        self.assertTrue(bench.match((1101,.5,'CQ N0BTN EM28'),known))
        self.assertFalse(bench.match((1100,.4,'CQ N0BTN EM29'),known))

    def test_weak_recovery(self):
        x,truth=bench.trial(-22,17)
        hits=bench.deep.search(x,80)
        self.assertTrue(all(bench.match(h,truth) for h in hits))
        self.assertGreaterEqual(len(hits),12)

    def test_control(self):
        x,truth=next(bench.controls(1,False))
        self.assertEqual(x.shape,(180000,))
        self.assertEqual(x.dtype,np.int16)
        self.assertEqual(truth,[])

    def test_noise_injection(self):
        x=np.tile([1000,-1000],90000).astype(np.int16)
        y=bench.noisier(x,2,700)
        self.assertEqual(y.dtype,np.int16)
        self.assertAlmostEqual(np.corrcoef(x,y)[0,1],1/np.sqrt(5),places=2)
        np.testing.assert_array_equal(y,bench.noisier(x,2,700))

    def test_levels(self):
        x,truth=bench.trial(-22,47)
        self.assertEqual(len(truth),24)
        self.assertEqual(len(x),180000)
        self.assertTrue(.94<np.std(x)<1.1)
