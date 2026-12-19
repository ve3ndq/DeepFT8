import unittest
from deepft8.research import analysis_ft8 as a


class Analysis(unittest.TestCase):
    def test_crossing(self):
        self.assertAlmostEqual(a.crossing([(-22,.25),(-21,.75)]),-21.5)
        self.assertIsNone(a.crossing([(-22,.51),(-21,.75)]))
        self.assertEqual(a.crossing([(-22,.50),(-21,.75)]),-22)
        self.assertIsNone(a.crossing([(-22,.51),(-21,.25)]))

    def test_correlated(self):
        self.assertEqual(a.interval([[2,2],[3,3]]),[0.,0.])
        self.assertEqual(a.interval([[2,3],[2,3]]),[50.,50.])

    def test_hash(self):
        with self.assertRaises(ValueError):
            a.unique([dict(sha256='x'),dict(sha256='x')])
