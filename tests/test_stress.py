import unittest
from deepft8.research import stress


class Stress(unittest.TestCase):
    def test_paired(self):
        a=(1277,.5,'CQ WA4TED EM75')
        b=(2300,.6,'CQ W3SSB FM03')
        c=(1287,.5,a[2])
        row=dict(stable=[a,b],standard=[a,b],rounds=[[a]],noisy_mt=[a,b],noisy_deep=[c])
        self.assertEqual(stress.score([row]),dict(targets=1,mt=1,deep=0,shared=0,mt_only=1,deep_only=0))

    def test_no_double_count(self):
        a=(1277,.5,'CQ WA4TED EM75')
        row=dict(stable=[a,a],standard=[a],rounds=[[a]],noisy_mt=[a],noisy_deep=[a,a])
        self.assertEqual(stress.score([row])['shared'],1)
