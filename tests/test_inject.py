import unittest
import numpy as np
from deepft8.research import inject


class Inject(unittest.TestCase):
    def test_balanced(self):
        x=np.random.default_rng(122).normal(size=180000)
        pcm,items=inject.mix(x,918)
        self.assertEqual(pcm.dtype,np.int16)
        self.assertLessEqual(abs(pcm).max(),30000)
        self.assertEqual(len(items),24)
        self.assertEqual(len(set(t['hit'][2] for t in items)),24)
        for mode in ('stable','flutter'):
            for db in inject.DB:
                group=[t for t in items if t['mode']==mode and t['db']==db]
                self.assertEqual(len(group),2)
                for t in group:
                    self.assertAlmostEqual(t['power'],10**(db/10)*2500/6000,places=9)
        np.testing.assert_array_equal(inject.mix(x,918)[0],pcm)

    def test_silent(self):
        with self.assertRaises(ValueError):
            inject.mix(np.zeros(180000),1)

    def test_match(self):
        h=[1200,.5,'CQ WA4TED EM75']
        row=dict(truth=[dict(hit=h,mode='stable',db=-21)],mt=[h],deep=[[1204,.5,h[2]]])
        self.assertEqual(inject.score([row])[('stable',-21)],(1,1,0,0))
