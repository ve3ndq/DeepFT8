import unittest
from pathlib import Path
import numpy as np
from deepft8.decoder import deep
from deepft8.decoder import tracking


class TrackingTest(unittest.TestCase):
    def test_follow(self):
        tones=deep.encode('CQ VE6CV DN39')
        phase=2.8*np.sin(np.arange(79)*.32)
        z=np.eye(8)[tones]*np.exp(1j*phase[:,None])
        out=tracking.metrics(z)
        self.assertEqual(deep.joint(out),'CQ VE6CV DN39')
        self.assertTrue(np.isfinite(tracking.metrics(z*0)).all())

    def test_air_gain(self):
        from deepft8.decoder import bench
        if not Path('data/slot.wav').exists():
            self.skipTest('private recording')
        x=bench.prepare('data/slot.wav')
        fixed=tracking.texts(deep.search(x,80))
        adaptive=tracking.texts(tracking.search(x))
        self.assertTrue(fixed <= adaptive)
        self.assertGreater(len(adaptive),len(fixed))

    def test_pair_must_match(self):
        with self.assertRaises(ValueError):
            tracking.compare({'sha256':'wrong'},np.zeros(180000,dtype=np.int16))

    def test_summary(self):
        a=(777,.3,'CQ KF0MSJ EM48')
        b=(980,.55,'CQ WY0V EN12')
        d=tracking.summary([dict(stable=[a],fixed=[],magnitude=[b],adaptive=[a,b])])
        self.assertEqual(d['adaptive_only'],1)
        self.assertEqual(d['phase_only_vs_magnitude'],1)
        self.assertEqual(d['shared'],1)

    def test_count_once(self):
        h=(991,.7,'CQ KQ4LTA EM92')
        self.assertEqual(tracking.texts([h,h,(101,.7,h[2]),(3200,.7,'OUT')]),{h[2]})

    @unittest.skipUnless(Path('data/slot.wav').exists(),'private recording')
    def test_reference(self):
        from deepft8.decoder import bench
        x=bench.prepare('data/slot.wav')
        self.assertIn('CQ WA4TED EM75',tracking.texts(tracking.stable(x)))
