import unittest
from pathlib import Path
import json
import numpy as np
from deepft8.decoder import bench
from deepft8.decoder import tracking
from deepft8.decoder import discovery


class Discovery(unittest.TestCase):
    def test_silence(self):
        self.assertEqual(list(discovery.peaks(np.zeros(180000),80)),[])

    @unittest.skipUnless(Path('data/phase-x6200.jsonl').exists(),'private X6200 capture')
    def test_crowded(self):
        with open('data/phase-x6200.jsonl') as f:
            r=json.loads(next(f))
        x=bench.prepare(r['path'])
        peaks=list(discovery.peaks(x,80))
        self.assertLessEqual(len(peaks),80)
        self.assertGreaterEqual(sum(any(abs(f-g)<=2 and abs(t-v)<=.12 for g,v in peaks)
                                    for f,t,m in r['stable']),25)

    @unittest.skipUnless(Path('data/slot.wav').exists(),'private X6200 capture')
    def test_iterative(self):
        x=bench.prepare('data/slot.wav')
        rounds=discovery.decode(x,passes=3,limit=50)
        self.assertGreater(len(rounds),1)
        labels=[m for hits in rounds for _,_,m in hits]
        self.assertEqual(len(set(labels)),len(labels))
        self.assertGreaterEqual(len(labels),28)
        self.assertIn('CQ WA4TED EM75',labels)

    def test_early(self):
        from deepft8.decoder import deep
        x=deep.simulate('CQ W4VPK FM02',970.9,.42,-12,374)
        x=np.r_[x[9600:],np.zeros(9600)]
        hits=discovery.rescue(x,limit=10)
        self.assertTrue(any(abs(t+.38)<.05 and m=='CQ W4VPK FM02' for f,t,m in hits))

    def test_safety(self):
        from deepft8.decoder import deep
        msg='CQ VE6CV DN39'
        z=np.eye(8)[deep.encode(msg)]
        self.assertTrue(discovery.supports(z,msg))
        self.assertFalse(discovery.supports(z*0,msg))
        self.assertFalse(discovery.supports(z,'CQ W4VPK FM02'))

    def test_final_pass(self):
        x=np.zeros(180000)
        self.assertEqual(discovery.decode(x,finish=True),[[],[]])

    def test_reject_short(self):
        with self.assertRaises(ValueError):
            list(discovery.peaks(np.ones(150000),80))
