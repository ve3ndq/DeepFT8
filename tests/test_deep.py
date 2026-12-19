import unittest
import numpy as np
from deepft8.decoder import deep


class DeepTest(unittest.TestCase):
    def test_roundtrip(self):
        tones = deep.encode('CQ VE6CV DN39')
        self.assertEqual(''.join(map(str,tones)), '3140652000000001140245507202335427163140652206743723011545630042500574603140652')
        self.assertEqual(deep.unpack(np.eye(8)[tones[deep.DATA]]), 'CQ VE6CV DN39')
        self.assertIsNone(deep.unpack(np.zeros((58,8))))

    def test_blind(self):
        x = deep.simulate('CQ WA4TED EM75', 966.37, .71, -20, 763)
        hits = deep.search(x)
        self.assertTrue(any(abs(f-966.37)<.1 and abs(t-.71)<.015 and m=='CQ WA4TED EM75' for f,t,m in hits))

    def test_single_signal(self):
        x = deep.simulate('CQ WA4TED EM75',966.37,.71,-20,287)
        self.assertTrue(any(m=='CQ WA4TED EM75' for _,_,m in deep.search(x)))

    def test_null(self):
        self.assertFalse(deep.search(np.random.default_rng(444).normal(size=180000)))
        self.assertFalse(deep.search(np.zeros(180000)))
