import unittest
import numpy as np
from deepft8.decoder import deep
from deepft8.research import quick


class Quick(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(quick.decode(np.zeros(180000)),[[],[]])

    def test_weak(self):
        text='CQ WA4TED EM75'
        x=deep.simulate(text,966.37,.71,-20,763)
        hits=sum(quick.decode(x),[])
        self.assertEqual([h[2] for h in hits],[text])
        self.assertLess(abs(hits[0][0]-966.37),.25)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            quick.decode(np.zeros(16000))
