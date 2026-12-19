import unittest
import numpy as np
from deepft8.research import controls


class Controls(unittest.TestCase):
    def test_preserve_blocks(self):
        x=np.arange(180000)
        x.flags.writeable=False
        y=controls.scramble(x,23)
        self.assertFalse(np.array_equal(x,y))
        np.testing.assert_array_equal(y,controls.scramble(x,23))
        np.testing.assert_array_equal(np.sort(y),x)
        self.assertTrue((np.diff(y.reshape(100,1800),axis=1)==1).all())

    def test_shift(self):
        x=np.zeros(180000); x[500]=1
        self.assertEqual(controls.translate(x,.125).argmax(),2000)
        self.assertFalse(controls.translate(x,-.125).any())
