import unittest
import numpy as np
from deepft8.decoder import deep
from deepft8.decoder import peel
from deepft8.decoder import waveform


class Waveform(unittest.TestCase):
    def test_raw(self):
        tones=deep.encode('CQ N0BTN EM28')
        msg=deep.joint(np.eye(8)[tones[deep.DATA]])
        raw=waveform.decoded(msg)
        self.assertEqual(str(raw),msg)
        np.testing.assert_array_equal(raw.tones,tones)
        np.testing.assert_allclose(peel.template(raw),peel.template(msg))
        with self.assertRaises(ValueError):
            waveform.decoded('wrong')

    def test_missing_call_identity(self):
        tones=deep.encode('CQ N0BTN EM28')
        partial=waveform.Frame('<...> TEST',tones)
        x=deep.simulate('CQ N0BTN EM28',1100,.52,5,42)
        y,accepted=peel.subtract(x,[(1100,.52,partial)])
        self.assertEqual(accepted,[partial])
        self.assertLess(y.std(),1.12)
        self.assertEqual(peel.subtract(x,[(1100,.52,str(partial))])[1],[])

    def test_invalid(self):
        for tones in (np.zeros(78),np.full(79,9)):
            with self.assertRaises(ValueError):
                waveform.Frame('text',tones)
