import unittest
import numpy as np
from scipy import fft
from deepft8.decoder import deep
from deepft8.decoder import refine
from deepft8.decoder import tracking


class Refine(unittest.TestCase):
    def test_drift(self):
        msg='CQ N0BTN EM28'
        x=deep.simulate(msg,1349.7,.71,-10,11)
        phase=np.arange(len(x))/12000
        from scipy.signal import hilbert
        y=(hilbert(x)*np.exp(1j*2*np.pi*.04*(phase-7)**2)).real
        f,t,z=refine.local(fft.fft(y),1349.45,.68)
        self.assertLess(abs(f-1349.7),.25)
        self.assertLess(abs(t-.71),.025)
        self.assertEqual(deep.joint(tracking.metrics(z)),msg)

    def test_templates(self):
        msg='CQ N0BTN EM28'
        x=deep.simulate(msg,1220,.48,-8,611)
        hits=tracking.search(x,3,finder=lambda x,n: [(1220,.48)],raw=True)
        self.assertEqual(len(hits),1)
        np.testing.assert_array_equal(hits[0][2].tones,deep.encode(msg))

    def test_residual(self):
        msg='CQ W4VPK FM02'
        x=deep.simulate(msg,970.9,.42,-12,374)
        x=refine.shifted(x,-9600)
        hits=refine.recover(x,limit=12)
        self.assertTrue(any(abs(t+.38)<.05 and m==msg for f,t,m in hits))
        self.assertFalse(refine.recover(np.zeros(180000),limit=12))

    def test_padded(self):
        for n in (-10,10):
            x=np.arange(180000)
            shifted=refine.shifted(x,n)
            self.assertEqual(shifted.shape,x.shape)
            self.assertEqual(shifted[1000],1000-n)
            self.assertEqual(shifted[0 if n>0 else -1],0)
