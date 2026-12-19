import unittest
import numpy as np
from deepft8.decoder import deep
from deepft8.decoder import trellis


class Trellis(unittest.TestCase):
    def test_soft_phase(self):
        tones=deep.encode('CQ N0BTN EM28')
        phase=2.8+.25*np.arange(79)
        z=np.eye(8)[tones]*np.exp(1j*phase[:,None])
        y=trellis.metrics(z)
        self.assertEqual(y.shape,(58,8))
        self.assertEqual(deep.joint(y),'CQ N0BTN EM28')
        np.testing.assert_allclose(trellis.metrics(z*1j),y,atol=1e-5)

    def test_batch_cq(self):
        msg='CQ W4VPK FM02'
        z=np.eye(8)[deep.encode(msg)]*np.exp(.2j*np.arange(79)[:,None])
        soft=trellis.metrics(np.stack([z,z*1j]),cq=True)
        self.assertEqual(soft.shape,(2,58,8))
        self.assertEqual(deep.joint(soft[0]),msg)

    def test_turbo(self):
        msg='K1ABC W9XYZ EN37'
        z=np.eye(8)[deep.encode(msg)]*np.exp(.2j*np.arange(79)[:,None])
        self.assertEqual(trellis.turbo(z),msg)
        self.assertIsNone(trellis.turbo(z*0))

    def test_osd(self):
        msg='CQ VE6CV DN39'
        coded=np.argsort(deep.GRAY)[deep.encode(msg)[deep.DATA]]
        llr=np.where(deep.BITS[coded],4.,-4.).ravel()
        # Two errors in systematic positions; parity bits less reliable.
        llr[91:]*=.7
        llr[[12,33]]*=-1
        self.assertEqual(trellis.osd(llr),msg)
        self.assertIsNone(trellis.osd(np.zeros(174)))

    def test_no_evidence(self):
        self.assertIsNone(deep.joint(trellis.metrics(np.zeros((79,8),complex))))
