import unittest
from deepft8.research import pair


class Pair(unittest.TestCase):
    def test_conservative(self):
        a=(1000,.5,'CQ K1ABC FN42')
        b=(1100,.7,'CQ WA4TED EM75')
        c=(1200,.4,'<...> NF3R FN20')
        d=(198,.8,'K1ABC W9XYZ +01')
        e=(1090,.7,b[2])
        result=pair.evaluate([a],[a,b,b,c,d],[e,c,d])
        self.assertEqual(result['extras'],[b,c,d])
        self.assertEqual(result['agreed'],[d])
        self.assertEqual(result['missed'],[])
        self.assertEqual(pair.evaluate([a],[],[b])['extras'],[])

    def test_unpaired(self):
        with self.assertRaises(ValueError):
            pair.measure(dict(path='vendor/ft8_lib/test/wav/20m_busy/test_07.wav',sha256='bad',stable=[]))
