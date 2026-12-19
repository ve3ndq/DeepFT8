import unittest
from deepft8.research import field


class Field(unittest.TestCase):
    def test_unique(self):
        row={'path':'a','stable':[(1500,.7,'CQ WA4TED EM75')],
             'standard':[(960,.5,'CQ W3SSB FM03')],
             'rounds':[[(960,.5,'CQ W3SSB FM03'),(2000,.2,'CQ W3SSB FM03')],
                       [(700,.6,'CQ W4VPK FM02')]]}
        stats=field.summarize([row])
        self.assertEqual((stats['deep'],stats['mt'],stats['both_refs'],stats['unique_deep']),(2,1,2,1))
        self.assertEqual(stats['all'],3)

    def test_unpaired(self):
        with self.assertRaises(ValueError):
            field.join([dict(path='a',sha256='1')],[dict(path='a',sha256='2')])

    def test_duplicate_masks_missing(self):
        a=dict(path='a',sha256='1')
        b=dict(path='b',sha256='2')
        with self.assertRaises(ValueError):
            field.join([a,b],[a,a])
