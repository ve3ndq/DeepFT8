import unittest
from deepft8.research import audit


class Audit(unittest.TestCase):
    def test_evidence(self):
        a=[1500,.6,'CQ N0BTN EM28']
        b=[1660,.7,'CQ WA4TED EM75']
        c=[1421,.5,'<...> NF3R FN20']
        d=[1830,.4,'CQ NC8X EN81']
        e=[2100,.6,'CQ JA1FWS QM05']
        rows=[dict(path='slot1',sha256='a',stable=[a],standard=[b],d3=[[a,b,c,d,e]],check=[b,c]),
              dict(path='slot2',sha256='b',stable=[d],standard=[],d3=[[d]],check=[])]
        table=audit.evidence(rows)
        self.assertEqual([r['support'] for r in table],['same slot','unresolved hash','other slot','unverified'])
        self.assertTrue(table[0]['standard'] and table[0]['residual'])
        self.assertFalse(table[2]['standard'])
        self.assertEqual(len(audit.slots(rows)),2)
        self.assertEqual(audit.slots(rows)[0]['both_refs'],2)
        self.assertEqual(audit.slots(rows)[0]['full_frame_deep'],4)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            audit.slots([dict(sha256='a'),dict(sha256='a')])
