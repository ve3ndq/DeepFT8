import unittest
from deepft8.research import report


class ReportTest(unittest.TestCase):
    def test_paired(self):
        a=[800,.5,'CQ N0BTN EM28']
        b=[1600,.6,'CQ NF3R FN20']
        wrong=[1300,.2,'CQ NF3R FN20']
        result=report.counts([dict(truth=[a,b],base=[a],deep=[a,b,wrong])])
        self.assertEqual(result,dict(n=2,base=1,deep=2,both=1,added=1,lost=0,base_wrong=0,deep_wrong=1))

    def test_threshold(self):
        self.assertAlmostEqual(report.threshold({-21:.7,-22:.1}),-21.333333333)
        self.assertIsNone(report.threshold({-21:.7,-22:.6}))

    def test_null(self):
        d=report.counts([dict(truth=[],base=[],deep=[[800,.5,'BAD']])])
        self.assertEqual(d['deep_wrong'],1)
