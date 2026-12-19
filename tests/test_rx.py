import unittest, struct, pathlib
from deepft8.x6200 import rx

class Receiver(unittest.TestCase):
    def test_live_requires_secure_url_and_pin(self):
        from unittest.mock import patch
        for url, pin in [('ws://radio.invalid', bytes(32)), ('wss://radio.invalid', b'')]:
            with patch.multiple(rx, URL=url, PIN=pin), self.assertRaises(ValueError):
                rx.fingerprint()

    def test_frame(self):
        packet = struct.pack('<16I',0,24000,0,0,0,512,1,1,*([0]*8))+bytes(1024)
        self.assertEqual(rx.pcm(packet),bytes(1024))
        for bad in [packet[:-1],packet[:24]+bytes(4)+packet[28:]]:
            with self.assertRaises(ValueError): rx.pcm(bad)

    def test_result(self):
        self.assertEqual(rx.parse('000000 +15.0 +0.56  669 ~  CQ WA4TED EM75'),dict(hz=669,offset_s=.56,score=15.,message='CQ WA4TED EM75'))

    def test_slot(self):
        self.assertEqual(rx.align(13.25),42000)
        self.assertEqual(rx.align(15),0)

    @unittest.skipUnless(pathlib.Path('data/x6200-1797443643.wav').exists(),'private recording')
    def test_replay(self):
        rows=rx.replay('data/x6200-1797443643.wav',11.67)
        self.assertIn('CQ CO8LY FL20',[r['message'] for r in rows])
