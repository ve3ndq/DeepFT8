import unittest
from pathlib import Path
import tempfile
import wave
from deepft8.x6200 import listen
from deepft8.x6200 import rx


class Listen(unittest.TestCase):
    def test_boundaries(self):
        # Exercise non-aligned packets and preserve the unused tail.
        stream=listen.Framer(29.99)
        frames=[]
        slot=15*rx.RATE*2
        audio=b'X'*480+b'A'*slot+b'B'*slot+b'C'*1024
        for n in range(0,len(audio)-1023,1024):
            frames.extend(stream.feed(audio[n:n+1024]))
        self.assertEqual(frames,[(30,b'A'*slot),(45,b'B'*slot)])

    def test_bad(self):
        with self.assertRaises(ValueError):
            listen.Framer(0).feed(bytes(100))

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=listen.archive(Path(tmp),30,bytes(720000))
            with wave.open(str(path)) as wav:
                self.assertEqual(wav.getnframes(),360000)
                self.assertEqual(wav.getframerate(),24000)
            with self.assertRaises(FileExistsError):
                listen.archive(Path(tmp),30,bytes(720000))

    def test_radio_state(self):
        with self.assertRaises(RuntimeError):
            listen.guard('TRX:0,true;')
        listen.guard('trx:0,false;')
