"""Keep the exact over-the-air tone sequence as well as printable text."""
import ctypes as ct
import numpy as np
from deepft8.decoder import deep


class Frame(str):
    def __new__(cls,text,tones):
        obj=super().__new__(cls,text)
        tones=np.asarray(tones)
        if tones.shape!=(79,) or not np.isin(tones,np.arange(8)).all():
            raise ValueError('Expected 79 tones numbered 0 to 7')
        obj.tones=tones.astype(np.uint8)
        obj.tones.setflags(write=False)
        return obj


def decoded(text):
    """Consume the most recent successful decode on this thread, once."""
    tones=np.empty(79,np.uint8)
    if not deep.CODEC.decoded_tones(text.encode('ascii'),ct.c_void_p(tones.ctypes.data)):
        raise ValueError('No matching decoded frame')
    return Frame(text,tones)
