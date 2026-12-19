"""Exercise the source checkout as a user, without station access."""
import json
import subprocess
import sys


def test_offline_example():
    result = subprocess.run(
        [sys.executable, '-m', 'deepft8', 'decode',
         'vendor/ft8_lib/test/wav/20m_busy/test_07.wav'],
        capture_output=True, text=True, timeout=120, check=True,
    )
    hits = json.loads(result.stdout)
    assert hits and len({hit['text'] for hit in hits}) == len(hits)
    assert all(100 <= hit['hz'] <= 3000 for hit in hits)


def test_missing_recording(tmp_path):
    result = subprocess.run(
        [sys.executable, '-m', 'deepft8', 'decode', str(tmp_path / 'absent.wav')],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 2
    assert 'not a file' in result.stderr
