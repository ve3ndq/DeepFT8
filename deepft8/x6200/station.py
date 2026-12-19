"""Offline defaults; live settings stay outside Git."""
from pathlib import Path

HOST = '127.0.0.1'
URL = ''
PIN = b''
if (Path(__file__).resolve().parents[2] / 'station_local.py').is_file():
    from station_local import HOST, URL, PIN
