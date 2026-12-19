"""Command-line entry point for the source checkout."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(prog='deepft8', description='Receive-only X6200 FT8 tools')
    commands = parser.add_subparsers(dest='command', required=True)
    decode = commands.add_parser('decode', help='Decode one 15-second WAV as JSON')
    decode.add_argument('wav', type=Path)
    commands.add_parser('monitor', help='Start the X6200 comparison dashboard')
    commands.add_parser('archive', help='Log dashboard observations to SQLite')
    args = parser.parse_args()
    if args.command == 'archive':
        from deepft8.dashboard import monitor_archive
        return monitor_archive.main()
    if args.command == 'monitor':
        from deepft8.dashboard import monitor
        return monitor.main()
    if not args.wav.is_file():
        parser.error(f'not a file: {args.wav}')
    from deepft8.decoder import bench, refine
    try:
        samples = bench.prepare(args.wav.resolve())
    except (ValueError, subprocess.CalledProcessError, OSError):
        parser.error('expected one 15-second recording readable by FFmpeg')
    hits = [dict(hz=float(hz), start_s=float(start), text=str(text))
            for group in refine.decode(samples) for hz, start, text in group]
    print(json.dumps(hits, allow_nan=False))


if __name__ == '__main__':
    main()
