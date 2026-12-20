"""Measure pre-Coin patch effects as positive controls for post-Coin patches."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(seed, arms):
    folder = ROOT / 'outputs' / f'study-{seed}'
    for arm in arms:
        prefix = folder / f'{arm}-pre'
        output = folder / f'{arm}-pre-patch.npz'
        report = folder / f'{arm}-pre-patch.json'
        if not output.exists():
            subprocess.run([sys.executable, 'src/measure.py', arm, '--split', 'test',
                            '--direction', str(prefix) + '-probe.npy', '--out', str(output)],
                           cwd=ROOT, check=True)
        if not report.exists():
            subprocess.run([sys.executable, 'src/analyze.py', 'report', str(output),
                            '--probe', str(prefix) + '-probe.npz', '--out', str(report)],
                           cwd=ROOT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--arm', choices=('A', 'B', 'C'))
    args = parser.parse_args()
    main(args.seed, (args.arm,) if args.arm else ('A', 'B', 'C'))
