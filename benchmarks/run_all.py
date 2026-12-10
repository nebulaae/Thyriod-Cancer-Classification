"""
run_all.py — one command for the whole testing harness.

  1. unit + system tests (pytest, JUnit XML)
  2. inference benchmark: latency / throughput / memory, CPU baseline vs GPU, 30 runs
  3. stress test: load ramp to breaking point, fault injection, recovery (live web server)
  4. diagnostic sensitivity sweeps (needs the A3 fold models from ablation.py)
  5. paper figures from the raw telemetry

Usage:  python benchmarks/run_all.py --data_root data/thyroid [--skip stress sensitivity]
Everything is written to results/ (raw CSV/logs) and paper/figures/ (vector PDFs).
"""

import os, sys, time, argparse, subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def step(name, cmd):
    print(f"\n=== {name} ===\n$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd, cwd=ROOT, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    print(f"--- {name}: exit {rc} in {time.time() - t0:.0f} s", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='data/thyroid')
    ap.add_argument('--skip', nargs='*', default=[], choices=['tests', 'bench', 'stress', 'sensitivity', 'figures'])
    args = ap.parse_args()
    py = sys.executable
    os.makedirs(os.path.join(ROOT, 'results', 'telemetry'), exist_ok=True)
    plan = [
        ('tests', [py, '-m', 'pytest', 'tests/', '-q', '--junitxml=results/telemetry/pytest_report.xml']),
        ('bench', [py, 'benchmarks/bench_inference.py', '--runs', '30', '--patients', '20']),
        ('stress', [py, 'benchmarks/stress_test.py']),
        ('sensitivity', [py, 'benchmarks/sensitivity.py', '--data_root', args.data_root]),
        ('figures', [py, 'benchmarks/make_figures.py']),
    ]
    failed = [name for name, cmd in plan if name not in args.skip and step(name, cmd) != 0]
    print('\nAll steps passed.' if not failed else f'\nFailed steps: {failed}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
