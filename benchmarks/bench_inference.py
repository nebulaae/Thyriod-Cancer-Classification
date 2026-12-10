"""
bench_inference.py — repeated, fixed-workload inference benchmark (latency, throughput, memory).

Workload: N patients sampled once with a fixed seed from metadata.csv (real images).
For each device (cpu = baseline deployment, cuda = GPU deployment) the workload is
run R times after a warm-up; every request is logged by the inference service
(results/telemetry/bench_requests.csv) and every run is summarised in
results/telemetry/bench_runs.csv.

Usage: python benchmarks/bench_inference.py --runs 30 --patients 20 [--devices cpu cuda]
"""

import os, sys, time, argparse, platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from inference import MedAIPredictor
from telemetry import process_rss_mb

OUT = os.path.join('results', 'telemetry')


def workload(metadata, n, seed):
    df = pd.read_csv(metadata)
    pick = df.sample(n=n, random_state=seed)
    return [(r.patient_id, r.us_path, r.patch_paths.split(';')) for r in pick.itertuples()]


def run_device(device, cases, runs, warmup, ckpt):
    pred = MedAIPredictor(ckpt, device=device, telemetry_path=os.path.join(OUT, 'bench_requests.csv'),
                          source=f'bench_{device}')
    for _, us, pats in cases[:warmup]:           # warm-up (not recorded in run summaries)
        pred.predict(us, pats)
    rows = []
    for r in range(runs):
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        lat = []
        t0 = time.perf_counter()
        for _, us, pats in cases:
            lat.append(pred.predict(us, pats).latency_ms)
        wall = time.perf_counter() - t0
        rows.append({
            'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'device': device, 'run': r, 'n_requests': len(cases),
            'latency_mean_ms': float(np.mean(lat)), 'latency_p50_ms': float(np.percentile(lat, 50)),
            'latency_p95_ms': float(np.percentile(lat, 95)), 'throughput_rps': len(cases) / wall,
            'rss_mb': process_rss_mb(),
            'cuda_peak_mb': torch.cuda.max_memory_allocated() / 2**20 if device == 'cuda' else np.nan,
        })
        print(f"[{device}] run {r + 1}/{runs}: mean {rows[-1]['latency_mean_ms']:.1f} ms, "
              f"{rows[-1]['throughput_rps']:.2f} req/s")
    del pred
    if device == 'cuda':
        torch.cuda.empty_cache()
    return rows


def environment():
    env = {'os': platform.platform(), 'python': platform.python_version(), 'torch': torch.__version__,
           'cpu': platform.processor(), 'cpu_threads': os.cpu_count()}
    if torch.cuda.is_available():
        env['gpu'] = torch.cuda.get_device_name(0)
        env['cuda'] = torch.version.cuda
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=os.path.join('checkpoints', 'medai_final.pth'))
    ap.add_argument('--metadata', default='metadata.csv')
    ap.add_argument('--runs', type=int, default=30)
    ap.add_argument('--patients', type=int, default=20)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--devices', nargs='+', default=['cpu', 'cuda'])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    cases = workload(args.metadata, args.patients, args.seed)
    all_rows = []
    for dev in args.devices:
        if dev == 'cuda' and not torch.cuda.is_available():
            print('CUDA not available, skipping GPU benchmark')
            continue
        all_rows += run_device(dev, cases, args.runs, args.warmup, args.ckpt)
    runs = pd.DataFrame(all_rows)
    runs.to_csv(os.path.join(OUT, 'bench_runs.csv'), index=False)
    pd.Series(environment()).to_csv(os.path.join(OUT, 'bench_environment.csv'), header=['value'])
    summary = runs.groupby('device').agg(
        n_runs=('run', 'count'),
        latency_mean_ms=('latency_mean_ms', 'mean'), latency_sd_ms=('latency_mean_ms', 'std'),
        p95_ms=('latency_p95_ms', 'mean'), throughput_rps=('throughput_rps', 'mean'),
        throughput_sd=('throughput_rps', 'std'), rss_mb=('rss_mb', 'max'), cuda_peak_mb=('cuda_peak_mb', 'max'))
    summary.to_csv(os.path.join(OUT, 'bench_summary.csv'))
    print(summary.round(2).to_string())


if __name__ == '__main__':
    main()
