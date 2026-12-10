"""
stress_test.py — load ramp, breaking point, fault injection and recovery against the live web app.

Starts app.py as a separate server process (or targets --url), then drives it through
the Gradio HTTP API (/gradio_api/upload → /gradio_api/call/analyse) with an increasing
number of concurrent clients. Each level sends a fixed number of real requests.

Phases:  ramp (1 → 128 clients) · fault injection (malformed inputs) · recovery (1 client)
Outputs (results/telemetry/):
  stress_requests.csv   one row per client request (phase, level, latency, status)
  stress_levels.csv     per level: throughput, latency p50/p95, error rate
  stress_server.csv     server process RSS / CPU sampled every 0.5 s
  stress_app_requests.csv  server-side inference telemetry (MEDAI_TELEMETRY)
Breaking point = first level with error rate > 5 % or p95 latency > SLO (default 10 s).

Usage: python benchmarks/stress_test.py [--levels 1 2 4 8 16 32 64 128] [--device cuda]
"""

import os, sys, json, time, socket, argparse, threading, subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import psutil
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'telemetry')
EXAMPLES = [os.path.join(ROOT, 'deploy', 'examples', c) for c in ('case1_benign', 'case2_ptc')]


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def case_files(d):
    us = [os.path.join(d, f) for f in os.listdir(d) if f.startswith('us')][0]
    pats = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith('patch'))
    return us, pats


def call(base, files, timeout):
    """One end-to-end client request: upload files, queue the job, wait for the result."""
    t0 = time.perf_counter()
    try:
        handles = [open(f, 'rb') for f in files]
        try:
            up = requests.post(f'{base}/gradio_api/upload', timeout=timeout,
                               files=[('files', (os.path.basename(f), h)) for f, h in zip(files, handles)])
        finally:
            for h in handles:
                h.close()
        up.raise_for_status()
        paths = up.json()
        fd = lambda p: {'path': p, 'meta': {'_type': 'gradio.FileData'}}
        body = {'data': [fd(paths[0]), [fd(p) for p in paths[1:]]]}
        ev = requests.post(f'{base}/gradio_api/call/analyse', json=body, timeout=timeout)
        ev.raise_for_status()
        eid = ev.json()['event_id']
        res = requests.get(f'{base}/gradio_api/call/analyse/{eid}', timeout=timeout, stream=True)
        status, detail = 'error', 'no result'
        for line in res.iter_lines(decode_unicode=True):
            if line.startswith('event:'):
                kind = line.split(':', 1)[1].strip()
                if kind == 'complete':
                    status, detail = 'ok', ''
                elif kind == 'error':
                    status = 'app_error'
            elif line.startswith('data:') and status != 'ok':
                detail = line[5:].strip()[:200]
            if status in ('ok', 'app_error') and line.startswith('data:'):
                break
        return status, detail, (time.perf_counter() - t0) * 1000
    except requests.Timeout:
        return 'timeout', 'client timeout', (time.perf_counter() - t0) * 1000
    except Exception as e:
        return 'conn_error', f'{type(e).__name__}: {e}'[:200], (time.perf_counter() - t0) * 1000


def run_level(base, phase, level, n_requests, jobs, timeout):
    rows = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=level) as pool:
        futs = [pool.submit(call, base, jobs[i % len(jobs)][1], timeout) for i in range(n_requests)]
        for i, f in enumerate(futs):
            status, detail, ms = f.result()
            rows.append({'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                         'phase': phase, 'level': level, 'request': i, 'kind': jobs[i % len(jobs)][0],
                         'status': status, 'latency_ms': ms, 'detail': detail})
    wall = time.perf_counter() - t0
    return rows, wall


class ResourceSampler(threading.Thread):
    def __init__(self, pid, path, every=0.5):
        super().__init__(daemon=True)
        self.proc, self.path, self.every = psutil.Process(pid), path, every
        self.rows, self.phase, self.level, self._stop = [], 'startup', 0, threading.Event()

    def run(self):
        self.proc.cpu_percent()
        while not self._stop.is_set():
            try:
                rss = self.proc.memory_info().rss + sum(c.memory_info().rss for c in self.proc.children(recursive=True))
                cpu = self.proc.cpu_percent()
            except psutil.Error:
                break
            self.rows.append({'t': time.time(), 'phase': self.phase, 'level': self.level,
                              'rss_mb': rss / 2**20, 'cpu_percent': cpu})
            time.sleep(self.every)

    def stop(self):
        self._stop.set()
        pd.DataFrame(self.rows).to_csv(self.path, index=False)


def start_server(port, device, telemetry):
    env = {**os.environ, 'GRADIO_SERVER_PORT': str(port), 'MEDAI_TELEMETRY': telemetry,
           'GRADIO_ANALYTICS_ENABLED': 'False', 'PYTHONIOENCODING': 'utf-8'}
    if device == 'cpu':
        env['MEDAI_DEVICE'] = 'cpu'
    log = open(os.path.join(OUT, 'stress_server.log'), 'w')
    proc = subprocess.Popen([sys.executable, 'app.py'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f'http://127.0.0.1:{port}'
    for _ in range(240):
        try:
            if requests.get(base + '/config', timeout=2).ok:
                return proc, base
        except requests.RequestException:
            pass
        if proc.poll() is not None:
            raise SystemExit('Server exited during start-up; see results/telemetry/stress_server.log')
        time.sleep(0.5)
    proc.kill()
    raise SystemExit('Server did not start within 120 s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', default=None, help='Target an already running app instead of starting one')
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    ap.add_argument('--levels', nargs='+', type=int, default=[1, 2, 4, 8, 16, 32, 64, 128])
    ap.add_argument('--per_level', type=int, default=32, help='requests per level (at least 2 x level)')
    ap.add_argument('--timeout', type=float, default=60.0)
    ap.add_argument('--slo_ms', type=float, default=10000.0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    telemetry = os.path.join(OUT, 'stress_app_requests.csv')
    if os.path.exists(telemetry):
        os.remove(telemetry)

    proc = None
    if args.url:
        base = args.url.rstrip('/')
    else:
        proc, base = start_server(free_port(), args.device, telemetry)
    sampler = ResourceSampler(proc.pid, os.path.join(OUT, 'stress_server.csv')) if proc else None
    if sampler:
        sampler.start()

    valid = [('valid', [*[case_files(d)[0]], *case_files(d)[1]]) for d in EXAMPLES]
    bad_txt = os.path.join(OUT, '_not_an_image.png')
    with open(bad_txt, 'w') as fh:
        fh.write('this is not an image')
    faults = [('fault_corrupt_patch', [valid[0][1][0], bad_txt]),
              ('fault_corrupt_us', [bad_txt, *valid[1][1][1:]]),
              ('fault_no_patches', [valid[0][1][0]])]

    all_rows, levels = [], []
    try:
        run_level(base, 'warmup', 1, 3, valid, args.timeout)
        for phase, lvls, jobs in [('ramp', args.levels, valid), ('fault', [4], faults + valid),
                                  ('recovery', [1], valid)]:
            for lvl in lvls:
                if sampler:
                    sampler.phase, sampler.level = phase, lvl
                n = max(args.per_level, 2 * lvl) if phase == 'ramp' else (24 if phase == 'fault' else 16)
                rows, wall = run_level(base, phase, lvl, n, jobs, args.timeout)
                all_rows += rows
                df = pd.DataFrame(rows)
                ok = df[df.status == 'ok']
                expected_err = df.kind.str.startswith('fault')
                lat = ok.latency_ms
                levels.append({
                    'phase': phase, 'level': lvl, 'n_requests': len(df), 'wall_s': wall,
                    'throughput_rps': len(ok) / wall,
                    'error_rate': float((df.status != 'ok')[~expected_err].mean()) if (~expected_err).any() else np.nan,
                    'faults_rejected': int((df.status[expected_err] == 'app_error').sum()),
                    'faults_sent': int(expected_err.sum()),
                    'p50_ms': float(lat.median()) if len(lat) else np.nan,
                    'p95_ms': float(lat.quantile(0.95)) if len(lat) else np.nan,
                    'max_ms': float(lat.max()) if len(lat) else np.nan,
                    'statuses': json.dumps(df.status.value_counts().to_dict()),
                })
                L = levels[-1]
                print(f"[{phase:8s}] clients={lvl:4d} req={L['n_requests']:4d} ok/s={L['throughput_rps']:6.2f} "
                      f"p50={L['p50_ms']:8.0f} ms p95={L['p95_ms']:8.0f} ms err={L['error_rate']:.2%} {L['statuses']}")
    finally:
        if sampler:
            sampler.stop()
        if proc:
            proc.terminate()
            proc.wait(timeout=30)
        os.remove(bad_txt)

    pd.DataFrame(all_rows).to_csv(os.path.join(OUT, 'stress_requests.csv'), index=False)
    lv = pd.DataFrame(levels)
    ramp = lv[lv.phase == 'ramp']
    broken = ramp[(ramp.error_rate > 0.05) | (ramp.p95_ms > args.slo_ms)]
    lv['breaking_point'] = int(broken.level.min()) if len(broken) else -1
    lv.to_csv(os.path.join(OUT, 'stress_levels.csv'), index=False)
    print(f"Breaking point (error > 5 % or p95 > {args.slo_ms / 1000:.0f} s): "
          f"{int(broken.level.min()) if len(broken) else 'not reached'} concurrent clients")


if __name__ == '__main__':
    main()
