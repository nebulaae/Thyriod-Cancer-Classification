"""
telemetry.py — structured, timestamped telemetry for every inference request.

One CSV row per request (append-only, thread-safe): when it happened, what was
asked, how long it took, how much memory it used, and whether it succeeded.
The same schema is used by the live app, the benchmarks and the stress test,
so the paper's tables can be recomputed from the raw logs in results/telemetry/.
"""

import csv
import os
import threading
import time
from dataclasses import dataclass, asdict, field

import psutil
import torch

FIELDS = ['timestamp_utc', 'request_id', 'source', 'device', 'n_patches', 'status', 'error',
          'latency_ms', 'preprocess_ms', 'forward_ms', 'rss_mb', 'cuda_peak_mb', 'p_ptc', 'decision']


@dataclass
class RequestRecord:
    request_id: str
    source: str
    device: str
    n_patches: int = 0
    status: str = 'ok'            # ok | input_error | runtime_error
    error: str = ''
    latency_ms: float = float('nan')
    preprocess_ms: float = float('nan')
    forward_ms: float = float('nan')
    rss_mb: float = float('nan')
    cuda_peak_mb: float = float('nan')
    p_ptc: float = float('nan')
    decision: str = ''
    timestamp_utc: str = field(default_factory=lambda: time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def process_rss_mb():
    """Resident set size of this process in MiB."""
    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def cuda_peak_mb(device):
    if device.type != 'cuda':
        return float('nan')
    return torch.cuda.max_memory_allocated(device) / 2**20


class TelemetryLogger:
    """Append-only CSV writer shared by concurrent requests."""

    def __init__(self, path):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if not os.path.exists(path):
            with open(path, 'w', newline='', encoding='utf-8') as fh:
                csv.DictWriter(fh, fieldnames=FIELDS).writeheader()

    def log(self, record: RequestRecord):
        row = asdict(record)
        with self._lock, open(self.path, 'a', newline='', encoding='utf-8') as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writerow({k: row[k] for k in FIELDS})
