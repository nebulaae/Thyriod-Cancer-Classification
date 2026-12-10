"""
inference.py — the inference service shared by the web app, the CLI and the benchmarks.

MedAIPredictor loads a deployment checkpoint once and turns one patient's
ultrasound image plus 1–7 cytology patches into a calibrated P(PTC), a decision
at the deployed threshold and a per-patch relevance ranking. Invalid inputs
raise InputError with a user-facing message; every request (successful or not)
is written to the telemetry log.
"""

import os
import time
import uuid
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from model import MultimodalTransformer, get_eval_transform
from telemetry import RequestRecord, TelemetryLogger, process_rss_mb, cuda_peak_mb

MAX_PATCHES = 7
MIN_VALIDATED_PATCHES = 2


class InputError(ValueError):
    """Raised for invalid user input; the message is safe to show to the user."""


@dataclass
class Prediction:
    p_ptc: float
    decision: str
    threshold: float
    temperature: float
    relevance: np.ndarray        # cosine relevance per patch, input order
    patches: list                # PIL images actually used
    notes: list
    latency_ms: float
    device: str
    request_id: str


DECODE_ERRORS = (UnidentifiedImageError, OSError, ValueError, SyntaxError)   # PIL raises SyntaxError on broken PNGs


def _open_rgb(path):
    with Image.open(path) as im:
        return im.convert('RGB')


def load_image(x, what, retry_delay=0.2):
    """Open a PIL image, numpy array or path as RGB; raise InputError if unreadable.

    A file that fails to decode is read once more after a short delay: under load the web
    framework may still be writing an uploaded file that another request already sees
    (observed in the stress test when identical files are uploaded concurrently)."""
    try:
        if isinstance(x, Image.Image):
            return x.convert('RGB')
        if isinstance(x, np.ndarray):
            return Image.fromarray(x).convert('RGB')
        if isinstance(x, (str, os.PathLike)):
            try:
                return _open_rgb(x)
            except DECODE_ERRORS:
                time.sleep(retry_delay)
                return _open_rgb(x)
    except DECODE_ERRORS as e:
        raise InputError(f'Could not read the {what} ({os.path.basename(str(x))}): not a valid image file.') from e
    raise InputError(f'Unsupported {what} type: {type(x).__name__}.')


class MedAIPredictor:
    def __init__(self, ckpt_path, device=None, telemetry_path=None, source='app'):
        self.device = torch.device(device) if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.cfg = ckpt['cfg']
        self.model = MultimodalTransformer(self.cfg, pretrained=False)
        self.model.load_state_dict(ckpt['model_state'])
        self.model.to(self.device).eval()
        self.deploy = ckpt.get('deploy', {})
        self.temperature = float(self.deploy.get('temperature', 1.0))
        self.threshold = float(self.deploy.get('threshold', 0.5))
        self.transform = get_eval_transform(self.cfg.get('img_size', 224))
        self.telemetry = TelemetryLogger(telemetry_path) if telemetry_path else None
        self.source = source

    def _validate(self, us_image, patch_files):
        if us_image is None:
            raise InputError('Please upload the ultrasound image.')
        if not patch_files:
            raise InputError('Please upload 2–7 cytology patches.')
        notes = []
        if len(patch_files) > MAX_PATCHES:
            notes.append(f'Only the first {MAX_PATCHES} patches were used.')
        if len(patch_files) < MIN_VALIDATED_PATCHES:
            notes.append('The model was trained with 2–7 patches; a single patch is outside the validated range.')
        return list(patch_files)[:MAX_PATCHES], notes

    def predict(self, us_image, patch_files):
        rid = uuid.uuid4().hex[:12]
        rec = RequestRecord(request_id=rid, source=self.source, device=self.device.type,
                            n_patches=len(patch_files or []))
        t0 = time.perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            files, notes = self._validate(us_image, patch_files)
            us_img = load_image(us_image, 'ultrasound image')
            patches = [load_image(f, f'cytology patch {i + 1}') for i, f in enumerate(files)]
            us = self.transform(us_img).unsqueeze(0).to(self.device)
            path = torch.stack([self.transform(p) for p in patches]).unsqueeze(0).to(self.device)
            mask = torch.ones(1, len(patches), dtype=torch.bool, device=self.device)
            t1 = time.perf_counter()
            with torch.inference_mode():
                logit, feats = self.model(us, path, mask, return_feats=True)
                cls_f = feats['fused'][0, 0]
                rel = F.cosine_similarity(cls_f.unsqueeze(0), feats['fused'][0, 2:2 + len(patches)])
                p = float(torch.sigmoid(logit.float() / self.temperature).item())
                rel = rel.float().cpu().numpy()
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            t2 = time.perf_counter()
        except InputError as e:
            rec.status, rec.error = 'input_error', str(e)
            rec.latency_ms = (time.perf_counter() - t0) * 1000
            self._log(rec)
            raise
        except Exception as e:                      # model/runtime failure: logged, re-raised
            rec.status, rec.error = 'runtime_error', f'{type(e).__name__}: {e}'[:300]
            rec.latency_ms = (time.perf_counter() - t0) * 1000
            self._log(rec)
            raise

        decision = 'PTC' if p >= self.threshold else 'Benign'
        rec.n_patches = len(patches)
        rec.preprocess_ms, rec.forward_ms = (t1 - t0) * 1000, (t2 - t1) * 1000
        rec.latency_ms = (t2 - t0) * 1000
        rec.rss_mb, rec.cuda_peak_mb = process_rss_mb(), cuda_peak_mb(self.device)
        rec.p_ptc, rec.decision = p, decision
        self._log(rec)
        return Prediction(p_ptc=p, decision=decision, threshold=self.threshold, temperature=self.temperature,
                          relevance=rel, patches=patches, notes=notes, latency_ms=rec.latency_ms,
                          device=self.device.type, request_id=rid)

    def _log(self, rec):
        if self.telemetry:
            self.telemetry.log(rec)
