"""
Inference service, telemetry and data-schema tests (CPU, tiny model, no downloads).
"""

import os, sys, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from model import MultimodalTransformer
from inference import MedAIPredictor, InputError
from telemetry import TelemetryLogger, RequestRecord, FIELDS

CFG = dict(dim=32, heads=4, depth=1, dropout=0.1, img_size=64, trainable_from_feature=5)


@pytest.fixture()
def predictor(tmp_path):
    torch.manual_seed(0)
    m = MultimodalTransformer(CFG, pretrained=False)
    ckpt = tmp_path / 'm.pth'
    torch.save({'cfg': CFG, 'model_state': m.state_dict(),
                'deploy': {'temperature': 2.0, 'threshold': 0.4}}, ckpt)
    return MedAIPredictor(str(ckpt), device='cpu', telemetry_path=str(tmp_path / 'tel.csv'), source='test')


def _img(tmp_path, name, seed):
    arr = np.random.default_rng(seed).integers(0, 255, (72, 72, 3), dtype=np.uint8)
    Image.fromarray(arr).save(tmp_path / name)
    return str(tmp_path / name)


def _telemetry(p):
    return pd.read_csv(p.telemetry.path)


def test_valid_request_is_logged_with_latency_and_memory(predictor, tmp_path):
    pred = predictor.predict(_img(tmp_path, 'us.png', 1), [_img(tmp_path, f'p{i}.png', i + 2) for i in range(3)])
    assert 0 <= pred.p_ptc <= 1 and pred.decision in ('PTC', 'Benign') and len(pred.relevance) == 3
    t = _telemetry(predictor)
    assert list(t.columns) == FIELDS
    row = t.iloc[-1]
    assert row.status == 'ok' and row.latency_ms > 0 and row.rss_mb > 0 and row.n_patches == 3
    assert row.latency_ms >= row.forward_ms


def test_temperature_is_applied(predictor, tmp_path):
    us, pats = _img(tmp_path, 'us.png', 1), [_img(tmp_path, 'p.png', 2), _img(tmp_path, 'q.png', 3)]
    p_t2 = predictor.predict(us, pats).p_ptc
    predictor.temperature = 1.0
    p_t1 = predictor.predict(us, pats).p_ptc
    logit = np.log(p_t1 / (1 - p_t1))
    assert abs(p_t2 - 1 / (1 + np.exp(-logit / 2.0))) < 1e-4


@pytest.mark.parametrize('case', ['corrupt_patch', 'corrupt_us', 'no_patches', 'no_us'])
def test_faults_raise_input_error_and_are_logged(predictor, tmp_path, case):
    bad = tmp_path / 'bad.png'
    bad.write_text('not an image')
    us, good = _img(tmp_path, 'us.png', 1), _img(tmp_path, 'p.png', 2)
    args = {'corrupt_patch': (us, [good, str(bad)]), 'corrupt_us': (str(bad), [good, good]),
            'no_patches': (us, []), 'no_us': (None, [good])}[case]
    with pytest.raises(InputError):
        predictor.predict(*args)
    assert _telemetry(predictor).iloc[-1].status == 'input_error'


def test_patch_limits_produce_notes(predictor, tmp_path):
    us = _img(tmp_path, 'us.png', 1)
    many = predictor.predict(us, [_img(tmp_path, f'p{i}.png', 10 + i) for i in range(9)])
    assert len(many.patches) == 7 and any('first 7' in n for n in many.notes)
    one = predictor.predict(us, [_img(tmp_path, 'single.png', 30)])
    assert any('outside the validated range' in n for n in one.notes)


def test_telemetry_logger_is_thread_safe(tmp_path):
    log = TelemetryLogger(str(tmp_path / 't.csv'))
    threads = [threading.Thread(target=lambda i=i: [log.log(RequestRecord(f'{i}-{k}', 'test', 'cpu'))
                                                    for k in range(25)]) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    df = pd.read_csv(tmp_path / 't.csv')
    assert len(df) == 200 and df.request_id.is_unique


def test_schema_tables_are_normalised(tmp_path):
    from schema import export_tables
    p = [_img(tmp_path, f'{k}.png', k) for k in range(5)]
    meta = pd.DataFrame({'patient_id': ['benign_1', 'ptc_1'], 'original_id': [1, 1], 'label': [0, 1],
                         'group': [0, 1], 'fold': [0, 1], 'us_path': [p[0], p[1]],
                         'patch_paths': [f'{p[2]};{p[3]}', p[4]]})
    patients, images = export_tables(meta, str(tmp_path / 'out'))
    assert patients.patient_id.is_unique and images.image_id.is_unique
    assert set(images.patient_id) <= set(patients.patient_id)
    assert (images.groupby('patient_id').modality.apply(lambda m: (m == 'us').sum()) == 1).all()
    assert len(images) == 5 and images.dhash.str.len().eq(64).all()
