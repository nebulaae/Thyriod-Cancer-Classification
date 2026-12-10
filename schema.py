"""
schema.py — normalised data model of the pipeline (written by main.build_metadata).

  patients(patient_id PK, original_id, class_name, label, dup_group, fold)
  images(image_id PK, patient_id FK -> patients, modality {us, cyto}, ordinal, file_path, dhash)
  requests (telemetry.FIELDS; request_id PK) — inference telemetry, one row per request

metadata.csv is the denormalised view used for training (one row per patient,
patch paths joined by ';'); patients.csv + images.csv are its normalised form
(third normal form: every non-key attribute depends only on its table's key).
"""

import os

import pandas as pd

from dedup import dhash


def export_tables(df, out_dir, with_hash=True):
    os.makedirs(out_dir, exist_ok=True)
    patients = pd.DataFrame({
        'patient_id': df['patient_id'],
        'original_id': df['original_id'],
        'class_name': df['patient_id'].str.split('_').str[0],
        'label': df['label'],
        'dup_group': df['group'],
        'fold': df['fold'],
    })
    rows = []
    for r in df.itertuples():
        rows.append({'image_id': f'{r.patient_id}/us', 'patient_id': r.patient_id, 'modality': 'us',
                     'ordinal': 0, 'file_path': r.us_path})
        for k, p in enumerate(r.patch_paths.split(';'), 1):
            rows.append({'image_id': f'{r.patient_id}/cyto{k}', 'patient_id': r.patient_id, 'modality': 'cyto',
                         'ordinal': k, 'file_path': p})
    images = pd.DataFrame(rows)
    if with_hash:
        images['dhash'] = [format(dhash(p), '064x') for p in images.file_path]
    assert patients.patient_id.is_unique and images.image_id.is_unique
    assert images.patient_id.isin(patients.patient_id).all()        # FK integrity
    patients.to_csv(os.path.join(out_dir, 'patients.csv'), index=False)
    images.to_csv(os.path.join(out_dir, 'images.csv'), index=False)
    return patients, images
