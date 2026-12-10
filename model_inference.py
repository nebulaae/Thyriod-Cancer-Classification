"""
model_inference.py — command-line interface to the MedAI inference service.

Uses inference.MedAIPredictor (the same code path as the web app), so the
calibrated probability, the deployed threshold and the telemetry are identical.

Usage examples
--------------
# Single patient
python model_inference.py --us_path data/thyroid/dataset2/12.jpg --patch_dir data/thyroid/dataset1 --patient_id 12

# Batch mode (CSV with columns patient_id, us_path, patch_paths[, label])
python model_inference.py --csv metadata.csv --output results/inference_results.csv

# Interactive demo (uses metadata.csv)
python model_inference.py
"""

import os, argparse, glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from inference import MedAIPredictor, InputError, load_image

DEFAULT_CKPT = os.path.join('checkpoints', 'medai_final.pth')
DEFAULT_TELEMETRY = os.path.join('results', 'telemetry', 'cli_requests.csv')


def predict_single(predictor, us_path, patch_paths, visualize=True):
    pred = predictor.predict(us_path, patch_paths)
    top = int(np.argmax(pred.relevance))
    print(f"\n{'=' * 50}")
    print(f"  Ultrasound : {os.path.basename(us_path)}")
    print(f"  Patches    : {[os.path.basename(p) for p in patch_paths]}")
    print(f"  P(PTC)     : {pred.p_ptc:.4f} (calibrated, T={pred.temperature:.2f})")
    print(f"  Decision   : {pred.decision} (threshold {pred.threshold:.3f})")
    print(f"  Relevance  : {[f'{s:.3f}' for s in pred.relevance]} -> most relevant patch {top + 1}")
    print(f"  Latency    : {pred.latency_ms:.0f} ms on {pred.device}")
    for n in pred.notes:
        print(f"  Note       : {n}")
    print('=' * 50)
    if visualize:
        _visualize(us_path, patch_paths, pred)
    return {'prob_ptc': pred.p_ptc, 'prediction': pred.decision,
            'patch_relevance': pred.relevance.tolist(), 'most_relevant_patch': patch_paths[top],
            'latency_ms': pred.latency_ms}


def _visualize(us_path, patch_paths, pred):
    n_p = len(pred.patches)
    fig, axes = plt.subplots(1, n_p + 1, figsize=(3 * (n_p + 1), 4))
    axes[0].imshow(load_image(us_path, 'ultrasound image'))
    axes[0].set_title(f"Ultrasound\nP(PTC)={pred.p_ptc:.3f} -> {pred.decision}", fontsize=9)
    axes[0].axis('off')
    rel = pred.relevance
    norm = (rel - rel.min()) / (rel.max() - rel.min() + 1e-9)
    for j, (img, r, nr) in enumerate(zip(pred.patches, rel, norm)):
        axes[j + 1].imshow(img)
        axes[j + 1].set_title(f"Patch {j + 1}\nrelevance={r:.3f}", fontsize=9, color=plt.cm.RdYlGn(nr)[:3])
        axes[j + 1].axis('off')
    plt.tight_layout()
    out = f"inference_{os.path.splitext(os.path.basename(us_path))[0]}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved -> {out}")


def predict_batch(predictor, csv_path, output_csv):
    df = pd.read_csv(csv_path)
    required = {'patient_id', 'us_path', 'patch_paths'}
    if not required.issubset(df.columns):
        raise SystemExit(f"CSV must have columns: {sorted(required)}")
    rows = []
    for _, row in df.iterrows():
        try:
            r = predict_single(predictor, row['us_path'], row['patch_paths'].split(';'), visualize=False)
        except InputError as e:
            print(f"  Skipped {row['patient_id']}: {e}")
            r = {'prob_ptc': np.nan, 'prediction': 'error', 'error': str(e)}
        r['patient_id'] = row['patient_id']
        if 'label' in row:
            r['true_label'] = int(row['label'])
        rows.append(r)
    out = pd.DataFrame(rows)
    ok = out.dropna(subset=['prob_ptc'])
    if 'true_label' in ok and ok['true_label'].nunique() == 2:
        from sklearn.metrics import roc_auc_score
        print(f"\nBatch AUROC: {roc_auc_score(ok['true_label'], ok['prob_ptc']):.4f} on {len(ok)} patients")
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    out.to_csv(output_csv, index=False)
    print(f"Saved batch results -> {output_csv}")
    return out


def main():
    ap = argparse.ArgumentParser(description='MedAI thyroid inference (CLI)')
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--device', default=None, help='cpu or cuda (default: cuda if available)')
    ap.add_argument('--us_path')
    ap.add_argument('--patch_dir')
    ap.add_argument('--patient_id')
    ap.add_argument('--patch_paths', help='semicolon-separated patch paths')
    ap.add_argument('--csv')
    ap.add_argument('--output', default=os.path.join('results', 'inference_results.csv'))
    ap.add_argument('--no_viz', action='store_true')
    args = ap.parse_args()

    if not os.path.exists(args.ckpt):
        raise SystemExit(f"Checkpoint not found: {args.ckpt} (train with: python main.py --final_only --data_root ...)")
    predictor = MedAIPredictor(args.ckpt, device=args.device, telemetry_path=DEFAULT_TELEMETRY, source='cli')

    if args.csv:
        predict_batch(predictor, args.csv, args.output)
    elif args.us_path:
        if args.patch_paths:
            patches = args.patch_paths.split(';')
        elif args.patch_dir and args.patient_id:
            patches = sorted(glob.glob(os.path.join(args.patch_dir, f"{args.patient_id}_*.tif")))
            if not patches:
                raise SystemExit(f"No patches found for ID={args.patient_id} in {args.patch_dir}")
        else:
            raise SystemExit("Provide --patch_paths or --patch_dir with --patient_id")
        try:
            predict_single(predictor, args.us_path, patches, visualize=not args.no_viz)
        except InputError as e:
            raise SystemExit(f"Input error: {e}")
    else:
        if not os.path.exists('metadata.csv'):
            raise SystemExit("metadata.csv not found. Use --us_path or --csv.")
        df = pd.read_csv('metadata.csv')
        print("[Demo mode] Enter a patient ID (e.g. benign_5 or ptc_12), or q to quit.")
        while True:
            pid = input("Patient ID: ").strip()
            if pid in ('q', 'quit', ''):
                break
            row = df[df.patient_id == pid]
            if row.empty:
                print(f"  Not found: {pid}")
                continue
            row = row.iloc[0]
            try:
                predict_single(predictor, row['us_path'], row['patch_paths'].split(';'))
            except InputError as e:
                print(f"  Input error: {e}")


if __name__ == '__main__':
    main()
