"""
sensitivity.py — diagnostic sensitivity sweeps on held-out folds.

For each outer fold, the A3 fold model (checkpoints/ablation_A3_full_fold{k}.pth,
written by ablation.py) is evaluated on its own test fold while one input factor
is varied:
  * patches: number of cytology patches kept (1, 2, 3, all)
  * noise:   additive Gaussian pixel noise sigma on both modalities (0, 0.05, 0.1, 0.2)
Outputs results/diagnostics/sensitivity.csv (fold × condition) and a summary.

Usage: python benchmarks/sensitivity.py --data_root data/thyroid
"""

import os, sys, argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import roc_auc_score

import main
from model import MultimodalTransformer, IMAGENET_MEAN, IMAGENET_STD

OUT = os.path.join('results', 'diagnostics')


class AddNoise:
    def __init__(self, sigma, seed):
        self.sigma, self.g = sigma, torch.Generator().manual_seed(seed)

    def __call__(self, x):
        if self.sigma == 0:
            return x
        return (x + self.sigma * torch.randn(x.shape, generator=self.g)).clamp(0, 1)


def transform(size, sigma, seed):
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                               AddNoise(sigma, seed), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def evaluate(model, df, cfg, sigma=0.0, keep=None, seed=0):
    tf = transform(cfg['img_size'], sigma, seed)
    loader = DataLoader(main.ThyroidDataset(df, tf, tf), batch_size=cfg['batch_size'],
                        shuffle=False, collate_fn=main.collate_fn)
    probs, ys = [], []
    with torch.inference_mode():
        for b in loader:
            path, mask = b['path'], b['mask']
            if keep:
                path, mask = path[:, :keep].contiguous(), mask[:, :keep]
            out = model(b['us'].to(main.device), path.to(main.device), mask.to(main.device))
            probs += torch.sigmoid(out.float()).cpu().flatten().tolist()
            ys += b['labels'].tolist()
    return roc_auc_score(ys, probs)


def main_():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default='data/thyroid')
    ap.add_argument('--ckpt_pattern', default=os.path.join('checkpoints', 'ablation_A3_full_fold{fold}.pth'))
    ap.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    cfg = {**main.CFG, 'data_root': args.data_root}
    df = main.build_metadata(cfg)
    rows = []
    for fold in args.folds:
        ck = args.ckpt_pattern.format(fold=fold)
        if not os.path.exists(ck):
            print(f'missing {ck}; run ablation.py first')
            continue
        state = torch.load(ck, map_location='cpu', weights_only=False)
        model = MultimodalTransformer(state['cfg'], pretrained=False)
        model.load_state_dict(state['model_state'])
        model.to(main.device).eval()
        _, _, test_df = main.split_fold(df, cfg, fold)
        for keep in (1, 2, 3, None):
            auc = evaluate(model, test_df, state['cfg'], keep=keep, seed=cfg['seed'] + fold)
            rows.append({'fold': fold, 'factor': 'patches', 'value': keep or 'all', 'auroc': auc})
            print(f'fold {fold} patches={keep or "all"}: AUROC {auc:.4f}')
        for sigma in (0.0, 0.05, 0.1, 0.2):
            auc = evaluate(model, test_df, state['cfg'], sigma=sigma, seed=cfg['seed'] + fold)
            rows.append({'fold': fold, 'factor': 'noise_sigma', 'value': sigma, 'auroc': auc})
            print(f'fold {fold} noise={sigma}: AUROC {auc:.4f}')
        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, 'sensitivity.csv'), index=False)
    summ = res.groupby(['factor', 'value'], sort=False).auroc.agg(['mean', 'std', 'count']).reset_index()
    summ.to_csv(os.path.join(OUT, 'sensitivity_summary.csv'), index=False)
    print(summ.round(4).to_string(index=False))


if __name__ == '__main__':
    main_()
