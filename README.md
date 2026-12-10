# MedAI — Interpretable Multimodal Thyroid Lesion Classification

[![tests](https://github.com/nebulaae/Thyriod-Cancer-Classification/actions/workflows/tests.yml/badge.svg)](https://github.com/nebulaae/Thyriod-Cancer-Classification/actions/workflows/tests.yml)

**Live demo:** https://huggingface.co/spaces/nebulaae/medai (Gradio on Hugging Face ZeroGPU)
**Course:** 4-SRC-10-804 Scientific Research and Communication, Central Asian University — Team MedAI
(Usmanov Lazizbek, ID 230405). **Research use only — not a medical device.**

## 1. Problem summary

Papillary thyroid carcinoma (PTC) is diagnosed from two separately read examinations: an ultrasound (US)
image and fine-needle-aspiration cytology. MedAI fuses **one US image and a bag of 2–7 cytology patches**
of the same patient into a calibrated probability of PTC, a decision at a validated threshold and a ranking
of the cytology patches by relevance. The project addresses three problems: overfitting on a small paired
dataset (RQ1), fragmented, irreproducible ML code (RQ2), and missing clinical evaluation and
interpretability (RQ3).

## 2. Architecture overview

```
data/thyroid ──► main.py  audit (dedup.py) ─► group-aware folds ─► train ─► evaluate (reliability.py) ─► explain
                   │                                                      │
                   └──► schema.py (patients / images tables)              └──► checkpoints/medai_final.pth (+ T, threshold)
                                                                                         │
                      app.py (Gradio UI) ──► inference.py (MedAIPredictor) ◄─────────────┘
                      model_inference.py (CLI) ──┘          │
                                                            └──► telemetry.py ─► results/telemetry/*.csv
```

| Layer | Module | Responsibility |
|---|---|---|
| Model | `model.py` | Dual ConvNeXt-Tiny encoders, patch transformer, [CLS]-token fusion transformer |
| Data | `main.py` (`build_metadata`), `dedup.py`, `schema.py` | Pairing, near-duplicate audit (dHash), group-aware 5-fold split, normalised tables |
| Training / evaluation | `main.py`, `reliability.py`, `ablation.py` | Regularised training, inner-split model selection, temperature scaling, ECE, deletion test, A0–A3 ablation |
| Service | `inference.py`, `telemetry.py` | Validated inference with calibrated output; per-request telemetry (latency, memory, status) |
| Interface | `app.py`, `model_inference.py` | Gradio web app (queue, error messages), command-line tool |
| Harness | `benchmarks/`, `tests/` | Latency/memory/throughput benchmark, stress test, sensitivity sweeps, figures; unit + system tests |
| Deployment | `deploy/` | Hugging Face Space bundle (ZeroGPU) and publishing script |

Data model (see `schema.py`): `patients(patient_id PK, original_id, class_name, label, dup_group, fold)`,
`images(image_id PK, patient_id FK, modality, ordinal, file_path, dhash)` and the telemetry table
`requests(request_id PK, timestamp_utc, source, device, n_patches, status, error, latency_ms, preprocess_ms,
forward_ms, rss_mb, cuda_peak_mb, p_ptc, decision)`.

## 3. Prerequisites

- Python 3.11 or 3.12, Git (with Git LFS only for publishing the Space)
- Optional NVIDIA GPU with CUDA 12.x driver (tested: RTX 3050 8 GB, i5-10400F, 16 GB RAM); everything also runs on CPU
- ~4 GB free disk for the dataset, ~3 GB for PyTorch

## 4. Installation

```bash
git clone https://github.com/nebulaae/Thyriod-Cancer-Classification.git
cd Thyriod-Cancer-Classification
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124   # or /whl/cpu
pip install -r requirements.txt
```

**Dataset** (public, CC BY 4.0): Y.-Y. Pang et al., Mendeley Data, doi:10.17632/dp7zp2pb2v.1.
Download the four folders into `data/thyroid/`:
`dataset1` cytology benign · `dataset2` US benign · `dataset3` US PTC · `dataset4` cytology PTC.
The data are anonymised (numeric IDs only) and are never committed (`.gitignore`).

## 5. Run

```bash
# Train and evaluate: audit + 5-fold CV + deployment model (≈18 min on an RTX 3050)
python main.py --data_root data/thyroid --all_folds --final --num_workers 2

# Overfitting ablation A0–A3 (RQ1) and same-seed re-run check (RQ2)
python ablation.py --data_root data/thyroid --folds 0 1 2 3 4
python ablation.py --data_root data/thyroid --configs A3_full --repro --folds 0 1

# Web app (http://127.0.0.1:7860) and CLI
python app.py
python model_inference.py --csv metadata.csv
```

## 6. Tests and benchmarks

```bash
python -m pytest tests/ -v                               # unit + full-pipeline system tests (CPU, no downloads)
python benchmarks/run_all.py --data_root data/thyroid    # tests + benchmark + stress + sensitivity + figures
```

`run_all.py` writes raw telemetry to `results/telemetry/` (per-request CSV, per-run summaries, server
resource samples, pytest JUnit XML) and diagnostics to `results/diagnostics/`; `benchmarks/make_figures.py`
regenerates the paper's vector figures in `paper/figures/` from those files. GitHub Actions runs the test
suite on every push.

## 7. Repository layout

```
app.py  inference.py  telemetry.py  model.py  main.py  dedup.py  reliability.py  schema.py
ablation.py  experiments.py (Computer Vision course: missing-modality study)  model_inference.py
benchmarks/  tests/  deploy/  docs/  paper/  results/  graphs/  data/ (local only)
```

## 8. Known limitations

- Single-source public dataset (one hospital, 363 patients after removing label conflicts); no external or
  prospective validation. The model is a research prototype, not a clinical tool.
- Calibration targets were not met (ECE 0.095 after temperature scaling vs target ≤ 0.05).
- The cosine patch-relevance ranking failed the deletion faithfulness test (51 % win rate vs target ≥ 70 %).
- The Space runs on shared ZeroGPU hardware: cold starts and per-user GPU quotas add latency.
- Gradio 5.9.1 fails to serve its `/info` schema for the Label/Gallery outputs, so `gradio_client` cannot
  introspect the API; the UI and the HTTP API (`/gradio_api/call/analyse`) work.
- The example cases in the demo were part of the training data of the deployed model.

## 9. Licence and attribution

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0 (Pang et al.); the demo's two example cases are reproduced
with attribution. Pretrained ConvNeXt-Tiny weights: torchvision (BSD-3-Clause).
