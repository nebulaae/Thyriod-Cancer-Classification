# MedAI — Project History, Roadmap and Progress

Team MedAI · Usmanov Lazizbek (ID 230405) · SRC 4-SRC-10-804 (Dr. Eugene Castro).
The same code base also serves the Computer Vision course (missing-modality study, `experiments.py`).
This page explains where the project started, what we had at each milestone and what the final results are.
Every number comes from logged files in `results/` and `graphs/`.

## Timeline at a glance

| # | Date | Milestone | Main result |
|---|---|---|---|
| 0 | Apr 2026 | Legacy prototype (`first commit`) | One script, fully fine-tuned ConvNeXt; ≈99 % training accuracy after a few epochs (overfitting); no clinical metrics, no tests |
| 1 | before Oct 2026 | Research proposal (accepted) | Problem, 3 research questions, objectives SO1–SO3, metrics |
| 2 | 19 Oct 2026 | Midterm: research and presentation | IEEE draft (Intro → Methodology), 42 references; shared `model.py` with explicit freezing; first tests; project renamed to MedAI |
| 3 | Nov 2026 (Week 10) | Design outline | 1-page IMRaD outline, deployment map, repo structure, class diagram, MoSCoW MVP and metrics |
| 4 | 19 Nov 2026 (Week 11) | System testing and first real results | Real dataset; near-duplicate audit; group 5-fold CV AUROC 0.945 ± 0.030; calibration; Gradio MVP |
| 5 | 26 Nov 2026 | Cloud deployment | Live demo on Hugging Face ZeroGPU; partial ablation (A0, A1, A2 on 4 folds) |
| 6 | 10 Dec 2026 | Final exam package | Full ablation, re-run check, sensitivity sweeps, benchmark, stress test, service layer + telemetry, IEEE paper, slides |

## Stage 0: where we started (legacy prototype)

- A single training script with a fully trainable ConvNeXt backbone, weak regularisation and a constant learning rate.
- Training accuracy reached ≈99 % within a few epochs, which showed **overfitting**; validation splits were random by image, so near-duplicate images could leak between train and test.
- Results were reported as accuracy only. There were no tests, no calibration and no deployment.
- This prototype became the **baseline A0** of the final ablation (0.876 ± 0.106 AUROC on clean, group-aware folds).

## Stage 1: research proposal

The proposal defined three research questions:
- **RQ1:** do freezing, regularisation and training strategies improve generalisation?
- **RQ2:** can a unified pipeline make experiments reproducible and efficient?
- **RQ3:** can clinical metrics and relevance maps make predictions assessable?

It also set concrete targets:
- SO1: generalisation, measured by AUROC with a small train/validation gap;
- SO2: reproducibility, i.e. identical re-runs;
- SO3: calibration ECE ≤ 0.05, Brier ≤ 0.08, and a deletion faithfulness win rate ≥ 70 %.

## Stage 2: midterm (19 Oct 2026)

- An IEEE paper draft from Introduction to Methodology, with 42 references, and the midterm presentation.
- Refactoring: one shared `model.py` with an explicit freezing rule (`features[:5]` frozen) and CPU smoke tests.
- For the Computer Vision course: missing-modality inputs, modality dropout and the E1–E5 experiment matrix.

## Stage 3: Week 10 outline

- A one-page IMRaD outline in LaTeX/IEEE.
- Deployment map, repository structure, class diagram, and a MoSCoW-prioritised MVP with success metrics.

## Stage 4: Week 11, system testing and first real results (19 Nov 2026)

**Data audit.**
- The public Pang et al. archive (CC BY 4.0) was downloaded.
- The dHash audit found **17 cross-patient near-duplicate pairs** and **10 label-conflict groups**. They were removed, leaving **363 patients** (154 benign, 209 PTC).

**Pipeline.**
- Stratified *group* 5-fold cross-validation, inner selection split, AMP, early stopping.
- Temperature scaling, ECE, a deletion test, and a deployment model trained with its stored temperature and threshold.

**Results (configuration A3, 5 folds):**

| Metric | Value |
|---|---|
| AUROC | 0.945 ± 0.030 |
| Pooled OOF AUROC | 0.931 [0.903, 0.957] |
| Sensitivity / specificity at 0.5 | 0.904 / 0.865 |
| ECE | 0.127 → 0.095 after temperature scaling |
| Brier | 0.097 → 0.089 after temperature scaling |

**MVP:** Gradio web app with example cases and patch relevance ranking.

## Stage 5: cloud deployment (26 Nov 2026)

- Hugging Face Space https://huggingface.co/spaces/nebulaae/medai on ZeroGPU (PyTorch 2.8).
- The PTC example returns P(PTC) = 0.902 in ≈6 s round trip, including GPU allocation.
- Partial ablation was finished at this point: A0, A1, and A2 on 4 of 5 folds.

## Stage 6: final exam package (10 Dec 2026)

**Engineering added for the MVP grade:**
- Service layer `inference.py` with input validation and graceful errors.
- Per-request telemetry `telemetry.py`: latency, RSS, CUDA peak, status.
- Normalised data schema `schema.py`.
- 35 tests running in CI.
- One-command harness `benchmarks/run_all.py`.

**Final results:**

| Question | Experiment | Baseline | Result |
|---|---|---|---|
| RQ1 | A0–A3 ablation, 5 folds | A0 0.876 ± 0.106 | A1 0.904 ± 0.078 · **A2 0.976 ± 0.018** · A3 0.951 ± 0.042 |
| RQ1 | Sensitivity: number of patches | all patches 0.951 | 1 patch 0.927 · 2 → 0.934 · 3 → 0.943 |
| RQ1 | Sensitivity: Gaussian noise σ | σ = 0: 0.951 | 0.05 → 0.953 · 0.1 → 0.910 · 0.2 → 0.719 |
| RQ2 | Same-seed re-runs (A3, folds 0–1) | – | identical AUROC (Δ = 0.0000) |
| RQ2 | Inference benchmark, 30 runs × 20 patients | CPU 209 ± 7 ms, 4.8 patients/s | GPU 41 ± 1 ms, 23.7 patients/s (5.1× faster), peak VRAM 317 MiB |
| RQ2 | Stress ramp 1 → 128 clients | – | peak 5.6 req/s; 0 % errors up to 64 clients; breaking point 64 (p95 > 10 s); at 128 the bounded queue rejects ≈70 %; full recovery |
| RQ2 | Fault injection (corrupt files, missing inputs) | – | 15/15 malformed requests rejected with a readable error and logged; valid requests unaffected |
| RQ3 | Calibration | T = 1: ECE 0.127 | ECE 0.095 (target 0.05 **not met**) |
| RQ3 | Deletion test, 151 cases | random patch | 51 % win rate (target 70 % **not met**; cosine relevance not faithful) |

**Defect found by the stress test and fixed.** Under concurrent uploads of identical files, a request could read a partially written upload. This caused 3–11 % failures at 16–64 clients. After the fix (decode errors classified as input errors, plus one re-read), there were 0 failures.

**Dependency fix.** Gradio 5.9.1 is incompatible with pydantic ≥ 2.11 (`TypeError: argument of type 'bool' is not iterable`). We pinned pydantic 2.10.6.

## Goal status

| Objective | Target | Final | Status |
|---|---|---|---|
| SO1 generalisation | higher AUROC than the baseline, small gap | 0.876 → 0.976 (A2); loss gap ≈ 0 | **met** (with A2; the deployed A3 is a near miss) |
| SO2 reproducibility | identical re-runs, one-command pipeline | Δ AUROC = 0; `run_all.py` | **met** |
| SO3 calibration | ECE ≤ 0.05, Brier ≤ 0.08 | ECE 0.095, Brier 0.089 | not met |
| SO3 faithfulness | deletion win rate ≥ 70 % | 51 % | not met |
| MVP deployment | public cloud demo | HF Space, ZeroGPU | **met** |

## Roadmap ahead (capstone, Spring 2027)

1. **Feb:** data agreements and a multi-centre dataset; extend the audit pipeline.
2. **Mar:** deploy the A2 configuration; faithful saliency (Grad-CAM, attention rollout); conformal calibration.
3. **Apr:** scalable serving (batching, autoscaling), a clinician UI, load tests.
4. **May:** external validation, a clinician user study, the paper and the final demo.
