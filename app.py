"""
app.py — MedAI MVP web demo (Gradio user interface layer).

Upload one thyroid ultrasound image and 2–7 cytology patches of the same
patient; the app returns the calibrated probability of papillary thyroid
carcinoma (PTC), the decision at the deployed Youden threshold, and the
cytology patches ranked by their relevance to the fused [CLS] token.
All inference logic lives in inference.MedAIPredictor; this file only maps
it to the user interface and turns input errors into readable messages.

Weights: MEDAI_CKPT (local file) if present, otherwise MEDAI_CKPT_FILE from
the Hugging Face model repo MEDAI_MODEL_REPO. Telemetry: MEDAI_TELEMETRY
(CSV, default results/telemetry/app_requests.csv).
Research use only — not a medical device.

Local run:  python app.py   (then open http://127.0.0.1:7860)
"""

import os, json, logging

import numpy as np
import gradio as gr

from inference import MedAIPredictor, InputError

try:                       # Hugging Face ZeroGPU: GPU is attached only inside @spaces.GPU calls
    import spaces
    gpu_task = spaces.GPU
except ImportError:        # local run / CI
    def gpu_task(fn):
        return fn

MODEL_REPO = os.environ.get('MEDAI_MODEL_REPO', 'nebulaae/medai-thyroid')
CKPT_FILE = os.environ.get('MEDAI_CKPT_FILE', 'medai_final.pth')
LOCAL_CKPT = os.environ.get('MEDAI_CKPT', os.path.join('checkpoints', 'medai_final.pth'))
TELEMETRY = os.environ.get('MEDAI_TELEMETRY', os.path.join('results', 'telemetry', 'app_requests.csv'))
HERE = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
log = logging.getLogger('medai.app')


def _resolve_ckpt():
    if os.path.exists(LOCAL_CKPT):
        return LOCAL_CKPT
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=MODEL_REPO, filename=CKPT_FILE)


PREDICTOR = MedAIPredictor(_resolve_ckpt(), device=os.environ.get('MEDAI_DEVICE') or None,
                           telemetry_path=TELEMETRY, source='app')
DEPLOY, CFG = PREDICTOR.deploy, PREDICTOR.cfg
TEMPERATURE, THRESHOLD = PREDICTOR.temperature, PREDICTOR.threshold
log.info('Model loaded on %s (T=%.3f, threshold=%.3f)', PREDICTOR.device, TEMPERATURE, THRESHOLD)

_card_path = os.path.join(HERE, 'metrics_summary.json')
CARD = json.load(open(_card_path)) if os.path.exists(_card_path) else {}


@gpu_task
def analyse(us_image, patch_files):
    try:
        pred = PREDICTOR.predict(us_image, patch_files)
    except InputError as e:
        log.warning('Rejected request: %s', e)
        raise gr.Error(str(e))
    except Exception:
        log.exception('Inference failed')
        raise gr.Error('Inference failed on the server; the error was logged. Please retry.')

    decision = 'PTC (suspicious for papillary carcinoma)' if pred.decision == 'PTC' else 'Benign'
    order = np.argsort(-pred.relevance)
    gallery = [(pred.patches[j], f"#{rank + 1} · patch {j + 1} · relevance {pred.relevance[j]:.3f}")
               for rank, j in enumerate(order)]
    md = [f"### Decision: **{decision}**",
          f"- Calibrated P(PTC) = **{pred.p_ptc:.3f}** (threshold {pred.threshold:.3f}, temperature {pred.temperature:.2f})",
          f"- Most relevant cytology patch: **patch {int(order[0]) + 1}**",
          f"- Inference time: {pred.latency_ms:.0f} ms on {pred.device.upper()} · request {pred.request_id}"]
    md += [f"- ⚠ {n}" for n in pred.notes]
    md.append("\n_Research prototype — not for clinical use._")
    return {'PTC': pred.p_ptc, 'Benign': 1 - pred.p_ptc}, '\n'.join(md), gallery


def _about():
    lines = ["**MedAI** — interpretable multimodal deep learning for thyroid lesion classification "
             "(benign vs papillary thyroid carcinoma). Dual ConvNeXt-Tiny encoders, a transformer over the "
             "cytology patch bag and a [CLS]-token fusion transformer."]
    if CARD:
        lines.append(f"**Validation ({CARD.get('protocol', '5-fold patient-level CV')}):** "
                     + ', '.join(f"{k} {v}" for k, v in CARD.get('metrics', {}).items()))
    if DEPLOY:
        lines.append(f"Deployed model trained {DEPLOY.get('trained_at', '?')} on "
                     f"{DEPLOY.get('n_train_patients', '?')} patients; calibration and threshold fitted on "
                     f"{DEPLOY.get('n_selection_patients', '?')} held-out patients.")
    lines.append("⚠ **Research use only.** Not a medical device; do not use for diagnosis or treatment.")
    return '\n\n'.join(lines)


def _example_cases():
    ex_dir = os.path.join(HERE, 'examples')
    cases = []
    if os.path.isdir(ex_dir):
        for case in sorted(os.listdir(ex_dir)):
            d = os.path.join(ex_dir, case)
            if not os.path.isdir(d):
                continue
            us = [f for f in os.listdir(d) if f.startswith('us')]
            pats = sorted(os.path.join(d, f) for f in os.listdir(d) if f.startswith('patch'))
            if us and pats:
                cases.append([os.path.join(d, us[0]), pats])
    return cases


def build_ui():
    with gr.Blocks(title='MedAI — Thyroid lesion classifier', theme=gr.themes.Soft()) as demo:
        gr.Markdown('# MedAI · Thyroid lesion classifier (ultrasound + cytology)')
        gr.Markdown(_about())
        with gr.Row():
            with gr.Column():
                us_in = gr.Image(type='pil', label='Ultrasound image', height=280)
                patch_in = gr.File(file_count='multiple', type='filepath',
                                   file_types=['image', '.tif', '.tiff'], label='Cytology patches (2–7)')
                btn = gr.Button('Analyse', variant='primary')
            with gr.Column():
                out_label = gr.Label(num_top_classes=2, label='Prediction')
                out_md = gr.Markdown()
        out_gallery = gr.Gallery(label='Cytology patches ranked by relevance', columns=4, height='auto')
        btn.click(analyse, [us_in, patch_in], [out_label, out_md, out_gallery], api_name='analyse')
        cases = _example_cases()
        if cases:
            gr.Examples(cases, [us_in, patch_in], label='Example cases from the public dataset (CC BY 4.0)')
    demo.queue(default_concurrency_limit=int(os.environ.get('MEDAI_CONCURRENCY', '1')),
               max_size=int(os.environ.get('MEDAI_QUEUE_SIZE', '64')))
    return demo


if __name__ == '__main__':
    build_ui().launch(server_name=os.environ.get('GRADIO_SERVER_NAME', '127.0.0.1'),
                      server_port=int(os.environ.get('GRADIO_SERVER_PORT', '7860')))
