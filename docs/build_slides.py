"""
build_slides.py — fill the course template with the final-project content.

Numbers are read from paper/generated/numbers.json and results/, so slides match the paper.
Usage: python docs/build_slides.py <template.pptx> <out.pptx> <mvp_screenshot.png> <arch.png>
"""

import os, sys, copy, json

import pandas as pd
from pptx import Presentation
from pptx.util import Emu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda *p: os.path.join(ROOT, *p)
PX = 9525
K = 1104 / 691                     # stretch factor once the right-hand guide column is removed

N = {k: str(v).replace(' $\\pm$ ', ' ± ').replace('\\%', '%') for k, v in
     json.load(open(R('paper', 'generated', 'numbers.json'))).items()}
first = lambda k: N[k].split(' ')[0]
stress = pd.read_csv(R('results', 'telemetry', 'stress_levels.csv'))
BP = int(stress.breaking_point.iloc[0])
BP_TXT = f'breaking point at {BP} concurrent clients' if BP > 0 else 'no breaking point up to 128 clients'


def shape(slide, prefix):
    for s in slide.shapes:
        if s.name.startswith(prefix):
            return s
    raise KeyError(prefix)


def set_text(sh, lines):
    """Replace text paragraph by paragraph, keeping each template paragraph's formatting."""
    tf = sh.text_frame
    paras = [p._p for p in tf.paragraphs]
    tmpl = [copy.deepcopy(p) for p in paras]
    body = paras[0].getparent()
    for p in paras:
        body.remove(p)
    for i, line in enumerate(lines):
        p = copy.deepcopy(tmpl[min(i, len(tmpl) - 1)])
        runs = p.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}r')
        for r in runs[1:]:
            p.remove(r)
        for br in p.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}br'):
            p.remove(br)
        if runs:
            runs[0].find('{http://schemas.openxmlformats.org/drawingml/2006/main}t').text = line
            body.append(p)
        else:
            body.append(p)
            tf.paragraphs[-1].add_run().text = line


def picture(slide, placeholder_prefix, img):
    ph = shape(slide, placeholder_prefix)
    from PIL import Image
    w, h = Image.open(img).size
    bw, bh = ph.width, ph.height
    scale = min(bw / w, bh / h)
    pw, phh = int(w * scale), int(h * scale)
    slide.shapes.add_picture(img, ph.left + (bw - pw) // 2, ph.top + (bh - phh) // 2, pw, phh)
    ph._element.getparent().remove(ph._element)


def duplicate(prs, src):
    new = prs.slides.add_slide(src.slide_layout)
    for s in list(new.shapes):
        s._element.getparent().remove(s._element)
    for s in src.shapes:
        new.shapes._spTree.append(copy.deepcopy(s._element))
    return new


def move(prs, slide, index):
    ids, el = prs.slides._sldIdLst, None
    for e in list(ids):
        if prs.part.related_part(e.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')) is slide.part:
            el = e
    ids.remove(el)
    ids.insert(index, el)


def main(template, out, mvp_png, arch_png):
    prs = Presentation(template)
    S = list(prs.slides)

    # extra slides: system results (copy of evaluation slide) and contribution statement (copy of discussion)
    sysres = duplicate(prs, S[7])
    contrib = duplicate(prs, S[8])

    # remove the "How to Use" slide
    ids = prs.slides._sldIdLst
    ids.remove(ids[1])

    for sl in prs.slides:
        for sh in list(sl.shapes):
            if sh.name.startswith('GUIDE box'):
                sh._element.getparent().remove(sh._element)
            elif sh.top >= 200 * PX and sh.top < 660 * PX and sh.left < 800 * PX and sl is not S[0]:
                sh.left = Emu(int(88 * PX + (sh.left - 88 * PX) * K))
                sh.width = Emu(int(sh.width * K))

    s = S[0]
    set_text(shape(s, 'Title 1'), ['MedAI: Interpretable Multimodal Deep Learning for Thyroid Lesion '
                                   'Classification from Ultrasound and Cytology Images'])
    set_text(shape(s, 'Subtitle 2'), ['Scientific Research and Communication (SRC) – Final Project Presentation',
                                      'Usmanov Lazizbek  ·  ID 230405  ·  Team MedAI',
                                      'Supervisor: Dr. Eugene Castro  ·  Central Asian University  ·  December 2026'])

    s = S[2]
    set_text(shape(s, 'Key statistic'), ['821k', 'new thyroid cancer cases worldwide in 2022 – the most common '
                                         'endocrine cancer [1]'])
    set_text(shape(s, 'Card: The problem'), ['The Problem', 'Papillary thyroid carcinoma (PTC) is diagnosed from two '
             'separately read exams – ultrasound (TI-RADS) and FNA cytology (Bethesda). Readings vary between '
             'observers and are never fused into one quantitative score.'])
    set_text(shape(s, 'Card: Context'), ['Context & Motivation', 'Deep models reach expert level on one modality [2], '
             '[3], but small paired datasets cause overfitting, leaky splits and over-confident, unexplained outputs.',
             'This project builds and evaluates a calibrated, explainable ultrasound + cytology classifier, delivered '
             'as a tested and monitored web service.'])

    s = S[3]
    set_text(shape(s, 'Card: What exists'), ['What Exists', 'Single-modality CNNs on ultrasound [2] or cytology [3]; '
             'attention-based MIL for image bags [4]; ultrasound + cytology fusion reporting AUROC 0.977 on the same '
             'public archive [5].'])
    set_text(shape(s, 'Card: The gap'), ['The Gap', 'No ablation of overfitting controls on a few hundred patients, no '
             'calibration or faithfulness tests, duplicates and label conflicts ignored, and no deployed, tested '
             'service.'])
    set_text(shape(s, 'Card: Research'), ['Research Questions & Objective',
             'RQ1: Do backbone freezing, regularisation and training strategies improve generalisation?  RQ2: Does '
             'a unified pipeline make experiments reproducible and efficient?  RQ3: Do clinical metrics and '
             'relevance maps make predictions assessable?',
             'Objective: a leakage-safe, calibrated, explained PTC classifier served as a monitored web app.'])

    s = S[4]
    picture(s, 'Figure placeholder', arch_png)
    set_text(shape(s, 'Caption'), ['Fig. 1.  MedAI training pipeline (top) and deployed serving path with telemetry '
             '(bottom).  Key design choice: freeze ConvNeXt stages 0–4 and fuse with a [CLS] transformer – far fewer '
             'trainable weights for 363 patients.'])

    s = S[5]
    set_text(shape(s, 'Card: Data'), ['Data', f"Pang et al. public archive (CC BY 4.0, anonymised): 1 ultrasound + "
             f"3–7 cytology patches per patient. dHash audit: {N['NDupPairs']} duplicate pairs, "
             f"{N['NConflictGroups']} label-conflict groups removed → {N['NPatients']} patients, group-aware 5-fold CV."])
    set_text(shape(s, 'Card: Tools'), ['Tools & Stack', 'Python 3.12, PyTorch 2.5 + CUDA 12.4, ConvNeXt-Tiny, '
             'Gradio 5.9, psutil telemetry; RTX 3050 8 GB + i5-10400F; Hugging Face ZeroGPU; GitHub Actions CI.'])
    set_text(shape(s, 'Card: Evaluation'), ['Evaluation Metrics', 'AUROC (95% CI), sensitivity, specificity, Brier, '
             'ECE, deletion win rate; latency p50/p95, throughput, RAM/VRAM, error rate. Mean ± SD over 5 folds or '
             '30 runs.'])
    set_text(shape(s, 'Card: Baseline'), ['Baseline / Comparison', 'A0 legacy prototype (fully fine-tuned, weak '
             'regularisation) for model quality; CPU deployment for system performance; T = 1 and a random patch '
             'for calibration and relevance.'])

    s = S[6]
    picture(s, 'Figure placeholder', mvp_png)
    set_text(shape(s, 'Card: What the MVP'), ['What the MVP Does',
             'Upload 1 ultrasound image + 2–7 cytology patches → calibrated P(PTC) and a decision at the validated '
             'threshold',
             'Patches ranked by relevance; readable errors for bad inputs; every request logged (latency, memory, '
             'status)',
             'Web app on Hugging Face ZeroGPU, HTTP API and CLI; 35 automated tests in CI',
             'Status: working and deployed – research use only'])

    s = S[7]
    s.shapes.title.text = 'Results: Model Quality (RQ1, RQ3)'
    picture(s, 'Figure placeholder', R('paper', 'figures', 'png', 'ablation_auroc.png'))
    tiles = [sh for sh in s.shapes if sh.name.startswith('Headline number')]
    set_text(tiles[0], [first('AblAtwo'), f"AUROC with freezing + regularisation (A2) vs {first('AblAzero')} for "
                        f"the A0 baseline, 5 folds"])
    set_text(tiles[1], [first('CvAuroc'), f"deployed A3 AUROC; pooled OOF {N['PooledAuroc']}; ECE "
                        f"{N['EceRaw']} → {N['EceCal']} after calibration"])

    s = sysres
    s.shapes.title.text = 'Results: System Performance (RQ2)'
    picture(s, 'Figure placeholder', R('paper', 'figures', 'png', 'stress_ramp.png'))
    tiles = [sh for sh in s.shapes if sh.name.startswith('Headline number')]
    set_text(tiles[0], [f"{N['GpuLatency']} ms", f"GPU latency per patient vs {N['CpuLatency']} ms on the CPU "
                        f"baseline ({N.get('Speedup', '?')}× faster; 30 runs × 20 patients)"])
    set_text(tiles[1], [f"{N['StressBestThroughput']} req/s", f"peak throughput; {BP_TXT}; malformed inputs rejected "
                        f"and logged; full recovery without restart"])

    s = S[8]
    set_text(shape(s, 'Text: What the Res'), [f"RQ1 – yes: regularisation raised AUROC {first('AblAzero')} → "
             f"{first('AblAtwo')} and cut fold variance. RQ2 – yes: one-command, same-seed re-runs "
             f"(identical AUROC, Δ = {N['ReproMax']}) and measured capacity limits. RQ3 – partly: metrics exposed "
             f"mis-calibration and unfaithful relevance."])
    set_text(shape(s, 'Text: Limitations'), [f"One hospital, {N['NPatients']} patients, no external cohort; ECE "
             f"{N['EceCal']} misses the 0.05 target; cosine patch relevance not faithful ({N['DelWin']} win rate); "
             f"shared ZeroGPU adds cold-start latency."])
    set_text(shape(s, 'Text: Compared'), ['AUROC close to the 0.977 of [5], but on a cleaned, leakage-safe split, '
             'and with calibration, ablation and a deployed, stress-tested service that [5] does not report.'])

    s = contrib
    s.shapes.title.text = 'Contribution Statement'
    shape(s, 'Section tag').text_frame.paragraphs[0].runs[0].text = 'CONTRIBUTION'
    set_text(shape(s, 'Label: What the Re'), ['Team'])
    set_text(shape(s, 'Text: What the Res'), ['Team MedAI has one member – Usmanov Lazizbek (ID 230405) – '
                                              'responsible for 100% of the work.'])
    set_text(shape(s, 'Label: Limitations'), ['Work done'])
    set_text(shape(s, 'Text: Limitations'), ['Problem and research questions, data audit and schema, model and '
             'training, evaluation, web app, deployment, test harness, paper and slides.'])
    set_text(shape(s, 'Label: Compared'), ['AI assistance'])
    set_text(shape(s, 'Text: Compared'), ['Claude (Anthropic) assisted with code and text drafting; all experiments '
             'were run and checked by the student. Signed statement and AI declaration are submitted.'])

    s = S[9]
    set_text(shape(s, 'Column text 1'), ['Contribution', 'A leakage-safe multimodal pipeline and a deployed, '
             'telemetry-instrumented web service with a one-command test harness.'])
    set_text(shape(s, 'Column text 2'), ['Finding', f"Freezing + regularisation: AUROC {first('AblAzero')} → "
             f"{first('AblAtwo')} vs the legacy baseline; GPU serving {N.get('Speedup', '?')}× faster than CPU."])
    set_text(shape(s, 'Column text 3'), ['Takeaway', 'On small medical datasets, regularisation and honest '
             'evaluation matter more than training tricks – and clinical metrics reveal what accuracy hides.'])

    s = S[10]
    set_text(shape(s, 'Banner'), ['Working capstone title', 'MedAI-2: An Externally Validated, Explainable '
                                  'Multimodal Thyroid Nodule Triage Service'])
    set_text(shape(s, 'Card: scale-up'), ['Scale-Up: MVP to Full System', 'Multi-centre data (≥ 1,000 patients, '
             'external test site); batched, autoscaled GPU serving; clinician-facing UI with report export; '
             'missing-modality support.'])
    set_text(shape(s, 'Card: new contribu'), ['New Contribution & Outcomes', 'Faithful explanations (Grad-CAM, '
             'attention rollout; deletion win rate ≥ 70%) and calibrated risk (ECE ≤ 0.05, conformal prediction).',
             'Deliverables: externally validated model, clinician user study (3–5 doctors), IEEE paper.'])

    s = S[11]
    phases = [('Feb 2027', 'Data agreements and multi-centre dataset; audit pipeline extended'),
              ('Mar 2027', 'Retrain on A2 settings; faithful saliency; conformal calibration'),
              ('Apr 2027', 'Scalable serving (batching, autoscaling), clinician UI, load tests'),
              ('May 2027', 'External validation, clinician user study, paper and final demo')]
    for i, (m, d) in enumerate(phases, 1):
        set_text(shape(s, f'Phase text {i}'), [f'Phase {i} · {m}', d])
    set_text(shape(s, 'Card: risks'), ['Risks & Resources', 'Hospital data access → start with further public '
             'archives; GPU budget → batching, quantisation, ZeroGPU. Needs: supervisor, clinical advisor, one GPU.'])

    s = S[12]
    set_text(shape(s, 'Card: references'), ['References (IEEE style)',
             '[1] F. Bray et al., "Global cancer statistics 2022," CA Cancer J. Clin., vol. 74, pp. 229–263, 2024.',
             '[2] X. Li et al., "Diagnosis of thyroid cancer using deep CNN models applied to sonographic images," '
             'Lancet Oncol., vol. 20, pp. 193–201, 2019.',
             '[3] Q. Guan et al., "Deep CNN VGG-16 model for differential diagnosing of PTC in cytological images," '
             'J. Cancer, vol. 10, pp. 4876–4882, 2019.',
             '[4] M. Ilse, J. Tomczak, M. Welling, "Attention-based deep multiple instance learning," in Proc. ICML, 2018.',
             '[5] B. Kiani Kalejahi, M. J. Rajabi, "Multimodal deep learning for PTC diagnosis using ultrasound and '
             'cytology," BMC Med. Imaging, vol. 26, 2026.',
             '[6] C. Guo et al., "On calibration of modern neural networks," in Proc. ICML, 2017.'])
    set_text(shape(s, 'Card: contact'), ['Contact & Links',
             'Code: github.com/nebulaae/Thyriod-Cancer-Classification  ·  Live demo: huggingface.co/spaces/nebulaae/medai'])

    move(prs, sysres, 7)      # after "Evaluation Findings"
    move(prs, contrib, 10)    # after the conclusion, before the capstone slides
    prs.save(out)
    print('saved', out, len(prs.slides), 'slides')


if __name__ == '__main__':
    main(*sys.argv[1:5])
