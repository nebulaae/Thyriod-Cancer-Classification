#!/bin/bash
# Sequential GPU chain used for the final submission (never run GPU jobs concurrently).
set -x
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
$PY ablation.py --data_root data/thyroid --configs A2_regularise A3_full --folds 0 1 2 3 4 > results/logs/ablation_final.log 2>&1
$PY ablation.py --data_root data/thyroid --configs A3_full --repro --folds 0 1 > results/logs/ablation_repro.log 2>&1
$PY benchmarks/sensitivity.py --data_root data/thyroid > results/logs/sensitivity.log 2>&1
$PY benchmarks/bench_inference.py --runs 30 --patients 20 > results/logs/bench.log 2>&1
$PY benchmarks/stress_test.py > results/logs/stress.log 2>&1
$PY benchmarks/make_figures.py > results/logs/figures.log 2>&1
echo CHAIN_DONE
