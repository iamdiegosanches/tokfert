#!/bin/bash
# Nível 0 completo e depois a calibração de estado e LR do Nível 1 (25/11/2026).
set -e
cd ~/tokfert-pt
F="recommend\|Falling back\|To install\|warn\|deprecated\|Loading weights\|falling back"
.venv/bin/python scripts/nivel0.py rodar --tamanhos 130m 370m 790m 1.4b 2.8b --saida resultados/nivel0.jsonl 2>&1 | grep -v -i "$F" || true
.venv/bin/python scripts/nivel1.py rodar --grade configs/nivel1_lr.yaml --resultados resultados/nivel1_lr.jsonl 2>&1 | grep -v -i "$F" || true
