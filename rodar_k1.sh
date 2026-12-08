#!/bin/bash
# Parte k = 1 da grade do Nível 1, num screen independente da IDE. Retoma do ponto em que parou.
cd ~/tokfert-pt
.venv/bin/python scripts/nivel1.py rodar --grade configs/nivel1_grade.yaml --k 1 --resultados resultados/nivel1.jsonl 2>&1 \
  | grep --line-buffered -v -i "recommend\|Falling back\|To install\|warn\|deprecated" | tee -a resultados/log_nivel1_k1.txt
echo "=== terminou: $(date) ==="
exec bash
