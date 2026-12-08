#!/bin/bash
# Grade completa do piloto do Nível 1 (3 sementes), depois da parte k = 1. Retoma do ponto em que parou.
cd ~/tokfert-pt
while pgrep -f "nivel1.py rodar --grade configs/nivel1_grade.yaml --k 1" > /dev/null; do sleep 60; done
echo "=== grade completa começou: $(date) ===" | tee -a resultados/log_nivel1_grade.txt
.venv/bin/python scripts/nivel1.py rodar --grade configs/nivel1_grade.yaml --por-semente --resultados resultados/nivel1.jsonl 2>&1 \
  | grep --line-buffered -v -i "recommend\|Falling back\|To install\|warn\|deprecated" | tee -a resultados/log_nivel1_grade.txt
echo "=== grade terminou: $(date) ===" | tee -a resultados/log_nivel1_grade.txt
exec bash
