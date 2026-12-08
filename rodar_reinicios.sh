#!/bin/bash
# Regra de reinício do Nível 1 (tokfert/nivel1/reinicio.py), depois que a grade do piloto terminar.
cd ~/tokfert-pt
while pgrep -f "nivel1.py rodar --grade configs/nivel1_grade.yaml" > /dev/null; do sleep 60; done
echo "=== reinícios começaram: $(date) ===" | tee -a resultados/log_nivel1_reinicios.txt
.venv/bin/python scripts/nivel1.py reiniciar --grade configs/nivel1_grade.yaml --resultados resultados/nivel1.jsonl 2>&1 \
  | grep --line-buffered -v -i "recommend\|Falling back\|To install\|warn\|deprecated" | tee -a resultados/log_nivel1_reinicios.txt
echo "=== reinícios terminaram: $(date) ===" | tee -a resultados/log_nivel1_reinicios.txt
exec bash
