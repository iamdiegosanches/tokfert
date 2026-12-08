# Decisões registradas antes da análise

## 27/11/2026, por volta das 10h: regra de reinício do Nível 1

Situação no momento da decisão: 446 das 510 execuções da grade do piloto prontas (sementes 0 e 1
completas, semente 2 até k = 4). A análise com 3 sementes ainda não tinha sido feita.

Regra (implementada em `tokfert/nivel1/reinicio.py`):

- Uma execução **não aprendeu** se divergiu (perda não finita) ou se a perda final de treino
  ficou acima de ln(W)/2 (4,16 com W = 4096).
- Uma execução que não aprendeu é refeita com outra inicialização dos pesos (semente
  + 7919 · tentativa), até 2 vezes. Dados de treino e de avaliação não mudam.
- A regra vale para toda a grade: todas as arquiteturas, valores de k, condições e regimes.
- Na análise entra a primeira tentativa que aprendeu; se nenhuma aprendeu, entra a última, com a
  acurácia que tiver. Nenhuma execução é descartada.
- O número de reinícios e de execuções que não aprenderam é reportado por grupo
  (`resultados/analise_nivel1/reinicios.csv`).
- Execuções que aprenderam mas ficaram com acurácia baixa não são refeitas, mesmo que destoem.

Motivação: na semente 1, a Gated DeltaNet com estado 4096 ficou na chance em k = 1 (perda 7,98),
o que inverte a inclinação da série inteira. Quando a regra foi fixada, 27 execuções a
satisfaziam, quase todas na condição de controle (atenção e Gated DeltaNet).

Limitação já conhecida: a condição de controle falha de forma sistemática na atenção e na Gated
DeltaNet, e então só testa a hipótese da distância em passos (H1) no Mamba-2. O regime "tokens"
mede sobretudo extrapolação de comprimento.
