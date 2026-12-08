"""Regra de reinício do Nível 1 (fixada em 27/11/2026, antes da análise da semente 2).

Uma execução "não aprendeu" quando diverge (perda não finita) ou termina com a perda final acima
de ln(W)/2, isto é, perto da chance. Ela é refeita com outra inicialização dos pesos, até
MAX_REINICIOS vezes. O fluxo de dados de treino e o conjunto de avaliação não mudam; só a semente da
inicialização muda (semente + PASSO_SEMENTE · tentativa).

A regra vale para toda execução da grade, em qualquer arquitetura, k, condição e regime. Na
análise entra a primeira tentativa que aprendeu; se nenhuma aprendeu, entra a última, com a
acurácia que tiver (não se descarta nada). O número de reinícios é reportado por grupo.

A tentativa 0 não grava o campo "tentativa" na configuração, para que os ids das execuções feitas
antes desta regra continuem valendo.
"""
from __future__ import annotations

import math
from collections import defaultdict

from ..utils import id_execucao

MAX_REINICIOS = 2
PASSO_SEMENTE = 7919


def tentativa(cfg: dict) -> int:
    return int(cfg.get("tentativa", 0))


def com_tentativa(cfg: dict, t: int) -> dict:
    novo = {k: v for k, v in cfg.items() if k != "tentativa"}
    if t > 0:
        novo["tentativa"] = t
    return novo


def id_base(cfg: dict) -> str:
    """Id da configuração sem a tentativa: o mesmo para todas as tentativas de uma execução."""
    return id_execucao(com_tentativa(cfg, 0))


def semente_inicializacao(cfg: dict) -> int:
    return cfg["semente"] + PASSO_SEMENTE * tentativa(cfg)


def limiar_perda(W: int) -> float:
    return math.log(W) / 2


def nao_aprendeu(registros: list[dict]) -> bool:
    """`registros`: os registros de uma tentativa (um por n_pares_eval, ou um só se falhou)."""
    if any(r.get("status") != "ok" for r in registros):
        return True
    perda = registros[0].get("perda_final")
    if perda is None or not math.isfinite(perda):
        return True
    return perda > limiar_perda(registros[0]["cfg"]["W"])


def agrupar_tentativas(registros: list[dict]) -> dict[str, dict[int, list[dict]]]:
    """{id_base: {tentativa: [registros]}}, só com registros do Nível 1."""
    grupos: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in registros:
        if r.get("nivel") != 1:
            continue
        grupos[id_base(r["cfg"])][tentativa(r["cfg"])].append(r)
    return grupos


def proxima_tentativa(tentativas: dict[int, list[dict]]) -> int | None:
    """Número da próxima tentativa a rodar, ou None se a execução já está resolvida."""
    for t in sorted(tentativas):
        if not nao_aprendeu(tentativas[t]):
            return None
    ultima = max(tentativas)
    return ultima + 1 if ultima < MAX_REINICIOS else None


def escolher(registros: list[dict]) -> list[dict]:
    """Os registros que entram na análise: uma tentativa por execução, segundo a regra acima.

    Cada registro escolhido ganha os campos `n_tentativas` e `aprendeu`.
    """
    escolhidos = []
    for tentativas in agrupar_tentativas(registros).values():
        ordem = sorted(tentativas)
        valida = next((t for t in ordem if not nao_aprendeu(tentativas[t])), None)
        t = ordem[-1] if valida is None else valida
        n = (ordem.index(t) + 1)
        escolhidos.extend({**r, "n_tentativas": n, "aprendeu": valida is not None} for r in tentativas[t])
    return escolhidos
