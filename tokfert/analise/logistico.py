"""Análise principal do Nível 1: modelo logístico com o termo de interação arquitetura × k.

Duas versões:
    efeitos_mistos   - BinomialBayesMixedGLM (statsmodels), intercepto aleatório por execução,
                       ajustado por Bayes variacional. É a análise principal do pré-projeto.
    glm_agrupado     - GLM binomial com erros robustos agrupados por execução. Serve de checagem,
                       por ser rápido e não depender da aproximação variacional.

A resposta é o acerto exato por consulta. As contagens por faixa de distância, gravadas em cada
execução, são expandidas em observações binárias (com limite por célula, para caber na memória).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..nivel1.reinicio import escolher
from ..utils import ler_jsonl


def _grupo(arq: str, nivel_estado: int) -> str:
    return "atencao" if arq == "atencao" else f"{arq}_e{nivel_estado}"


def contagens(caminho, n_pares_eval: int, controle: bool = False, regime: str = "conteudo") -> pd.DataFrame:
    """Uma linha por (execução, faixa de distância) com n e acertos. Inclui k = 1 em toda série."""
    linhas = []
    for r in escolher(ler_jsonl(caminho)):  # uma tentativa por execução (nivel1/reinicio.py)
        if r.get("nivel") != 1 or r.get("status") != "ok" or r.get("n_pares_eval") != n_pares_eval:
            continue
        c = r["cfg"]
        eh_k1 = c["k"] == 1 and not c["controle"] and c["regime"] == "conteudo"
        if not eh_k1 and (c["controle"] != controle or c["regime"] != regime):
            continue
        for f in r["faixas_distancia"]:
            linhas.append({"id": r["id"], "grupo": _grupo(c["arq"], c["nivel_estado"]), "k": c["k"],
                           "semente": c["semente"], "faixa": f"{f['lo']}-{f['hi']}", "n": f["n"],
                           "acertos": f["acertos"]})
    return pd.DataFrame(linhas)


def glm_agrupado(cont: pd.DataFrame):
    import patsy
    import statsmodels.api as sm

    X = patsy.dmatrix('C(grupo, Treatment("atencao")) * k + C(faixa)', cont, return_type="dataframe")
    y = np.column_stack([cont.acertos, cont.n - cont.acertos])
    grupos = pd.factorize(cont.id)[0]
    ajuste = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": grupos})
    return ajuste, _interacoes(ajuste.params, ajuste.bse)


def efeitos_mistos(cont: pd.DataFrame, max_por_celula: int = 200, semente: int = 0):
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

    rng = np.random.default_rng(semente)
    partes = []
    for row in cont.itertuples(index=False):
        y = np.r_[np.ones(row.acertos), np.zeros(row.n - row.acertos)]
        if y.size > max_por_celula:
            y = rng.choice(y, max_por_celula, replace=False)
        partes.append(pd.DataFrame({"y": y, "grupo": row.grupo, "k": row.k, "faixa": row.faixa, "id": row.id}))
    dados = pd.concat(partes, ignore_index=True)
    modelo = BinomialBayesMixedGLM.from_formula(
        'y ~ C(grupo, Treatment("atencao")) * k + C(faixa)', {"execucao": "0 + C(id)"}, dados
    )
    ajuste = modelo.fit_vb()
    nomes = modelo.exog_names
    media = pd.Series(ajuste.fe_mean, index=nomes)
    dp = pd.Series(ajuste.fe_sd, index=nomes)
    return ajuste, _interacoes(media, dp)


def _interacoes(coef: pd.Series, ep: pd.Series) -> pd.DataFrame:
    """Termos grupo × k: quanto a inclinação em logit de cada grupo difere da atenção."""
    linhas = []
    for nome in coef.index:
        if ":k" in nome and nome.startswith("C(grupo"):
            grupo = nome.split("[T.")[1].split("]")[0]
            b, s = float(coef[nome]), float(ep[nome])
            linhas.append({"grupo": grupo, "interacao_logit": b, "ep": s, "ic_lo": b - 1.96 * s,
                           "ic_hi": b + 1.96 * s, "exclui_zero": (b + 1.96 * s < 0) or (b - 1.96 * s > 0)})
    return pd.DataFrame(linhas)
