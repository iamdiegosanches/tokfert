"""Inclinações da acurácia em função de k e os critérios de decisão do Nível 1.

Critérios do pré-projeto, fixados antes dos dados:
    - unidade de análise: inclinação da acurácia exata contra k, por arquitetura e semente;
    - leitura descritiva: diferença de inclinação (recorrente menos atenção), IC bootstrap de 95%
      por semente, com correção de Holm entre comparações;
    - efeito relevante: diferença de pelo menos `limiar` (0,05 = 5 pontos percentuais por unidade de k);
    - seguir para o Nível 2: efeito existente e relevante em pelo menos duas arquiteturas recorrentes.

A análise principal (modelo logístico de efeitos mistos) está em `logistico.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..nivel1.reinicio import escolher
from ..utils import ler_jsonl

CHAVES_GRUPO = ["arq", "nivel_estado", "controle", "regime"]


def carregar(caminho, n_pares_eval: int | None = None) -> pd.DataFrame:
    linhas = []
    # Uma tentativa por execução, pela regra de reinício (nivel1/reinicio.py)
    for r in escolher(ler_jsonl(caminho)):
        c = r["cfg"]
        linhas.append({
            "id": r["id"], "status": r["status"], "arq": c["arq"], "nivel_estado": c["nivel_estado"],
            "estado_total": (r.get("estado") or {}).get("total"), "k": c["k"], "controle": c["controle"],
            "regime": c["regime"], "semente": c["semente"], "lr": c["lr"], "n_camadas": c["n_camadas"],
            "n_pares_eval": r.get("n_pares_eval"), "acc_exata": r.get("acc_exata"),
            "acc_token": r.get("acc_token"), "perda_final": r.get("perda_final"),
            "n_tentativas": r["n_tentativas"], "aprendeu": r["aprendeu"],
        })
    df = pd.DataFrame(linhas)
    if df.empty:
        return df
    falhas = df[df.status != "ok"]
    if len(falhas):
        print(f"Aviso: {len(falhas)} execuções falharam; ficam fora das inclinações, mas devem ser reportadas.")
    df = df[df.status == "ok"]
    if n_pares_eval is not None:
        df = df[df.n_pares_eval == n_pares_eval]
    return df


def completar_series(df: pd.DataFrame) -> pd.DataFrame:
    """Inclui a execução de k = 1 nas séries de controle e do regime 'tokens'.

    Em k = 1 o controle e os dois regimes coincidem, então a grade roda só uma vez.
    """
    k1 = df[(df.k == 1) & (~df.controle) & (df.regime == "conteudo")]
    extras = []
    for controle in (False, True):
        for regime in df.regime.unique():
            if not controle and regime == "conteudo":
                continue
            extras.append(k1.assign(controle=controle, regime=regime))
    return pd.concat([df, *extras], ignore_index=True)


def inclinacoes(df: pd.DataFrame) -> pd.DataFrame:
    """Uma inclinação (acurácia por unidade de k) por grupo e semente."""
    df = completar_series(df)
    linhas = []
    for chave, g in df.groupby(CHAVES_GRUPO + ["lr", "semente"]):
        if g.k.nunique() < 2:
            continue
        g = g.groupby("k", as_index=False).acc_exata.mean()
        inc = np.polyfit(g.k.to_numpy(float), g.acc_exata.to_numpy(float), 1)[0]
        linhas.append({**dict(zip(CHAVES_GRUPO + ["lr", "semente"], chave)), "inclinacao": inc,
                       "acc_k1": float(g.loc[g.k == 1, "acc_exata"].iloc[0]) if (g.k == 1).any() else np.nan,
                       "n_k": len(g)})
    return pd.DataFrame(linhas)


def bootstrap_diferenca(a: np.ndarray, b: np.ndarray, n: int = 10_000, semente: int = 0):
    """Diferença de médias (a - b) com IC percentil de 95% e p bilateral, reamostrando sementes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(semente)
    da = rng.choice(a, (n, a.size), replace=True).mean(1)
    db = rng.choice(b, (n, b.size), replace=True).mean(1)
    d = da - db
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (n + 1))
    return float(a.mean() - b.mean()), float(lo), float(hi), float(p)


def holm(pvalores) -> np.ndarray:
    p = np.asarray(pvalores, float)
    m = p.size
    ordem = np.argsort(p)
    ajust = np.empty(m)
    acumulado = 0.0
    for i, j in enumerate(ordem):
        acumulado = max(acumulado, (m - i) * p[j])
        ajust[j] = min(1.0, acumulado)
    return ajust


def escolher_lr(sl: pd.DataFrame) -> pd.DataFrame:
    """Se houve varredura de taxa de aprendizado, fica com a melhor por arquitetura e estado.

    A melhor é a de maior acurácia média em k = 1 na condição real, regime 'conteudo'.
    """
    ref = sl[(~sl.controle) & (sl.regime == "conteudo")]
    melhor = ref.groupby(["arq", "nivel_estado", "lr"]).acc_k1.mean().reset_index()
    melhor = melhor.loc[melhor.groupby(["arq", "nivel_estado"]).acc_k1.idxmax(), ["arq", "nivel_estado", "lr"]]
    return sl.merge(melhor, on=["arq", "nivel_estado", "lr"])


def comparar_com_atencao(sl: pd.DataFrame, limiar: float = 0.05, n_boot: int = 10_000) -> pd.DataFrame:
    linhas = []
    for (controle, regime), g in sl.groupby(["controle", "regime"]):
        att = g[g.arq == "atencao"].inclinacao.to_numpy()
        if att.size == 0:
            continue
        for (arq, nivel), gr in g[g.arq != "atencao"].groupby(["arq", "nivel_estado"]):
            dif, lo, hi, p = bootstrap_diferenca(gr.inclinacao.to_numpy(), att, n_boot)
            linhas.append({"controle": controle, "regime": regime, "arq": arq, "nivel_estado": nivel,
                           "n_sementes": gr.semente.nunique(), "inc_recorrente": gr.inclinacao.mean(),
                           "inc_atencao": att.mean(), "diferenca": dif, "ic_lo": lo, "ic_hi": hi, "p": p})
    tab = pd.DataFrame(linhas)
    if tab.empty:
        return tab
    tab["p_holm"] = np.nan
    for _, idx in tab.groupby(["controle", "regime"]).groups.items():
        tab.loc[idx, "p_holm"] = holm(tab.loc[idx, "p"])
    tab["existe"] = ((tab.ic_hi < 0) | (tab.ic_lo > 0)) & (tab.n_sementes >= 3)
    tab["relevante"] = tab.diferenca <= -limiar
    return tab


def decisao(tab: pd.DataFrame, regime: str = "conteudo") -> dict:
    """Regra de passagem ao Nível 2 (condição real, regime indicado)."""
    real = tab[(~tab.controle) & (tab.regime == regime)]
    positivos = real[real.existe & real.relevante]
    arqs = sorted(positivos.arq.unique())
    return {"regime": regime, "arquiteturas_com_efeito": arqs, "seguir_para_nivel_2": len(arqs) >= 2}


def calibracao(sl: pd.DataFrame, faixa=(0.85, 0.95)) -> pd.DataFrame:
    """Acurácia em k = 1 por arquitetura e estado. Fora da faixa, a inclinação fica distorcida pelo teto/chão."""
    ref = sl[(~sl.controle) & (sl.regime == "conteudo")]
    tab = ref.groupby(["arq", "nivel_estado"]).acc_k1.agg(["mean", "min", "max", "count"]).reset_index()
    tab["na_faixa"] = tab["mean"].between(*faixa)
    return tab


def mecanismo(sl: pd.DataFrame, n_boot: int = 10_000) -> pd.DataFrame:
    """Real contra controle, por arquitetura recorrente.

    Se a queda com k real for maior que com distratores, há sinal de composição de chave (H2).
    Se o controle também cai mais que na atenção, há sinal de distância em passos (H1); isso sai
    de `comparar_com_atencao` com controle=True.
    """
    linhas = []
    for (arq, nivel, regime), g in sl[sl.arq != "atencao"].groupby(["arq", "nivel_estado", "regime"]):
        real = g[~g.controle].inclinacao.to_numpy()
        ctrl = g[g.controle].inclinacao.to_numpy()
        if real.size and ctrl.size:
            dif, lo, hi, p = bootstrap_diferenca(real, ctrl, n_boot)
            linhas.append({"arq": arq, "nivel_estado": nivel, "regime": regime, "inc_real": real.mean(),
                           "inc_controle": ctrl.mean(), "real_menos_controle": dif, "ic_lo": lo, "ic_hi": hi,
                           "p": p, "sinal_H2": hi < 0})
    return pd.DataFrame(linhas)


def reinicios(df: pd.DataFrame) -> pd.DataFrame:
    """Quantas execuções precisaram de reinício e quantas não aprenderam nem assim, por grupo."""
    por_exec = df.drop_duplicates("id")
    return (por_exec.groupby(["arq", "nivel_estado", "controle", "regime"])
            .agg(execucoes=("id", "size"), reiniciadas=("n_tentativas", lambda s: int((s > 1).sum())),
                 nao_aprenderam=("aprendeu", lambda s: int((~s).sum())))
            .reset_index())
