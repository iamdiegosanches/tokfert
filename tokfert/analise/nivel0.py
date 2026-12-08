"""Análise do Nível 0: inclinação da acurácia contra k, Mamba contra Pythia do mesmo porte.

As amostras são pareadas entre k (mesmo conteúdo) e entre famílias (mesmas entradas), então o
bootstrap reamostra os índices das amostras uma vez e aplica a todos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils import ler_jsonl


def carregar(caminho) -> pd.DataFrame:
    return pd.DataFrame([r for r in ler_jsonl(caminho) if r.get("nivel") == 0])


def _inclinacao(ks: np.ndarray, accs: np.ndarray) -> float:
    return float(np.polyfit(ks, accs, 1)[0])


def comparar(df: pd.DataFrame, n_boot: int = 10_000, semente: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(semente)
    linhas = []
    for (tamanho, n_pares), g in df.groupby(["tamanho", "n_pares"]):
        ks = np.sort(g.k.unique()).astype(float)
        mats = {}
        for fam in ("mamba", "pythia"):
            gf = g[g.familia == fam].set_index("k")
            if len(gf) != len(ks):
                break
            mats[fam] = np.stack([np.asarray(gf.loc[int(k), "acertos"]) for k in ks])  # [n_k, n_amostras]
        if len(mats) < 2:
            continue
        n = mats["mamba"].shape[1]
        inc = {f: _inclinacao(ks, m.mean(1)) for f, m in mats.items()}
        difs = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            difs[b] = _inclinacao(ks, mats["mamba"][:, idx].mean(1)) - _inclinacao(ks, mats["pythia"][:, idx].mean(1))
        lo, hi = np.percentile(difs, [2.5, 97.5])
        linhas.append({"tamanho": tamanho, "n_pares": n_pares, "inc_mamba": inc["mamba"],
                       "inc_pythia": inc["pythia"], "diferenca": inc["mamba"] - inc["pythia"],
                       "ic_lo": lo, "ic_hi": hi,
                       **{f"acc_{f}_k{int(k)}": mats[f][i].mean() for f in mats for i, k in enumerate(ks)}})
    return pd.DataFrame(linhas)
