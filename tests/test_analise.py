import numpy as np
import pandas as pd

from tokfert.analise import inclinacoes as inc


def test_holm():
    ajust = inc.holm([0.01, 0.04, 0.03])
    np.testing.assert_allclose(ajust, [0.03, 0.06, 0.06])


def test_bootstrap_detecta_diferenca():
    dif, lo, hi, p = inc.bootstrap_diferenca([-0.10, -0.11, -0.09], [0.0, 0.01, -0.01], n=2000)
    assert dif < 0 and hi < 0 and p < 0.05


def _df_sintetico():
    linhas = []
    for arq, queda in [("atencao", 0.0), ("mamba2", 0.08), ("gdn", 0.07)]:
        for s in range(3):
            for k in [1, 2, 3, 4, 6]:
                for controle in ([False, True] if k > 1 else [False]):
                    q = queda if not controle else queda / 4
                    linhas.append({"id": f"{arq}{s}{k}{controle}", "status": "ok", "arq": arq, "nivel_estado": 0,
                                   "estado_total": 1, "k": k, "controle": controle, "regime": "conteudo",
                                   "semente": s, "lr": 1e-3, "n_pares_eval": 64,
                                   "acc_exata": 0.9 - q * (k - 1) + 0.002 * s, "acc_token": None})
    return pd.DataFrame(linhas)


def test_decisao_segue_com_duas_recorrentes():
    sl = inc.escolher_lr(inc.inclinacoes(_df_sintetico()))
    tab = inc.comparar_com_atencao(sl, limiar=0.05, n_boot=2000)
    dec = inc.decisao(tab)
    assert dec["seguir_para_nivel_2"]
    assert dec["arquiteturas_com_efeito"] == ["gdn", "mamba2"]
    mec = inc.mecanismo(sl, n_boot=2000)
    assert mec.sinal_H2.all()
