import math

from tokfert.nivel1 import reinicio
from tokfert.utils import id_execucao

CFG = {"W": 4096, "arq": "gdn", "k": 1, "semente": 1}


def _reg(t, perda, status="ok", n=(32, 64)):
    cfg = reinicio.com_tentativa(CFG, t)
    if status != "ok":
        return [{"nivel": 1, "cfg": cfg, "id": id_execucao(cfg), "status": status}]
    return [{"nivel": 1, "cfg": cfg, "id": id_execucao(cfg), "status": "ok", "perda_final": perda,
             "n_pares_eval": m, "acc_exata": 0.0 if perda > 4 else 0.9} for m in n]


def test_tentativa_zero_mantem_id():
    assert id_execucao(reinicio.com_tentativa(CFG, 0)) == id_execucao(CFG)
    assert reinicio.id_base(reinicio.com_tentativa(CFG, 2)) == id_execucao(CFG)
    assert reinicio.semente_inicializacao(reinicio.com_tentativa(CFG, 1)) != CFG["semente"]


def test_criterio():
    lim = math.log(4096) / 2
    assert reinicio.nao_aprendeu(_reg(0, lim + 0.01))
    assert not reinicio.nao_aprendeu(_reg(0, lim - 0.01))
    assert reinicio.nao_aprendeu(_reg(0, None, status="falhou"))


def test_proxima_e_escolha():
    g = reinicio.agrupar_tentativas(_reg(0, 8.0))
    assert reinicio.proxima_tentativa(next(iter(g.values()))) == 1
    regs = _reg(0, 8.0) + _reg(1, 0.5) + _reg(2, 8.0)
    esc = reinicio.escolher(regs)
    assert {r["cfg"].get("tentativa") for r in esc} == {1}
    assert all(r["n_tentativas"] == 2 and r["aprendeu"] for r in esc)
    assert len(esc) == 2
    # Nenhuma aprendeu: entra a última, marcada
    esc = reinicio.escolher(_reg(0, 8.0) + _reg(1, 8.0) + _reg(2, 7.9))
    assert {r["cfg"].get("tentativa") for r in esc} == {2} and not esc[0]["aprendeu"]
    assert reinicio.proxima_tentativa(next(iter(reinicio.agrupar_tentativas(_reg(0, 8.0) + _reg(1, 8.0) + _reg(2, 7.9)).values()))) is None
    # Primeira já aprendeu: nada a refazer
    assert reinicio.proxima_tentativa(next(iter(reinicio.agrupar_tentativas(_reg(0, 0.1)).values()))) is None
