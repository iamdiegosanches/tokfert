"""Treino e avaliação de uma execução do Nível 1.

Uma execução é uma combinação de arquitetura, tamanho de estado, k, condição (real ou controle),
regime de comprimento de treino e semente. Os dados são gerados na GPU a cada passo.

Regimes de comprimento de treino:
    conteudo - mesmo número de pares para todo k (a sequência cresce com k)
    tokens   - mesmo comprimento em tokens que k = 1, com n_pares_treino / k pares

A avaliação usa sempre o mesmo número de pares (conteúdo fixo) para todo k.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..modelos import construir_modelo, contar_parametros, corpo_e_cabeca, estados_ocultos, tamanho_estado
from ..utils import commit_git, fixar_semente, id_execucao
from .reinicio import semente_inicializacao
from .tarefa import IGNORAR, Tarefa, acertos_por_consulta

# Bordas dos intervalos de distância, em unidades de conteúdo (pares)
BORDAS_DISTANCIA = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]

SEMENTE_AVALIACAO = 1_000_003


def n_pares_treino(cfg: dict) -> list[int]:
    """Números de pares usados no treino, já ajustados ao regime de comprimento.

    `n_pares_treino` pode ser um inteiro ou uma lista. Com uma lista, cada passo sorteia um valor
    (mistura no estilo do Zoology), o que ajuda o modelo a sair da chance nos casos fáceis.
    """
    valores = cfg["n_pares_treino"]
    valores = valores if isinstance(valores, list) else [valores]
    if cfg["regime"] == "conteudo":
        return list(valores)
    if cfg["regime"] == "tokens":
        return [max(1, round(v / cfg["k"])) for v in valores]
    raise ValueError(f"Regime desconhecido: {cfg['regime']}")


def _agenda(passo: int, total: int, aquecimento: int) -> float:
    if passo < aquecimento:
        return (passo + 1) / aquecimento
    prog = (passo - aquecimento) / max(1, total - aquecimento)
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))


def _passo_perda(corpo, cabeca, lote) -> torch.Tensor:
    h = estados_ocultos(corpo, lote["input_ids"])
    m = lote["alvos"] != IGNORAR
    logits = cabeca(h[m])
    return F.cross_entropy(logits.float(), lote["alvos"][m])


@torch.no_grad()
def avaliar(modelo, tarefa: Tarefa, n_pares: int, lotes: int, B: int, semente: int, device) -> dict:
    corpo, cabeca = corpo_e_cabeca(modelo)
    modelo.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(SEMENTE_AVALIACAO + semente)
    acertos, distancias = [], []
    tok_ok = tok_tot = 0
    for _ in range(lotes):
        lote = tarefa.lote(B, n_pares, gen=gen, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            h = estados_ocultos(corpo, lote["input_ids"])
            m = lote["alvos"] != IGNORAR
            pred = torch.full_like(lote["alvos"], -1)
            pred[m] = cabeca(h[m]).argmax(-1)
        certo, ok, tot = acertos_por_consulta(pred, lote["alvos"], lote["id_consulta"], lote["n_consultas"])
        acertos.append(certo.flatten().cpu().numpy())
        distancias.append(lote["dist_unidades"].flatten().cpu().numpy())
        tok_ok += ok
        tok_tot += tot
    modelo.train()
    acertos = np.concatenate(acertos)
    distancias = np.concatenate(distancias)
    faixas = []
    for lo, hi in zip(BORDAS_DISTANCIA[:-1], BORDAS_DISTANCIA[1:]):
        sel = (distancias >= lo) & (distancias < hi)
        if sel.any():
            faixas.append({"lo": lo, "hi": hi, "n": int(sel.sum()), "acertos": int(acertos[sel].sum())})
    return {
        "n_pares_eval": n_pares,
        "n_consultas": int(acertos.size),
        "acc_exata": float(acertos.mean()),
        "acc_token": tok_ok / max(1, tok_tot),
        "faixas_distancia": faixas,
    }


def executar(cfg: dict, device: str = "cuda") -> list[dict]:
    """Treina e avalia uma execução. Devolve um registro por n_pares_eval.

    Divergência (perda NaN ou infinita) gera um registro com status "falhou", que também é salvo.
    """
    t0 = time.time()
    # Só a inicialização dos pesos depende da tentativa (ver reinicio.py); dados e avaliação não
    fixar_semente(semente_inicializacao(cfg))
    tarefa = Tarefa(W=cfg["W"], k=cfg["k"], controle=cfg["controle"], n_distratores=cfg.get("n_distratores", 64))
    n_treino = n_pares_treino(cfg)
    max_len = max(tarefa.comprimento(n) for n in [*n_treino, *cfg["n_pares_eval"]])
    sorteio_n = random.Random(cfg["semente"])

    modelo = construir_modelo(
        cfg["arq"], tarefa.vocab, cfg["d_model"], cfg["n_camadas"], cfg.get("estado"),
        backend=cfg.get("backend", "fla"), max_len=max(2048, max_len),
    ).to(device)
    corpo, cabeca = corpo_e_cabeca(modelo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["lr"], betas=(0.9, 0.98),
                            weight_decay=cfg.get("weight_decay", 0.1))
    passos, aquec = cfg["passos"], cfg.get("aquecimento", max(1, cfg["passos"] // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda p: _agenda(p, passos, aquec))

    gen = torch.Generator(device=device)
    gen.manual_seed(cfg["semente"])
    base = {
        "id": id_execucao(cfg),
        "nivel": 1,
        "cfg": cfg,
        "n_pares_treino_efetivo": n_treino,
        "vocab": tarefa.vocab,
        "alfabeto": tarefa.A,
        "estado": tamanho_estado(cfg["arq"], cfg["d_model"], cfg["n_camadas"], cfg.get("estado")),
        "parametros": contar_parametros(modelo),
        "git": commit_git(),
    }

    historico = []
    perda_media = None
    for passo in range(passos):
        n = n_treino[0] if len(n_treino) == 1 else sorteio_n.choice(n_treino)
        lote = tarefa.lote(cfg["batch"], n, gen=gen, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            perda = _passo_perda(corpo, cabeca, lote)
        if not torch.isfinite(perda):
            return [{**base, "status": "falhou", "motivo": f"perda não finita no passo {passo}",
                     "tempo_s": time.time() - t0}]
        perda.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        v = perda.item()
        perda_media = v if perda_media is None else 0.98 * perda_media + 0.02 * v
        if (passo + 1) % cfg.get("log_cada", 500) == 0:
            historico.append({"passo": passo + 1, "perda": perda_media})

    registros = []
    for n in cfg["n_pares_eval"]:
        aval = avaliar(modelo, tarefa, n, cfg.get("lotes_eval", 16), cfg.get("batch_eval", cfg["batch"]),
                       cfg["semente"], device)
        registros.append({**base, **aval, "status": "ok", "perda_final": perda_media,
                          "historico": historico, "tempo_s": time.time() - t0})
    return registros
