"""Pré-treino do Nível 2 com orçamento igual em bytes.

O número de passos sai do orçamento: tokenizadores mais finos geram mais tokens para os mesmos
bytes e, portanto, mais passos. A taxa de aprendizado segue cosseno sobre os passos de cada modelo.

Checkpoints salvos a cada `salvar_cada` passos permitem retomar do último.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..modelos import construir_modelo, contar_parametros, corpo_e_cabeca, estados_ocultos
from ..utils import anexar_jsonl, commit_git, fixar_semente, id_execucao
from .dados import FluxoOrcamento


def _agenda(passo, total, aquec, lr_min_frac=0.1):
    if passo < aquec:
        return (passo + 1) / aquec
    prog = min(1.0, (passo - aquec) / max(1, total - aquec))
    return lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * prog))


def perda_lm(corpo, cabeca, x, y, pedaco: int = 16384) -> torch.Tensor:
    """Entropia cruzada média, com a cabeça aplicada a `pedaco` posições por vez.

    Evita guardar em fp32 os logits de todas as posições do lote ao mesmo tempo.
    """
    h = estados_ocultos(corpo, x)
    h = h.reshape(-1, h.shape[-1])
    y = y.reshape(-1)
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], pedaco):
        total = total + F.cross_entropy(cabeca(h[i:i + pedaco]).float(), y[i:i + pedaco], reduction="sum")
    return total / y.numel()


@torch.no_grad()
def bpb_validacao(modelo, prefixo_val: str | Path, seq_len: int, device: str) -> dict:
    """Bits por byte na validação inteira: soma de NLL (nats) / (ln 2 · bytes).

    Janelas sem sobreposição; todo token, menos o primeiro, é previsto. BPB não é neutro em relação
    ao tokenizador (Schaeffer e Koyejo, 2026) e fica só como sinal secundário.
    """
    corpo, cabeca = corpo_e_cabeca(modelo)
    prefixo_val = Path(prefixo_val)
    idx = np.load(prefixo_val.with_suffix(".idx.npz"))
    toks = np.memmap(prefixo_val.with_suffix(".bin"), dtype=np.dtype(str(idx["dtype"])), mode="r")
    n_bytes = int(idx["cum_bytes"][-1])
    modelo.eval()
    nll = 0.0
    n_prev = 0
    for ini in range(0, len(toks) - 1, seq_len):
        fim = min(ini + seq_len, len(toks) - 1)
        x = torch.as_tensor(np.asarray(toks[ini:fim], dtype=np.int64), device=device)[None]
        y = torch.as_tensor(np.asarray(toks[ini + 1:fim + 1], dtype=np.int64), device=device)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            nll += perda_lm(corpo, cabeca, x, y).item() * y.numel()
        n_prev += y.numel()
    modelo.train()
    return {"bpb": nll / (math.log(2) * n_bytes), "nll_por_token": nll / max(1, n_prev), "bytes_val": n_bytes}


def treinar(cfg: dict, device: str = "cuda") -> None:
    saida = Path(cfg["saida_dir"]) / f"{cfg['nome']}_s{cfg['semente']}"
    saida.mkdir(parents=True, exist_ok=True)
    log = saida / "log.jsonl"
    fixar_semente(cfg["semente"])

    fluxo = FluxoOrcamento(cfg["dados_treino"], cfg["orcamento_bytes"], cfg["seq_len"], cfg["lote"])
    vocab = int(np.load(Path(cfg["dados_treino"]).with_suffix(".idx.npz"))["vocab"])
    modelo = construir_modelo(cfg["arq"], vocab, cfg["d_model"], cfg["n_camadas"], cfg.get("estado"),
                              backend=cfg.get("backend", "fla"), max_len=cfg["seq_len"]).to(device)
    corpo, cabeca = corpo_e_cabeca(modelo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=cfg["lr"], betas=(0.9, 0.95),
                            weight_decay=cfg.get("weight_decay", 0.1), fused=device.startswith("cuda"))
    acum = cfg.get("acumulacao", 1)
    passos = fluxo.passos // acum
    aquec = cfg.get("aquecimento", 2000)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda p: _agenda(p, passos, aquec))

    inicio = 0
    ckpt = saida / "ultimo.pt"
    if ckpt.exists():
        estado = torch.load(ckpt, map_location=device)
        modelo.load_state_dict(estado["modelo"])
        opt.load_state_dict(estado["opt"])
        sched.load_state_dict(estado["sched"])
        inicio = estado["passo"]
        print(f"Retomando do passo {inicio}")
    else:
        anexar_jsonl(log, {"evento": "inicio", "id": id_execucao(cfg), "cfg": cfg, "git": commit_git(),
                           "parametros": contar_parametros(modelo), "passos": passos,
                           "tokens_usados": fluxo.tokens_usados, "bytes_usados": fluxo.bytes_usados,
                           "documentos": fluxo.n_docs})

    t0 = time.time()
    modelo.train()
    for passo in range(inicio, passos):
        perda_total = 0.0
        for m in range(acum):
            x, y = fluxo.lote_em(passo * acum + m)
            x = torch.as_tensor(x, device=device)
            y = torch.as_tensor(y, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                perda = perda_lm(corpo, cabeca, x, y) / acum
            perda.backward()
            perda_total += perda.item()
        if not math.isfinite(perda_total):
            anexar_jsonl(log, {"evento": "falhou", "passo": passo, "motivo": "perda não finita"})
            raise RuntimeError(f"Perda não finita no passo {passo}")
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        feito = passo + 1
        if feito % cfg.get("log_cada", 50) == 0:
            anexar_jsonl(log, {"evento": "passo", "passo": feito, "perda": perda_total,
                               "lr": sched.get_last_lr()[0], "tokens_vistos": feito * acum * fluxo.tokens_por_passo,
                               "bytes_vistos": fluxo.bytes_vistos(feito * acum), "tempo_s": time.time() - t0})
        if feito % cfg.get("validar_cada", 2000) == 0 or feito == passos:
            anexar_jsonl(log, {"evento": "validacao", "passo": feito,
                               **bpb_validacao(modelo, cfg["dados_val"], cfg["seq_len"], device)})
        if feito % cfg.get("salvar_cada", 1000) == 0 or feito == passos:
            torch.save({"modelo": modelo.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "passo": feito}, ckpt)
    torch.save(modelo.state_dict(), saida / "final.pt")
    anexar_jsonl(log, {"evento": "fim", "passos": passos, "bytes_vistos": fluxo.bytes_vistos(passos * acum),
                       "tempo_s": time.time() - t0})
