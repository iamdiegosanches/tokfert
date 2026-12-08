"""Avaliação do Nível 0: Mamba contra Pythia (mesmo tokenizador, mesmos dados, 300B tokens do Pile).

O trio de 1B da HazyResearch (atenção, Mamba e Based) depende do código do repositório `based`
e ainda não está integrado; veja `carregar_trio_hazy`.

Acerto exato com teacher forcing: certo só se os k tokens do valor tiverem o maior logit. Isso
equivale à decodificação gulosa (ver nivel1/tarefa.py).
"""
from __future__ import annotations

import gc
import time

import numpy as np
import torch

from ..utils import anexar_jsonl, commit_git, ler_jsonl
from .lista_telefonica import montar_alfabetos, montar_ids, sortear_conteudo

PARES = {
    "130m": ("state-spaces/mamba-130m-hf", "EleutherAI/pythia-160m"),
    "370m": ("state-spaces/mamba-370m-hf", "EleutherAI/pythia-410m"),
    "790m": ("state-spaces/mamba-790m-hf", "EleutherAI/pythia-1b"),
    "1.4b": ("state-spaces/mamba-1.4b-hf", "EleutherAI/pythia-1.4b"),
    "2.8b": ("state-spaces/mamba-2.8b-hf", "EleutherAI/pythia-2.8b"),
}
TOKENIZADOR = "EleutherAI/pythia-160m"


def carregar_trio_hazy(nome: str):
    raise NotImplementedError(
        "Os modelos hazyresearch/{attn,mamba,based}-1b precisam do pacote do repositório "
        "HazyResearch/based. Instale-o e adapte esta função para devolver (modelo, tokenizador)."
    )


def carregar(nome: str, dtype=torch.float32, device="cuda"):
    from transformers import AutoModelForCausalLM

    # fp32 nas duas famílias. O Pythia quebra em meia precisão: em fp16 gera NaN, e em bf16 o
    # Pythia-160M caiu de 60% para 0% de acerto em k = 1 (teste na CPU, 20 amostras, 24/11/2026).
    modelo = AutoModelForCausalLM.from_pretrained(nome, dtype=dtype).to(device).eval()
    return modelo


@torch.no_grad()
def avaliar_modelo(modelo, amostras_ids: list[tuple[list[int], list[int]]], lote: int, device="cuda") -> np.ndarray:
    """Acerto (0/1) por amostra. Todas as amostras de uma condição têm o mesmo comprimento."""
    acertos = []
    for i in range(0, len(amostras_ids), lote):
        bloco = amostras_ids[i:i + lote]
        x = torch.tensor([ids for ids, _ in bloco], device=device)
        alvo = torch.tensor([a for _, a in bloco], device=device)
        k = alvo.shape[1]
        logits = modelo(input_ids=x).logits[:, -k:, :]
        pred = logits.argmax(-1)
        acertos.append((pred == alvo).all(dim=1).cpu().numpy())
    return np.concatenate(acertos).astype(np.int8)


def rodar(saida: str, tamanhos: list[str], ks=(1, 2, 3), n_pares=(8, 16, 32, 64), n_amostras: int = 200,
          W: int = 4096, idioma: str = "en", semente: int = 0, lote: int = 8, device: str = "cuda",
          dtype=torch.float32) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZADOR)
    alf = montar_alfabetos(tok, W=W)
    conteudo = {n: sortear_conteudo(n_amostras, n, alf, semente + n) for n in n_pares}
    entradas = {(n, k): [montar_ids(a, k, alf, tok, idioma) for a in conteudo[n]] for n in n_pares for k in ks}

    feitos = {(r["modelo"], r["n_pares"], r["k"], r["idioma"], r["semente"]) for r in ler_jsonl(saida)}
    for tamanho in tamanhos:
        for familia, nome in zip(("mamba", "pythia"), PARES[tamanho]):
            pendentes = {c: ids for c, ids in entradas.items() if (nome, *c, idioma, semente) not in feitos}
            if not pendentes:
                print(f"{nome}: já feito")
                continue
            t0 = time.time()
            modelo = carregar(nome, dtype=dtype, device=device)
            for (n, k), ids in pendentes.items():
                acertos = avaliar_modelo(modelo, ids, lote, device)
                anexar_jsonl(saida, {
                    "nivel": 0, "modelo": nome, "familia": familia, "tamanho": tamanho, "idioma": idioma,
                    "n_pares": n, "k": k, "W": W, "semente": semente, "dtype": str(dtype), "acc_exata": float(acertos.mean()),
                    "acertos": acertos.tolist(), "comprimento": len(ids[0][0]), "git": commit_git(),
                })
                print(f"{nome} n={n} k={k}: {acertos.mean():.3f}", flush=True)
            del modelo
            gc.collect()
            torch.cuda.empty_cache()
            print(f"{nome}: {time.time() - t0:.0f}s")
