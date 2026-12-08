"""Recuperação em português com comprimento em bytes (Nível 2).

As amostras são geradas uma vez, como texto, e salvas em JSONL. Todos os modelos e tokenizadores
recebem exatamente o mesmo texto; só a tokenização muda. Assim o comprimento é fixo em conteúdo
(bytes), não em tokens, ao contrário do RULER e do OneRULER originais.

Tarefa: agulhas no palheiro com várias chaves. O palheiro vem da validação do GigaVerbo-v2.
Cada agulha é "A senha do cofre <nome> é <número>." e a pergunta pede uma delas.

O RULER-PT do Tucano 2 e o OneRULER em português ainda não estão integrados: o formato das
tarefas e o harness deles precisam ser conferidos antes. A ideia é reaproveitar as tarefas com
comprimentos redefinidos em bytes, como feito aqui.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..modelos import corpo_e_cabeca, estados_ocultos
from .tokenizadores import Tokenizador

NOMES = [
    "Amarelo", "Azul", "Bronze", "Cedro", "Cobre", "Coral", "Esmeralda", "Ferro", "Granito", "Jade",
    "Jasmim", "Lótus", "Marfim", "Mármore", "Oliva", "Ônix", "Pérola", "Prata", "Quartzo", "Rubi",
    "Safira", "Topázio", "Turquesa", "Violeta", "Âmbar", "Ametista", "Basalto", "Carvalho", "Cristal",
    "Diamante", "Ébano", "Grafite", "Índigo", "Lilás", "Magnólia", "Netuno", "Orquídea", "Pinho",
]


def _cortar_bytes(texto: str, n_bytes: int) -> str:
    return texto.encode("utf-8")[:n_bytes].decode("utf-8", errors="ignore")


def gerar_amostras(textos_val: list[str], saida: str | Path, comprimentos_bytes=(1_000, 2_000, 4_000, 5_500),
                   profundidades=(0.1, 0.5, 0.9), n_agulhas: int = 4, n_por_celula: int = 50,
                   semente: int = 0) -> None:
    rng = np.random.default_rng(semente)
    palheiro = "\n\n".join(textos_val)
    if len(palheiro.encode("utf-8")) < max(comprimentos_bytes) * 2:
        raise ValueError("Validação pequena demais para o maior comprimento pedido")
    with open(saida, "w", encoding="utf-8") as f:
        for nb in comprimentos_bytes:
            for prof in profundidades:
                for _ in range(n_por_celula):
                    ini = int(rng.integers(0, len(palheiro) // 2))
                    fundo = _cortar_bytes(palheiro[ini:], nb)
                    nomes = rng.choice(NOMES, n_agulhas, replace=False).tolist()
                    senhas = [f"{int(rng.integers(100_000, 1_000_000))}" for _ in nomes]
                    alvo_i = int(rng.integers(0, n_agulhas))
                    # A agulha-alvo fica na profundidade pedida; as outras, em posições sorteadas
                    posicoes = rng.uniform(0, 1, n_agulhas)
                    posicoes[alvo_i] = prof
                    pedacos, ultimo = [], 0
                    for i in np.argsort(posicoes):
                        corte = int(posicoes[i] * len(fundo))
                        corte = fundo.rfind(" ", 0, corte) + 1 if " " in fundo[:corte] else corte
                        pedacos.append(fundo[ultimo:corte])
                        pedacos.append(f" A senha do cofre {nomes[i]} é {senhas[i]}. ")
                        ultimo = corte
                    pedacos.append(fundo[ultimo:])
                    contexto = "".join(pedacos)
                    pergunta = f"\n\nPergunta: qual é a senha do cofre {nomes[alvo_i]}?\n" \
                               f"Resposta: A senha do cofre {nomes[alvo_i]} é"
                    f.write(json.dumps({"bytes": nb, "profundidade": prof, "n_agulhas": n_agulhas,
                                        "prompt": contexto + pergunta, "resposta": f" {senhas[alvo_i]}"},
                                       ensure_ascii=False) + "\n")


@torch.no_grad()
def avaliar(modelo, tokenizador: Tokenizador, amostras: str | Path, device: str = "cuda") -> list[dict]:
    """Acerto exato da resposta (todos os seus tokens), com teacher forcing."""
    corpo, cabeca = corpo_e_cabeca(modelo)
    modelo.eval()
    resultados = []
    with open(amostras, encoding="utf-8") as f:
        for linha in f:
            a = json.loads(linha)
            p_ids = tokenizador.encode(a["prompt"])
            completo = tokenizador.encode(a["prompt"] + a["resposta"])
            # A resposta é tokenizada junto do prompt, como o modelo a veria. Se a junção mudar o
            # último token do prompt, o alvo começa no primeiro token que difere.
            comum = 0
            while comum < min(len(p_ids), len(completo)) and p_ids[comum] == completo[comum]:
                comum += 1
            p_ids = completo[:comum]
            alvo = completo[comum:]
            x = torch.tensor([completo[:-1]], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                h = estados_ocultos(corpo, x)[0, -len(alvo):]
                pred = cabeca(h).argmax(-1).tolist()
            resultados.append({"bytes": a["bytes"], "profundidade": a["profundidade"],
                               "tokens_contexto": len(p_ids), "tokens_resposta": len(alvo),
                               "acerto": int(pred == alvo)})
    modelo.train()
    return resultados
