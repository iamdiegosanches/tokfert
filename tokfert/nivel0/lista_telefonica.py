"""Lista telefônica com conteúdo fixo e valores de 1, 2 ou 3 tokens (Nível 0).

Mesmo princípio do Nível 1, mas com tokens reais do GPT-NeoX. Cada valor é um inteiro em [0, W).
Com k tokens, ele vira k palavras de um alfabeto de A = W^(1/k) palavras de um token só. Com
W = 4096: k = 1 usa 4096 palavras, k = 2 usa 64 e k = 3 usa 16. O conteúdo de cada valor (12 bits)
não muda com k.

As chaves são palavras de um token de um conjunto separado e não mudam entre as condições.
As sequências são montadas direto como ids, o que garante entrada idêntica para Mamba e Pythia
(mesmo tokenizador).

Formato (texto equivalente):
    <cabeçalho>
     chave: palavra palavra\n
     ...
     chave_consultada: <alvo: k tokens>
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

CABECALHOS = {
    "en": "The following is a phone book. Each line has a name and its code.\n",
    "pt": "A seguir, uma lista telefônica. Cada linha tem um nome e o seu código.\n",
}

_PALAVRA = re.compile(r"^[a-z]{3,10}$")


def palavras_de_um_token(tokenizador, n: int, pular: int = 0) -> list[tuple[int, str]]:
    """Primeiras palavras minúsculas que viram exatamente um token com espaço antes.

    Os ids baixos do BPE do GPT-NeoX costumam ser os mais frequentes, então a ordem por id dá
    palavras comuns primeiro.
    """
    achadas = []
    for tid in range(tokenizador.vocab_size):
        txt = tokenizador.decode([tid])
        if not txt.startswith(" ") or not _PALAVRA.match(txt[1:]):
            continue
        if tokenizador.encode(txt, add_special_tokens=False) != [tid]:
            continue
        achadas.append((tid, txt[1:]))
        if len(achadas) >= n + pular:
            break
    if len(achadas) < n + pular:
        raise ValueError(f"Só encontrei {len(achadas)} palavras de um token; precisava de {n + pular}")
    return achadas[pular:pular + n]


@dataclass
class Alfabetos:
    valores: list[int]   # ids das W palavras de valor, da mais frequente para a menos
    chaves: list[int]    # ids das palavras-chave, disjuntas das de valor
    W: int

    def alfabeto(self, k: int) -> list[int]:
        A = round(self.W ** (1 / k))
        if A**k != self.W:
            raise ValueError(f"W={self.W} não é potência exata de grau {k}")
        return self.valores[:A]

    def codificar(self, valor: int, k: int) -> list[int]:
        alf = self.alfabeto(k)
        A = len(alf)
        digitos = [(valor // A ** (k - 1 - i)) % A for i in range(k)]
        return [alf[d] for d in digitos]


def montar_alfabetos(tokenizador, W: int = 4096, n_chaves: int = 512) -> Alfabetos:
    palavras = palavras_de_um_token(tokenizador, W + n_chaves)
    ids = [t for t, _ in palavras]
    return Alfabetos(valores=ids[:W], chaves=ids[W:], W=W)


def sortear_conteudo(n_amostras: int, n_pares: int, alf: Alfabetos, semente: int) -> list[dict]:
    """Conteúdo de cada amostra, independente de k: chaves, valores e qual par é consultado."""
    rng = np.random.default_rng(semente)
    amostras = []
    for _ in range(n_amostras):
        chaves = rng.choice(len(alf.chaves), n_pares, replace=False)
        valores = rng.integers(0, alf.W, n_pares)
        consulta = int(rng.integers(0, n_pares))
        amostras.append({"chaves": chaves.tolist(), "valores": valores.tolist(), "consulta": consulta})
    return amostras


def montar_ids(amostra: dict, k: int, alf: Alfabetos, tokenizador, idioma: str = "en"):
    """Devolve (input_ids, alvo): input_ids já inclui o alvo menos o último token (teacher forcing)."""
    cab = tokenizador.encode(CABECALHOS[idioma], add_special_tokens=False)
    dois_pontos = tokenizador.encode(":", add_special_tokens=False)
    quebra = tokenizador.encode("\n", add_special_tokens=False)
    ids = list(cab)
    for c, v in zip(amostra["chaves"], amostra["valores"]):
        ids += [alf.chaves[c]] + dois_pontos + alf.codificar(v, k) + quebra
    q = amostra["consulta"]
    ids += [alf.chaves[amostra["chaves"][q]]] + dois_pontos
    alvo = alf.codificar(amostra["valores"][q], k)
    return ids + alvo[:-1], alvo
