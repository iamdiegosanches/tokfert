r"""MQAR com palavras de k tokens e conteúdo fixo (Nível 1).

Cada palavra é um inteiro em [0, W). Na condição real, ela vira k tokens: os dígitos em base A,
com A^k = W. Com W = 4096 = 2^12, os valores k = 1, 2, 3, 4 e 6 dão A = 4096, 64, 16, 8 e 4.
Todos os códigos são usados, então nenhum token sozinho identifica a palavra, e cada palavra
carrega sempre log2(W) bits, qualquer que seja k.

Na condição de controle, a palavra ocupa 1 token (A = W), seguido de k - 1 distratores. Os
distratores vêm de um alfabeto separado e são sorteados de novo em cada posição. Um token
constante não serve, porque um modelo seletivo aprende a ignorá-lo. Assim o número de passos de
recorrência é igual ao da condição real, mas o modelo não precisa juntar tokens para formar a chave.

Layout de uma sequência (u = k tokens por palavra no fluxo, nas duas condições):

    [chave_1 valor_1] ... [chave_n valor_n] [chave_q1 valor_q1] ... [chave_qm valor_qm]
     \___________ pares (2·u·n) ________/   \________ consultas (2·u·m) _________/

As consultas repetem chaves já vistas (sem repetição) e pedem o valor. O alvo são os tokens do
valor nas consultas: os k tokens na condição real, ou só o token da palavra no controle.

Vocabulário: 0 = PAD, depois o alfabeto das chaves, o dos valores e o dos distratores, disjuntos.

O conteúdo (chaves, valores, ordem das consultas) é sorteado antes dos distratores. Com o mesmo
gerador e a mesma semente, ele sai igual para todos os k e para as duas condições.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

PAD = 0
IGNORAR = -100


def alfabeto_exato(W: int, k: int) -> int:
    """Menor alfabeto A com A^k = W. Exige que W seja uma potência k-ésima exata."""
    base = round(W ** (1.0 / k))
    for a in (base - 1, base, base + 1):
        if a > 1 and a**k == W:
            return a
    raise ValueError(
        f"W={W} não é potência exata de grau {k}. Use W = A^k para todos os k da grade "
        "(W = 4096 serve para k = 1, 2, 3, 4 e 6)."
    )


@dataclass(frozen=True)
class Tarefa:
    W: int = 4096
    k: int = 1
    controle: bool = False
    n_distratores: int = 64

    def __post_init__(self):
        if self.k < 1:
            raise ValueError("k precisa ser >= 1")
        alfabeto_exato(self.W, self.k_palavra)

    @property
    def k_palavra(self) -> int:
        """Tokens que carregam a palavra (k no real; 1 no controle)."""
        return 1 if self.controle else self.k

    @property
    def unidade(self) -> int:
        """Tokens que cada palavra ocupa no fluxo (k nas duas condições)."""
        return self.k

    @property
    def A(self) -> int:
        return alfabeto_exato(self.W, self.k_palavra)

    @property
    def inicio_chaves(self) -> int:
        return 1

    @property
    def inicio_valores(self) -> int:
        return 1 + self.A

    @property
    def inicio_distratores(self) -> int:
        return 1 + 2 * self.A

    @property
    def vocab(self) -> int:
        return 1 + 2 * self.A + self.n_distratores

    def comprimento(self, n_pares: int, n_consultas: int | None = None) -> int:
        nq = n_pares if n_consultas is None else n_consultas
        return 2 * self.unidade * (n_pares + nq)

    def codificar(self, palavras: torch.Tensor) -> torch.Tensor:
        """[...] -> [..., k_palavra]: dígitos em base A, do mais significativo ao menos."""
        kp, A = self.k_palavra, self.A
        potencias = A ** torch.arange(kp - 1, -1, -1, device=palavras.device)
        return (palavras.unsqueeze(-1) // potencias) % A

    def _no_fluxo(self, palavras: torch.Tensor, inicio: int, gen: torch.Generator | None) -> torch.Tensor:
        """[B, n] palavras -> [B, n, unidade] tokens."""
        tokens = self.codificar(palavras) + inicio
        if not self.controle or self.k == 1:
            return tokens
        B, n, _ = tokens.shape
        distratores = torch.randint(
            0, self.n_distratores, (B, n, self.k - 1), generator=gen, device=palavras.device
        ) + self.inicio_distratores
        return torch.cat([tokens, distratores], dim=-1)

    def lote(
        self,
        B: int,
        n_pares: int,
        n_consultas: int | None = None,
        gen: torch.Generator | None = None,
        device: str | torch.device = "cpu",
    ) -> dict:
        nq = n_pares if n_consultas is None else n_consultas
        if nq > n_pares:
            raise ValueError("n_consultas não pode passar de n_pares (cada par é consultado no máximo uma vez)")
        if n_pares > self.W:
            raise ValueError("n_pares não pode passar de W (chaves distintas)")

        # 1) Conteúdo, sempre na mesma ordem de sorteio
        chaves = torch.rand(B, self.W, generator=gen, device=device).argsort(dim=1)[:, :n_pares]
        valores = torch.randint(0, self.W, (B, n_pares), generator=gen, device=device)
        ordem = torch.rand(B, n_pares, generator=gen, device=device).argsort(dim=1)[:, :nq]

        # 2) Fluxo de tokens (os distratores das consultas são novos, para não servirem de pista)
        u = self.unidade
        pares = torch.stack(
            [self._no_fluxo(chaves, self.inicio_chaves, gen), self._no_fluxo(valores, self.inicio_valores, gen)],
            dim=2,
        ).reshape(B, 2 * u * n_pares)
        consultas = torch.stack(
            [
                self._no_fluxo(chaves.gather(1, ordem), self.inicio_chaves, gen),
                self._no_fluxo(valores.gather(1, ordem), self.inicio_valores, gen),
            ],
            dim=2,
        ).reshape(B, 2 * u * nq)
        seq = torch.cat([pares, consultas], dim=1)

        # 3) Alvos: tokens da palavra-valor dentro de cada consulta
        alvos = torch.full_like(seq, IGNORAR)
        id_consulta = torch.full_like(seq, -1)
        n_alvo = self.k_palavra
        inicio = 2 * u * n_pares
        pos = (
            inicio
            + 2 * u * torch.arange(nq, device=device)[:, None]
            + u
            + torch.arange(n_alvo, device=device)[None, :]
        ).reshape(-1)
        alvos[:, pos] = seq[:, pos]
        id_consulta[:, pos] = torch.arange(nq, device=device).repeat_interleave(n_alvo)

        # Distância em unidades de conteúdo: pares depois do consultado + consultas antes desta
        dist = (n_pares - 1 - ordem) + torch.arange(nq, device=device)[None, :]

        # Deslocamento para previsão do próximo token
        return {
            "input_ids": seq[:, :-1],
            "alvos": alvos[:, 1:],
            "id_consulta": id_consulta[:, 1:],
            "dist_unidades": dist,
            "n_consultas": nq,
        }


@torch.no_grad()
def acertos_por_consulta(pred: torch.Tensor, alvos: torch.Tensor, id_consulta: torch.Tensor, nq: int):
    """Acerto exato por consulta e acerto por token.

    pred, alvos e id_consulta têm forma [B, L]. Uma consulta só conta como certa se todos os seus
    tokens-alvo estiverem certos. Com teacher forcing e contexto com as respostas corretas, isso é
    igual ao acerto exato em decodificação gulosa: se a gulosa acerta tudo, cada prefixo coincide
    com o correto, e vice-versa.
    """
    mascara = alvos != IGNORAR
    erro = ((pred != alvos) & mascara).long()
    B = alvos.shape[0]
    erros_q = torch.zeros(B, nq, dtype=torch.long, device=alvos.device)
    erros_q.scatter_add_(1, id_consulta.clamp(min=0), erro)
    acertos_token = ((pred == alvos) & mascara).sum().item()
    total_token = mascara.sum().item()
    return erros_q == 0, acertos_token, total_token
