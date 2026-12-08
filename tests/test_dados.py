import json

import numpy as np

from tokfert.nivel2.dados import FluxoOrcamento, pretokenizar


class TokFalso:
    """Tokenizador de brinquedo: `por_token` bytes por token, EOS = 0."""

    def __init__(self, por_token):
        self.por_token = por_token
        self.vocab_size = 1000
        self.eos_id = 0
        self.caminho = f"falso_{por_token}"

    def encode_lote(self, textos):
        return [[1 + (i % 900) for i in range(max(1, len(t.encode()) // self.por_token))] for t in textos]


def test_orcamento_em_bytes_mesmos_documentos(tmp_path):
    docs = tmp_path / "docs.jsonl"
    with docs.open("w") as f:
        for i in range(200):
            f.write(json.dumps({"text": "palavra " * (10 + i % 7)}) + "\n")
    fluxos = []
    for por_token in (2, 5):
        prefixo = tmp_path / f"t{por_token}"
        pretokenizar(docs, TokFalso(por_token), prefixo, lote=32)
        fluxos.append(FluxoOrcamento(prefixo, orcamento_bytes=5000, seq_len=16, lote=2))
    fino, grosso = fluxos
    assert fino.n_docs == grosso.n_docs and fino.bytes_usados == grosso.bytes_usados <= 5000
    assert fino.tokens_usados > grosso.tokens_usados and fino.passos > grosso.passos
    x, y = fino.lote_em(0)
    assert x.shape == (2, 16) and np.array_equal(x[0, 1:], y[0, :-1])
    vistos = [fino.bytes_vistos(p) for p in range(fino.passos + 1)]
    assert all(a <= b for a, b in zip(vistos, vistos[1:])) and vistos[-1] <= fino.bytes_usados
