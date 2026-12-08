"""Dados do Nível 2 com orçamento igual em bytes.

Fluxo:
    1. `baixar_amostra`: lê o corpus em streaming, intercalando os arquivos parquet, e grava
       validação (primeiros documentos) e treino (os seguintes) em JSONL. A ordem é a mesma para
       todos os modelos.
    2. `amostra_para_tokenizador`: os primeiros N bytes do treino, um documento por linha.
    3. `pretokenizar`: tokens contíguos em .bin (um EOS no fim de cada documento) e um índice
       com os totais acumulados de tokens e de bytes por documento.
    4. `FluxoOrcamento`: entrega lotes até o orçamento em bytes. O corte é feito na fronteira de
       documento pelo total de bytes, que não depende do tokenizador. Assim todos os tokenizadores
       veem exatamente os mesmos documentos, e só o número de tokens (e de passos) muda.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .tokenizadores import Tokenizador


def _fluxo_intercalado(nome: str, config: str | None, split: str):
    """Um documento de cada arquivo parquet por vez, em ordem fixa (round-robin).

    No GigaVerbo-v2 as fontes (fineweb-2, mc4, HPLT, CrawlPT...) se agrupam dentro de cada arquivo.
    Ler os arquivos em sequência enviesaria a mistura da amostra e daria ao treino uma fonte de cada
    vez. Intercalar mantém a ordem determinística e mistura as fontes desde o começo.
    """
    from datasets import interleave_datasets, load_dataset
    from huggingface_hub import HfFileSystem

    padrao = f"datasets/{nome}/{config + '/' if config else ''}{split}-*.parquet"
    arquivos = sorted(HfFileSystem().glob(padrao))
    if not arquivos:
        raise FileNotFoundError(f"Nenhum parquet em hf://{padrao}")
    fluxos = [load_dataset("parquet", data_files=[f"hf://{a}"], split="train", streaming=True) for a in arquivos]
    return interleave_datasets(fluxos, stopping_strategy="all_exhausted"), len(arquivos)


def baixar_amostra(nome: str, saida_dir: str | Path, bytes_val: int, bytes_treino: int,
                   config: str | None = None, split: str = "train", campo: str = "text",
                   intercalar: bool = True) -> dict:
    from datasets import load_dataset

    saida_dir = Path(saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)
    if intercalar:
        ds, n_arquivos = _fluxo_intercalado(nome, config, split)
    else:
        ds, n_arquivos = load_dataset(nome, config, split=split, streaming=True), None
    contagem = {"val": [0, 0], "treino": [0, 0]}  # [documentos, bytes]
    with open(saida_dir / "val.jsonl", "w", encoding="utf-8") as fv, \
         open(saida_dir / "treino.jsonl", "w", encoding="utf-8") as ft:
        for ex in ds:
            texto = ex[campo]
            if not texto or not texto.strip():
                continue
            nb = len(texto.encode("utf-8"))
            destino = "val" if contagem["val"][1] < bytes_val else "treino"
            if destino == "treino" and contagem["treino"][1] >= bytes_treino:
                break
            (fv if destino == "val" else ft).write(json.dumps({"text": texto}, ensure_ascii=False) + "\n")
            contagem[destino][0] += 1
            contagem[destino][1] += nb
    resumo = {"dataset": nome, "config": config, "split": split, "intercalado": intercalar,
              "arquivos_intercalados": n_arquivos,
              **{f"{k}_docs": v[0] for k, v in contagem.items()},
              **{f"{k}_bytes": v[1] for k, v in contagem.items()}}
    (saida_dir / "resumo.json").write_text(json.dumps(resumo, indent=2))
    return resumo


def amostra_para_tokenizador(treino_jsonl: str | Path, saida_txt: str | Path, n_bytes: int) -> int:
    """Os primeiros `n_bytes` do treino, um parágrafo por linha.

    O SentencePiece descarta linhas acima de `max_sentence_length` (4.192 bytes por padrão), então
    gravar um documento inteiro por linha jogaria fora a maior parte da amostra.
    """
    total = 0
    with open(treino_jsonl, encoding="utf-8") as fi, open(saida_txt, "w", encoding="utf-8") as fo:
        for linha in fi:
            for paragrafo in json.loads(linha)["text"].split("\n"):
                if paragrafo.strip():
                    fo.write(paragrafo + "\n")
                    total += len(paragrafo.encode("utf-8"))
            if total >= n_bytes:
                break
    return total


def pretokenizar(jsonl: str | Path, tokenizador: Tokenizador, prefixo: str | Path, lote: int = 1024) -> dict:
    prefixo = Path(prefixo)
    prefixo.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if tokenizador.vocab_size <= 65535 else np.uint32
    cum_tokens, cum_bytes = [], []
    n_tok = n_bytes = 0
    with open(jsonl, encoding="utf-8") as fi, open(prefixo.with_suffix(".bin"), "wb") as fo:
        bloco = []

        def descarregar():
            nonlocal n_tok, n_bytes
            for texto, ids in zip(bloco, tokenizador.encode_lote(bloco)):
                arr = np.asarray(list(ids) + [tokenizador.eos_id], dtype=dtype)
                fo.write(arr.tobytes())
                n_tok += arr.size
                n_bytes += len(texto.encode("utf-8"))
                cum_tokens.append(n_tok)
                cum_bytes.append(n_bytes)
            bloco.clear()

        for linha in fi:
            bloco.append(json.loads(linha)["text"])
            if len(bloco) >= lote:
                descarregar()
        if bloco:
            descarregar()
    np.savez(prefixo.with_suffix(".idx.npz"), cum_tokens=np.asarray(cum_tokens, np.int64),
             cum_bytes=np.asarray(cum_bytes, np.int64), dtype=np.dtype(dtype).str,
             vocab=tokenizador.vocab_size, tokenizador=tokenizador.caminho)
    return {"tokens": n_tok, "bytes": n_bytes, "documentos": len(cum_tokens)}


class FluxoOrcamento:
    """Lotes contíguos [lote, seq_len] em ordem fixa, até o orçamento em bytes."""

    def __init__(self, prefixo: str | Path, orcamento_bytes: int, seq_len: int, lote: int):
        prefixo = Path(prefixo)
        idx = np.load(prefixo.with_suffix(".idx.npz"))
        self.cum_tokens = idx["cum_tokens"]
        self.cum_bytes = idx["cum_bytes"]
        self.tokens = np.memmap(prefixo.with_suffix(".bin"), dtype=np.dtype(str(idx["dtype"])), mode="r")
        self.seq_len, self.lote = seq_len, lote
        self.n_docs = int(np.searchsorted(self.cum_bytes, orcamento_bytes, side="right"))
        if self.n_docs == 0:
            raise ValueError("Orçamento menor que o primeiro documento")
        if self.n_docs == len(self.cum_bytes) and self.cum_bytes[-1] < orcamento_bytes:
            raise ValueError(f"O corpus pré-tokenizado tem só {self.cum_bytes[-1]} bytes; "
                             f"o orçamento pede {orcamento_bytes}")
        self.bytes_usados = int(self.cum_bytes[self.n_docs - 1])
        self.tokens_usados = int(self.cum_tokens[self.n_docs - 1])
        self.tokens_por_passo = lote * seq_len
        self.passos = (self.tokens_usados - 1) // self.tokens_por_passo

    def lote_em(self, passo: int) -> tuple[np.ndarray, np.ndarray]:
        if passo >= self.passos:
            raise IndexError(passo)
        ini = passo * self.tokens_por_passo
        bloco = np.asarray(self.tokens[ini:ini + self.tokens_por_passo + 1], dtype=np.int64)
        x = bloco[:-1].reshape(self.lote, self.seq_len)
        y = bloco[1:].reshape(self.lote, self.seq_len)
        return x, y

    def bytes_vistos(self, passos_concluidos: int) -> float:
        """Bytes de texto equivalentes aos tokens consumidos (interpolado dentro do documento)."""
        t = passos_concluidos * self.tokens_por_passo
        return float(np.interp(t, np.r_[0, self.cum_tokens], np.r_[0, self.cum_bytes]))
