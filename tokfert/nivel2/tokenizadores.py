"""Tokenizadores do Nível 2 e medida de fertilidade.

Três SentencePiece (BPE, com byte fallback) treinados na mesma amostra em português, com
vocabulários de cerca de 4K, 16K e 64K. Só o tamanho do vocabulário muda: o algoritmo, a amostra
e as opções ficam iguais. O GPT-NeoX entra como caso realista, centrado em inglês.

64K aqui é 64.000, para os ids caberem em uint16.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ID_PAD, ID_UNK, ID_BOS, ID_EOS = 0, 1, 2, 3


class Tokenizador:
    """Interface mínima comum a SentencePiece e Hugging Face."""

    def __init__(self, caminho: str):
        self.caminho = caminho
        if caminho.endswith(".model"):
            import sentencepiece as spm

            self._sp = spm.SentencePieceProcessor(model_file=caminho)
            self._hf = None
            self.vocab_size = self._sp.get_piece_size()
            self.eos_id = self._sp.eos_id()
        else:
            from transformers import AutoTokenizer

            self._sp = None
            self._hf = AutoTokenizer.from_pretrained(caminho)
            self.vocab_size = len(self._hf)
            self.eos_id = self._hf.eos_token_id

    def encode(self, texto: str) -> list[int]:
        if self._sp is not None:
            return self._sp.encode(texto)
        return self._hf.encode(texto, add_special_tokens=False)

    def encode_lote(self, textos: list[str]) -> list[list[int]]:
        if self._sp is not None:
            return self._sp.encode(textos)
        return self._hf(textos, add_special_tokens=False)["input_ids"]

    @property
    def nome(self) -> str:
        return Path(self.caminho).stem


def treinar_sentencepiece(amostra_txt: str | Path, saida_dir: str | Path, vocabularios=(4000, 16000, 64000),
                          max_sentencas: int = 10_000_000, threads: int = 8) -> list[Path]:
    import sentencepiece as spm

    saida_dir = Path(saida_dir)
    saida_dir.mkdir(parents=True, exist_ok=True)
    modelos = []
    for v in vocabularios:
        prefixo = saida_dir / f"sp_bpe_{v // 1000}k"
        spm.SentencePieceTrainer.train(
            input=str(amostra_txt),
            model_prefix=str(prefixo),
            vocab_size=v,
            model_type="bpe",
            byte_fallback=True,
            character_coverage=0.9999,
            normalization_rule_name="identity",
            split_digits=True,
            allow_whitespace_only_pieces=True,
            remove_extra_whitespaces=False,
            input_sentence_size=max_sentencas,
            max_sentence_length=16384,
            shuffle_input_sentence=True,
            seed_sentencepiece_size=1_000_000,
            num_threads=threads,
            pad_id=ID_PAD, unk_id=ID_UNK, bos_id=ID_BOS, eos_id=ID_EOS,
            train_extremely_large_corpus=False,
        )
        modelos.append(prefixo.with_suffix(".model"))
    return modelos


def fertilidade(tokenizador: Tokenizador, textos: list[str]) -> dict:
    """Tokens por palavra (separação por espaço) e bytes por token num conjunto de textos."""
    n_tok = sum(len(ids) for ids in tokenizador.encode_lote(textos))
    n_pal = sum(len(re.findall(r"\S+", t)) for t in textos)
    n_bytes = sum(len(t.encode("utf-8")) for t in textos)
    return {"tokenizador": tokenizador.nome, "vocab": tokenizador.vocab_size, "tokens": n_tok,
            "palavras": n_pal, "bytes": n_bytes, "fertilidade": n_tok / max(1, n_pal),
            "bytes_por_token": n_bytes / max(1, n_tok)}


def ler_textos(jsonl: str | Path, limite: int | None = None) -> list[str]:
    textos = []
    with open(jsonl, encoding="utf-8") as f:
        for i, linha in enumerate(f):
            if limite is not None and i >= limite:
                break
            textos.append(json.loads(linha)["text"])
    return textos
