"""Construção dos modelos comparados (Níveis 1 e 2).

Todas as arquiteturas usam a flash-linear-attention (fla) por padrão, para que camadas de
embedding, normalização e MLP sejam as mesmas. O Mamba-2 pode usar o mamba-ssm como alternativa.

Arquiteturas:
    atencao  - transformer estilo Llama (RoPE, SwiGLU), da fla
    mamba2   - Mamba-2
    gdn      - Gated DeltaNet
    hibrido  - Gated DeltaNet com uma camada de atenção a cada quatro (3:1)
    mamba3   - Mamba-3 da fla (SISO por padrão; MIMO com `is_mimo: true` no estado)

Os nomes dos parâmetros das configs da fla mudam entre versões, e um nome errado é aceito em
silêncio (vira um atributo solto). Por isso `_conferir` verifica os valores que importam depois de
montar a config. Rode o smoke test após instalar ou atualizar a fla.
"""
from __future__ import annotations

import torch
from torch import nn

from . import _compat  # noqa: F401  (antes de qualquer import da fla)

ARQUITETURAS = ("atencao", "mamba2", "gdn", "hibrido", "mamba3")


def _conferir(cfg, esperado: dict) -> None:
    for nome, valor in esperado.items():
        atual = getattr(cfg, nome, "<ausente>")
        if atual != valor:
            raise ValueError(
                f"{type(cfg).__name__}.{nome} = {atual!r}, esperado {valor!r}. "
                "A versão instalada da fla deve usar outro nome para esse parâmetro."
            )


def camadas_atencao_hibrido(n_camadas: int, periodo: int = 4) -> list[int]:
    """Índices das camadas de atenção num híbrido 3:1 (a última de cada bloco de quatro)."""
    camadas = [i for i in range(n_camadas) if (i + 1) % periodo == 0]
    if not camadas:
        raise ValueError(f"Um híbrido com período {periodo} precisa de pelo menos {periodo} camadas")
    return camadas


def construir_modelo(
    arq: str,
    vocab: int,
    d_model: int,
    n_camadas: int,
    estado: dict | None = None,
    backend: str = "fla",
    max_len: int = 8192,
) -> nn.Module:
    estado = dict(estado or {})
    if arq not in ARQUITETURAS:
        raise ValueError(f"Arquitetura desconhecida: {arq}")
    # O Mamba-2 da fla 0.6 não propaga informação pelo estado: em bf16, a influência de um token
    # além da janela da convolução é exatamente zero (teste em scripts/verificar.py, 25/11/2026).
    # Por isso o Mamba-2 usa o mamba_ssm, a menos que backend="fla_mamba2" seja pedido.
    if arq == "mamba2" and backend != "fla_mamba2":
        return _mamba2_mamba_ssm(vocab, d_model, n_camadas, estado)

    if arq == "atencao" and backend == "hf_llama":
        from transformers import LlamaConfig, LlamaForCausalLM

        n_cabecas = estado.get("num_heads", max(1, d_model // 64))
        cfg = LlamaConfig(hidden_size=d_model, num_hidden_layers=n_camadas, num_attention_heads=n_cabecas,
                          num_key_value_heads=n_cabecas, intermediate_size=4 * d_model, vocab_size=vocab,
                          max_position_embeddings=max_len, tie_word_embeddings=False, attn_implementation="sdpa")
        return LlamaForCausalLM(cfg)

    if arq == "atencao":
        from fla.models import TransformerConfig, TransformerForCausalLM

        n_cabecas = estado.get("num_heads", max(1, d_model // 64))
        cfg = TransformerConfig(
            hidden_size=d_model,
            num_hidden_layers=n_camadas,
            num_heads=n_cabecas,
            num_kv_heads=n_cabecas,
            qk_norm=estado.get("qk_norm", False),
            vocab_size=vocab,
            max_position_embeddings=max_len,
            tie_word_embeddings=False,
        )
        _conferir(cfg, {"hidden_size": d_model, "num_hidden_layers": n_camadas, "num_heads": n_cabecas,
                        "qk_norm": estado.get("qk_norm", False)})
        return TransformerForCausalLM(cfg)

    if arq in ("mamba2", "mamba3"):
        from fla.models import Mamba2Config, Mamba2ForCausalLM, Mamba3Config, Mamba3ForCausalLM

        expand = estado.get("expand", 2)
        head_dim = estado.get("head_dim", 32)
        if (expand * d_model) % head_dim:
            raise ValueError("expand · d_model precisa ser múltiplo de head_dim")
        comum = dict(hidden_size=d_model, num_hidden_layers=n_camadas, state_size=estado["state_size"],
                     expand=expand, head_dim=head_dim, n_groups=1, vocab_size=vocab, tie_word_embeddings=False)
        if arq == "mamba2":
            cfg, classe = Mamba2Config(**comum), Mamba2ForCausalLM
        else:
            extra = {"is_mimo": estado.get("is_mimo", False), "mimo_rank": estado.get("mimo_rank", 4)}
            cfg, classe = Mamba3Config(**comum, **extra), Mamba3ForCausalLM
        # A fla deriva num_heads = expand · hidden_size / head_dim
        _conferir(cfg, {"hidden_size": d_model, "state_size": estado["state_size"], "head_dim": head_dim,
                        "num_heads": expand * d_model // head_dim})
        return classe(cfg)

    # gdn e hibrido
    from fla.models import GatedDeltaNetConfig, GatedDeltaNetForCausalLM

    attn = None
    if arq == "hibrido":
        n_cab_attn = estado.get("attn_num_heads", max(1, d_model // 64))
        attn = {
            "layers": camadas_atencao_hibrido(n_camadas),
            "num_heads": n_cab_attn,
            "num_kv_heads": n_cab_attn,
            "qkv_bias": False,
            "window_size": None,
            "rope_theta": 10000.0,
        }
    cfg = GatedDeltaNetConfig(
        hidden_size=d_model,
        num_hidden_layers=n_camadas,
        num_heads=estado["num_heads"],
        head_dim=estado["head_dim"],
        expand_v=estado.get("expand_v", 1),
        attn=attn,
        vocab_size=vocab,
        max_position_embeddings=max_len,
        tie_word_embeddings=False,
    )
    _conferir(cfg, {"hidden_size": d_model, "num_heads": estado["num_heads"], "head_dim": estado["head_dim"],
                    "attn": attn})
    return GatedDeltaNetForCausalLM(cfg)


def _mamba2_mamba_ssm(vocab: int, d_model: int, n_camadas: int, estado: dict) -> nn.Module:
    from mamba_ssm.models.config_mamba import MambaConfig
    from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

    cfg = MambaConfig(
        d_model=d_model,
        n_layer=n_camadas,
        d_intermediate=0,
        vocab_size=vocab,
        ssm_cfg={
            "layer": "Mamba2",
            "d_state": estado["state_size"],
            "headdim": estado.get("head_dim", 32),
            "expand": estado.get("expand", 2),
        },
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        pad_vocab_size_multiple=8,
        tie_embeddings=False,
    )
    return MambaLMHeadModel(cfg)


def tamanho_estado(arq: str, d_model: int, n_camadas: int, estado: dict | None) -> dict:
    """Tamanho do estado recorrente em números (floats) por camada e no total.

    Atenção não tem estado fixo (o cache cresce com o contexto), então devolve None.
    """
    estado = estado or {}
    if arq == "atencao":
        return {"por_camada": None, "total": None, "camadas_recorrentes": 0}
    if arq in ("mamba2", "mamba3"):
        # cabeças · head_dim · state_size = expand · d_model · state_size
        # No Mamba-3 a conta é a mesma do Mamba-2; conferir com o artigo, sobretudo no modo MIMO.
        por_camada = estado.get("expand", 2) * d_model * estado["state_size"]
        n_rec = n_camadas
    elif arq in ("gdn", "hibrido"):
        h, dk = estado["num_heads"], estado["head_dim"]
        por_camada = h * dk * dk * estado.get("expand_v", 1)
        n_rec = n_camadas - (len(camadas_atencao_hibrido(n_camadas)) if arq == "hibrido" else 0)
    else:
        raise ValueError(arq)
    return {"por_camada": por_camada, "total": por_camada * n_rec, "camadas_recorrentes": n_rec}


def corpo_e_cabeca(modelo: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Separa o corpo (sem a projeção de saída) e a cabeça de linguagem.

    Assim os logits são calculados só nas posições de alvo, o que evita um tensor
    [lote, comprimento, vocabulário] inteiro na memória.
    """
    corpo = getattr(modelo, "model", None) or getattr(modelo, "backbone", None)
    if corpo is None or not hasattr(modelo, "lm_head"):
        raise TypeError(f"Não sei separar corpo e cabeça de {type(modelo).__name__}")
    return corpo, modelo.lm_head


def estados_ocultos(corpo: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    saida = corpo(input_ids)
    if torch.is_tensor(saida):
        return saida
    if hasattr(saida, "last_hidden_state"):
        return saida.last_hidden_state
    return saida[0]


def contar_parametros(modelo: nn.Module) -> dict:
    total = sum(p.numel() for p in modelo.parameters())
    emb = 0
    if hasattr(modelo, "get_input_embeddings") and modelo.get_input_embeddings() is not None:
        emb += modelo.get_input_embeddings().weight.numel()
    elif hasattr(modelo, "backbone") and hasattr(modelo.backbone, "embedding"):
        emb += modelo.backbone.embedding.weight.numel()
    cabeca = getattr(modelo, "lm_head", None)
    if cabeca is not None:
        emb_w = modelo.get_input_embeddings().weight if hasattr(modelo, "get_input_embeddings") else None
        if emb_w is None or cabeca.weight.data_ptr() != emb_w.data_ptr():
            emb += cabeca.weight.numel()
    return {"total": total, "embedding_e_saida": emb, "fora_do_embedding": total - emb}
