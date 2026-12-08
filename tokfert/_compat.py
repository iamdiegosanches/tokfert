"""Compatibilidade com pacotes de kernels que não têm build pronto para RTX 5070 Ti + torch 2.11.

Precisa ser importado antes de qualquer `import fla` (o `tokfert.modelos` faz isso).

1. `selective_scan_cuda`: `mamba_ssm/__init__.py` importa sem proteção essa extensão CUDA do
   Mamba-1, que não usamos. O mamba-ssm é instalado com MAMBA_SKIP_CUDA_BUILD=TRUE, então ela não
   existe. Um módulo vazio basta: a fla usa só os kernels Triton do mamba-ssm (Mamba-2 e Mamba-3).

2. `flash_attn`: a camada de atenção da fla exige `flash_attn_func`, e o flash-attn não tem wheel
   para torch 2.11 nem compila com o nvcc 12.0 do sistema. Esta versão usa o
   `scaled_dot_product_attention` do PyTorch, que tem kernels próprios para sm_120. Cobre só o
   caso usado aqui: atenção causal completa, sem padding, sem janela e sem cache (q e k com o
   mesmo comprimento). Os outros casos levantam erro em vez de dar resultado errado.

Se o pacote real estiver instalado, nada é substituído.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types


def _instalado(nome: str) -> bool:
    if nome in sys.modules:
        return True
    try:
        return importlib.util.find_spec(nome) is not None
    except (ImportError, ValueError):
        return False


def _registrar(nome: str, modulo: types.ModuleType) -> None:
    modulo.__spec__ = importlib.machinery.ModuleSpec(nome, loader=None)
    modulo.__file__ = __file__
    modulo.SUBSTITUTO_TOKFERT = True
    sys.modules[nome] = modulo


def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, window_size=(-1, -1), **kwargs):
    import torch.nn.functional as F

    if tuple(window_size) != (-1, -1):
        raise NotImplementedError("flash_attn substituto: atenção com janela não implementada")
    if q.shape[1] != k.shape[1]:
        raise NotImplementedError("flash_attn substituto: q e k com comprimentos diferentes (cache) não implementado")
    if dropout_p:
        raise NotImplementedError("flash_attn substituto: dropout não implementado")
    # flash-attn usa [B, T, H, D]; o SDPA usa [B, H, T, D]
    o = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        is_causal=causal, scale=softmax_scale, enable_gqa=k.shape[2] != q.shape[2],
    )
    return o.transpose(1, 2)


def flash_attn_varlen_func(*args, **kwargs):
    raise NotImplementedError("flash_attn substituto: sequências com padding (varlen) não implementadas")


def instalar() -> dict:
    feitos = {}
    if not _instalado("selective_scan_cuda"):
        _registrar("selective_scan_cuda", types.ModuleType("selective_scan_cuda"))
        feitos["selective_scan_cuda"] = "vazio"
    if not _instalado("flash_attn"):
        m = types.ModuleType("flash_attn")
        m.flash_attn_func = flash_attn_func
        m.flash_attn_varlen_func = flash_attn_varlen_func
        m.__version__ = "0.0.0+sdpa-tokfert"
        _registrar("flash_attn", m)
        feitos["flash_attn"] = "sdpa"
    return feitos


SUBSTITUIDOS = instalar()
