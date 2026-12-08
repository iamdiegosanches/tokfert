"""Verificação do ambiente.

    python scripts/verificar.py         # só CPU: versões, kernels disponíveis, configs das grades
    python scripts/verificar.py --gpu   # + um passo de forward/backward minúsculo por arquitetura

Rode com --gpu antes do primeiro smoke test: leva segundos e acusa kernel quebrado (Triton,
causal-conv1d compilado para sm_120, substituto do flash_attn) antes de gastar uma execução.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--forcar", action="store_true")
    args = p.parse_args()

    import torch

    from tokfert import _compat
    from tokfert.modelos import construir_modelo, corpo_e_cabeca, estados_ocultos
    from tokfert.nivel1.grade import carregar_grade, expandir

    import fla
    import fla.layers.mamba2 as m2
    import fla.layers.mamba3 as m3
    import transformers

    print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, "
          f"fla {getattr(fla, '__version__', '?')}")
    print(f"substitutos ativos: {_compat.SUBSTITUIDOS}")
    print(f"Mamba-2 caminho rápido: {m2.is_fast_path_available}; causal-conv1d CUDA: {m2.causal_conv1d_fn is not None}")
    print(f"Mamba-3 caminho rápido: {m3.is_fast_path_available}")

    vistos = {}
    for g in ("nivel1_smoke", "nivel1_lr", "nivel1_grade"):
        for c in expandir(carregar_grade(Path(__file__).parent.parent / "configs" / f"{g}.yaml")):
            vistos.setdefault((c["arq"], str(c["estado"])), c)
    for c in vistos.values():
        construir_modelo(c["arq"], 100, c["d_model"], c["n_camadas"], c["estado"])
    print(f"{len(vistos)} configurações distintas das grades constroem")

    if not args.gpu:
        return
    from tokfert.utils import exigir_gpu_livre

    exigir_gpu_livre(args.forcar)
    print(f"GPU: {torch.cuda.get_device_name(0)}, capacidade {torch.cuda.get_device_capability(0)}")
    ok = True
    # Alcance: mudar o token da posição 10 precisa afetar posições bem além da janela da convolução.
    # Pegou o Mamba-2 da fla 0.6, cuja influência a 40 posições era exatamente zero em bf16.
    print("Alcance (influência da posição 10 na posição 50, 1 camada, bf16):")
    x = torch.randint(1, 300, (2, 128), device="cuda")
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 7) % 300
    for arq, estado in [("atencao", None), ("mamba2", {"state_size": 32}), ("mamba3", {"state_size": 32}),
                        ("gdn", {"num_heads": 2, "head_dim": 32}), ("hibrido", {"num_heads": 2, "head_dim": 32})]:
        torch.manual_seed(0)
        n_camadas = 4 if arq == "hibrido" else 1
        m = construir_modelo(arq, 300, 128, n_camadas, estado).cuda()
        corpo, _ = corpo_e_cabeca(m)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            d = (estados_ocultos(corpo, x) - estados_ocultos(corpo, x2)).float().abs().amax(-1)[0, 50].item()
        passou = d > 1e-4
        ok &= passou
        print(f"  {arq:8s} {d:.1e} {'ok' if passou else 'FALHOU: o estado não carrega informação'}")
    print("Passo de treino:")
    for arq, estado in [("atencao", None), ("mamba2", {"state_size": 16}), ("mamba3", {"state_size": 16}),
                        ("gdn", {"num_heads": 2, "head_dim": 32}), ("hibrido", {"num_heads": 2, "head_dim": 32})]:
        try:
            m = construir_modelo(arq, 300, 128, 4, estado).cuda()
            corpo, cabeca = corpo_e_cabeca(m)
            x = torch.randint(0, 300, (4, 256), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                perda = cabeca(estados_ocultos(corpo, x)).float().logsumexp(-1).mean()
            perda.backward()
            finito = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
            print(f"  {arq:8s} ok (perda {perda.item():.3f}, gradientes finitos: {finito})")
            ok &= finito
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  {arq:8s} FALHOU: {type(e).__name__}: {e}")
        finally:
            torch.cuda.empty_cache()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
