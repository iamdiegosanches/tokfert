"""Nível 0: lista telefônica com Mamba e Pythia (só inferência).

    python scripts/nivel0.py rodar    --tamanhos 130m 370m --saida resultados/nivel0.jsonl
    python scripts/nivel0.py analisar --resultados resultados/nivel0.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokfert.utils import exigir_gpu_livre  # noqa: E402


def cmd_rodar(args):
    from tokfert.nivel0.avaliar import rodar

    exigir_gpu_livre(args.forcar)
    rodar(args.saida, args.tamanhos, ks=args.ks, n_pares=args.n_pares, n_amostras=args.amostras,
          W=args.W, idioma=args.idioma, semente=args.semente, lote=args.lote, device=args.device)


def cmd_analisar(args):
    import pandas as pd

    from tokfert.analise.nivel0 import carregar, comparar

    pd.set_option("display.width", 200)
    tab = comparar(carregar(args.resultados))
    print(tab.to_string(index=False))
    if args.csv:
        tab.to_csv(args.csv, index=False)


def main():
    from tokfert.nivel0.avaliar import PARES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rodar")
    a.add_argument("--tamanhos", nargs="+", default=["130m", "370m"], choices=list(PARES))
    a.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3])
    a.add_argument("--n-pares", type=int, nargs="+", default=[8, 16, 32, 64])
    a.add_argument("--amostras", type=int, default=200)
    a.add_argument("--W", type=int, default=4096)
    a.add_argument("--idioma", choices=["en", "pt"], default="en")
    a.add_argument("--semente", type=int, default=0)
    a.add_argument("--lote", type=int, default=8)
    a.add_argument("--saida", default="resultados/nivel0.jsonl")
    a.add_argument("--device", default="cuda")
    a.add_argument("--forcar", action="store_true")
    a.set_defaults(f=cmd_rodar)
    a = sub.add_parser("analisar")
    a.add_argument("--resultados", default="resultados/nivel0.jsonl")
    a.add_argument("--csv")
    a.set_defaults(f=cmd_analisar)
    args = p.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
