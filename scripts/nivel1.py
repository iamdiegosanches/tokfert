"""Nível 1: listar a grade, rodar execuções e analisar.

    python scripts/nivel1.py listar   --grade configs/nivel1_grade.yaml
    python scripts/nivel1.py rodar    --grade configs/nivel1_smoke.yaml --resultados resultados/smoke.jsonl
    python scripts/nivel1.py reiniciar --grade configs/nivel1_grade.yaml --resultados resultados/nivel1.jsonl
    python scripts/nivel1.py analisar --resultados resultados/nivel1.jsonl --n-pares-eval 64

`reiniciar` aplica a regra de reinício (tokfert/nivel1/reinicio.py) às execuções já feitas.

`rodar` aborta se outro processo estiver usando a GPU (use --forcar para ignorar) e pula as
execuções que já estão no arquivo de resultados, então pode ser interrompido e retomado.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokfert.nivel1.grade import carregar_grade, expandir, ids_concluidos, reiniciar, rodar  # noqa: E402
from tokfert.utils import id_execucao  # noqa: E402


def _grade(args):
    grade = carregar_grade(args.grade)
    if getattr(args, "sementes", None):
        grade["sementes"] = args.sementes
    if getattr(args, "k", None):
        grade["k"] = args.k  # subconjunto da grade; os ids são os mesmos da grade completa
    return grade


def cmd_listar(args):
    execucoes = expandir(_grade(args))
    feitos = ids_concluidos(args.resultados) if args.resultados else set()
    pendentes = [c for c in execucoes if id_execucao(c) not in feitos]
    print(f"{len(execucoes)} execuções na grade, {len(pendentes)} pendentes")
    por_arq = Counter((c["arq"], c["nivel_estado"]) for c in execucoes)
    for (arq, nivel), n in sorted(por_arq.items()):
        print(f"  {arq:8s} estado {nivel}: {n}")
    if args.minutos:
        horas = len(pendentes) * args.minutos / 60
        print(f"Estimativa a {args.minutos} min por execução: {horas:.0f} h de GPU")


def cmd_rodar(args):
    rodar(_grade(args), args.resultados, device=args.device, forcar_gpu=args.forcar, limite=args.limite,
          por_semente=args.por_semente)


def cmd_reiniciar(args):
    reiniciar(_grade(args), args.resultados, device=args.device, forcar_gpu=args.forcar, listar=args.listar)


def cmd_analisar(args):
    import pandas as pd

    from tokfert.analise import inclinacoes as inc
    from tokfert.analise import logistico

    pd.set_option("display.width", 200)
    df = inc.carregar(args.resultados, args.n_pares_eval)
    if df.empty:
        raise SystemExit("Nenhum resultado do Nível 1 nesse arquivo")
    sl = inc.escolher_lr(inc.inclinacoes(df))
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    rei = inc.reinicios(df)
    print("\nReinícios (regra de 27/11/2026):\n", rei.to_string(index=False))
    rei.to_csv(saida / "reinicios.csv", index=False)
    cal = inc.calibracao(sl)
    print("\nCalibração (acurácia em k = 1, faixa alvo 85% a 95%):\n", cal.to_string(index=False))
    tab = inc.comparar_com_atencao(sl, limiar=args.limiar)
    print("\nDiferença de inclinação, recorrente menos atenção:\n", tab.to_string(index=False))
    mec = inc.mecanismo(sl)
    print("\nMecanismo, real menos controle:\n", mec.to_string(index=False))

    principal = {}
    if not args.sem_logistico:
        cont = logistico.contagens(args.resultados, args.n_pares_eval, controle=False, regime=args.regime)
        _, inter = logistico.efeitos_mistos(cont)
        _, inter_glm = logistico.glm_agrupado(cont)
        print("\nInteração grupo × k (logit), efeitos mistos:\n", inter.to_string(index=False))
        print("\nInteração grupo × k (logit), GLM com erros agrupados:\n", inter_glm.to_string(index=False))
        inter.to_csv(saida / "interacao_mista.csv", index=False)
        inter_glm.to_csv(saida / "interacao_glm.csv", index=False)
        principal = {"interacao_exclui_zero": inter[inter.exclui_zero].grupo.tolist()}

    dec = inc.decisao(tab, regime=args.regime)
    print("\nDecisão:", json.dumps({**dec, **principal}, ensure_ascii=False))
    sl.to_csv(saida / "inclinacoes.csv", index=False)
    tab.to_csv(saida / "comparacao_atencao.csv", index=False)
    mec.to_csv(saida / "mecanismo.csv", index=False)
    cal.to_csv(saida / "calibracao.csv", index=False)
    (saida / "decisao.json").write_text(json.dumps({**dec, **principal}, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("listar")
    a.add_argument("--grade", required=True)
    a.add_argument("--resultados")
    a.add_argument("--sementes", type=int, nargs="+")
    a.add_argument("--minutos", type=float, default=15.0, help="minutos estimados por execução")
    a.add_argument("--k", type=int, nargs="+")
    a.set_defaults(f=cmd_listar)

    a = sub.add_parser("rodar")
    a.add_argument("--grade", required=True)
    a.add_argument("--resultados", required=True)
    a.add_argument("--sementes", type=int, nargs="+")
    a.add_argument("--limite", type=int, help="rodar no máximo N execuções")
    a.add_argument("--k", type=int, nargs="+", help="rodar só estes valores de k")
    a.add_argument("--por-semente", action="store_true", help="completar uma semente antes de começar a próxima")
    a.add_argument("--device", default="cuda")
    a.add_argument("--forcar", action="store_true", help="rodar mesmo com outro processo na GPU")
    a.set_defaults(f=cmd_rodar)

    a = sub.add_parser("reiniciar")
    a.add_argument("--grade", required=True)
    a.add_argument("--resultados", required=True)
    a.add_argument("--sementes", type=int, nargs="+")
    a.add_argument("--k", type=int, nargs="+")
    a.add_argument("--listar", action="store_true", help="só mostrar o que seria refeito")
    a.add_argument("--device", default="cuda")
    a.add_argument("--forcar", action="store_true", help="rodar mesmo com outro processo na GPU")
    a.set_defaults(f=cmd_reiniciar)

    a = sub.add_parser("analisar")
    a.add_argument("--resultados", required=True)
    a.add_argument("--n-pares-eval", type=int, default=64)
    a.add_argument("--regime", default="conteudo")
    a.add_argument("--limiar", type=float, default=0.05, help="diferença mínima relevante por unidade de k")
    a.add_argument("--saida", default="resultados/analise_nivel1")
    a.add_argument("--sem-logistico", action="store_true")
    a.set_defaults(f=cmd_analisar)

    args = p.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
