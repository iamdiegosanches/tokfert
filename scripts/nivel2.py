"""Nível 2: dados, tokenizadores, pré-treino e avaliação, na ordem.

    python scripts/nivel2.py baixar        --config configs/nivel2.yaml
    python scripts/nivel2.py tokenizadores --config configs/nivel2.yaml
    python scripts/nivel2.py fertilidade   --config configs/nivel2.yaml
    python scripts/nivel2.py pretokenizar  --config configs/nivel2.yaml
    python scripts/nivel2.py contar        --config configs/nivel2.yaml
    python scripts/nivel2.py treinar       --config configs/nivel2.yaml --arq gdn --tokenizador sp_bpe_16k --semente 0
    python scripts/nivel2.py amostras      --config configs/nivel2.yaml
    python scripts/nivel2.py avaliar       --config configs/nivel2.yaml --execucao execucoes/nivel2/gdn_sp_bpe_16k_s0

Só `treinar` e `avaliar` usam a GPU, e os dois abortam se outro processo estiver nela (--forcar ignora).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokfert.utils import anexar_jsonl, exigir_gpu_livre  # noqa: E402


def _cfg(args) -> dict:
    with open(args.config, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _tokenizadores(cfg) -> list[str]:
    d = Path(cfg["tokenizadores"]["dir"])
    sp = [str(d / f"sp_bpe_{v // 1000}k.model") for v in cfg["tokenizadores"]["vocabularios"]]
    return sp + list(cfg["tokenizadores"].get("hf_extra", []))


def _nome_tok(caminho: str) -> str:
    return Path(caminho).stem if caminho.endswith(".model") else caminho.split("/")[-1]


def cmd_baixar(args):
    from tokfert.nivel2.dados import amostra_para_tokenizador, baixar_amostra

    c = _cfg(args)["dados"]
    bytes_treino = args.bytes_treino or c["bytes_treino"]
    print(baixar_amostra(c["dataset"], c["dir"], c["bytes_val"], bytes_treino, c.get("config"),
                         c.get("split", "train"), c.get("campo", "text")))
    n = amostra_para_tokenizador(Path(c["dir"]) / "treino.jsonl", Path(c["dir"]) / "amostra_tok.txt",
                                 c["bytes_amostra_tokenizador"])
    print(f"Amostra do tokenizador: {n} bytes")


def cmd_tokenizadores(args):
    from tokfert.nivel2.tokenizadores import treinar_sentencepiece

    cfg = _cfg(args)
    modelos = treinar_sentencepiece(Path(cfg["dados"]["dir"]) / "amostra_tok.txt", cfg["tokenizadores"]["dir"],
                                    cfg["tokenizadores"]["vocabularios"], threads=args.threads)
    print("\n".join(map(str, modelos)))


def cmd_fertilidade(args):
    from tokfert.nivel2.tokenizadores import Tokenizador, fertilidade, ler_textos

    cfg = _cfg(args)
    textos = ler_textos(Path(cfg["dados"]["dir"]) / "val.jsonl", limite=args.docs)
    for caminho in _tokenizadores(cfg):
        r = fertilidade(Tokenizador(caminho), textos)
        print(json.dumps(r, ensure_ascii=False))
        anexar_jsonl(Path(cfg["tokenizadores"]["dir"]) / "fertilidade.jsonl", r)


def cmd_pretokenizar(args):
    from tokfert.nivel2.dados import pretokenizar
    from tokfert.nivel2.tokenizadores import Tokenizador

    cfg = _cfg(args)
    d = Path(cfg["dados"]["dir"])
    for caminho in _tokenizadores(cfg):
        tok = Tokenizador(caminho)
        for parte in ("val", "treino"):
            r = pretokenizar(d / f"{parte}.jsonl", tok, d / "tokens" / f"{_nome_tok(caminho)}_{parte}")
            print(_nome_tok(caminho), parte, r)


def cmd_contar(args):
    from tokfert.modelos import construir_modelo, contar_parametros
    from tokfert.nivel2.tokenizadores import Tokenizador

    cfg = _cfg(args)
    t = cfg["treino"]
    for caminho in _tokenizadores(cfg):
        vocab = Tokenizador(caminho).vocab_size
        for arq, spec in cfg["arquiteturas"].items():
            m = construir_modelo(arq, vocab, t["d_model"], t["n_camadas"], spec.get("estado"), backend=t["backend"])
            p = contar_parametros(m)
            print(f"{_nome_tok(caminho):14s} {arq:8s} fora do embedding: {p['fora_do_embedding'] / 1e6:6.1f}M "
                  f"embedding e saída: {p['embedding_e_saida'] / 1e6:5.1f}M")
            del m


def cmd_treinar(args):
    from tokfert.nivel2.pretreino import treinar

    exigir_gpu_livre(args.forcar)
    cfg = _cfg(args)
    spec = cfg["arquiteturas"][args.arq]
    d = Path(cfg["dados"]["dir"]) / "tokens"
    run = {
        **cfg["treino"],
        "nome": f"{args.arq}_{args.tokenizador}",
        "arq": args.arq,
        "lr": spec["lr"],
        "estado": spec.get("estado"),
        "semente": args.semente,
        "tokenizador": args.tokenizador,
        "dados_treino": str(d / f"{args.tokenizador}_treino"),
        "dados_val": str(d / f"{args.tokenizador}_val"),
    }
    treinar(run, device=args.device)


def cmd_amostras(args):
    from tokfert.nivel2.avaliar import gerar_amostras
    from tokfert.nivel2.tokenizadores import ler_textos

    cfg = _cfg(args)
    a = cfg["avaliacao"]
    textos = ler_textos(Path(cfg["dados"]["dir"]) / "val.jsonl")
    gerar_amostras(textos, a["amostras"], a["comprimentos_bytes"], a["profundidades"], a["n_agulhas"],
                   a["n_por_celula"])


def cmd_avaliar(args):
    import torch

    from tokfert.modelos import construir_modelo
    from tokfert.nivel2.avaliar import avaliar
    from tokfert.nivel2.tokenizadores import Tokenizador

    exigir_gpu_livre(args.forcar)
    cfg = _cfg(args)
    execucao = Path(args.execucao)
    inicio = json.loads((execucao / "log.jsonl").read_text(encoding="utf-8").splitlines()[0])
    rc = inicio["cfg"]
    caminho_tok = next(c for c in _tokenizadores(cfg) if _nome_tok(c) == rc["tokenizador"])
    tok = Tokenizador(caminho_tok)
    modelo = construir_modelo(rc["arq"], tok.vocab_size, rc["d_model"], rc["n_camadas"], rc.get("estado"),
                              backend=rc.get("backend", "fla"), max_len=rc["seq_len"]).to(args.device)
    modelo.load_state_dict(torch.load(execucao / "final.pt", map_location=args.device))
    res = avaliar(modelo, tok, cfg["avaliacao"]["amostras"], device=args.device)
    for r in res:
        anexar_jsonl(execucao / "avaliacao_agulhas.jsonl", {**r, "arq": rc["arq"], "tokenizador": rc["tokenizador"],
                                                            "semente": rc["semente"]})
    print(f"{len(res)} amostras; acerto médio {sum(r['acerto'] for r in res) / max(1, len(res)):.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for nome, f in [("baixar", cmd_baixar), ("tokenizadores", cmd_tokenizadores), ("fertilidade", cmd_fertilidade),
                    ("pretokenizar", cmd_pretokenizar), ("contar", cmd_contar), ("treinar", cmd_treinar),
                    ("amostras", cmd_amostras), ("avaliar", cmd_avaliar)]:
        a = sub.add_parser(nome)
        a.add_argument("--config", default="configs/nivel2.yaml")
        a.set_defaults(f=f)
        if nome == "baixar":
            a.add_argument("--bytes-treino", type=int,
                           help="baixar só o começo do treino (ex.: a amostra do tokenizador); a ordem é a mesma")
        if nome == "tokenizadores":
            a.add_argument("--threads", type=int, default=8)
        if nome == "fertilidade":
            a.add_argument("--docs", type=int, default=20_000)
        if nome == "treinar":
            a.add_argument("--arq", required=True)
            a.add_argument("--tokenizador", required=True, help="ex.: sp_bpe_16k ou pythia-160m")
            a.add_argument("--semente", type=int, default=0)
        if nome == "avaliar":
            a.add_argument("--execucao", required=True)
        if nome in ("treinar", "avaliar"):
            a.add_argument("--device", default="cuda")
            a.add_argument("--forcar", action="store_true")
    args = p.parse_args()
    args.f(args)


if __name__ == "__main__":
    main()
