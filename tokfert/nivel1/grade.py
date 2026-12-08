"""Expansão da grade de fatores do Nível 1 e execução sequencial com retomada.

O arquivo YAML tem quatro partes:

    base:          parâmetros comuns a todas as execuções
    arquiteturas:  lista de {arq, lr, n_camadas?, estados: [ {..}, {..} ]}; lr e n_camadas podem ser
                   listas (varredura); n_camadas ausente = o valor de base
    k, regimes, sementes: listas de níveis
    controle:      true para incluir a condição com distratores (só para k > 1)

Duplicatas são evitadas: com k = 1 os dois regimes de comprimento coincidem, e o controle não se
aplica. A análise reaproveita a execução de k = 1 em todas as séries.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from ..utils import anexar_jsonl, exigir_gpu_livre, id_execucao, ler_jsonl
from . import reinicio


def carregar_grade(caminho: str | Path) -> dict:
    with open(caminho, encoding="utf-8") as f:
        return yaml.safe_load(f)


def expandir(grade: dict) -> list[dict]:
    base = grade["base"]
    execucoes = []
    for spec in grade["arquiteturas"]:
        estados = spec.get("estados") or [None]
        lrs = spec["lr"] if isinstance(spec["lr"], list) else [spec["lr"]]
        # A profundidade pode ser fixada por arquitetura (ou varrida, com uma lista)
        prof = spec.get("n_camadas", base["n_camadas"])
        profundidades = prof if isinstance(prof, list) else [prof]
        for nivel_estado, estado in enumerate(estados):
            for lr, n_camadas in ((lr, n) for lr in lrs for n in profundidades):
                for k in grade["k"]:
                    condicoes = [False, True] if (k > 1 and grade.get("controle", True)) else [False]
                    for controle in condicoes:
                        for regime in grade["regimes"]:
                            if k == 1 and regime != "conteudo":
                                continue
                            for semente in grade["sementes"]:
                                execucoes.append({
                                    **base,
                                    "n_camadas": n_camadas,
                                    "arq": spec["arq"],
                                    "estado": estado,
                                    "nivel_estado": nivel_estado,
                                    "lr": lr,
                                    "k": k,
                                    "controle": controle,
                                    "regime": regime,
                                    "semente": semente,
                                })
    return execucoes


def ids_concluidos(resultados: str | Path) -> set[str]:
    return {r["id"] for r in ler_jsonl(resultados)}


def rodar(grade: dict, resultados: str | Path, device: str = "cuda", forcar_gpu: bool = False,
          limite: int | None = None, por_semente: bool = False) -> None:
    feitos = ids_concluidos(resultados)
    pendentes = [c for c in expandir(grade) if id_execucao(c) not in feitos]
    if por_semente:
        # Uma semente inteira antes da próxima: dá para analisar resultados parciais mais cedo
        pendentes.sort(key=lambda c: (c["semente"], c["k"]))
    if limite is not None:
        pendentes = pendentes[:limite]
    print(f"{len(pendentes)} execuções pendentes ({len(feitos)} já no arquivo)")
    for i, cfg in enumerate(pendentes, 1):
        _rodar_uma(cfg, resultados, device, forcar_gpu, f"[{i}/{len(pendentes)}]")


def _rotulo(cfg: dict) -> str:
    t = reinicio.tentativa(cfg)
    return (f"{cfg['arq']}/e{cfg['nivel_estado']} k={cfg['k']} ctrl={cfg['controle']} "
            f"{cfg['regime']} s={cfg['semente']} lr={cfg['lr']}" + (f" tentativa={t}" if t else ""))


def _rodar_uma(cfg: dict, resultados, device, forcar_gpu: bool, prefixo: str) -> list[dict]:
    from .treino import executar

    exigir_gpu_livre(forcar_gpu)  # checa antes de cada execução, pois outro job pode ter começado
    print(f"{prefixo} {_rotulo(cfg)}", flush=True)
    registros = executar(cfg, device=device)
    for registro in registros:
        anexar_jsonl(resultados, registro)
        if registro["status"] == "ok":
            print(f"    n={registro['n_pares_eval']}: acc_exata={registro['acc_exata']:.3f} "
                  f"perda_final={registro['perda_final']:.3f} ({registro['tempo_s']:.0f}s)")
        else:
            print(f"    falhou: {registro['motivo']}")
    return registros


def reiniciar(grade: dict, resultados: str | Path, device: str = "cuda", forcar_gpu: bool = False,
              listar: bool = False) -> None:
    """Aplica a regra de reinício (reinicio.py) a todas as execuções da grade já feitas.

    Execuções ainda não feitas são ignoradas: rode a grade antes. Pode ser interrompido e retomado.
    """
    grupos = reinicio.agrupar_tentativas(ler_jsonl(resultados))
    fila = []
    for cfg in expandir(grade):
        tentativas = grupos.get(reinicio.id_base(cfg))
        if not tentativas:
            continue
        t = reinicio.proxima_tentativa(tentativas)
        if t is not None:
            fila.append((cfg, t))
    print(f"{len(fila)} execuções precisam de reinício (limite de {reinicio.MAX_REINICIOS} por execução)")
    if listar:
        for cfg, t in fila:
            print(f"  {_rotulo(reinicio.com_tentativa(cfg, t))}")
        return
    for i, (cfg, t) in enumerate(fila, 1):
        while t is not None:
            nova = reinicio.com_tentativa(cfg, t)
            registros = _rodar_uma(nova, resultados, device, forcar_gpu, f"[reinício {i}/{len(fila)}]")
            if not reinicio.nao_aprendeu(registros):
                break
            t = t + 1 if t < reinicio.MAX_REINICIOS else None
