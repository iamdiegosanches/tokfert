"""Utilidades comuns: sementes, registro em JSONL, identificação das execuções e checagem da GPU."""
from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
from pathlib import Path
from typing import Iterator

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent


def fixar_semente(semente: int) -> None:
    random.seed(semente)
    np.random.seed(semente)
    try:
        import torch

        torch.manual_seed(semente)
        torch.cuda.manual_seed_all(semente)
    except ImportError:
        pass


def id_execucao(cfg: dict) -> str:
    """Hash estável da configuração. A mesma configuração gera sempre o mesmo id."""
    texto = json.dumps(cfg, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(texto.encode("utf-8")).hexdigest()[:12]


def anexar_jsonl(caminho: str | Path, registro: dict) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")


def ler_jsonl(caminho: str | Path) -> Iterator[dict]:
    caminho = Path(caminho)
    if not caminho.exists():
        return
    with caminho.open(encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if linha:
                yield json.loads(linha)


def commit_git() -> str | None:
    try:
        r = subprocess.run(
            ["git", "-C", str(RAIZ), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return r.stdout.strip() or None
    except Exception:
        return None


def estado_gpu() -> list[dict] | None:
    """Uso atual de cada GPU segundo o nvidia-smi, ou None se ele não existir."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    gpus = []
    for linha in r.stdout.strip().splitlines():
        idx, util, usada, total = (int(x.strip()) for x in linha.split(","))
        gpus.append({"indice": idx, "uso_pct": util, "mem_usada_mib": usada, "mem_total_mib": total})
    return gpus


def outros_processos_gpu() -> list[dict] | None:
    """Processos de computação na GPU que não são este, ou None se não houver nvidia-smi."""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    proprio = os.getpid()
    outros = []
    for linha in r.stdout.strip().splitlines():
        partes = [p.strip() for p in linha.split(",")]
        if len(partes) < 3 or not partes[0].isdigit():
            continue
        pid = int(partes[0])
        if pid != proprio:
            outros.append({"pid": pid, "nome": partes[1], "mem_mib": partes[2]})
    return outros


def exigir_gpu_livre(forcar: bool = False) -> None:
    """Aborta se outro processo estiver usando a GPU.

    A máquina é compartilhada com outros experimentos. A memória deste próprio processo não conta,
    então a checagem pode ser repetida entre as execuções de uma grade. Use --forcar para ignorar.
    """
    if forcar:
        return
    outros = outros_processos_gpu()
    if outros:
        desc = "; ".join(f"pid {p['pid']} ({p['nome']}, {p['mem_mib']} MiB)" for p in outros)
        raise SystemExit(f"GPU em uso por outro processo: {desc}. Espere terminar ou use --forcar.")
