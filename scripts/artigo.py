"""Gera as figuras, tabelas e números do artigo a partir dos resultados brutos.

    python scripts/artigo.py            # escreve em artigo/figuras, artigo/tabelas e artigo/numeros.tex

Tudo o que aparece no artigo sai daqui: rode de novo depois de novos resultados e recompile.
A seleção de tentativas segue a regra de reinício (tokfert/nivel1/reinicio.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tokfert.analise import inclinacoes as inc  # noqa: E402
from tokfert.analise import nivel0  # noqa: E402
from tokfert.nivel1.reinicio import escolher  # noqa: E402
from tokfert.utils import ler_jsonl  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados" / "nivel1.jsonl"
SAIDA = RAIZ / "artigo"
FIG, TAB = SAIDA / "figuras", SAIDA / "tabelas"
N_EVAL = 64
KS = [1, 2, 3, 4, 6]
NOMES_K = {1: "Um", 2: "Dois", 3: "Tres", 4: "Quatro", 6: "Seis"}  # nomes de macro LaTeX não aceitam dígitos

# Paleta categórica de referência (slots 1-4, em ordem fixa) e tinta de texto
COR = {"atencao": "#257de0", "mamba2": "#f47230", "gdn": "#00b894", "hibrido": "#f2a600"}
TEXTO, TEXTO2, GRADE = "#1f1f1f", "#5c5c5c", "#e4e4e4"
NOME = {"atencao": "Attention", "mamba2": "Mamba-2", "gdn": "Gated DeltaNet", "hibrido": "Hybrid 3:1"}
MARCA = ["o", "s", "^"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.edgecolor": TEXTO2, "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6, "legend.frameon": False,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def clarear(hexcor: str, f: float) -> tuple:
    """Mistura a cor com branco (f = 0 mantém, f = 1 vira branco): rampa sequencial de um matiz."""
    c = np.array(matplotlib.colors.to_rgb(hexcor))
    return tuple(c + (1 - c) * f)


def rotulo_estado(arq: str, e: dict) -> str:
    por = e["por_camada"]
    return f"state {int(por):,}/layer".replace(",", " ")


def fmt(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


# ---------------------------------------------------------------- dados

def dados_nivel1() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    regs = escolher(ler_jsonl(RES))
    df_all = inc.carregar(RES, None)
    df = df_all[df_all.n_pares_eval == N_EVAL]
    return df_all, df, regs


def tabela_k(df: pd.DataFrame, controle=False, regime="conteudo") -> pd.DataFrame:
    d = inc.completar_series(df)
    d = d[(d.controle == controle) & (d.regime == regime)]
    return d


# ---------------------------------------------------------------- figuras

def fig_principal(df):
    d = tabela_k(df)
    fig, eixos = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    att = d[d.arq == "atencao"].groupby("k").acc_exata
    for ax, arq in zip(eixos, ["mamba2", "gdn", "hibrido"]):
        ax.plot(KS, att.mean().reindex(KS), color=COR["atencao"], ls="--", marker="D", ms=3.5,
                label="Attention")
        g = d[d.arq == arq]
        for e in sorted(g.nivel_estado.unique()):
            ge = g[g.nivel_estado == e]
            cor = clarear(COR[arq], [0.55, 0.28, 0.0][e])
            m = ge.groupby("k").acc_exata.mean().reindex(KS)
            for s, gs in ge.groupby("semente"):
                gs = gs.groupby("k").acc_exata.mean().reindex(KS)
                ax.scatter(KS, gs, color=cor, s=6, alpha=0.6, lw=0, zorder=1)
            por = ge.estado_total.iloc[0] / 3 if arq != "hibrido" else ge.estado_total.iloc[0] / 3
            ax.plot(KS, m, color=cor, marker=MARCA[e], label=f"{int(por):,}".replace(",", " "), zorder=2)
        ax.set_title(NOME[arq], color=TEXTO, fontsize=9)
        ax.set_xticks(KS)
        ax.set_xlabel("$k$ (tokens per word)")
        ax.set_ylim(-0.03, 1.03)
        ax.legend(title="state per layer", fontsize=7, title_fontsize=7, loc="upper center",
                  bbox_to_anchor=(0.5, -0.3), ncol=2)
    eixos[0].set_ylabel(f"exact-match accuracy ({N_EVAL} pairs)")
    fig.savefig(FIG / "acuracia_k.pdf")
    plt.close(fig)


def fig_mecanismo(df):
    real, ctrl = tabela_k(df, False), tabela_k(df, True)
    fig, eixos = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
    for ax, e in zip(eixos, [0, 1, 2]):
        for d, nome, ls, cor in ((real, "real $k$-token words", "-", COR["mamba2"]),
                                 (ctrl, "1 token + $(k-1)$ distractors", ":", TEXTO2)):
            g = d[(d.arq == "mamba2") & (d.nivel_estado == e)]
            m = g.groupby("k").acc_exata.mean().reindex(KS)
            ax.plot(KS, m, color=cor, ls=ls, marker="o" if ls == "-" else "x", label=nome)
            for _, gs in g.groupby("semente"):
                ax.scatter(KS, gs.groupby("k").acc_exata.mean().reindex(KS), color=cor, s=6, alpha=0.5, lw=0)
        por = df[(df.arq == "mamba2") & (df.nivel_estado == e)].estado_total.iloc[0] / 3
        ax.set_title("Mamba-2, state " + f"{int(por):,}".replace(",", " ") + "/layer", color=TEXTO, fontsize=9)
        ax.set_xticks(KS)
        ax.set_xlabel("$k$ (tokens per step of content)")
        ax.set_ylim(-0.03, 1.03)
    eixos[0].set_ylabel(f"exact-match accuracy ({N_EVAL} pairs)")
    eixos[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(1.65, -0.3), ncol=2)
    fig.savefig(FIG / "mecanismo_mamba2.pdf")
    plt.close(fig)


def fig_distancia(regs):
    """Acurácia por distância (em pares) entre a escrita e a consulta, condição principal."""
    alvo = [("mamba2", 2), ("gdn", 0)]
    fig, eixos = plt.subplots(1, 2, figsize=(5.6, 2.2), sharey=True)
    for ax, (arq, e) in zip(eixos, alvo):
        for i, k in enumerate(KS):
            tot = {}
            for r in regs:
                c = r["cfg"]
                if (r.get("status") != "ok" or r["n_pares_eval"] != 128 or c["arq"] != arq
                        or c["nivel_estado"] != e or c["k"] != k or c["controle"] or c["regime"] != "conteudo"):
                    continue
                for f in r["faixas_distancia"]:
                    n, a = tot.get(f["lo"], (0, 0))
                    tot[f["lo"]] = (n + f["n"], a + f["acertos"])
            los = sorted(l for l in tot if tot[l][0] >= 200)
            if not los:
                continue
            cor = clarear(COR[arq], 0.75 - 0.75 * i / (len(KS) - 1))
            ax.plot([max(l, 0.5) for l in los], [tot[l][1] / tot[l][0] for l in los], color=cor,
                    marker="o", ms=3, label=f"$k={k}$")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("distance write→query (pairs)")
        por = rotulo_estado(arq, next(r["estado"] for r in regs if r["cfg"]["arq"] == arq
                                      and r["cfg"]["nivel_estado"] == e))
        ax.set_title(f"{NOME[arq]}, {por}", color=TEXTO, fontsize=9)
        ax.set_ylim(-0.03, 1.03)
    eixos[0].set_ylabel("exact-match accuracy (128 pairs)")
    eixos[1].legend(fontsize=7, loc="lower left")
    fig.savefig(FIG / "distancia.pdf")
    plt.close(fig)


def fig_nivel0(d0):
    tamanhos = ["130m", "370m", "790m", "1.4b", "2.8b"]
    pythia = {"130m": "160M", "370m": "410M", "790m": "1B", "1.4b": "1.4B", "2.8b": "2.8B"}
    fig, eixos = plt.subplots(2, 5, figsize=(7.0, 3.3), sharey=True, sharex=True)
    for lin, n in enumerate([8, 32]):
        for col, t in enumerate(tamanhos):
            ax = eixos[lin, col]
            for fam, cor, mk, ls in (("pythia", COR["atencao"], "D", "--"), ("mamba", COR["mamba2"], "o", "-")):
                g = d0[(d0.tamanho == t) & (d0.n_pares == n) & (d0.familia == fam)].sort_values("k")
                ax.plot(g.k, g.acc_exata, color=cor, marker=mk, ls=ls,
                        label="Pythia" if fam == "pythia" else "Mamba")
            if lin == 0:
                ax.set_title(f"Mamba-{t.upper()}\nPythia-{pythia[t]}", fontsize=7.5, color=TEXTO)
            ax.set_xticks([1, 2, 3])
            ax.set_ylim(-0.03, 1.0)
            if col == 0:
                ax.set_ylabel(f"accuracy, {n} pairs")
            if lin == 1:
                ax.set_xlabel("tokens per value")
    eixos[0, 0].legend(fontsize=7, loc="lower left")
    fig.savefig(FIG / "nivel0.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- tabelas

def escrever(nome: str, linhas: list[str]):
    (TAB / f"{nome}.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def tab_configs(regs):
    vistos = {}
    for r in regs:
        c = r["cfg"]
        if c["k"] == 1 and not c["controle"]:
            vistos[(c["arq"], c["nivel_estado"])] = (r, c)
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Architecture & State config. & State/layer & Layers & Non-emb.\ params & LR \\", r"\midrule"]
    for arq in ["atencao", "mamba2", "gdn", "hibrido"]:
        for (a, e), (r, c) in sorted(vistos.items()):
            if a != arq:
                continue
            s = c["estado"] or {}
            if arq == "atencao":
                desc, por = "2 heads, QK-norm", "--"
            elif arq == "mamba2":
                desc, por = f"$N={s['state_size']}$, expand 2, head dim 32", f"{int(r['estado']['por_camada']):,}"
            else:
                desc = f"{s['num_heads']} heads $\\times$ {s['head_dim']}" + \
                       (f", $e_v={s['expand_v']}$" if s.get("expand_v", 1) != 1 else "")
                por = f"{int(r['estado']['por_camada']):,}"
            camadas = f"{c['n_camadas']}" + (" (3 GDN + 1 attn.)" if arq == "hibrido" else "")
            L.append(f"{NOME[arq]} & {desc} & {por.replace(',', '{,}')} & {camadas} & "
                     f"{r['parametros']['fora_do_embedding'] / 1e3:.0f}K & {c['lr']:g} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    escrever("configs", L)


def tab_acuracia(df):
    d = tabela_k(df)
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Architecture & State/layer & $k=1$ & $k=2$ & $k=3$ & $k=4$ & $k=6$ \\", r"\midrule"]
    for arq in ["atencao", "mamba2", "gdn", "hibrido"]:
        g = d[d.arq == arq]
        for e in sorted(g.nivel_estado.unique()):
            ge = g[g.nivel_estado == e]
            por = "--" if arq == "atencao" else f"{int(ge.estado_total.iloc[0] / 3):,}".replace(",", "{,}")
            celulas = []
            for k in KS:
                v = ge[ge.k == k].groupby("semente").acc_exata.mean()
                celulas.append(f"{v.mean():.2f}\\,{{\\scriptsize[{v.min():.2f}, {v.max():.2f}]}}" if len(v) else "--")
            L.append(f"{NOME[arq]} & {por} & " + " & ".join(celulas) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    escrever("acuracia", L)


def tab_preregistrada(sl):
    tab = inc.comparar_com_atencao(sl, limiar=0.05)
    t = tab[(~tab.controle) & (tab.regime == "conteudo")]
    L = [r"\begin{tabular}{llrrrrcc}", r"\toprule",
         r"Architecture & State/layer & Slope & $\Delta$ vs.\ attn. & 95\% CI & $p_{\mathrm{Holm}}$ & CI excl.\ 0 & $|\Delta|\geq 0.05$ \\",
         r"\midrule"]
    estados = {}
    for r in escolher(ler_jsonl(RES)):
        estados[(r["cfg"]["arq"], r["cfg"]["nivel_estado"])] = r["estado"]["por_camada"]
    att = float(t.inc_atencao.iloc[0])
    L.append(f"Attention & -- & {fmt(att, 3)} & -- & -- & -- & -- & -- \\\\")
    for _, x in t.sort_values(["arq", "nivel_estado"]).iterrows():
        por = f"{int(estados[(x.arq, x.nivel_estado)]):,}".replace(",", "{,}")
        L.append(f"{NOME[x.arq]} & {por} & {fmt(x.inc_recorrente, 3)} & {fmt(x.diferenca, 3)} & "
                 f"[{fmt(x.ic_lo, 3)}, {fmt(x.ic_hi, 3)}] & {x.p_holm:.2f} & "
                 f"{'yes' if x.existe else 'no'} & {'yes' if x.relevante else 'no'} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    escrever("preregistrada", L)
    return tab


def tab_exploratoria(df):
    """Contraste exploratório (não registrado): queda de k = 2 para k = 6."""
    d = tabela_k(df)
    p = d.pivot_table(index=["arq", "nivel_estado", "semente"], columns="k", values="acc_exata")
    p["queda"] = p[2] - p[6]
    p["queda34"] = p[3] - p[4]
    att = p.loc["atencao"].queda
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"Architecture & State/layer & $\mathrm{acc}(k{=}2)-\mathrm{acc}(k{=}6)$ & seeds & minus attention \\",
         r"\midrule"]
    linhas = {}
    for arq in ["atencao", "mamba2", "gdn", "hibrido"]:
        for e in sorted(p.loc[arq].index.get_level_values(0).unique()):
            q = p.loc[(arq, e)].queda
            por = "--" if arq == "atencao" else \
                f"{int(df[(df.arq == arq) & (df.nivel_estado == e)].estado_total.iloc[0] / 3):,}".replace(",", "{,}")
            seeds = ", ".join(fmt(v) for v in q)
            menos = "--" if arq == "atencao" else fmt(q.mean() - att.mean())
            L.append(f"{NOME[arq]} & {por} & {fmt(q.mean())} & {seeds} & {menos} \\\\")
            linhas[(arq, e)] = q.mean()
    L += [r"\bottomrule", r"\end{tabular}"]
    escrever("exploratoria", L)
    return p, linhas


def tab_mecanismo(sl, df_all):
    mec = inc.mecanismo(sl)
    mec = mec[mec.regime == "conteudo"]
    # Fração das execuções de controle que não aprenderam (depois dos reinícios)
    ctrl = df_all[(df_all.controle) & (df_all.regime == "conteudo")].drop_duplicates("id")
    falha = ctrl.groupby(["arq", "nivel_estado"]).aprendeu.apply(lambda s: int((~s).sum()))
    total = ctrl.groupby(["arq", "nivel_estado"]).size()
    estados = df_all.drop_duplicates(["arq", "nivel_estado"]).set_index(["arq", "nivel_estado"]).estado_total
    L = [r"\begin{tabular}{llrrrc}", r"\toprule",
         r"Architecture & State/layer & Slope, real & Slope, control & Real $-$ control [95\% CI] & Control runs not learned \\",
         r"\midrule"]
    att = df_all[(df_all.arq == "atencao") & df_all.controle & (df_all.regime == "conteudo")].drop_duplicates("id")
    L.append(f"Attention & -- & -- & -- & -- & {int((~att.aprendeu).sum())}/{len(att)} \\\\")
    ordem = {"mamba2": 0, "gdn": 1, "hibrido": 2}
    mec = mec.assign(_o=mec.arq.map(ordem)).sort_values(["_o", "nivel_estado"])
    for _, x in mec.iterrows():
        por = f"{int(estados[(x.arq, x.nivel_estado)] / 3):,}".replace(",", "{,}")
        L.append(f"{NOME[x.arq]} & {por} & {fmt(x.inc_real, 3)} & {fmt(x.inc_controle, 3)} & "
                 f"{fmt(x.real_menos_controle, 3)} [{fmt(x.ic_lo, 3)}, {fmt(x.ic_hi, 3)}] & "
                 f"{falha[(x.arq, x.nivel_estado)]}/{total[(x.arq, x.nivel_estado)]} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    escrever("mecanismo", L)
    return mec


def tab_nivel0(t0):
    pythia = {"130m": "160M", "370m": "410M", "790m": "1B", "1.4b": "1.4B", "2.8b": "2.8B"}
    ordem = ["130m", "370m", "790m", "1.4b", "2.8b"]
    L = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"Pair (Mamba / Pythia) & Pairs & Slope, Mamba & Slope, Pythia & $\Delta$ (M $-$ P) & 95\% CI \\", r"\midrule"]
    for t in ordem:
        for _, x in t0[t0.tamanho == t].sort_values("n_pares").iterrows():
            L.append(f"{t.upper()} / {pythia[t]} & {x.n_pares} & {fmt(x.inc_mamba, 3)} & {fmt(x.inc_pythia, 3)} & "
                     f"{fmt(x.diferenca, 3)} & [{fmt(x.ic_lo, 3)}, {fmt(x.ic_hi, 3)}] \\\\")
        if t != ordem[-1]:
            L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]
    escrever("nivel0", L)


def tab_tokens(df):
    d = tabela_k(df, False, "tokens")
    L = [r"\begin{tabular}{llccccc}", r"\toprule",
         r"Architecture & State/layer & $k=1$ & $k=2$ & $k=3$ & $k=4$ & $k=6$ \\", r"\midrule"]
    for arq in ["atencao", "mamba2", "gdn", "hibrido"]:
        g = d[d.arq == arq]
        for e in sorted(g.nivel_estado.unique()):
            ge = g[g.nivel_estado == e]
            por = "--" if arq == "atencao" else f"{int(ge.estado_total.iloc[0] / 3):,}".replace(",", "{,}")
            m = ge.groupby("k").acc_exata.mean().reindex(KS)
            L.append(f"{NOME[arq]} & {por} & " + " & ".join(f"{v:.2f}" for v in m) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    escrever("tokens", L)


# ---------------------------------------------------------------- números para o texto

def numeros(df_all, df, regs, sl, tab, p, mec, t0):
    M = {}
    base = df_all.drop_duplicates("id")
    grade = base  # uma linha por execução (tentativa escolhida)
    M["NExecucoes"] = len(grade)
    todos = {}
    for r in ler_jsonl(RES):
        todos[r["id"]] = r
    M["NTentativasExtras"] = sum(1 for r in todos.values() if r["cfg"].get("tentativa"))
    M["NReiniciadas"] = int((grade.n_tentativas > 1).sum())
    M["NNaoAprenderam"] = int((~grade.aprendeu).sum())
    principal = grade[(~grade.controle)]
    M["NNaoAprenderamPrincipal"] = int((~principal.aprendeu).sum())
    M["NNaoAprenderamControle"] = int((~grade[grade.controle].aprendeu).sum())
    M["NControle"] = int(grade.controle.sum())
    horas = sum(r["tempo_s"] for r in todos.values()) / 3600
    M["HorasGPU"] = f"{horas:.0f}"
    d = tabela_k(df)
    acc = d.groupby(["arq", "nivel_estado", "k"]).acc_exata.mean()
    for arq, e, nome in [("mamba2", 2, "MambaGrande"), ("mamba2", 1, "MambaMedio"), ("mamba2", 0, "MambaPequeno"),
                         ("gdn", 0, "GDNa"), ("gdn", 1, "GDNb"), ("gdn", 2, "GDNc"), ("hibrido", 0, "Hib")]:
        for k in KS:
            M[f"acc{nome}k{NOMES_K[k]}"] = f"{acc[(arq, e, k)]:.2f}"
    att = d[d.arq == "atencao"].pivot_table(index="semente", columns="k", values="acc_exata")
    M["accAttSeisMin"] = f"{att[6].min():.2f}"
    M["accAttQuatroMin"] = f"{att[4].min():.3f}"
    M["incAtt"] = fmt(float(tab[(~tab.controle) & (tab.regime == 'conteudo')].inc_atencao.iloc[0]), 3)
    tk = tabela_k(df, False, "tokens")
    M["accAttTokensSeis"] = f"{tk[(tk.arq == 'atencao') & (tk.k == 6)].acc_exata.mean():.2f}"
    dec = inc.decisao(tab, regime="conteudo")
    M["NArqEfeito"] = len(dec["arquiteturas_com_efeito"])
    # Nível 0
    M["NModelosNivelZero"] = int(t0.shape[0] // 4 * 2)
    with open(SAIDA / "numeros.tex", "w", encoding="utf-8") as f:
        f.write("% Gerado por scripts/artigo.py; não editar à mão\n")
        for k, v in M.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    return M


def main():
    for d in (FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    df_all, df, regs = dados_nivel1()
    sl = inc.escolher_lr(inc.inclinacoes(df))
    fig_principal(df)
    fig_mecanismo(df)
    d0 = nivel0.carregar(RAIZ / "resultados" / "nivel0.jsonl")
    t0 = nivel0.comparar(d0, n_boot=10_000)
    fig_nivel0(d0)
    tab_configs(regs)
    tab_acuracia(df)
    tab = tab_preregistrada(sl)
    p, _ = tab_exploratoria(df)
    mec = tab_mecanismo(sl, df_all)
    tab_nivel0(t0)
    tab_tokens(df)
    M = numeros(df_all, df, regs, sl, tab, p, mec, t0)
    for k, v in M.items():
        print(f"{k} = {v}")


if __name__ == "__main__":
    main()
