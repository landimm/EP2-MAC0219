#!/usr/bin/env python3
import csv
import os
import runpy
import shutil
import statistics
import sys
import tempfile
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
SECOES = os.path.join(ROOT, "relatorio", "Secoes")
IMAGES = os.path.join(SECOES, "images")
CORES = {"semcorpo": "#257de0", "comcorpo": "#f47230"}
NOMES = {"semcorpo": "Sem corpo", "comcorpo": "Com corpo"}


def fail(msg):
    sys.exit(f"analise.py: {msg}")


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 66:
        fail(f"{path} tem {len(rows)} linhas de dados, esperado 66")
    for r in rows:
        if r["ok"] not in ("", "1"):
            fail(f"validação falhou: {r}")
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["versao"], int(r["n"]), int(r["t"]), int(r["b"]))].append(r)
    out = {}
    for key, rs in groups.items():
        if len(rs) != 3 or sum(r["ok"] == "1" for r in rs) != 1:
            fail(f"configuração {key} não tem 1 execução com CPU e 2 sem")
        cpu = next(r for r in rs if r["ok"] == "1")
        out[key] = {
            "K": statistics.median(float(r["kernel_ms"]) for r in rs),
            "T": statistics.median(
                float(r["h2d_ms"]) + float(r["kernel_ms"]) + float(r["d2h_ms"]) for r in rs
            ),
            "J": float(cpu["cpu_jacobi_ms"]),
            "G": float(cpu["cpu_gs_ms"]),
        }
    configs = list(dict.fromkeys(k[1:] for k in groups))
    for c in configs:
        if ("semcorpo", *c) not in out or ("comcorpo", *c) not in out:
            fail(f"configuração {c} sem as duas versões")
    return out, configs


def num(v):
    return f"{v:.2f}".replace(".", ",")


def tables(s, configs):
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{rrr|rr|rrrr}",
        "$n$ & $t$ & $b$ & $K$ (ms) & $T$ (ms) & $J/K$ & $J/T$ & $G/K$ & $G/T$ \\\\ \\hline",
    ]
    for n, t, b in configs:
        d = s[("comcorpo", n, t, b)]
        lines.append(
            f"{n} & {t} & {b} & {num(d['K'])} & {num(d['T'])} & {num(d['J'] / d['K'])} & "
            f"{num(d['J'] / d['T'])} & {num(d['G'] / d['K'])} & {num(d['G'] / d['T'])} \\\\"
        )
    lines += [
        "\\end{tabular}",
        "\\caption{Speedup da versão com corpo em relação ao sequencial com corpo.}",
        "\\label{tab:speedup-comcorpo}",
        "\\end{table}",
        "",
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{rrr|rrr|rrr}",
        "$n$ & $t$ & $b$ & $K_s$ (ms) & $K_c$ (ms) & $K_s/K_c$ & $T_s$ (ms) & $T_c$ (ms) & $T_s/T_c$ \\\\ \\hline",
    ]
    for n, t, b in configs:
        a, c = s[("semcorpo", n, t, b)], s[("comcorpo", n, t, b)]
        lines.append(
            f"{n} & {t} & {b} & {num(a['K'])} & {num(c['K'])} & {num(a['K'] / c['K'])} & "
            f"{num(a['T'])} & {num(c['T'])} & {num(a['T'] / c['T'])} \\\\"
        )
    lines += [
        "\\end{tabular}",
        "\\caption{Efeito do corpo: razão entre os tempos sem corpo ($s$) e com corpo ($c$).}",
        "\\label{tab:efeito-corpo}",
        "\\end{table}",
    ]
    path = os.path.join(SECOES, "tabelas_t3.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"gravado {path}")


def style(ax):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.tick_params(colors="#555555")


def plot_kernel(s, configs, out):
    ns = sorted({n for n, _, b in configs})
    fig, axes = plt.subplots(1, len(ns), figsize=(4 * len(ns), 3.6))
    for ax, n in zip(axes, ns):
        auto = [(t, b) for m, t, b in configs if m == n and b == -(-n // t)]
        ts = [t for t, _ in auto]
        for v in ("semcorpo", "comcorpo"):
            ax.plot(ts, [s[(v, n, t, b)]["K"] for t, b in auto], color=CORES[v],
                    linewidth=2, marker="o", markersize=6, label=NOMES[v])
        ax.set_xscale("log", base=2)
        ax.set_xticks(ts, [f"{t}×{t}" for t in ts])
        ax.set_ylim(bottom=0)
        ax.set_title(f"n = {n}", fontsize=11)
        ax.set_xlabel("threads por bloco")
        style(ax)
    axes[0].set_ylabel("tempo do kernel (ms)")
    axes[0].legend(frameon=False)
    fig.suptitle("Tempo do kernel com grade automática (mediana de 3 execuções)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"gravado {out}")


def plot_effect(s, configs, out):
    labels = [f"n={n}\nt={t}, b={b}" for n, t, b in configs]
    ratio = [s[("semcorpo", *c)]["K"] / s[("comcorpo", *c)]["K"] for c in configs]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.axhline(1, color="#9c9c9c", linewidth=1, linestyle="--")
    ax.plot(range(len(configs)), ratio, linestyle="none", marker="o", markersize=8,
            color=CORES["comcorpo"])
    for x, r in enumerate(ratio):
        ax.annotate(num(r), (x, r), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color="#333333")
    ax.set_xticks(range(len(configs)), labels, fontsize=8)
    ax.set_ylabel("$K_s / K_c$")
    ax.set_title("Efeito do corpo no tempo do kernel (acima de 1: com corpo mais rápido)",
                 fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"gravado {out}")


def heat_map(room, out):
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(room, os.path.join(tmp, "room.txt"))
        cwd, show = os.getcwd(), plt.show
        plt.show = lambda: (plt.savefig(out, dpi=200), plt.close("all"))
        try:
            os.chdir(tmp)
            runpy.run_path(os.path.join(ROOT, "show_room.py"))
        finally:
            os.chdir(cwd)
            plt.show = show
    print(f"gravado {out}")


def main():
    data = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dados", "vegeta", "t3"))
    s, configs = summarize(load(os.path.join(data, "resultados.csv")))
    os.makedirs(os.path.join(IMAGES, "analise"), exist_ok=True)
    tables(s, configs)
    plot_kernel(s, configs, os.path.join(IMAGES, "analise", "kernel_t3.png"))
    plot_effect(s, configs, os.path.join(IMAGES, "analise", "efeito_corpo.png"))
    for prog, name in (("heat_cuda", "mapa_semcorpo.png"), ("heat_body", "mapa_comcorpo.png")):
        room = os.path.join(data, f"room_{prog}.txt")
        if os.path.exists(room):
            heat_map(room, os.path.join(IMAGES, name))


if __name__ == "__main__":
    main()
