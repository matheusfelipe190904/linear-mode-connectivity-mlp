"""Figuras dos slides de Resultados, nas cores da apresentação (tema INF/UFG).

Lê as tabelas das frentes em resultados/tabelas/ e salva os PNG nesta pasta:
    python apresentacao/figuras-slides/figuras_slides.py
As figuras do relatório (README) saem de analise.gerar_relatorio, no notebook 04.
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent
T = OUT.parent.parent / "resultados" / "tabelas"
AZUL, LARANJA, VERDE, CINZA, SUAVE, GRADE, C2COR = "#0072B9", "#C76E00", "#5B8D08", "#212121", "#6B6B6B", "#E3E3E3", "#7A7A7A"
CORES = {"C1": LARANJA, "C2": C2COR, "C3": AZUL, "C4": VERDE}
NOMES = {"C1": "C1 · inicializações diferentes", "C2": "C2 · mesma inicialização", "C3": "C3 · C1 alinhada", "C4": "C4 · curva de Bézier"}
plt.rcParams.update({"font.family": ["Carlito", "DejaVu Sans"], "font.size": 15, "axes.edgecolor": SUAVE,
    "axes.labelcolor": CINZA, "xtick.color": SUAVE, "ytick.color": SUAVE, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})

def ler(tipo, ds):
    arqs = sorted(T.glob(f"{tipo}_{ds}_*.csv")) if tipo != "comite" else [T / f"comite_{ds}.csv"]
    return pd.concat([pd.read_csv(a) for a in arqs], ignore_index=True)

def figura_curvas(ds="fashion_mnist", nome="fig1_curvas"):
    c = ler("curvas", ds)
    c = c[(c.conjunto == "teste") & c.condicao.isin(["C1", "C2", "C3", "C4"])]
    c = c.assign(erro=100 * (1 - c.acuracia))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    for ax, col, rot in ((axes[0], "perda", "Perda de teste (entropia cruzada)"), (axes[1], "erro", "Erro de teste (%)")):
        for cond in ["C1", "C2", "C3", "C4"]:
            g = c[c.condicao == cond]
            if g.empty:
                continue
            est = g.groupby("alpha")[col].agg(["mean", "min", "max"])
            ax.fill_between(est.index, est["min"], est["max"], color=CORES[cond], alpha=0.15, lw=0)
            ax.plot(est.index, est["mean"], color=CORES[cond], lw=2.8, label=NOMES[cond])
        ax.set_xlim(0, 1); ax.set_ylim(bottom=0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["A", "0,25", "0,5", "0,75", "B"])
        ax.set_xlabel("posição no caminho (α na reta, t na curva)", fontsize=13, color=SUAVE)
        ax.set_title(rot, fontsize=15, color=CINZA, loc="left")
        ax.grid(axis="y", color=GRADE)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",")))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=13, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.01))
    fig.text(0.99, -0.06, "média dos 10 pares (faixa: mínimo a máximo)", ha="right", fontsize=11, color=SUAVE)
    fig.savefig(OUT / f"{nome}.png", facecolor="white"); plt.close(fig)

def figura_acuracias(ds="fashion_mnist", nome="fig2_media_x_comite"):
    b = ler("barreiras", ds); b = b[b.conjunto == "teste"]
    com = ler("comite", ds)
    ext = pd.concat([b[b.condicao == "C1"].acuracia_a, b[b.condicao == "C1"].acuracia_b])
    linhas = [("Modelos A e B", ext.mean(), "#B5B5B5"),
              ("Média dos pesos (C1)", b[b.condicao == "C1"].acuracia_media.mean(), LARANJA),
              ("Média com a mesma inicialização (C2)", b[b.condicao == "C2"].acuracia_media.mean(), C2COR),
              ("Média depois de alinhar (C3)", b[b.condicao == "C3"].acuracia_media.mean(), AZUL)]
    if (b.condicao == "C4").any():
        linhas.append(("Meio da curva de Bézier (C4)", b[b.condicao == "C4"].acuracia_media.mean(), VERDE))
    linhas.append(("Comitê de A e B", com.acuracia_comite.mean(), CINZA))
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * len(linhas) + 0.4))
    y = np.arange(len(linhas))[::-1]
    for yi, (rot, v, cor) in zip(y, linhas):
        ax.barh(yi, 100 * v, color=cor, height=0.62)
        ax.text(100 * v + 1, yi, f"{100*v:.1f}%".replace(".", ","), va="center", fontsize=15, color=CINZA, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([l[0] for l in linhas], fontsize=15, color=CINZA)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRADE); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(OUT / f"{nome}.png", facecolor="white"); plt.close(fig)

def figura_largura(ds="fashion_mnist", nome="fig3_largura"):
    b = ler("barreiras", ds); b = b[(b.conjunto == "teste") & b.condicao.isin(["P5-C1", "P5-C3"])]
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    larg = sorted(b.largura.unique()); x = np.log2(larg)
    ext = b[b.condicao == "P5-C1"].groupby("largura")[["acuracia_a", "acuracia_b"]].mean().mean(axis=1)
    ax.plot(x, 100 * ext.values, "--", color=SUAVE, lw=2, label="modelos A e B")
    for cond, cor, rot in (("P5-C3", AZUL, "média depois de alinhar"), ("P5-C1", LARANJA, "média sem alinhar")):
        g = b[b.condicao == cond]
        m = g.groupby("largura").acuracia_media.mean()
        ax.scatter(np.log2(g.largura), 100 * g.acuracia_media, color=cor, s=28, alpha=0.45, lw=0)
        ax.plot(x, 100 * m.values, "-o", color=cor, lw=2.8, ms=7, label=rot)
    ax.set_xticks(x); ax.set_xticklabels([str(l) for l in larg])
    ax.set_xlabel("neurônios por camada oculta", fontsize=13, color=SUAVE)
    ax.set_ylabel("acurácia de teste (%)", fontsize=13, color=SUAVE)
    ax.set_ylim(0, 100); ax.grid(axis="y", color=GRADE)
    ax.legend(frameon=False, fontsize=13, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / f"{nome}.png", facecolor="white"); plt.close(fig)

for f in (figura_curvas, figura_acuracias, figura_largura):
    f()
print(sorted(p.name for p in OUT.glob("*.png")))
