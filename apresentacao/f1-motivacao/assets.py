"""Prepara os recursos dos slides da F1 em ``build/`` (fora do git).

- fundos e logos do tema INF/UFG (os mesmos do seminário de PDSI, em ``lib/``);
- figuras esquemáticas da motivação (paisagem de perda e simetria de permutação; a barreira é
  mostrada pelo André, com o par 0 real);
- ``deck_data.json``: acurácias reais dos modelos de C1, de ``dados/modelos_fashion_mnist_C1.csv``
  (cópia da tabela que a F2 gravou no Drive do grupo em 01/12).

Uso (desta pasta)::

    python assets.py
    node build_pptx.js [saida.pptx]
"""
from __future__ import annotations

import csv
import json
import shutil
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402

HERE = Path(__file__).resolve().parent
LIB = HERE / "lib"
OUT = HERE / "build"
UFGBLUE = (0, 114 / 255, 185 / 255)

AZUL, LARANJA, VERDE = "#0072B9", "#C76E00", "#5B8D08"
CINZA, SUAVE = "#212121", "#6B6B6B"

plt.rcParams.update({
    "font.family": ["Calibri", "DejaVu Sans"],
    "font.size": 15,
    "axes.edgecolor": SUAVE,
    "axes.labelcolor": CINZA,
    "xtick.color": SUAVE,
    "ytick.color": SUAVE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 220,
    "savefig.transparent": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})


# --------------------------------------------------------------------------- tema
def fundos_e_logos() -> None:
    # Só os slides de conteúdo: a capa, o sumário e os divisores são do deck do grupo.
    src = pymupdf.open(LIB / "layouts" / "vertical_bg.pdf")
    doc = pymupdf.open()
    page = doc.new_page(width=src[0].rect.width, height=src[0].rect.height)
    page.draw_rect(page.rect, color=None, fill=UFGBLUE)
    page.show_pdf_page(page.rect, src, 0)
    zoom = 1920 / page.rect.width
    page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(OUT / "vertical_bg.png")
    shutil.copy(LIB / "logos" / "INF-compact-white.png", OUT / "INF-compact-white.png")


# --------------------------------------------------------------------------- figuras
def perda_esquematica(x, y):
    """Superfície esquemática: mínimos em A = (-1, 0) e B = (1, 0); a perda sobe no meio da reta."""
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    return 3 * (r - 1) ** 2 + 0.35 * np.sin(th) ** 2 + 1.5 * np.clip(-y, 0, None)


def figura_paisagem() -> None:
    """Só o mapa: dois mínimos A e B, a reta entre eles e o modelo médio (a curva entra com o Matheus)."""
    a, b = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
    t = np.linspace(0, 1, 201)
    reta = (1 - t)[:, None] * a + t[:, None] * b

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    xs, ys = np.meshgrid(np.linspace(-1.8, 1.8, 400), np.linspace(-0.9, 1.7, 300))
    z = perda_esquematica(xs, ys)
    ax.contourf(xs, ys, np.minimum(z, 4), levels=14, cmap="Blues_r", alpha=0.9)
    ax.plot(reta[:, 0], reta[:, 1], "--", color=LARANJA, lw=3)
    for p, nome in ((a, "A"), (b, "B")):
        ax.plot(*p, "o", ms=14, color=CINZA, mec="white", mew=2)
        ax.annotate(nome, p, xytext=(0, -26), textcoords="offset points", ha="center", fontsize=19,
                    fontweight="bold", color="white")
    ax.plot(0, 0, "X", ms=15, color=LARANJA, mec="white", mew=1.5)
    ax.annotate("modelo médio = ?", (0, 0), xytext=(0, -28), textcoords="offset points", ha="center",
                fontsize=15, color="white", fontweight="bold")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_xlabel("pesos (2 das ~930 mil direções) · cor: perda (mais escuro = menor)", fontsize=12, color=SUAVE)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.99, 0.01, "esquema ilustrativo", ha="right", fontsize=11, color=SUAVE, style="italic")
    fig.tight_layout()
    fig.savefig(OUT / "fig_paisagem.png")
    plt.close(fig)


def _mistura(c1: str, c2: str) -> tuple:
    r1, r2 = matplotlib.colors.to_rgb(c1), matplotlib.colors.to_rgb(c2)
    return tuple((u + v) / 2 for u, v in zip(r1, r2))


def figura_permutacao() -> None:
    cores_a = [AZUL, LARANJA, VERDE]
    cores_b = [VERDE, AZUL, LARANJA]                 # os mesmos três neurônios, em outra ordem
    cores_m = [_mistura(u, v) for u, v in zip(cores_a, cores_b)]
    paineis = [("Rede A", cores_a), ("Rede B", cores_b), ("Média posição a posição", cores_m)]

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    ent_y, oc_y = [0.8, 0.5, 0.2], [0.82, 0.5, 0.18]
    for ax, (titulo, cores) in zip(axes, paineis):
        for yo, cor in zip(oc_y, cores):
            for yi in ent_y:
                ax.plot([0.1, 0.5], [yi, yo], color=cor, lw=2.2, alpha=0.85, zorder=1)
            ax.plot([0.5, 0.9], [yo, 0.5], color=cor, lw=2.2, alpha=0.85, zorder=1)
        for yi in ent_y:
            ax.add_patch(plt.Circle((0.1, yi), 0.05, color="#BDBDBD", zorder=2))
        for yo, cor in zip(oc_y, cores):
            ax.add_patch(plt.Circle((0.5, yo), 0.075, color=cor, ec="white", lw=2, zorder=3))
        ax.add_patch(plt.Circle((0.9, 0.5), 0.06, color=CINZA, zorder=2))
        ax.set_xlim(0, 1), ax.set_ylim(0.08, 0.92), ax.set_aspect("equal"), ax.axis("off")
        ax.set_title(titulo, fontsize=17, color=CINZA, fontweight="bold")
    axes[1].text(0.5, -0.04, "mesmos neurônios, outra ordem:\nmesma função", ha="center", va="top", fontsize=14,
                 color=CINZA, transform=axes[1].transAxes)
    axes[0].text(0.5, -0.04, "cada cor = um detector\n(ex.: “gola”, “manga”, “sola”)", ha="center", va="top",
                 fontsize=14, color=CINZA, transform=axes[0].transAxes)
    axes[2].text(0.5, -0.04, "mistura detectores diferentes:\nneurônios “borrados”", ha="center", va="top",
                 fontsize=14, color=LARANJA, fontweight="bold", transform=axes[2].transAxes)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(OUT / "fig_permutacao.png")
    plt.close(fig)


# --------------------------------------------------------------------------- números
def deck_data() -> dict:
    with open(HERE / "dados" / "modelos_fashion_mnist_C1.csv", encoding="utf-8") as f:
        modelos = list(csv.DictReader(f))
    acc = [float(m["acuracia_teste"]) for m in modelos]
    par0 = modelos[0], modelos[1]
    return {
        "c1": {
            "n": len(acc), "acc_media": statistics.mean(acc), "acc_dp": statistics.stdev(acc),
            "acc_min": min(acc), "acc_max": max(acc),
            "par0": [{"id": m["id"], "semente_init": int(m["semente_init"]), "acc": float(m["acuracia_teste"])}
                     for m in par0],
        },
        "parametros": 784 * 512 + 512 + 2 * (512 * 512 + 512) + 512 * 10 + 10,
    }


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fundos_e_logos()
    figura_paisagem()
    figura_permutacao()
    dados = deck_data()
    for nome in ("paisagem", "permutacao"):  # proporção real de cada figura, para o build não distorcer
        pix = pymupdf.Pixmap(str(OUT / f"fig_{nome}.png"))
        dados[f"fig_{nome}_aspecto"] = pix.width / pix.height
    (OUT / "deck_data.json").write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding="utf-8")
    print("recursos em", OUT)
