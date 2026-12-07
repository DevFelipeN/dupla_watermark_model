#!/usr/bin/env python3
"""
analise_limiar.py

Gráficos para escolher o limiar da semi-frágil (concordância abaixo do limiar =
imagem alterada), a partir das avaliações que já existem (nada é recalculado):

    1_limiar_taxas         limiar x detecção dos deepfakes e falsos positivos
                           (CelebA-HQ e LFW), dupla e semi-frágil sozinha
    2_distribuicao         histograma da concordância: imagens verdadeiras com
                           ataques benignos x deepfakes
    3_roc                  falso positivo x detecção, com 0,70 / 0,75 / 0,80 marcados
    4_mapa_ataques         falso positivo de cada ataque benigno em cada limiar (dupla)

Deepfakes: só os que a marca detecta (SimSwap, InSwapper, LivePortrait; 200 imagens).
Falsos positivos: média dos 16 ataques benignos (2.000 imagens).

    python analise_limiar.py            # salva PNG e PDF em my_tests/analise_limiar/
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "results")
SAIDA = os.path.join(AQUI, "my_tests", "analise_limiar")

MODELOS = {
    # marca dupla com 60 bits (30 robusta + 30 semi-frágil, cada uma comparada com os próprios bits)
    "Marca dupla": ("marca_dupla_60bits_2000", "lfw_2000_marca_dupla_60bits",
                    "marca_dupla_60bits_deepfakes_200"),
    "Semi-frágil sozinha": ("semifragil_sozinha_2000", "lfw_2000_semifragil_sozinha",
                            "semifragil_sozinha_msg_por_imagem"),
}
DEEPFAKES = ["simswap", "inswapper", "liveportrait"]
LIMIARES = [0.70, 0.75, 0.80]

# paleta categórica padrão (ordem fixa): azul, laranja, verde-água; texto em tons neutros
AZUL, LARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, GRADE = "#1f1f1d", "#5f5e5a", "#e4e2dc"

NOMES_ATAQUES = {
    "none": "Sem ataque", "jpeg_test": "JPEG 75", "jpeg_test_forte50": "JPEG 50", "jpeg_test_forte30": "JPEG 30",
    "blur": "Blur σ 2", "median_blur": "Median 3", "median_blur_forte": "Median 5", "noise": "Ruído 0,02",
    "noise_forte": "Ruído 0,05", "salt_pepper": "S&P 1%", "salt_pepper_forte": "S&P 5%", "dropout": "Dropout 5%",
    "dropout_forte10": "Dropout 10%", "dropout_forte20": "Dropout 20%", "resize": "Resize 0,5", "resize_forte": "Resize 0,3",
}


def carregar(pasta):
    r = pd.read_csv(os.path.join(RES, pasta, "results_per_image.csv"))
    r["c"] = r.Concordancia if r.Concordancia.max() <= 1.01 else r.Concordancia / 100
    return r


def virgula(x, casas=0):
    return f"{x:.{casas}f}".replace(".", ",")


def estilo(ax):
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
    for lado in ["left", "bottom"]:
        ax.spines[lado].set_color(TINTA2)
    ax.tick_params(colors=TINTA2, labelsize=10)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.grid(True, color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)


def taxas(dados, t):
    """(detecção média dos 3 deepfakes, FP CelebA, FP LFW) em % para o limiar t."""
    celeba, lfw, df = dados
    det = (df.c < t).groupby(df.Attack).mean()[DEEPFAKES].mean() * 100
    fp = lambda r: (r.c < t).groupby(r.Attack).mean().mean() * 100
    return det, fp(celeba), fp(lfw)


def rotular_limiares(ax, y):
    """Linhas em 0,70 / 0,75 / 0,80 com o rótulo acima, alinhado para fora (não sobrepõe)."""
    for t, ha in zip(LIMIARES, ["right", "center", "left"]):
        ax.axvline(t, color=TINTA, linewidth=1.2 if t == 0.75 else 1, linestyle="-" if t == 0.75 else "--", alpha=0.8)
        dx = {"right": -0.004, "center": 0, "left": 0.004}[ha]
        ax.text(t + dx, y, virgula(t, 2), ha=ha, va="bottom", fontsize=9, color=TINTA,
                fontweight="bold" if t == 0.75 else "normal")


def salvar(fig, nome):
    for ext in ["png", "pdf"]:
        fig.savefig(os.path.join(SAIDA, f"{nome}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    os.makedirs(SAIDA, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelcolor": TINTA, "text.color": TINTA})
    dados = {}
    for nome, (cel, lfw, df) in MODELOS.items():
        c, l, d = carregar(cel), carregar(lfw), carregar(df)
        dados[nome] = (c[c.Tipo == "benigno"], l[l.Tipo == "benigno"], d[d.Attack.isin(DEEPFAKES)])

    # a concordância anda de 1/30 em 1/30: avalia no meio de cada degrau e nos limiares do texto
    grade = np.unique(np.concatenate([np.arange(15, 31) / 30 - 1 / 60, LIMIARES]))

    # ---------------- 1: limiar x taxas ----------------
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (nome, d) in zip(eixos, dados.items()):
        curvas = np.array([taxas(d, t) for t in grade])
        for k, (rot, cor, mk) in enumerate([("Deepfakes detectados (SimSwap, InSwapper, LivePortrait)", AZUL, "o"),
                                             ("Falsos positivos — CelebA-HQ", LARANJA, "s"),
                                             ("Falsos positivos — LFW", AQUA, "^")]):
            ax.plot(grade, curvas[:, k], color=cor, linewidth=2, marker=mk, markersize=5, label=rot, drawstyle="steps-mid")
        rotular_limiares(ax, 103)
        ax.set_title(nome, loc="left", fontweight="bold")
        ax.set_xlabel("Limiar de concordância (abaixo = imagem alterada)")
        ax.set_xlim(0.55, 0.95)
        ax.set_ylim(0, 110)
        ax.set_yticks(range(0, 101, 20))
        estilo(ax)
    eixos[0].set_ylabel("% das imagens")
    h, l = eixos[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Escolha do limiar: detecção dos deepfakes × falsos positivos", x=0.07, ha="left", fontsize=13)
    salvar(fig, "1_limiar_taxas")

    # ---------------- 2: distribuição da concordância ----------------
    bins = (np.arange(0, 32) - 0.5) / 30
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (nome, (cel, lfw, df)) in zip(eixos, dados.items()):
        pesos = lambda s: np.full(len(s), 100 / len(s))
        ax.hist(cel.c, bins=bins, weights=pesos(cel.c), color=LARANJA, alpha=0.75, label="Verdadeiras + ataques benignos (CelebA-HQ)",
                edgecolor="white", linewidth=1)
        ax.hist(df.c, bins=bins, weights=pesos(df.c), color=AZUL, alpha=0.75, label="Deepfakes (SimSwap, InSwapper, LivePortrait)",
                edgecolor="white", linewidth=1)
        rotular_limiares(ax, 60.5)
        ax.set_title(nome, loc="left", fontweight="bold")
        ax.set_xlabel("Concordância da semi-frágil")
        ax.set_xlim(0.2, 1.02)
        ax.set_ylim(0, 65)
        estilo(ax)
    eixos[0].set_ylabel("% das imagens de cada grupo")
    h, l = eixos[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=9.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Distribuição da concordância: imagens verdadeiras × deepfakes", x=0.07, ha="left", fontsize=13)
    salvar(fig, "2_distribuicao")

    # ---------------- 3: ROC ----------------
    fig, ax = plt.subplots(figsize=(6, 5.2))
    for (nome, d), cor, ls in zip(dados.items(), [AZUL, LARANJA], ["-", "--"]):
        ts = np.arange(0, 32) / 30 + 1e-9
        pts = np.array([taxas(d, t) for t in ts])
        neg, pos = d[0].c.values, d[2].c.values
        auc = (pos[:, None] < neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
        ax.plot(pts[:, 1], pts[:, 0], color=cor, linewidth=2, linestyle=ls, label=f"{nome} (AUC {virgula(auc, 3)})")
        for t, mk in zip(LIMIARES, ["o", "s", "^"]):
            det, fpc, _ = taxas(d, t)
            ax.plot(fpc, det, marker=mk, color=cor, markersize=8, markeredgecolor="white", markeredgewidth=1.5, linestyle="none")
            ax.annotate(virgula(t, 2), (fpc, det), xytext=(6, -12), textcoords="offset points", fontsize=8.5, color=TINTA2)
    ax.set_xlabel("Falsos positivos — CelebA-HQ (%)")
    ax.set_ylabel("Deepfakes detectados (%)")
    ax.set_xlim(0, 20)
    ax.set_ylim(40, 101)
    ax.set_title("Curva ROC (marcadores: limiares 0,70 / 0,75 / 0,80)", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    estilo(ax)
    salvar(fig, "3_roc")

    # ---------------- 4: mapa ataque x limiar (marca dupla) ----------------
    cel, lfw, _ = dados["Marca dupla"]
    fig, eixos = plt.subplots(1, 2, figsize=(9, 6.4), sharey=True)
    for ax, (base, r) in zip(eixos, [("CelebA-HQ", cel), ("LFW", lfw)]):
        m = np.array([[(r[r.Attack == a].c < t).mean() * 100 for t in LIMIARES] for a in NOMES_ATAQUES])
        ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("azul", ["#ffffff", "#9ec5f4", "#2a78d6", "#104281"]),
                  vmin=0, vmax=65, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, virgula(m[i, j], 1), ha="center", va="center", fontsize=8.5,
                        color="white" if m[i, j] > 35 else TINTA)
        ax.set_xticks(range(len(LIMIARES)), [virgula(t, 2) for t in LIMIARES])
        ax.set_yticks(range(len(NOMES_ATAQUES)), list(NOMES_ATAQUES.values()))
        ax.set_title(base, loc="left", fontweight="bold")
        ax.set_xlabel("Limiar")
        ax.tick_params(length=0, colors=TINTA2)
        for lado in ax.spines.values():
            lado.set_visible(False)
    fig.suptitle("Marca dupla: falsos positivos (%) por ataque benigno", x=0.12, ha="left", fontsize=13)
    salvar(fig, "4_mapa_ataques")

    print(f"Figuras em {SAIDA}")


if __name__ == "__main__":
    main()
