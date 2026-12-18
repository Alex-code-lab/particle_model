"""Comparaison des deux cinétiques dans les essais sur cellule unique."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

INK = "#162e42"
BLUE = "#276692"
RED = "#bf4925"
GRAY = "#566777"


def plot(folder, curves, dose, bolus):
    fig, grid = plt.subplots(2, 3, figsize=(15, 9.2))
    fig.subplots_adjust(left=.072, right=.97, top=.79, bottom=.105, hspace=.94, wspace=.34)
    fig.text(.028, .937, "Relais du cAMP chez Dictyostelium", color=INK, size=22, weight="bold")
    fig.text(.029, .897, "Une cellule immobile   /   Simulations sans diffusion ni horloge imposée",
             color=GRAY, size=12)
    colors = {"reference": BLUE, "variante": RED}
    handles = [Line2D([], [], lw=3, color=c) for c in colors.values()]
    fig.legend(handles, ["Référence", "Adaptation ajustée"], loc="upper right",
               bbox_to_anchor=(.98, .959), frameon=False, ncol=2, fontsize=12)
    fig.text(.029, .834, f"01    Perfusion à {dose} nM", color=INK, size=15, weight="bold")
    fig.text(.029, .382, "02    Milieu bien mélangé avec dégradation extracellulaire",
             color=INK, size=15, weight="bold")

    a, b, c, d, e, f = grid.flat
    a.axvspan(0, 1, color="#e0eaf1")
    a.text(.072, .95, f"{dose} nM", transform=a.transAxes, ha="center", va="top", color=GRAY, size=9)
    c.axvspan(3, 4, color="#e0eaf1")
    c.text(.26, .12, "3–4 min¹", transform=c.transAxes, color=GRAY, size=10)
    for name, s in curves.items():
        color = colors[name]
        perf, wash = s["perfusion"], s["lavage"]
        doses, bath, pair = s["doses"], s["milieu"], s["double_ajout"]
        a.plot(perf["t_min"], perf["impulsion_1min_intra_uM"], color=color, lw=2.5)
        flux = perf["export_net_uM_min"]
        b.plot(perf["t_min"], flux / flux.max(), color=color, lw=2.5)
        c.plot(wash["lavage_min"], wash[f"Q2_Q1_{dose}_nM"], color=color, lw=2.5)
        d.plot(doses["ajout_nM"], doses["hausse_intra_max_uM"], color=color, lw=2.5)
        e.plot(bath["t_min"], bath["externe_nM"], color=color, lw=2.5)
        e.plot(bath["t_min"], bath["sans_relais_nM"], color=color, ls="--", lw=1.3, alpha=.7)
        f.plot(pair["intervalle_min"], pair["Q2_Q1"], color=color, lw=2.5)
    for ax in (b, c, f):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, 1.06)
    for ax in (c, f):
        ax.axhline(.5, color=GRAY, lw=1, ls=":", zorder=0)
    d.axhline(1, color=GRAY, lw=1, ls=":", zorder=0)
    e.set_yscale("log")
    e.set_yticks([1, 10, 100, 1000], labels=["1", "10", "100", "1 000"])
    e.set_ylim(.3, 1000)
    e.text(.96, .37, "Tirets · décroissance\nsans relais", transform=e.transAxes,
           ha="right", color=GRAY, size=10)
    for ax, title, xlabel, ylabel, left, right in (
        (a, "Impulsion de 1 min", "Temps (min)", "cAMP interne (µM)", 0, 5),
        (b, "Signal maintenu pendant 5 min", "Temps (min)", "Sécrétion nette / pic", 0, 5),
        (c, "Deux stimulations de 5 min", "Lavage entre les stimulations (min)", "Seconde réponse / première", 0, 15),
        (d, "Réponse à un seul ajout", "Ajout externe (nM)", "Hausse maximale interne (µM)", 0, 30),
        (e, f"Amplification après +{bolus} nM", "Temps (min)", "cAMP externe (nM)", 0, 10),
        (f, f"Deux ajouts de +{bolus} nM", "Temps entre les ajouts (min)", "Seconde réponse / première", 3, 25),
    ):
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10, weight="bold")
        ax.set_xlim(left, right)
        if ax in (a, d):
            ax.set_ylim(bottom=0)
        ax.set_xlabel(xlabel, labelpad=6, color=INK, fontsize=10)
        ax.set_ylabel(ylabel, labelpad=7, color=INK, fontsize=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both", length=0, pad=5, colors=GRAY, labelsize=10)
        ax.grid(axis="y", color="#dce4e9", linewidth=.8)
        ax.set_axisbelow(True)
    fig.text(.029, .022, "¹ Demi-récupération mesurée après lavage par Dinauer et coll. (1980), fig. 4.   "
             "Les rapports de réponse comparent les quantités sécrétées après soustraction du témoin.",
             color=GRAY, size=10)
    fig.savefig(folder / "biochimie.png", dpi=150)
    plt.close(fig)
