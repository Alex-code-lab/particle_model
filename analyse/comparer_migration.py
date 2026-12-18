"""Comparer les mêmes tirages sur les tapis immobiles et mobiles."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime

import numpy as np

from analyse.propagation import Fronts
from motilite import Migration
from simuler_vagues_camp_2d import SIMULATIONS_DIR, TAPIS, TAPIS_MOBILE, initiations, simulate

MODES = {
    "fixe": TAPIS,
    "marche": replace(TAPIS_MOBILE, chem_speed=0),
    "couple": TAPIS_MOBILE,
    "compense": replace(TAPIS_MOBILE, compensate_density=True),
}


def evaluate(key):
    mode, seed = key
    p = replace(MODES[mode], seed=seed, duration=150)
    events = initiations(p)
    tracker = Fronts(p)
    migration = Migration(p) if p.stage3 else None
    peak = 0.
    for i, _, field, _, _ in simulate(p, events, migration):
        tracker.add(i * p.dt, field)
        peak = max(peak, field.mean() * 1e9)
    row = dict(mode=mode, seed=seed, tentatives=len(events), pic_moyen_nM=peak, **tracker.summary())
    if migration:
        row.update(migration.summary())
    return row


def plot(file):
    """Relier les résultats obtenus pour les mêmes temps et identités de départ."""
    from matplotlib.figure import Figure

    with file.open() as stream:
        rows = list(csv.DictReader(stream))
    labels = ["Fixe", "Marche\nseule", "Couplage\ncomplet", "Densité\ncompensée"]
    colors = ["#56748d", "#3679a6", "#c24918", "#008176"]
    ink = "#162e42"
    fig = Figure(figsize=(14, 5.5))
    fig.subplots_adjust(left=.055, right=.985, bottom=.22, top=.73, wspace=.23)
    fig.text(.028, .90, "Effet de la migration sur les vagues de cAMP", size=20, color=ink, weight="bold")
    fig.text(.029, .836, f"Tapis de 1 mm²    /    150 minutes    /    {len(rows)//4} tirages par condition",
             size=12, color="#506579")
    for ax, metric, title, first, factor in zip(
        fig.subplots(1, 3), ("periode_min", "projection_front_um_min", "cv_densite_moyen"),
        ("Intervalle médian (min)", "Vitesse vers le signal (µm/min)", "Variation spatiale de densité (%)"),
        (0, 1, 0), (1, 1, 100)
    ):
        matrix = np.array([float(r.get(metric) or (0 if metric == "cv_densite_moyen" else "nan"))
                           for r in rows]).reshape(-1, 4)[:, first:] * factor
        x = np.arange(4-first)
        ax.plot(x, matrix.T, color="#a8bac7", lw=1, marker="o", ms=3, alpha=.72)
        for i, col in enumerate(matrix.T):
            if not np.any(np.isfinite(col)):
                continue
            value = np.nanmean(col)
            ax.scatter(i, value, s=90, c=colors[i+first], zorder=4, edgecolor="white", linewidths=1.5)
            label = "≈ 0" if 0 < abs(value) < .005 else f"{value:.2f}".replace(".", ",")
            ax.annotate(label, (i, value), xytext=(0, 13), ha="center",
                        textcoords="offset points", weight="bold", color=colors[i+first], size=11,
                        bbox=dict(boxstyle="round,pad=.12", fc="white", alpha=.88, ec="none"))
        ax.set_xticks(x, labels[first:], fontsize=10)
        ax.set_title(title, fontsize=12, loc="left", color=ink, weight="bold", pad=12)
        ax.margins(x=.14, y=.19)
        if metric == "cv_densite_moyen":
            ax.set_ylim(bottom=-.2)
        ax.grid(axis="y", color="#e2e8ee")
        ax.tick_params(length=0, pad=6, colors="#445c70")
        ax.spines[:].set_visible(False)
    fig.text(.03, .043, "Chaque ligne grise relie un même tirage. Les points colorés indiquent les moyennes. "
             "La vitesse projetée est mesurée sur les fronts montants.", size=10, color="#506579")
    fig.savefig(file.with_suffix(".png"), dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processus", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(100, 108))
    args = parser.parse_args()
    jobs = [(mode, seed) for seed in args.seeds for mode in MODES]
    with ProcessPoolExecutor(max_workers=args.processus) as pool:
        rows = list(pool.map(evaluate, jobs))
    SIMULATIONS_DIR.mkdir(exist_ok=True)
    file = SIMULATIONS_DIR / datetime.now().strftime("migration_%Y-%m-%d_%H-%M-%S_%f.csv")
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    plot(file)
    for mode in MODES:
        periods = [r["periode_min"] for r in rows if r["mode"] == mode and "periode_min" in r]
        if periods:
            print(f"{mode}   {len(periods)}/{len(args.seeds)} tirages avec période   "
                  f"moyenne des médianes de {np.mean(periods):.2f} min")
        else:
            print(f"{mode}   aucune période estimable")
    print(file)


if __name__ == "__main__":
    main()
