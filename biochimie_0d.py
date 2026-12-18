"""Étape 1. Excitation, adaptation et récupération du relais de cAMP sur une cellule."""

import argparse
import json
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from biochimie import CANDIDATE, REFERENCE, K_R, R0, cell_step, medium_step_coefficients, steps, synthesis

NM = K_R * 1e9
UM = K_R * 1e6
DOSES = np.array([10, 100, 1000, 10000])  # nM en perfusion
BOLUS = 20  # ajout instantané en nM dans le milieu bien mélangé


def trace(p, state, duration, *, perfused=False):
    """États (r, beta, gamma) aux deux bornes et à chaque pas, essais en parallèle."""
    r, beta, gamma = np.broadcast_arrays(*state)
    n = steps(duration, p.dt)
    history = np.empty((n + 1, 3, *r.shape))
    history[0] = r, beta, gamma
    decay, gain = medium_step_coefficients(p, p.k_e)
    for i in range(1, n + 1):
        if perfused:
            # La perfusion emporte le cAMP exporté et maintient le signal prescrit.
            r, beta = cell_step(r, beta, gamma, p, p.dt, p.sigma)
        else:
            r, beta = cell_step(r, beta, gamma, p, p.dt / 2, p.sigma)
            gamma = decay * gamma + gain * beta
            r, beta = cell_step(r, beta, gamma, p, p.dt / 2, p.sigma)
        history[i] = r, beta, gamma
    return history


def secreted(p, beta, control):
    """Quantité supplémentaire exportée par volume cellulaire, en µM équivalents."""
    return p.k_t * UM * trapezoid(beta - control, dx=p.dt, axis=0)


def crossing(times, response, level):
    """Premier franchissement par interpolation. Aucune extrapolation."""
    hits = np.flatnonzero(response >= level)
    if not len(hits):
        return None
    i = hits[0]
    if i == 0:
        return float(times[0])
    return float(np.interp(level, response[i-1:i+1], times[i-1:i+1]))


def perfusion(p):
    """Deux stimulations identiques de 5 min, séparées par un lavage à 0 nM."""
    basal = synthesis(p.sigma, 0., p.basal) / (p.k_i + p.k_t)
    first = trace(p, (R0, basal, DOSES / NM), 5, perfused=True)
    gaps = np.arange(201) / 10
    # À gamma nul la synthèse est constante. Un seul pas exact par durée de lavage.
    r, b = cell_step(first[-1, 0, :, None], first[-1, 1, :, None], 0., p, gaps, p.sigma)
    second = trace(p, (r, b, DOSES[:, None] / NM), 5, perfused=True)
    control = trace(p, (r, b, 0.), 5, perfused=True)
    q1 = secreted(p, first[:, 1], basal)
    ratio = secreted(p, second[:, 1], control[:, 1]) / q1[:, None]

    # Comparer une impulsion d'une minute et le maintien de la même dose.
    n = steps(1, p.dt)
    short = trace(p, (*first[n, :2, 0], 0.), 4, perfused=True)
    pulse = np.concatenate((first[:n, :, 0], short))
    t = np.arange(len(first)) * p.dt
    r, beta, _ = first[:, :, 0].T
    flux = p.k_t * UM * (beta - basal)
    summary = dict(
        pic_intra_uM=float(UM * beta.max()), temps_pic_min=float(t[flux.argmax()]),
        secretion_residuelle_fraction=float(flux[-1] / flux.max()),
        dose_nM=int(DOSES[0]), export_5min_uM=float(q1[0]),
        recuperation={f"{dose}_nM": dict(
            t50_min=crossing(gaps, y, 0.5), t90_min=crossing(gaps, y, 0.9),
            fraction_apres_30s=float(y[5])) for dose, y in zip(DOSES, ratio)})
    series = dict(
        perfusion=dict(t_min=t, r=r, intra_uM=beta * UM, export_net_uM_min=flux,
                       impulsion_1min_intra_uM=pulse[:, 1] * UM),
        lavage=dict(lavage_min=gaps, **{f"Q2_Q1_{d}_nM": y for d, y in zip(DOSES, ratio)}))
    return summary, series


def compartment(p):
    """Volume local sans diffusion. Aucun forçage après l'ajout extracellulaire."""
    r, b, g = trace(p, (R0, 0., 0.), 60)[-1]
    doses = np.arange(301) / 10
    scan = trace(p, (r, b, g + doses / NM), 10)
    peaks = (scan[:, 1].max(axis=0) - b) * UM
    above = doses[peaks >= 1]  # repère d'analyse, sans effet sur la dynamique
    # Le témoin sans apport doit rester au repos pendant toute la mesure.
    if np.max(np.abs(scan[:, 2, 0] - g)) * NM > 1e-4:
        raise ValueError("Le milieu ne s'est pas stabilisé avant stimulation.")

    single = trace(p, (r, b, g + BOLUS / NM), 35)
    t = np.arange(len(single)) * p.dt
    # Isoler l'effet d'un second ajout en soustrayant la trajectoire à ajout unique.
    gaps = np.arange(3, 25.1, 0.5)
    indices = np.array([steps(gap, p.dt) for gap in gaps])
    r2, b2, g2 = single[indices].T
    second = trace(p, (r2, b2, g2 + BOLUS / NM), 10)
    window = np.arange(len(second))
    control = single[window[:, None] + indices, 1]
    ratio = secreted(p, second[:, 1], control) / secreted(p, single[window, 1], b)

    summary = dict(
        ajout_nM=BOLUS, repos_nM=float(g * NM), pic_externe_nM=float(single[:, 2].max() * NM),
        pic_intra_uM=float(single[:, 1].max() * UM), fin_nM=float(single[-1, 2] * NM),
        premier_ajout_teste_pour_1uM_nM=float(above[0]) if above.size else None,
        recuperation={f"{gap}_min": float(ratio[gaps == gap][0]) for gap in (5, 10, 15, 20)})
    series = dict(
        doses=dict(ajout_nM=doses, hausse_intra_max_uM=peaks),
        milieu=dict(t_min=t, r=single[:, 0], intra_uM=single[:, 1] * UM,
                    externe_nM=single[:, 2] * NM, sans_relais_nM=g * NM + BOLUS * np.exp(-p.k_e*t)),
        double_ajout=dict(intervalle_min=gaps, Q2_Q1=ratio))
    return summary, series


def run(root, dt):
    from analyse.figure_biochimie import plot

    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Le pas de temps doit être positif et fini.")
    steps(0.5, dt)
    folder = root / datetime.now().strftime("biochimie_%Y-%m-%d_%H-%M-%S_%f")
    results, curves = {}, {}
    for name, model in (("reference", REFERENCE), ("variante", CANDIDATE)):
        p = replace(model, dt=dt)
        perf, a = perfusion(p)
        bath, b = compartment(p)
        results[name] = dict(parametres=dict(asdict(p), k2=p.off_bound, K_R_M=K_R),
                             perfusion=perf, milieu=bath)
        curves[name] = a | b
    folder.mkdir(parents=True)
    for name, assays in curves.items():
        for assay, columns in assays.items():
            np.savetxt(folder / f"{name}_{assay}.csv", np.column_stack(list(columns.values())),
                       delimiter=",", comments="", fmt="%.9g", header=",".join(columns))
    (folder / "bilan.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    plot(folder, curves, DOSES[0], BOLUS)
    print(f"Résultats dans {folder}")
    for name, result in results.items():
        perf = result["perfusion"]
        half = perf["recuperation"]["10_nM"]["t50_min"]
        label = "50 % non atteints" if half is None else f"50 % après {half:.2f} min"
        if half == 0:
            label = "déjà ≥ 50 % sans lavage"
        print(f"{name.capitalize()} à 10 nM   sécrétion à 5 min {perf['secretion_residuelle_fraction']:.1%} "
              f"du pic   {label}")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sortie", type=Path,
                         default=Path(__file__).resolve().parent.parent / "simulations" / "temoins")
    parser.add_argument("--dt", type=float, default=REFERENCE.dt, help="Pas en minutes, diviseur de 0,5")
    args = parser.parse_args()
    try:
        run(args.sortie, args.dt)
    except ValueError as exc:
        parser.error(str(exc))
