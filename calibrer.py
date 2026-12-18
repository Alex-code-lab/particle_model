"""Comparer la période et la propagation pour plusieurs dégradations et placements."""

import argparse
import csv
from dataclasses import replace
from datetime import datetime

import numpy as np

from analyse.ondes import measure, rings
from analyse.propagation import Fronts
from simuler_vagues_camp_2d import TAPIS, Params, SIMULATIONS_DIR, simulate


def evaluate(p):
    if p.sheet:
        tracker = Fronts(p)
        peak = 0.
        for i, _, field, _, _ in simulate(p):
            tracker.add(i * p.dt, field)
            peak = max(peak, field.mean() * 1e9)
        return dict(tracker.summary(), pic_moyen_nM=peak)
    radii, profile = rings(p.size // p.dx, p.dx)
    traces = np.array([profile(field) for _, _, field, _, _ in simulate(p)])
    times = np.arange(len(traces)) * p.sample
    return measure(times, traces, radii, p.radius)


def compare(p, seeds, target):
    rows = []
    for seed in seeds:
        result = evaluate(replace(p, seed=seed))
        rows.append(dict(k1=p.k1, k_e=p.k_e, seed=seed, **result))
    key = "periode_min" if p.sheet else "periode_centre_min"
    usable = [r for r in rows if r["fronts"] >= 3 and key in r]
    periods = [r[key] for r in usable]
    if periods:
        error = np.mean(np.abs(np.array(periods) - target))
        print(f"k_e = {p.k_e:.2f}   {len(usable)}/{len(rows)} avec fronts   "
              f"période {np.mean(periods):.2f} min   erreur absolue moyenne {error:.2f} min")
    else:
        error = np.inf
        print(f"k_e = {p.k_e:.2f}   aucun tirage avec période et au moins trois fronts")
    return rows, error if len(usable) == len(rows) else np.inf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cible", type=float, default=15, help="Période visée en minutes")
    parser.add_argument("--etape2", action="store_true", help="Comparer les tirages de départs spontanés du tapis immobile")
    parser.add_argument("--ke", nargs="+", type=float)
    args = parser.parse_args()
    if args.etape2:
        base = replace(TAPIS, duration=150)
        grid = [7., 7.3, 7.6, 7.9, 8.2]
    else:
        base = Params(duration=150)
        grid = [3.4, 3.5, 3.55, 3.6, 3.65, 3.7, 3.8, 4.2]
    results, scores = [], {}
    for ke in args.ke or grid:
        rows, scores[ke] = compare(replace(base, k_e=ke), [42, 3, 7, 10], args.cible)
        results.extend(dict(serie="reglage", **row) for row in rows)
    best = min(scores, key=scores.get)
    if np.isfinite(scores[best]):
        print(f"Contrôle sur huit nouveaux tirages pour k_e = {best:g}")
        rows, _ = compare(replace(base, k_e=best), range(100, 108), args.cible)
        results.extend(dict(serie="controle", **row) for row in rows)
    else:
        print("Aucun réglage ne donne une période et trois fronts sur chaque tirage.")
    SIMULATIONS_DIR.mkdir(exist_ok=True)
    prefix = "calibrage_tapis" if args.etape2 else "calibrage"
    file = SIMULATIONS_DIR / datetime.now().strftime(f"{prefix}_%Y-%m-%d_%H-%M-%S_%f.csv")
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in results for k in row)))
        writer.writeheader()
        writer.writerows(results)
    print(file)


if __name__ == "__main__":
    main()
