"""Vagues de cAMP avant agrégation, modèle particulaire de Martiel–Goldbeter.

Modèle dérivé de Vidal-Henriquez et Gholami (2019). L'option --etape2
active les tentatives spontanées sur un tapis confluent immobile.
L'option --etape3 ajoute marche, contacts et chimiotaxie.
Temps en minutes, distances en µm. Les concentrations internes au solveur
sont divisées par K_R. Les sorties de concentration sont en mol/L.
"""

import argparse
import csv
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from itertools import chain
from math import isqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from analyse import propagation
from analyse.ondes import measure, plot, plot_front, rings
from biochimie import CANDIDATE, K_R, R0, Kinetics, cell_step, medium_step_coefficients, steps
from motilite import DIAMETER, Migration, compensate, motion_parameters

SIMULATIONS_DIR = Path(__file__).resolve().parent.parent / "simulations"
CELL_SIZE = DIAMETER  # côté d'un site cellulaire, indépendant du maillage de diffusion


@dataclass(frozen=True)
class Params(Kinetics):
    """Valeurs du scénario historique. Pour les étapes 2 et 3, voir TAPIS et TAPIS_MOBILE ci-dessous.

    Afficher les valeurs réellement utilisées avec --etape3 --resume.
    """
    # 1. Surface observée et durée
    size: int = 1000  # Côté du domaine carré périodique (µm).
    cells: int = 4600  # Hors confluence. Aux étapes 2 et 3, le programme calcule (size / 10)².
    seed: int = 42  # Graine des tirages aléatoires, à garder identique pour comparer deux essais.
    duration: float = 500  # Durée totale simulée (min).
    # 2. Grille de calcul du cAMP. Une maille est un petit carré où on calcule une concentration.
    # Sur 1 mm de côté, dx=10 donne 100 × 100 carrés. Avec dx=5, on suit les mêmes
    # cellules sur 200 × 200 carrés. Le diamètre cellulaire reste fixé à 10 µm.
    dx: int = 5#10  # Côté du carré en µm. Valeurs possibles : 1, 2, 5 ou 10.
    sample: float = 0.1  # Intervalle entre deux états enregistrés (min). 0,1 min équivaut à 6 s.
    # 3. Disque central du scénario historique. Inactif aux étapes 2 et 3.
    radius: float = 160  # Rayon du disque central (µm). Zéro désactive le foyer.
    occupancy: float = 0.8  # Fraction initiale de sites occupés dans le disque, de 0 à 1.
    # Active le relais. Si faux, coupe la synthèse induite aux étapes 2 et 3 ou limite l’export au foyer dans le scénario initial.
    relay: bool = True
    # La cinétique commune à la cellule et au tapis est dans biochimie.py.
    diffusion: float = 24000  # Plus ce coefficient est grand, plus le cAMP s’étale vite (µm²/min).
    sigma_center: float | None = None  # Activité de synthèse des cellules du foyer (min⁻¹). None conserve sigma.
    # 4. Qui lance une vague ? Chaque cellule peut être tirée au sort, même plusieurs fois.
    # Une tentative stimule sa production. Elle peut échouer si la cellule récupère encore.
    stage2: bool = False  # Tapis confluent immobile, sans foyer imposé.
    stage3: bool = False  # Tapis initialement confluent avec migration et relais couplés.
    rate: float = 2.0  # Sur 1 mm², une tentative par minute en moyenne, à des instants aléatoires.
    pulse: float = 0.5  # Stimulation d’une cellule pendant 30 s. La durée de la vague dépend du relais.
    # None = tirages pendant toute la simulation. 0 = aucune tentative.
    # 1, 2 ou 3 = un seul groupe central à 1 min, avec 9 s entre cellules, puis plus de tirage.
    starters: int = 3 # | None = None
    # 5. Mouvement. speed1, speed2 et sensitivity ne servent que dans l’ancien mode --mobile.
    mobile: bool = False  # Active les déplacements, automatiquement à l’étape 3.
    move_dt: float = 0.1  # Intervalle entre deux mises à jour des positions (min).
    speed1: float = 0.7  # Vitesse libre de la première population du mode mobile historique (µm/min).
    speed2: float = 0.5  # Vitesse libre de la seconde population du mode mobile historique (µm/min).
    sensitivity: float = 3.0  # Gain de réorientation vers le gradient du mode mobile historique (min⁻¹).
    # Propulsion libre et dérive maximale du tapis mobile en µm/min.
    walk_speed: float = 2.  # Étape 3, vitesse de marche persistante avant contacts (µm/min).
    chem_speed: float = 4.  # Étape 3, dérive maximale vers le cAMP (µm/min). Zéro désactive la chimiotaxie.
    # Étape 3, témoin atténuant l’effet de la densité sur le dépôt à flux total conservé.
    compensate_density: bool = False

    @property
    def sheet(self):
        return self.stage2 or self.stage3

    def __post_init__(self):
        super().__post_init__()
        if self.seed < 0:
            raise ValueError("Utiliser une graine positive ou nulle.")
        if self.size <= 0 or self.size % CELL_SIZE or self.dx <= 0 or CELL_SIZE % self.dx:
            raise ValueError("Le domaine doit être un multiple de 10 µm et dx doit diviser 10.")
        if not 0 < self.cells <= (self.size // CELL_SIZE)**2:
            raise ValueError("Effectif incompatible avec le nombre de sites.")
        if not 0 <= self.radius <= self.size / 2 or not 0 <= self.occupancy <= 1:
            raise ValueError("Rayon ou occupation du centre hors limites.")
        if self.sigma_center is not None and (self.sigma_center < 0 or not self.radius):
            raise ValueError("Le foyer actif nécessite un rayon positif et une synthèse non négative.")
        if self.sheet:
            if self.stage2 == self.stage3 or self.mobile != self.stage3:
                raise ValueError("Le tapis est fixe à l'étape 2 et mobile à l'étape 3.")
            if self.radius or self.cells != (self.size // CELL_SIZE)**2:
                raise ValueError("Le tapis doit être initialement confluent, sans disque central.")
            if self.rate < 0 or self.starters not in (None, 0, 1, 2, 3) or (self.starters or 0) > self.cells:
                raise ValueError("Taux négatif ou nombre de départs hors de 0 à 3.")
            steps(self.pulse, self.dt)
            if self.starters:
                steps(1, self.dt)
            if self.starters and self.starters > 1:
                steps(0.15, self.dt)
        elif not self.relay and not self.radius:
            raise ValueError("Le témoin sans relais nécessite un foyer de rayon positif.")
        if min(self.diffusion, self.speed1, self.speed2, self.walk_speed, self.chem_speed) < 0:
            raise ValueError("Diffusion et vitesses doivent être positives ou nulles.")
        steps(self.sample, self.dt)
        steps(self.duration, self.sample)
        if self.mobile:
            steps(self.move_dt, self.dt)
        if self.stage3:
            steps(self.sample, self.move_dt)
            if self.move_dt > .1 or (self.walk_speed + self.chem_speed) * self.move_dt > CELL_SIZE / 4:
                raise ValueError("Réduire le pas mécanique pour résoudre les déplacements et les contacts.")


# Étape 2 : biochimie de l'étape 1 ajustée pour le tapis. Un pas de calcul dure 3 s.
TAPIS = Params(**asdict(replace(CANDIDATE, dt=.05, K_activation_nM=30, basal=4e-5, k_e=7.6)),
               stage2=True, cells=10000, occupancy=1, radius=0)
TAPIS_MOBILE = replace(TAPIS, stage2=False, stage3=True, mobile=True)


def initiations(p):
    """Liste ordonnée de (pas de début, cellule). Les pas sont numérotés depuis zéro."""
    if not p.sheet:
        return []
    if p.starters is not None:
        # Témoin reproductible, cellules voisines distantes de 10 µm.
        n = p.size // CELL_SIZE
        mid = n // 2 * (n + 1)
        ids = (mid, mid-1, mid-n)
        return [(round((1 + i*.15) / p.dt), j) for i, j in enumerate(ids[:p.starters])
                if 1 + i*.15 < p.duration]
    rate = p.rate * (p.size / 1000)**2
    events = []
    if rate:
        rng = np.random.default_rng(p.seed)
        t = rng.exponential(1 / rate)
        while t < p.duration:
            events.append((int(t / p.dt), int(rng.integers(p.cells))))
            t += rng.exponential(1 / rate)
    return events


def placement(p, rng):
    n = p.size // CELL_SIZE
    sites = (np.indices((n, n)).reshape(2, -1).T + 0.5) * CELL_SIZE
    if p.cells == len(sites):
        return sites
    if p.radius == 0:
        return rng.choice(sites, p.cells, replace=False)
    inside = np.linalg.norm(sites - p.size / 2, axis=1) < p.radius
    count = round(p.occupancy * inside.sum())
    if not 0 <= p.cells - count <= (~inside).sum():
        raise ValueError("Effectif incompatible avec la zone dense. Réduire son rayon ou son occupation.")
    center = rng.choice(sites[inside], count, replace=False)
    outer = rng.choice(sites[~inside], p.cells - count, replace=False)
    return np.vstack([center, outer])


def mapping(pos, p):
    """Fraction du carré de chaque cellule dans chaque maille du tore.

    La même matrice sert à lire le champ et, transposée, à répartir les
    sécrétions. Chaque ligne somme à un, y compris au bord du domaine.
    """
    n = p.size // p.dx
    width = CELL_SIZE // p.dx
    start = (pos - CELL_SIZE / 2) / p.dx
    if width == 1:
        # À la résolution usuelle, quatre poids bilinéaires suffisent, même au bord.
        base = np.floor(start).astype(int)
        x, y = (start - base).T
        a, b = (base % n).T
        c, d = (base + 1).T % n
        weights = np.column_stack(((1-x)*(1-y), (1-x)*y, x*(1-y), x*y))
        cols = np.column_stack((a*n+b, a*n+d, c*n+b, c*n+d))
        return csr_matrix((weights.ravel(), cols.ravel(), np.arange(len(pos)+1)*4),
                          shape=(len(pos), n*n))
    idx = np.floor(start).astype(int)[:, :, None] + np.arange(width + 1)
    left = np.maximum(idx, start[:, :, None])
    right = np.minimum(idx + 1, start[:, :, None] + width)
    w = np.maximum(0, right - left) / width
    weights = w[:, 0, :, None] * w[:, 1, None, :]
    col = (idx[:, 0, :, None] % n) * n + idx[:, 1, None, :] % n
    row, a, b = np.nonzero(weights)
    return csr_matrix((weights[row, a, b], (row, col[row, a, b])), shape=(len(pos), n*n))


def propagator(p):
    """Solution du champ périodique pour une source constante sur un pas."""
    n = p.size // p.dx
    f = np.sin(np.pi * np.fft.fftfreq(n))**2
    # Valeurs propres de -D Laplacien + k_e sur la grille à cinq points.
    rates = p.k_e + 4 * p.diffusion / p.dx**2 * (f[:, None] + f[None, :n//2+1])
    decay, gain = medium_step_coefficients(p, rates)
    return decay, gain * (CELL_SIZE / p.dx)**2


def forces(pos, size):
    """Répulsion sous 8 µm, adhésion entre 8 et 12 µm, bords périodiques."""
    i, j = cKDTree(pos, boxsize=size).query_pairs(12, output_type="ndarray").T
    delta = pos[i] - pos[j]
    delta -= size * np.rint(delta / size)
    d = np.maximum(np.linalg.norm(delta, axis=1), 1e-6)
    strength = np.where(d < 8, 750 * (1 / d - 1 / 8), -25 * (d - 8) / 4)
    pair = delta * (strength / d)[:, None]
    force = np.zeros_like(pos)
    np.add.at(force, i, pair)
    np.add.at(force, j, -pair)
    return force


def move(pos, angle, speed, gamma, previous, read, p, rng):
    """Marche persistante et biais vers le front montant, en géométrie périodique."""
    c = read @ gamma.ravel()
    grad = np.column_stack([
        read @ ((np.roll(gamma, -1, ax) - np.roll(gamma, 1, ax)) / (2 * p.dx)).ravel()
        for ax in (0, 1)
    ])
    # Différence de fraction de récepteurs liés sur un diamètre de cellule.
    contrast = CELL_SIZE * grad / (1 + c[:, None])**2
    direction = np.column_stack([np.cos(angle), np.sin(angle)])
    turn = direction[:, 0] * contrast[:, 1] - direction[:, 1] * contrast[:, 0]
    angle += p.sensitivity * np.where(c > previous, turn, 0) * p.move_dt
    angle += rng.normal(0, np.sqrt(p.move_dt), p.cells)
    velocity = speed[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    pos[:] = (pos + p.move_dt * (velocity + 0.005 * forces(pos, p.size))) % p.size
    return c


def simulate(p, events=None, migration=None):
    """Produit des états échantillonnés sans écrire sur disque."""
    rng = np.random.default_rng(p.seed)
    pos = placement(p, rng)
    # L'activité est attachée aux cellules, même si elles quittent le foyer.
    center = np.linalg.norm(pos - p.size / 2, axis=1) < p.radius
    sigma = p.sigma if p.sigma_center is None else np.where(center, p.sigma_center, p.sigma)
    aligned = not p.mobile and p.dx == CELL_SIZE and p.cells == (p.size // CELL_SIZE)**2
    if not aligned:
        read = mapping(pos, p)
        deposit = read.T
    active_steps = {}
    if p.sheet:
        length = steps(p.pulse, p.dt)
        if events is None:
            events = initiations(p)
        for start, cell in events:
            for i in range(start, start + length):
                active_steps.setdefault(i, []).append(cell)
    # Le témoin historique restreint l'export au foyer. À l'étape 2, seule
    # l'activation par le cAMP est coupée, en conservant les mêmes tentatives.
    respond = p.relay or not p.sheet
    focus_only = not p.relay and not p.sheet
    decay, gain = propagator(p)
    n = p.size // p.dx
    gamma = np.zeros((n, n))
    beta = np.zeros(p.cells)
    r = np.full(p.cells, R0)
    if p.mobile:
        motion = steps(p.move_dt, p.dt)
    if p.stage3:
        migration = migration or Migration(p)
        event_index = 0
    elif p.mobile:
        angle = rng.uniform(-np.pi, np.pi, p.cells)
        pop = rng.permutation(p.cells) < p.cells // 2
        speed = np.where(pop, p.speed1, p.speed2)
        previous = np.zeros(p.cells)

    stride = steps(p.sample, p.dt)
    yield 0, pos.copy(), gamma * K_R, beta * K_R, r
    for step in range(1, steps(p.duration, p.dt) + 1):
        # Décomposition symétrique cellule / champ / cellule.
        active = active_steps.get(step - 1)
        if p.stage3 and active:
            while event_index < len(events) and events[event_index][0] == step - 1:
                start, cell = events[event_index]
                migration.starts.append((round(start * p.dt, 9), cell, *pos[cell]))
                event_index += 1
        local = gamma.ravel() if aligned else read @ gamma.ravel()
        r, beta = cell_step(r, beta, local, p, p.dt / 2, sigma, active, relay=respond)
        secretion = beta * center if focus_only else beta
        source = (secretion if aligned else deposit @ secretion).reshape(n, n)
        if p.stage3 and p.compensate_density:
            source = compensate(source, migration.relative)
        gamma = irfft2(decay * rfft2(gamma) + gain * rfft2(source), s=gamma.shape)
        local = gamma.ravel() if aligned else read @ gamma.ravel()
        r, beta = cell_step(r, beta, local, p, p.dt / 2, sigma, active, relay=respond)
        if p.mobile and step % motion == 0:
            if p.stage3:
                migration.advance(pos, gamma, read)
            else:
                previous = move(pos, angle, speed, gamma, previous, read, p, rng)
            read = mapping(pos, p)
            deposit = read.T
            if p.stage3:
                migration.update_density(read)
        if step % stride == 0:
            yield step, pos.copy(), gamma * K_R, beta * K_R, r


def resume(p):
    """Décrire les réglages effectifs et les tentatives avant de calculer les vagues."""
    n = p.size // p.dx
    print(f"Grille du cAMP : {n} × {n} carrés de {p.dx} µm de côté, une concentration par carré.")
    print(f"Durée : {p.duration:g} min. Calcul toutes les {60*p.dt:g} s, mesure toutes les {60*p.sample:g} s.")
    if not p.sheet:
        print("Scénario historique. Pour le tapis mobile avec départs aléatoires, utiliser --etape3.")
        return
    events = initiations(p)
    if p.starters is None:
        print(f"Départs aléatoires : {p.rate*(p.size/1000)**2:g} tentative(s)/min en moyenne sur tout le tapis.")
    else:
        print(f"Essai unique : {p.starters} cellule(s) au centre, sans tirages ultérieurs.")
    print(f"Graine {p.seed} : {len(events)} tentatives prévues de {60*p.pulse:g} s, "
          f"dont {sum(i == 0 for i, _ in events)} au démarrage.")
    if events:
        first = events[0][0]
        ids = [str(j) for i, j in events if i == first]
        print(f"Premier pas avec stimulation à {first*p.dt:g} min. Identifiants : {', '.join(ids)}.")
    print("Une tentative ne garantit pas une vague. Le relais est " + ("actif." if p.relay else "désactivé."))
    if p.stage3:
        print(f"Marche libre : {p.walk_speed:g} µm/min. Dérive maximale vers le cAMP : {p.chem_speed:g} µm/min.")


def run(p, root, light=False, trajectories=False):
    """Enregistrer les champs et quelques états cellulaires, ou seulement le bilan."""
    start = perf_counter()
    events = initiations(p)
    tracker = propagation.Fronts(p) if p.sheet else None
    if tracker is None:
        radii, profile = rings(p.size // p.dx, p.dx)
    migration = Migration(p) if p.stage3 else None
    states = simulate(p, events, migration)
    initial = next(states)  # vérifier le placement avant de créer le dossier
    folder = root / datetime.now().strftime("simu_%Y-%m-%d_%H-%M-%S_%f")
    folder.mkdir(parents=True)
    metadata = dict(asdict(p), k2=p.off_bound, SPACE_SIZE=p.size, GRID_RESOLUTION=p.dx,
                    N_CELLS_PLACED=p.cells, K_R=K_R, CELL_SIZE=CELL_SIZE,
                    initial_coverage=p.cells / (p.size // CELL_SIZE)**2,
                    light=light, trajectories=trajectories)
    if p.stage3:
        metadata.update(motion_parameters())
    with (folder / "simulation_parameters.txt").open("w") as f:
        for key, value in metadata.items():
            print(f"{key} = {value}", file=f)
    if not light:
        (folder / "fields").mkdir()
        if p.stage3:
            (folder / "positions").mkdir()

    times, profiles, cuts, diagnostics = [], [], [], []
    frames = np.linspace(0, steps(p.duration, p.sample), 6).round().astype(int)
    for i, (step, pos, camp, beta, r) in enumerate(chain([initial], states)):
        t = step * p.dt
        times.append(t)
        if tracker is None:
            profiles.append(profile(camp))
        else:
            tracker.add(t, camp)
        cuts.append(camp[:, camp.shape[1] // 2] * 1e9)
        diagnostics.append((step, t, camp.mean(), camp.max(), beta.mean(), r.mean(), r.min()))
        if not light:
            np.save(folder / "fields" / f"camp_{step}.npy", camp.astype("float32"))
            if p.stage3:
                np.savez(folder / "positions" / f"cellules_{step}.npz", xy=pos.astype("float32"),
                         densite=migration.relative.astype("float16"))
        if trajectories or (not light and i in frames):
            with (folder / "simulation_data.csv").open("a", newline="") as f:
                out = csv.writer(f)
                if i == 0:
                    out.writerow(["frame", "time", "cell_id", "x", "y", "b", "r_T"])
                out.writerows((step, t, j, x, y, beta[j], r[j]) for j, (x, y) in enumerate(pos))

    elapsed = perf_counter() - start
    profiles = np.asarray(profiles)
    if tracker is None:
        result = measure(times, profiles, radii, p.radius)
        np.savetxt(folder / "profils_nM.csv", np.column_stack((times, profiles)),
                   delimiter=",", comments="", fmt="%.9g",
                   header="time," + ",".join(f"r_{x:g}_um" for x in radii))
    else:
        result = dict(tracker.summary(), tentatives=len(events),
                      pic_moyen_nM=max(row[2] for row in diagnostics) * 1e9)
        with (folder / "initiations.csv").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["temps_min", "cell_id", "x_um", "y_um"])
            if p.stage3:
                out.writerows(migration.starts)
            else:
                out.writerows((round(i * p.dt, 9), j, *initial[1][j]) for i, j in events)
        if p.stage3:
            result.update(migration.summary())
            np.savetxt(folder / "mouvement.csv", migration.rows, delimiter=",", comments="", fmt="%.9g",
                       header="t_min,vitesse_um_min,n_front,somme_projection_um_min,somme_vitesse_front_um_min,cv_densite")
        with (folder / "episodes.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=propagation.COLUMNS)
            writer.writeheader()
            writer.writerows(tracker.episodes)
    result["calcul_et_sorties_s"] = elapsed
    with (folder / "field_diagnostics.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "time", "camp_mean", "camp_max", "b_mean", "r_T_mean", "r_T_min"])
        out.writerows(diagnostics)
    if not light:
        with (folder / "field_times.csv").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["iteration", "time"])
            out.writerows(row[:2] for row in diagnostics)
    (folder / "bilan.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Résultats dans {folder}")
    print(f"{elapsed:.2f} s de calcul et d'enregistrement hors figure et bilan.")
    if tracker is not None:
        propagation.plot(folder, times, cuts, diagnostics, tracker, events, light)
        print(f"Tentatives {len(events)}   réponses étendues {result['reponses_etendues']}   "
              f"fronts radiaux confirmés {result['fronts']}")
        if "periode_min" in result:
            print(f"Intervalle médian entre réponses étendues de {result['periode_min']:.2f} min.")
        if result["fronts"]:
            print(f"Vitesse médiane des fronts de {result['vitesse_um_min']:.0f} µm/min.")
        if p.stage3:
            print(f"Vitesse cellulaire moyenne de {result['vitesse_cellules_um_min']:.2f} µm/min.")
            if "projection_front_um_min" in result:
                print(f"Projection sur le gradient au passage du front de {result['projection_front_um_min']:.2f} µm/min.")
        return folder
    plot(folder / "vagues.png", times, profiles, radii, np.asarray(cuts), p.size, result)
    if not light:
        plot_front(folder, np.asarray(times), profiles, radii, p.size)
    if "periode_centre_min" in result:
        print(f"Période médiane au centre : {result['periode_centre_min']:.2f} min")
    else:
        print("Moins de quatre pics au centre. Période non estimée.")
    if result["fronts"]:
        print(f"{result['fronts']} fronts radiaux, vitesse apparente médiane {result['vitesse_um_min']:.0f} µm/min")
    else:
        print("Pas de propagation radiale confirmée depuis le centre.")
    print(f"Pics sur la seconde moitié (nM) : centre {result['pic_centre_nM']:.1f}, "
          f"périphérie {result['pic_bord_nM']:.1f}")
    return folder


def geometry(size, cells, confluent):
    """Calculer l'effectif à partir du côté en µm, ou l'inverse à confluence."""
    if confluent and cells is not None and size is None:
        if cells <= 0:
            raise ValueError("L'effectif doit être positif.")
        size = CELL_SIZE * isqrt(cells)
    if size is None:
        size = Params.size
    sites = (size // CELL_SIZE)**2
    if confluent:
        if cells is not None and cells != sites:
            raise ValueError(f"Un carré confluent de {size} µm contient {sites} cellules. "
                             "Indiquer seulement --taille ou un effectif carré parfait.")
        cells = sites
    elif cells is None:
        cells = round(Params.cells * (size / Params.size)**2)
    return size, cells


def main():
    from analyse.exporter import export, options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="Afficher les réglages et les départs sans lancer la simulation")
    parser.add_argument("--duree", type=float, default=Params.duration, help="Durée en minutes")
    parser.add_argument("--taille", type=int, help="Côté du domaine carré en µm (défaut 1000)")
    parser.add_argument("--cellules", type=int, help="Effectif, par défaut 46 %% des sites")
    parser.add_argument("--confluent", action="store_true", help="Une cellule par site de 10 × 10 µm à t=0")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--etape2", action="store_true", help="Tapis confluent immobile, départs spontanés dispersés")
    stage.add_argument("--etape3", action="store_true", help="Tapis initialement confluent, migration et relais couplés")
    chem = parser.add_mutually_exclusive_group()
    chem.add_argument("--sans-chimiotaxie", dest="chem_speed", action="store_const", const=0.,
                      help="Conserver la marche et les contacts à l'étape 3")
    chem.add_argument("--vitesse-chimio", dest="chem_speed", type=float, help="Dérive maximale en µm/min (étape 3)")
    parser.add_argument("--vitesse-libre", type=float, help="Vitesse de marche en µm/min avant contacts (étape 3)")
    parser.add_argument("--compenser-densite", action="store_true", help="Témoin de l'étape 3 à flux total conservé")
    starts = parser.add_mutually_exclusive_group()
    starts.add_argument("--taux", type=float, help="Tentatives spontanées par mm² et par minute (étapes 2 et 3, défaut 1)")
    starts.add_argument("--depart", type=int, choices=range(4), help="Étapes 2 et 3, essai unique de 0 à 3 cellules voisines")
    parser.add_argument("--seed", type=int, default=Params.seed)
    parser.add_argument("--ke", type=float, help="Dégradation extracellulaire (min⁻¹)")
    parser.add_argument("--k1", type=float, help="Cinétique des récepteurs (min⁻¹)")
    parser.add_argument("--sigma", type=float, help="Activité de synthèse (min⁻¹)")
    parser.add_argument("--sigma-centre", type=float, help="Activité des cellules du disque initial (min⁻¹)")
    parser.add_argument("--rayon", type=float, help="Rayon du disque en µm (16 %% du côté, 0 pour le désactiver)")
    parser.add_argument("--occupation", type=float, help="Fraction de sites occupés dans le disque initial")
    parser.add_argument("--sans-relais", action="store_true", help="Étapes 2 et 3, couper la synthèse induite par le cAMP. Sinon, sécrétion du foyer seul")
    parser.add_argument("--mobile", action="store_true", help="Activer motilité et chimiotaxie")
    parser.add_argument("--leger", action="store_true", help="Sans grilles ni positions individuelles")
    parser.add_argument("--trajectoires", action="store_true", help="Toutes les cellules à chaque échantillon")
    parser.add_argument("--sortie", type=Path, default=SIMULATIONS_DIR)
    options(parser)
    args = parser.parse_args()
    try:
        if args.leger and (args.images or args.video):
            parser.error("Retirer --leger pour exporter les images à partir des grilles.")
        sheet = args.etape2 or args.etape3
        if args.etape2 and args.mobile:
            parser.error("Utiliser --etape3 pour le tapis mobile.")
        if sheet and (args.sigma_centre is not None or args.rayon):
            parser.error("Les étapes 2 et 3 sont sans foyer central imposé.")
        if not sheet and (args.taux is not None or args.depart is not None):
            parser.error("--taux et --depart nécessitent --etape2 ou --etape3.")
        if not args.etape3 and (args.chem_speed is not None or args.vitesse_libre is not None or args.compenser_densite):
            parser.error("Les réglages de la marche et de la chimiotaxie nécessitent --etape3.")
        size, cells = geometry(args.taille, args.cellules, args.confluent or sheet)
        full = cells == (size // CELL_SIZE)**2
        if full and args.occupation not in (None, 1):
            parser.error("Sur un tapis confluent, tous les sites du centre sont occupés.")
        occupancy = Params.occupancy if args.occupation is None else args.occupation
        base = TAPIS_MOBILE if args.etape3 else TAPIS if args.etape2 else Params()
        radius = base.radius * size / Params.size if args.rayon is None else args.rayon
        overrides = dict(k_e=args.ke, k1=args.k1, sigma=args.sigma, rate=args.taux,
                         chem_speed=args.chem_speed, walk_speed=args.vitesse_libre)
        p = replace(base, size=size, cells=cells, duration=args.duree, seed=args.seed,
                    compensate_density=args.compenser_densite,
                    sigma_center=args.sigma_centre, radius=radius, starters=args.depart,
                    occupancy=1 if full else occupancy, mobile=args.mobile or args.etape3, relay=not args.sans_relais,
                    **{k: v for k, v in overrides.items() if v is not None})
        print(f"Domaine de {p.size} × {p.size} µm, {p.cells} cellules, "
              f"occupation initiale {p.cells / (p.size // CELL_SIZE)**2:.2%}.")
        resume(p)
        if args.resume:
            return
        folder = run(p, args.sortie, args.leger, args.trajectoires)
        if args.images or args.video:
            export(folder, args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
