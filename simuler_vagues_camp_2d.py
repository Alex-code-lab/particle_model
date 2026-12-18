#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Vagues de cAMP chez Dictyostelium en début de famine, en 2D.

Les cellules pionnières émettent des impulsions autonomes. Les cellules
relais répondent au cAMP diffusé et se déplacent sur le domaine périodique.
Les temps sont en minutes, les distances en µm et le cAMP en mol/L.
"""

import math
import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd


# ============================================
# Configuration de l'appareil (GPU si dispo)
# ============================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================
# 1) Paramètres GLOBAUX
# ============================================
SIMULATIONS_DIR = Path(__file__).resolve().parent.parent / "simulations"

# ------------------
# Etat initial
# ------------------
use_saved_state = False
save_new_initial_state = False
save_snapshot_flag = False
use_saved_snap_shot = False

# ------------------
# Espace / Temps
# ------------------
SPACE_SIZE = 1000.0   # taille du domaine de la simulation (microns)
TIME_SIMU = 600.0     # durée de la simulation (minutes)
PLOT_INTERVAL = 1000   # fréquence de traçage/sauvegarde en png
FIELD_DUMP_INTERVAL = 500   # dump des champs .npy toutes les 500 pas = 0.5 min (DELTA_T=0.001)
LOG_EVERY_MVT = 20          # logger 1 pas de mouvement sur 20 dans simulation_data.csv
                            # (1 = tout, 20 = ~0.4 min de resolution, divise le CSV par 20)


delta_t_diff = 0.001
delta_t_prod = 0.005
delta_t_mvt  = 0.02

# ------------------
# Paramètres "physiques" (forces)
# ------------------
MU = 0.005              # coefficient de mobilité — 0 pour valider d'abord la diffusion sans mouvement
F_REP = 1500 # 51.2          # force répulsive maximale
F_ADH = 25 #8.96          # force adhésive maximale
R_EQ = 8.0             # distance d'équilibre (µm) — diamètre réel Dictyostelium ~10 µm → R_EQ ≈ diamètre
R_0 = 12.0            # distance maximale d'interaction (µm) — 1.5 × R_EQ
COEFF_REP = 0.5       # coefficient pour la répulsion
FLUCTUATION_FACTOR = 0

# ------------------
# Paramètres "biochimiques" (cAMP / PDE)
# ------------------
GRID_RESOLUTION = 2.0        # taille d'une case en microns (2 µm → grille 500×500 pour 1000 µm)
D_CAMP = 5000.0              # Diffusion du cAMP (µm²/min)
D_PDE = 50.0                 # Diffusion de la PDE (µm²/min)
rho = 0.0                    # Pas de production basale : toute sécrétion passe par le relais (b > 0)
alpha0 = 5.5e-5              # (inutilisé si rho=0 — conservé pour référence)
J = 0.20                     # perte globale minimale, comme dans le test 1D fonctionnel
PDE_inhibition_threshold = 5.0e-5  # référence pour le réarmement des cellules
k_PDE = 2e4                  # dégradation du cAMP par la PDE

# ------------------
# Martiel–Goldbeter (paramètres cellulaires)
# ------------------
F1_base = 0.6    # taux de désensibilisation (min⁻¹) — réfractaire modéré pour permettre le relais
F2_base = 0.20 #0.15  # taux de réactivation (min⁻¹) — récupération suffisante entre deux vagues
N_HILL = 4       # exposant de Hill : réponse excitable coopérative
K_h = 3e-8       # constante demi-saturation (M) = 30 nM

q_s = 2.0e-5     # production intracellulaire (cAMP/min) — renforce la réponse relais
k_t = 0.9       # dégradation intracellulaire (min^-1)

# ------------------
# Paramètres pour la production extracellulaire de cAMP
# ------------------
K_relay = 8e-5        # gain de sécrétion du cAMP extracellulaire
CAMP_EMISSION_B_FRAC_THRESHOLD = 0.05  # affichage : cellule considérée émettrice si b/bmax >= 5 %

# ------------------
# Paramètres pour la production de PDE
# ------------------
hill_n_PDE = 2
PDE_rate = 3.84e-3
PDE_threshold = 3e-8
PDE_decay = 0.12

# Cellules pionnières / pacemaker de famine
# ------------------
PIONEER_FRACTION = 0.002       # fraction des cellules placées
PIONEER_A_INITIAL = 0.74       # borne supérieure du tirage initial de A
PIONEER_A_MIN = 0.02
PIONEER_A_MAX = 1.0
PIONEER_A_TRIGGER = 0.75       # seuil de déclenchement autonome
PIONEER_A_RESET = 0.04         # remise à zéro après un pulse
PIONEER_A_RECOVERY = 0.050     # récupération un peu accélérée pour retrouver plusieurs pulses dans un test court
PIONEER_PULSE_DURATION = 2.8   # durée d'un pulse autonome (min)
PIONEER_PULSE_STRENGTH = 1.0   # activation AC pendant le pulse
F0_PIONEER_BASE = 0.0          # pas de source tonique : une pionnière pulse puis se tait
F0_RELAY_BASE = 0.0            # cellules relais silencieuses sans stimulation

# Cellules relais activées : une exposition au cAMP les fait entrer durablement
# dans un cycle pulse -> inhibition/récupération -> pulse.
RELAY_CAMP_TRIGGER = K_h
RELAY_REARM_CAMP = 0.2 * K_h
RELAY_REARM_PDE = 0.5 * PDE_inhibition_threshold
RELAY_A_MIN = 0.0
RELAY_A_MAX = 1.0
RELAY_A_TRIGGER = 0.95
RELAY_A_RESET = 0.0
RELAY_A_RECOVERY = 0.35
RELAY_RT_RETRIGGER = 0.8 # 0.65
RELAY_PULSE_DURATION = 0.7 #1.5
RELAY_PULSE_STRENGTH = 1.0

# ------------------
# Paramètres Chimiotaxie
# ------------------
CHI_CHEMO = 20 # 10
ALPHA_CHEMO = 5e4 #2e4
LAMBDA_CHEMO = 10
BETA_CHEMO_DERIV = 0.3     # pondère l'effet de la dérivée du cAMP sur la direction
MIN_CAMP_SENSITIVITY = 1e-9 # 1e-8

# ------------------
# Paramètres population
# ------------------
N_CELLS = 8000  # effectif demandé, limité par la distance minimale de placement

# ------------------
# Condition CFL et pas de temps
# ------------------
# Pas de temps EXTERNE de la boucle : fixe, piloté par la biochimie et le coût
# par cellule (PAS par la diffusion). La diffusion est sous-cyclée (voir ci-dessous).
DELTA_T = delta_t_diff
dt_base = DELTA_T

# Sous-cyclage de la diffusion pour respecter la CFL 2D explicite :
# stabilité du stencil 5 points => D_eff * dt <= 0.25 ; on prend 0.2 (marge 20 %).
# ATTENTION : l'ancienne formule utilisait 0.5 (limite 1D), 2× trop permissive en 2D
# → divergence dès D_CAMP > ~2000. Corrigé ici. D_CAMP élevé ⇒ plusieurs pas internes.
dt_diff_max = 0.2 * (GRID_RESOLUTION ** 2) / max(D_CAMP, D_PDE)
N_DIFF_SUBSTEPS = max(1, int(math.ceil(DELTA_T / dt_diff_max)))
dt_diff_sub = DELTA_T / N_DIFF_SUBSTEPS

# Conversion explicite en int pour éviter toute ambiguïté
ratio_prod      = int(round(delta_t_prod / dt_base))
ratio_mouvement = int(round(delta_t_mvt  / dt_base))

if not math.isclose(delta_t_prod / dt_base, ratio_prod, rel_tol=1e-6):
    print("Attention: delta_t_prod / dt_base n'est pas un entier exact.")

# ------------------
# Paramètres cinétiques (mouvement)
# ------------------
velocity_magnitude_pop1 = 0.7 # 0.25
ECART_TYPE_POP1 = 0.5
NOISE_POP_1 = 1.0
TAU_POP_1 = 5
PERSISTENCE_POP1 = 1.0

velocity_magnitude_pop2 = 0.5 # 0.5
ECART_TYPE_POP2 = 0.2
NOISE_POP_2 = 1.0
TAU_POP_2 = 5
PERSISTENCE_POP2 = 1.0

MIN_DISTANCE_INIT = 1.5 * R_EQ

pop1 = N_CELLS // 2
pop2 = N_CELLS - pop1


# ============================================
# 2) Fonctions utilitaires
# ============================================

def compute_forces_celllist(pos_np, L, Req, R0, Frep, Fadh, coeff_rep):
    """
    Calcule les forces de répulsion et d'adhésion entre voisins à distance
    inférieure à R0, avec des conditions aux limites périodiques.
    """
    N = pos_np.shape[0]
    forces = np.zeros((N, 2), dtype=np.float64)
    pos_wrapped = np.mod(pos_np, L)                      # cKDTree périodique exige [0, L)
    tree = cKDTree(pos_wrapped, boxsize=L)
    pairs = tree.query_pairs(r=R0, output_type='ndarray')  # (P,2), i<j, distinctes
    if len(pairs) == 0:
        return forces

    i = pairs[:, 0]
    j = pairs[:, 1]
    # Vecteur j -> i en image minimale (== coordinates_diff[i,j] de la version pleine)
    dij = pos_np[i] - pos_np[j]
    dij = np.mod(dij + L / 2.0, L) - L / 2.0
    R = np.sqrt((dij ** 2).sum(axis=1))
    R = np.clip(R, 1e-6, None)

    fmag = np.zeros_like(R)
    adh = (R < R0) & (R > Req)
    rep = (R <= Req)
    # Force d’adhésion = -(Fadh/(R0-Req))·(R-Req)  (négatif dans la plage adhésive)
    fmag[adh] = -((Fadh / (R0 - Req)) * R[adh] - Fadh * Req / (R0 - Req))
    fmag[rep] = -Frep * coeff_rep * (1.0 / Req - 1.0 / R[rep])

    unit_ji = dij / R[:, None]              # dirige de j vers i
    f_on_i = fmag[:, None] * unit_ji        # force sur i (== force[i,j]·directions[i,j])
    # Les forces des deux cellules sont opposées.
    np.add.at(forces, i, f_on_i)
    np.add.at(forces, j, -f_on_i)
    return forces


# -------------------------------------
# Fonctions cAMP/PDE (Martiel–Goldbeter)
# -------------------------------------

def diffuse_np(grid, D, dt):
    """
    Diffusion spatiale 2D avec laplacien discret (voisinage 4) et BC périodiques.
    """
    laplacian = (
        np.roll(grid,  1, axis=0) + np.roll(grid, -1, axis=0) +
        np.roll(grid,  1, axis=1) + np.roll(grid, -1, axis=1)
        - 4.0 * grid
    )
    return grid + D * laplacian * dt


# ============================================
# 3) Classes
# ============================================

class CellAgent:
    """
    Représente une cellule Dictyostelium avec :
    - Position et vitesse dans un espace 2D
    - Direction de déplacement avec persistance et bruit
    - État interne Martiel-Goldbeter : AMPc intracellulaire (b), récepteurs actifs (r_T)
    """
    _id_counter = 0

    def __init__(self, position, velocity, velocity_magnitude, space_size,
                 tau, noise, persistence, pop_tag="Unknown"):
        self.id = CellAgent._id_counter
        CellAgent._id_counter += 1

        self.position = position.clone().to(device)
        self.velocity = velocity.clone().to(device)
        self.velocity_magnitude = velocity_magnitude
        self.space_size = space_size
        self.tau = tau
        self.noise = noise
        self.persistence = persistence
        self.direction = torch.nn.functional.normalize(velocity, p=2, dim=0)
        self.pop = pop_tag

        self.b = 0.0
        self.r_T = 1.0
        self.pde_production_level = 0.0
        self.last_cAMP = 0.0
        self.f0_AC = 0.0   # activité basale éventuelle de l'AC
        self.is_pioneer = False
        self.A_pioneer = 0.0
        self.pulse_active = False
        self.pulse_timer = 0.0
        self.relay_activated = False
        self.A_relay = 0.0


class Population:
    """
    Génère une population de cellules avec une distance minimale garantie.
    Utilise un hachage spatial (O(N) moyen) au lieu d'une vérification O(N²).
    """

    def __init__(self, num_cells, space_size, velocity_magnitude, tau, noise,
                 ecart_type, persistence, min_distance, req, pop_tag,
                 existing_cells=None):
        self.num_cells = num_cells
        self.space_size = space_size
        self.velocity_magnitude = velocity_magnitude
        self.tau = tau
        self.noise = noise
        self.ecart_type = ecart_type
        self.persistence = persistence
        self.req = req
        self.min_distance = min_distance
        self.pop_tag = pop_tag
        self.existing_cells = existing_cells if existing_cells is not None else []
        self.cells = []
        self.initialize_cells()

    def initialize_cells(self):
        """
        Place les cellules aléatoirement avec un hachage spatial pour
        vérifier efficacement les distances minimales (O(N) moyen).
        """
        max_attempts = 100
        cell_size = self.min_distance  # côté de chaque case de la grille spatiale
        spatial_hash: dict = {}

        def grid_key(pos):
            return (int(pos[0] / cell_size), int(pos[1] / cell_size))

        def has_conflict(candidate_np):
            gx, gy = grid_key(candidate_np)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for existing_pos in spatial_hash.get((gx + dx, gy + dy), []):
                        if np.linalg.norm(candidate_np - existing_pos) < self.min_distance:
                            return True
            return False

        def register(pos_np):
            key = grid_key(pos_np)
            spatial_hash.setdefault(key, []).append(pos_np)

        # Enregistrer les cellules déjà placées (autres populations)
        for other in self.existing_cells:
            register(other.position.cpu().numpy())

        for _ in range(self.num_cells):
            placed = False
            for _ in range(max_attempts):
                candidate = torch.rand(2, device=device) * self.space_size
                candidate_np = candidate.cpu().numpy()
                if not has_conflict(candidate_np):
                    direction = torch.nn.functional.normalize(
                        torch.empty(2, device=device).uniform_(-1, 1), dim=0
                    )
                    speed = torch.normal(
                        mean=self.velocity_magnitude, std=self.ecart_type, size=(1,)
                    ).item()
                    velocity = direction * speed
                    new_cell = CellAgent(
                        candidate, velocity, speed, self.space_size,
                        self.tau, self.noise, self.persistence, pop_tag=self.pop_tag
                    )
                    self.cells.append(new_cell)
                    register(candidate_np)
                    placed = True
                    break
            if not placed:
                print(f"Avertissement: impossible de placer une cellule "
                      f"dans {self.pop_tag} après {max_attempts} essais.")


# ============================================
# 4) Fonctions de visualisation
# ============================================

def plot_cells_and_fields(cells, camp_grid, pde_grid, iteration, time_now,
                          space_size, path_saving=None):
    """Trace un triptyque : positions des cellules, champ cAMP, champ PDE."""
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)

    ax = axes[0]
    ax.set_title(f"Positions des cellules (t={time_now:.2f} min)")
    ax.set_xlim(0, space_size)
    ax.set_ylim(0, space_size)
    ax.set_aspect('equal')

    xvals_pop1 = [c.position[0].item() for c in cells if c.pop == "Population 1"]
    yvals_pop1 = [c.position[1].item() for c in cells if c.pop == "Population 1"]
    xvals_pop2 = [c.position[0].item() for c in cells if c.pop == "Population 2"]
    yvals_pop2 = [c.position[1].item() for c in cells if c.pop == "Population 2"]
    xvals_pioneer = [c.position[0].item() for c in cells if c.is_pioneer]
    yvals_pioneer = [c.position[1].item() for c in cells if c.is_pioneer]

    b_max = q_s / k_t
    emission_label_added = False
    emitting_x = []
    emitting_y = []
    for cell in cells:
        b_frac = cell.b / b_max if b_max > 0 else 0.0
        emits_camp = cell.pulse_active or (b_frac >= CAMP_EMISSION_B_FRAC_THRESHOLD)
        if emits_camp:
            emitting_x.append(cell.position[0].item())
            emitting_y.append(cell.position[1].item())
            emission_patch = patches.Circle(
                (cell.position[0].item(), cell.position[1].item()),
                R_EQ,
                facecolor='limegreen',
                edgecolor='none',
                alpha=0.25,
                label="Émission cAMP" if not emission_label_added else None,
                zorder=1,
            )
            ax.add_patch(emission_patch)
            emission_label_added = True

    ax.scatter(xvals_pop1, yvals_pop1, s=10, color='blue', alpha=0.6, label="Population 1", zorder=3)
    ax.scatter(xvals_pop2, yvals_pop2, s=10, color='red',  alpha=0.6, label="Population 2", zorder=3)
    if xvals_pioneer:
        ax.scatter(
            xvals_pioneer, yvals_pioneer,
            s=24,
            facecolor='yellow',
            edgecolor='black',
            linewidth=0.4,
            alpha=0.95,
            label="Pionnières",
            zorder=5,
        )
    if emitting_x:
        ax.scatter(
            emitting_x, emitting_y,
            s=34,
            facecolor='none',
            edgecolor='limegreen',
            linewidth=1.0,
            alpha=0.95,
            label="_nolegend_",
            zorder=6,
        )
    for cell in cells:
        circle = patches.Circle(
            (cell.position[0].item(), cell.position[1].item()),
            R_EQ, fill=False, edgecolor='black', linestyle='dotted', alpha=0.5,
            zorder=4,
        )
        ax.add_patch(circle)
    ax.legend()

    extent = [0, space_size, 0, space_size]

    ax1 = axes[1]
    ax1.set_title("Champ de cAMP (échelle log)")
    ax1.set_aspect('equal')
    cAMP_img = ax1.imshow(
        camp_grid.T, origin='lower', extent=extent,
        cmap='viridis', norm=LogNorm(vmin=1e-10, vmax=1e-3)
    )
    plt.colorbar(cAMP_img, ax=ax1, label="Concentration de cAMP (M)", shrink=0.8)

    ax2 = axes[2]
    ax2.set_title("Champ de PDE")
    ax2.set_aspect('equal')
    PDE_img = ax2.imshow(
        pde_grid.T, origin='lower', extent=extent,
        cmap='plasma', vmin=0, vmax=1e-4
    )
    plt.colorbar(PDE_img, ax=ax2, shrink=0.8)

    if path_saving:
        plt.savefig(os.path.join(path_saving, f"frame_{iteration}.png"), dpi=200)
    plt.close(fig)


# ============================================
# 5) Sauvegarde et chargement d'état
# ============================================

def save_simulation_parameters(output_path, timestamp, cells):
    """Enregistre les paramètres et les effectifs effectivement placés."""
    filename = output_path / "simulation_parameters.txt"
    with open(filename, "w") as f:
        f.write("# ============================================\n")
        f.write("# PARAMÈTRES DE SIMULATION\n")
        f.write("# ============================================\n\n")
        f.write(f"timestamp = {timestamp}\n")
        f.write(f"GENERAL_PATH = '{output_path.parent}/'\n")
        f.write(f"PATH = '{output_path}/'\n")
        f.write(f"use_saved_state = {use_saved_state}\n")
        f.write(f"save_new_initial_state = {save_new_initial_state}\n")
        f.write(f"save_snapshot_flag = {save_snapshot_flag}\n")
        f.write(f"use_saved_snap_shot = {use_saved_snap_shot}\n\n")

        f.write(f"SPACE_SIZE = {SPACE_SIZE}\n")
        f.write(f"TIME_SIMU = {TIME_SIMU}\n")
        f.write(f"PLOT_INTERVAL = {PLOT_INTERVAL}\n")
        f.write(f"FIELD_DUMP_INTERVAL = {FIELD_DUMP_INTERVAL}\n")
        f.write(f"LOG_EVERY_MVT = {LOG_EVERY_MVT}\n")
        f.write(f"N_DIFF_SUBSTEPS = {N_DIFF_SUBSTEPS}\n")
        f.write(f"delta_t_diff = {delta_t_diff}\n")
        f.write(f"delta_t_prod = {delta_t_prod}\n")
        f.write(f"delta_t_mvt = {delta_t_mvt}\n")
        f.write(f"DELTA_T = {DELTA_T}\n\n")

        f.write(f"MU = {MU}\n")
        f.write(f"F_REP = {F_REP}\n")
        f.write(f"F_ADH = {F_ADH}\n")
        f.write(f"R_EQ = {R_EQ}\n")
        f.write(f"R_0 = {R_0}\n")
        f.write(f"COEFF_REP = {COEFF_REP}\n")
        f.write(f"FLUCTUATION_FACTOR = {FLUCTUATION_FACTOR}\n\n")

        f.write(f"GRID_RESOLUTION = {GRID_RESOLUTION}\n")
        f.write(f"D_CAMP = {D_CAMP}\n")
        f.write(f"D_PDE = {D_PDE}\n")
        f.write(f"rho = {rho}\n")
        f.write(f"alpha0 = {alpha0}\n")
        f.write(f"J = {J}\n")
        f.write(f"k_PDE = {k_PDE}\n")
        f.write(f"PDE_inhibition_threshold = {PDE_inhibition_threshold}\n")
        f.write(f"PDE_threshold = {PDE_threshold}\n")
        f.write(f"PDE_rate = {PDE_rate}\n")
        f.write(f"PDE_decay = {PDE_decay}\n")
        f.write(f"hill_n_PDE = {hill_n_PDE}\n\n")

        f.write(f"F1_base = {F1_base}\n")
        f.write(f"F2_base = {F2_base}\n")
        f.write(f"N_HILL = {N_HILL}\n")
        f.write(f"K_h = {K_h}\n")
        f.write(f"q_s = {q_s}\n")
        f.write(f"k_t = {k_t}\n")
        f.write(f"K_relay = {K_relay}\n")
        f.write(f"CAMP_EMISSION_B_FRAC_THRESHOLD = {CAMP_EMISSION_B_FRAC_THRESHOLD}\n\n")
        f.write(f"PIONEER_FRACTION = {PIONEER_FRACTION}\n")
        f.write(f"PIONEER_A_INITIAL = {PIONEER_A_INITIAL}\n")
        f.write(f"PIONEER_A_MIN = {PIONEER_A_MIN}\n")
        f.write(f"PIONEER_A_MAX = {PIONEER_A_MAX}\n")
        f.write(f"PIONEER_A_TRIGGER = {PIONEER_A_TRIGGER}\n")
        f.write(f"PIONEER_A_RESET = {PIONEER_A_RESET}\n")
        f.write(f"PIONEER_A_RECOVERY = {PIONEER_A_RECOVERY}\n")
        f.write(f"PIONEER_PULSE_DURATION = {PIONEER_PULSE_DURATION}\n")
        f.write(f"PIONEER_PULSE_STRENGTH = {PIONEER_PULSE_STRENGTH}\n")
        f.write(f"F0_PIONEER_BASE = {F0_PIONEER_BASE}\n")
        f.write(f"F0_RELAY_BASE = {F0_RELAY_BASE}\n\n")

        f.write(f"RELAY_CAMP_TRIGGER = {RELAY_CAMP_TRIGGER}\n")
        f.write(f"RELAY_REARM_CAMP = {RELAY_REARM_CAMP}\n")
        f.write(f"RELAY_REARM_PDE = {RELAY_REARM_PDE}\n")
        f.write(f"RELAY_A_MIN = {RELAY_A_MIN}\n")
        f.write(f"RELAY_A_MAX = {RELAY_A_MAX}\n")
        f.write(f"RELAY_A_TRIGGER = {RELAY_A_TRIGGER}\n")
        f.write(f"RELAY_A_RESET = {RELAY_A_RESET}\n")
        f.write(f"RELAY_A_RECOVERY = {RELAY_A_RECOVERY}\n")
        f.write(f"RELAY_RT_RETRIGGER = {RELAY_RT_RETRIGGER}\n")
        f.write(f"RELAY_PULSE_DURATION = {RELAY_PULSE_DURATION}\n")
        f.write(f"RELAY_PULSE_STRENGTH = {RELAY_PULSE_STRENGTH}\n\n")

        f.write(f"N_CELLS = {N_CELLS}\n")
        f.write(f"N_CELLS_PLACED = {len(cells)}\n")
        f.write(f"N_PIONEERS_PLACED = {sum(c.is_pioneer for c in cells)}\n")
        f.write(f"MIN_DISTANCE_INIT = {MIN_DISTANCE_INIT}\n\n")

        f.write(f"velocity_magnitude_pop1 = {velocity_magnitude_pop1}\n")
        f.write(f"ECART_TYPE_POP1 = {ECART_TYPE_POP1}\n")
        f.write(f"NOISE_POP_1 = {NOISE_POP_1}\n")
        f.write(f"TAU_POP_1 = {TAU_POP_1}\n")
        f.write(f"PERSISTENCE_POP1 = {PERSISTENCE_POP1}\n")
        f.write(f"velocity_magnitude_pop2 = {velocity_magnitude_pop2}\n")
        f.write(f"ECART_TYPE_POP2 = {ECART_TYPE_POP2}\n")
        f.write(f"NOISE_POP_2 = {NOISE_POP_2}\n")
        f.write(f"TAU_POP_2 = {TAU_POP_2}\n")
        f.write(f"PERSISTENCE_POP2 = {PERSISTENCE_POP2}\n\n")

        f.write(f"CHI_CHEMO = {CHI_CHEMO}\n")
        f.write(f"ALPHA_CHEMO = {ALPHA_CHEMO}\n")
        f.write(f"LAMBDA_CHEMO = {LAMBDA_CHEMO}\n")
        f.write(f"BETA_CHEMO_DERIV = {BETA_CHEMO_DERIV}\n")
        f.write(f"MIN_CAMP_SENSITIVITY = {MIN_CAMP_SENSITIVITY}\n")
        f.write(f"pop1 = {pop1}\n")
        f.write(f"pop2 = {pop2}\n\n")
        f.write("# Fin des paramètres de simulation.\n")

    print(f"Paramètres sauvegardés dans '{filename}'.\n")


def save_initial_state(cells, filename="initial_state.pkl"):
    """Sauvegarde l'état initial des cellules."""
    state_data = [
        {
            'id': cell.id,
            'position': cell.position.cpu().numpy(),
            'velocity': cell.velocity.cpu().numpy(),
            'direction': cell.direction.cpu().numpy(),
            'velocity_magnitude': cell.velocity_magnitude,
            'b': cell.b,
            'r_T': cell.r_T,
            'pop': cell.pop,
            'f0_AC': cell.f0_AC,
            'is_pioneer': cell.is_pioneer,
            'A_pioneer': cell.A_pioneer,
            'pulse_active': cell.pulse_active,
            'pulse_timer': cell.pulse_timer,
            'relay_activated': cell.relay_activated,
            'A_relay': cell.A_relay,
        }
        for cell in cells
    ]
    with open(filename, "wb") as f:
        pickle.dump(state_data, f)
    print(f"État initial sauvegardé dans '{filename}'")


def load_initial_state(filename="initial_state.pkl"):
    """Charge un état initial enregistré et recrée les cellules."""
    with open(filename, "rb") as f:
        state_data = pickle.load(f)
    loaded_cells = []
    for data in state_data:
        cell = CellAgent(
            position=torch.tensor(data['position'], dtype=torch.float, device=device),
            velocity=torch.tensor(data['velocity'], dtype=torch.float, device=device),
            velocity_magnitude=data['velocity_magnitude'],
            space_size=SPACE_SIZE,
            tau=TAU_POP_1 if data['pop'] == "Population 1" else TAU_POP_2,
            noise=NOISE_POP_1 if data['pop'] == "Population 1" else NOISE_POP_2,
            persistence=PERSISTENCE_POP1 if data['pop'] == "Population 1" else PERSISTENCE_POP2,
            pop_tag=data['pop'],
        )
        cell.direction = torch.tensor(data['direction'], dtype=torch.float, device=device)
        cell.b = data['b']
        cell.r_T = data['r_T']
        cell.f0_AC = data.get('f0_AC', 0.0)
        cell.is_pioneer = data.get('is_pioneer', False)
        cell.A_pioneer = data.get('A_pioneer', PIONEER_A_INITIAL if cell.is_pioneer else 0.0)
        cell.pulse_active = data.get('pulse_active', False)
        cell.pulse_timer = data.get('pulse_timer', 0.0)
        cell.relay_activated = data.get('relay_activated', False)
        cell.A_relay = data.get('A_relay', 0.0)
        loaded_cells.append(cell)
    print(f"État initial chargé depuis '{filename}'")
    return loaded_cells


def save_snapshot(time, iteration, cells, camp_grid, pde_grid,
                  positions, directions, data_log, path, filename="snapshot.pkl"):
    """Sauvegarde un snapshot complet de l'état de la simulation."""
    snapshot_data = {
        "time": time,
        "iteration": iteration,
        "cells": [],
        "camp_grid": camp_grid,
        "pde_grid": pde_grid,
        "positions": positions.cpu().numpy() if torch.is_tensor(positions) else positions,
        "directions": directions.cpu().numpy() if torch.is_tensor(directions) else directions,
        "data_log": data_log,
    }
    for cell in cells:
        snapshot_data["cells"].append({
            "id": cell.id,
            "position": cell.position.cpu().numpy(),
            "velocity": cell.velocity.cpu().numpy(),
            "direction": cell.direction.cpu().numpy(),
            "velocity_magnitude": cell.velocity_magnitude,
            "b": cell.b,
            "r_T": cell.r_T,
            "pop": cell.pop,
            "pde_production_level": cell.pde_production_level,
            "f0_AC": cell.f0_AC,
            "is_pioneer": cell.is_pioneer,
            "A_pioneer": cell.A_pioneer,
            "pulse_active": cell.pulse_active,
            "pulse_timer": cell.pulse_timer,
            "relay_activated": cell.relay_activated,
            "A_relay": cell.A_relay,
        })
    path_file = os.path.join(path, filename)
    with open(path_file, "wb") as f:
        pickle.dump(snapshot_data, f)
    print(f"Snapshot sauvegardé dans {path_file}")


def load_snapshot(path=SIMULATIONS_DIR, filename="snapshot.pkl"):
    """Charge un snapshot complet de la simulation."""
    filepath = os.path.join(path, filename)
    with open(filepath, "rb") as f:
        snapshot_data = pickle.load(f)

    time       = snapshot_data["time"]
    iteration  = snapshot_data["iteration"]
    camp_grid  = snapshot_data["camp_grid"]   # grilles restaurées — ne pas écraser
    pde_grid   = snapshot_data["pde_grid"]
    data_log   = snapshot_data["data_log"]
    positions  = torch.tensor(snapshot_data["positions"],  device=device, dtype=torch.float)
    directions = torch.tensor(snapshot_data["directions"], device=device, dtype=torch.float)

    cells = []
    for cell_data in snapshot_data["cells"]:
        cell = CellAgent(
            position=torch.tensor(cell_data["position"], device=device, dtype=torch.float),
            velocity=torch.tensor(cell_data["velocity"], device=device, dtype=torch.float),
            velocity_magnitude=cell_data["velocity_magnitude"],
            space_size=SPACE_SIZE,
            tau=TAU_POP_1 if cell_data["pop"] == "Population 1" else TAU_POP_2,
            noise=NOISE_POP_1 if cell_data["pop"] == "Population 1" else NOISE_POP_2,
            persistence=PERSISTENCE_POP1 if cell_data["pop"] == "Population 1" else PERSISTENCE_POP2,
            pop_tag=cell_data["pop"],
        )
        cell.direction = torch.tensor(cell_data["direction"], device=device, dtype=torch.float)
        cell.b = cell_data["b"]
        cell.r_T = cell_data["r_T"]
        cell.pde_production_level = cell_data["pde_production_level"]
        cell.f0_AC = cell_data.get("f0_AC", 0.0)
        cell.is_pioneer = cell_data.get("is_pioneer", False)
        cell.A_pioneer = cell_data.get("A_pioneer", PIONEER_A_INITIAL if cell.is_pioneer else 0.0)
        cell.pulse_active = cell_data.get("pulse_active", False)
        cell.pulse_timer = cell_data.get("pulse_timer", 0.0)
        cell.relay_activated = cell_data.get("relay_activated", False)
        cell.A_relay = cell_data.get("A_relay", 0.0)
        cells.append(cell)

    print(f"Snapshot chargé depuis {filepath}")
    return time, iteration, cells, camp_grid, pde_grid, positions, directions, data_log


# ============================================
# 6) Boucle principale de simulation
# ============================================

def main():
    print(f"Appareil : {device}, threads : {torch.get_num_threads()}")
    print(f"Cellules demandées : {N_CELLS}")
    print(f"Diffusion : {N_DIFF_SUBSTEPS} sous-pas de {dt_diff_sub:.2e} min")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_path = SIMULATIONS_DIR / f"simu_{timestamp}"
    output_path.mkdir(parents=True, exist_ok=False)
    print(f"Dossier de simulation créé : {output_path}")
    n_steps = int(TIME_SIMU / DELTA_T)
    save_snapshot_pending = save_snapshot_flag

    # --------------------------------------------------
    # Initialisation : snapshot ou état neuf
    # --------------------------------------------------
    if use_saved_snap_shot:
        (time, iteration, cells, camp_grid, pde_grid,
         positions, directions, data_log) = load_snapshot(
            path=SIMULATIONS_DIR, filename="snapshot.pkl"
        )
        print(f"Reprise à l'itération {iteration}, t={time:.4f} min")

        GRID_SIZE = int(np.ceil(SPACE_SIZE / GRID_RESOLUTION))
        # Les grilles camp_grid et pde_grid proviennent du snapshot — ne pas les réinitialiser
        D_camp_eff = D_CAMP / GRID_RESOLUTION**2  # formule correcte : D_phys/Δx² (laplacien en indices grille)
        D_pde_eff  = D_PDE  / GRID_RESOLUTION**2
        positions  = torch.stack([c.position  for c in cells])
        directions = torch.stack([c.direction for c in cells])
        v0 = torch.tensor([c.velocity_magnitude for c in cells],
                          device=device).unsqueeze(1)

    else:
        if use_saved_state:
            cells = load_initial_state(SIMULATIONS_DIR / "initial_state.pkl")
        else:
            CellAgent._id_counter = 0
            population1 = Population(
                num_cells=pop1,
                space_size=SPACE_SIZE,
                velocity_magnitude=velocity_magnitude_pop1,
                ecart_type=ECART_TYPE_POP1,
                persistence=PERSISTENCE_POP1,
                min_distance=MIN_DISTANCE_INIT,
                pop_tag="Population 1",
                tau=TAU_POP_1,
                noise=NOISE_POP_1,
                req=R_EQ,
            )
            population2 = Population(
                num_cells=pop2,
                space_size=SPACE_SIZE,
                velocity_magnitude=velocity_magnitude_pop2,
                ecart_type=ECART_TYPE_POP2,
                persistence=PERSISTENCE_POP2,
                min_distance=MIN_DISTANCE_INIT,
                pop_tag="Population 2",
                tau=TAU_POP_2,
                noise=NOISE_POP_2,
                req=R_EQ,
                existing_cells=population1.cells,
            )
            cells = population1.cells + population2.cells
            if save_new_initial_state:
                save_initial_state(cells, SIMULATIONS_DIR / "initial_state.pkl")

        # ---- Initialisation biologique : état de famine ----
        # Toutes les cellules partent du silence (b=0). Les pionnières déclenchent
        # par A_pioneer, sans production constitutive permanente.
        rng_bio = np.random.default_rng(seed=0)
        for cell in cells:
            cell.b   = 0.0
            cell.r_T = float(rng_bio.uniform(0.8, 1.0))  # sensibilité variable (hétérogénéité de famine)

        # ---- Cellules pionnières : pacemakers autonomes discrets ----
        # Elles ne sont plus des sources toniques continues.
        # Leur variable A_pioneer monte lentement, déclenche un pulse court,
        # puis redescend : repos -> pulse -> réfractaire -> récupération.
        N_PIONEER = max(1, int(round(PIONEER_FRACTION * len(cells))))
        N_PIONEER = min(N_PIONEER, len(cells))

        rng_pio = np.random.default_rng(seed=42)
        pioneer_indices = rng_pio.choice(len(cells), size=N_PIONEER, replace=False)

        for cell in cells:
            cell.f0_AC = F0_RELAY_BASE
            cell.is_pioneer = False
            cell.A_pioneer = 0.0
            cell.pulse_active = False
            cell.pulse_timer = 0.0
            cell.relay_activated = False
            cell.A_relay = 0.0

        for idx in pioneer_indices:
            cells[idx].is_pioneer = True
            cells[idx].f0_AC = F0_PIONEER_BASE
            cells[idx].A_pioneer = float(rng_pio.uniform(PIONEER_A_MIN, PIONEER_A_INITIAL))  # ex. [0.02, 0.74]

            cells[idx].pulse_active = False
            cells[idx].pulse_timer = 0.0
            cells[idx].b = 0.0
            cells[idx].r_T = float(rng_pio.uniform(0.8, 1.0))
            cells[idx].relay_activated = False
            cells[idx].A_relay = 0.0

        print(f"Nombre de cellules placées = {len(cells)}")
        print(f"Nombre de cellules pionnières = {N_PIONEER}")
        print("IDs pionnières :", [cells[i].id for i in pioneer_indices[:20]])
        print("A pionnières initiales :", [round(cells[i].A_pioneer, 3) for i in pioneer_indices[:20]])

        GRID_SIZE = int(np.ceil(SPACE_SIZE / GRID_RESOLUTION))
        print("GRID_SIZE =", GRID_SIZE)
        D_camp_eff = D_CAMP / GRID_RESOLUTION**2  # formule correcte : D_phys/Δx² (laplacien en indices grille)
        D_pde_eff  = D_PDE  / GRID_RESOLUTION**2

        # Départ du silence absolu : cAMP=0 partout (rho=0, aucune production basale)
        camp_grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        pde_grid  = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)

        time      = 0.0
        iteration = 0
        data_log  = []

        positions  = torch.stack([c.position  for c in cells])
        directions = torch.stack([c.direction for c in cells])
        v0 = torch.tensor([c.velocity_magnitude for c in cells],
                          device=device).unsqueeze(1)

    save_simulation_parameters(output_path, timestamp, cells)

    # --------------------------------------------------
    # Précomputation du noyau gaussien (constant, calculé une seule fois)
    # --------------------------------------------------
    R_kernel     = max(1, int(R_EQ / GRID_RESOLUTION))
    sigma_kernel = float(R_kernel)   # GRID_RESOLUTION = 1.0 → sigma = R_kernel
    gauss_kernel = np.zeros((2 * R_kernel + 1, 2 * R_kernel + 1), dtype=np.float64)
    for di in range(-R_kernel, R_kernel + 1):
        for dj in range(-R_kernel, R_kernel + 1):
            gauss_kernel[di + R_kernel, dj + R_kernel] = math.exp(
                -(di**2 + dj**2) / (2 * sigma_kernel**2)
            )
    gauss_kernel /= gauss_kernel.sum()

    # --------------------------------------------------
    # CSV en écriture incrémentale (évite l'accumulation en RAM)
    # --------------------------------------------------
    csv_path = os.path.join(output_path, "simulation_data.csv")
    csv_header_written = os.path.exists(csv_path)
    # Seuil de flush : dès qu'on a accumulé PLOT_INTERVAL pas de mouvement
    # flush_threshold = PLOT_INTERVAL * len(cells)
    flush_threshold = min(PLOT_INTERVAL * len(cells), 200_000)   # plafonne à ~150 Mo


    # --------------------------------------------------
    # Dump des champs cAMP/PDE en .npy (cadence dédiée)
    # --------------------------------------------------
    fields_dir = os.path.join(output_path, "fields")
    os.makedirs(fields_dir, exist_ok=True)
    field_times_path = os.path.join(output_path, "field_times.csv")
    field_times_header_written = os.path.exists(field_times_path)


    # Tenseurs constants pour autovel vectorisé (invariants sur toute la simulation)
    tau_t   = torch.tensor([c.tau   for c in cells], device=device, dtype=torch.float)  # (N,)
    noise_t = torch.tensor([c.noise for c in cells], device=device, dtype=torch.float)  # (N,)

    # Variables pionnières / pacemaker par cellule
    f0_arr = np.array([getattr(c, 'f0_AC', 0.0) for c in cells], dtype=np.float64)
    is_pioneer_arr = np.array([getattr(c, 'is_pioneer', False) for c in cells], dtype=bool)
    f0_arr[is_pioneer_arr] = F0_PIONEER_BASE
    A_pioneer_arr = np.array([getattr(c, 'A_pioneer', 0.0) for c in cells], dtype=np.float64)
    pulse_active_arr = np.array([getattr(c, 'pulse_active', False) for c in cells], dtype=bool)
    pulse_timer_arr = np.array([getattr(c, 'pulse_timer', 0.0) for c in cells], dtype=np.float64)
    relay_activated_arr = np.array([getattr(c, 'relay_activated', False) for c in cells], dtype=bool)
    A_relay_arr = np.array([getattr(c, 'A_relay', 0.0) for c in cells], dtype=np.float64)
    relay_activated_arr[is_pioneer_arr] = False
    A_relay_arr[is_pioneer_arr] = 0.0

    # Diagnostics champ/réaction : permet de voir si la production dépasse encore la dégradation.
    diagnostics_path = os.path.join(output_path, "field_diagnostics.csv")
    diagnostics_header_written = os.path.exists(diagnostics_path)
    last_camp_prod_rate_mean = 0.0
    last_pde_prod_rate_mean = 0.0
    last_camp_deg_rate_mean = 0.0
    last_pde_decay_rate_mean = 0.0

    # ======================================================
    # Boucle principale
    # ======================================================
    while iteration < n_steps:

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # (a) Production de cAMP et PDE — vectorisée avec NumPy
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if iteration % ratio_prod == 0:
            cAMP_production_grid = np.zeros_like(camp_grid)
            PDE_production_grid  = np.zeros_like(pde_grid)

            # Positions de toutes les cellules sur la grille (batch numpy)
            pos_np   = positions.cpu().numpy()
            x_indices = (pos_np[:, 0] / GRID_RESOLUTION).astype(int)
            y_indices = (pos_np[:, 1] / GRID_RESOLUTION).astype(int)

            valid = (
                (x_indices >= 0) & (x_indices < GRID_SIZE) &
                (y_indices >= 0) & (y_indices < GRID_SIZE)
            )
            xi = x_indices[valid]
            yi = y_indices[valid]

            # Valeurs locales (lecture vectorisée)
            cAMP_local_arr = camp_grid[xi, yi].astype(np.float64)

            b_arr_prod = np.array([c.b for c in cells], dtype=np.float64)[valid]
            b_max      = q_s / k_t

            # La PDE intervient dans la dégradation et le réarmement.
            # La sécrétion est répartie sur la surface des mailles.
            cAMP_brut_arr = (rho * alpha0 + K_relay * (b_arr_prod / b_max)) * delta_t_prod / (GRID_RESOLUTION ** 2)

            # Production de PDE vectorisée — même raisonnement : taux × delta_t_prod
            # Bug corrigé : sans ce facteur dt, la PDE s'accumule ~200× trop vite
            # En 2D, la production de PDE est elle aussi déposée sur une surface de grille.
            denom_pde = PDE_threshold ** hill_n_PDE + cAMP_local_arr ** hill_n_PDE
            PDE_brut_arr = np.where(
                denom_pde > 0,
                PDE_rate * cAMP_local_arr ** hill_n_PDE / denom_pde,
                0.0
            ) * delta_t_prod / (GRID_RESOLUTION ** 2)

            # Distribution gaussienne via np.add.at (scatter vectorisé)
            for di in range(-R_kernel, R_kernel + 1):
                for dj in range(-R_kernel, R_kernel + 1):
                    w = gauss_kernel[di + R_kernel, dj + R_kernel]
                    if w == 0.0:
                        continue
                    nx = np.clip(xi + di, 0, GRID_SIZE - 1)
                    ny = np.clip(yi + dj, 0, GRID_SIZE - 1)
                    np.add.at(cAMP_production_grid, (nx, ny), cAMP_brut_arr * w)
                    np.add.at(PDE_production_grid,  (nx, ny), PDE_brut_arr  * w)

            last_camp_prod_rate_mean = float(cAMP_production_grid.mean() / delta_t_prod)
            last_pde_prod_rate_mean = float(PDE_production_grid.mean() / delta_t_prod)

            camp_grid = (camp_grid + cAMP_production_grid).astype(np.float32)
            pde_grid  = (pde_grid  + PDE_production_grid).astype(np.float32)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # (b) Diffusion + dégradation
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Sous-cyclage : N_DIFF_SUBSTEPS petits pas internes (CFL 2D) par pas externe.
        # Le travail par cellule (étapes a, c, d) reste cadencé à DELTA_T ; seule la
        # diffusion de grille (bon marché) se répète, ce qui rend D_CAMP élevé abordable.
        for _ in range(N_DIFF_SUBSTEPS):
            camp_grid = diffuse_np(camp_grid, D_camp_eff, dt_diff_sub)
            pde_grid  = diffuse_np(pde_grid,  D_pde_eff,  dt_diff_sub)

        cAMP_degradation_rate_grid = J * camp_grid + k_PDE * pde_grid * camp_grid
        PDE_decay_rate_grid = PDE_decay * pde_grid
        last_camp_deg_rate_mean = float(cAMP_degradation_rate_grid.mean())
        last_pde_decay_rate_mean = float(PDE_decay_rate_grid.mean())

        camp_grid -= cAMP_degradation_rate_grid * DELTA_T
        # La PDE est une enzyme catalytique : elle N'EST PAS consommée en dégradant le cAMP.
        # Seul la dégradation basale (PDE_decay) la diminue.
        pde_grid  -= PDE_decay_rate_grid * DELTA_T

        camp_grid = np.clip(camp_grid, 0, None)
        pde_grid  = np.clip(pde_grid,  0, None)

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # (c) Mise à jour état interne MG — vectorisée NumPy (P1)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        pos_np_mg = positions.cpu().numpy()
        xi_mg = np.clip((pos_np_mg[:, 0] / GRID_RESOLUTION).astype(int), 0, GRID_SIZE - 1)
        yi_mg = np.clip((pos_np_mg[:, 1] / GRID_RESOLUTION).astype(int), 0, GRID_SIZE - 1)
        cAMP_mg = camp_grid[xi_mg, yi_mg].astype(np.float64)     # (N,)
        PDE_mg  = pde_grid[xi_mg, yi_mg].astype(np.float64)      # (N,)

        r_T_mg = np.array([c.r_T for c in cells], dtype=np.float64)  # (N,)
        b_mg   = np.array([c.b   for c in cells], dtype=np.float64)  # (N,)

        # --- Modèles de pulse : pionnières autonomes et relais activés ---
        # Les tableaux sont créés une fois avant la boucle.
        # Important : les pionnières sont identifiées par is_pioneer, pas par f0_AC,
        # car elles n'ont plus de source tonique continue.

        cAMP_pos  = np.maximum(cAMP_mg, 0.0)
        # Désensibilisation coopérative N_HILL=4 (validé 0D) : switch plus brutal → réfractaire plus net
        f1_eff = F1_base * cAMP_pos**N_HILL / (K_h**N_HILL + cAMP_pos**N_HILL + 1e-60)
        # F = r_T × [pulse + f0 + (1-f0) × Hill(cAMP)]
        # Les relais deviennent des oscillateurs excités après un premier seuil cAMP.
        hill_frac = cAMP_pos ** N_HILL / (K_h ** N_HILL + cAMP_pos ** N_HILL + 1e-60)

        low_signal = (cAMP_pos <= RELAY_REARM_CAMP) & (PDE_mg <= RELAY_REARM_PDE)

        pioneer_trigger = (
            is_pioneer_arr
            & (~pulse_active_arr)
            & low_signal
            & (A_pioneer_arr >= PIONEER_A_TRIGGER)
            & (r_T_mg > 0.8)
            & (hill_frac < 0.2)
        )
        pulse_active_arr[pioneer_trigger] = True
        pulse_timer_arr[pioneer_trigger] = PIONEER_PULSE_DURATION
        A_pioneer_arr[pioneer_trigger] = PIONEER_A_RESET

        relay_cells = ~is_pioneer_arr
        first_relay_trigger = (
            relay_cells
            & (~relay_activated_arr)
            & (~pulse_active_arr)
            & (cAMP_pos >= RELAY_CAMP_TRIGGER)
        )
        relay_activated_arr[first_relay_trigger] = True
        pulse_active_arr[first_relay_trigger] = True
        pulse_timer_arr[first_relay_trigger] = RELAY_PULSE_DURATION
        A_relay_arr[first_relay_trigger] = RELAY_A_RESET

        relay_ready = relay_cells & relay_activated_arr & (~pulse_active_arr) & low_signal
        relay_retrigger = (
            relay_ready
            & (A_relay_arr >= RELAY_A_TRIGGER)
            & (r_T_mg >= RELAY_RT_RETRIGGER)
        )
        pulse_active_arr[relay_retrigger] = True
        pulse_timer_arr[relay_retrigger] = RELAY_PULSE_DURATION
        A_relay_arr[relay_retrigger] = RELAY_A_RESET
        relay_recovering = relay_ready & (~relay_retrigger)

        pulse_drive = np.zeros_like(cAMP_pos)
        pulse_drive[pulse_active_arr & is_pioneer_arr] = PIONEER_PULSE_STRENGTH
        pulse_drive[pulse_active_arr & relay_cells & relay_activated_arr] = RELAY_PULSE_STRENGTH

        pulse_timer_arr[pulse_active_arr] -= DELTA_T
        ended_pulses = pulse_active_arr & (pulse_timer_arr <= 0.0)
        pulse_active_arr[ended_pulses] = False
        pulse_timer_arr[ended_pulses] = 0.0

        relay_activation = f0_arr + (1.0 - f0_arr) * hill_frac
        relay_activation = np.minimum(relay_activation, 1.0)
        F_val = r_T_mg * relay_activation
        # Pendant un pulse, l'oscillateur interne drive b directement,
        # indépendamment de r_T. La PDE et le cAMP élevés bloquent ensuite le réarmement.
        F_val = np.maximum(F_val, pulse_drive)

        dr_T = -f1_eff * r_T_mg + F2_base * (1.0 - r_T_mg)
        db   = q_s * F_val - k_t * b_mg

        recovery_drive = r_T_mg * (1.0 - hill_frac)
        dA_pioneer = np.zeros_like(A_pioneer_arr)
        recovering_pioneers = is_pioneer_arr & (~pulse_active_arr) & low_signal
        dA_pioneer[recovering_pioneers] = (
            PIONEER_A_RECOVERY
            * recovery_drive[recovering_pioneers]
            * (PIONEER_A_MAX - A_pioneer_arr[recovering_pioneers])
        )
        dA_relay = np.zeros_like(A_relay_arr)
        dA_relay[relay_recovering] = (
            RELAY_A_RECOVERY
            * recovery_drive[relay_recovering]
            * (RELAY_A_MAX - A_relay_arr[relay_recovering])
        )

        r_T_mg = np.clip(r_T_mg + dr_T * DELTA_T, 0.0, 1.0)
        b_mg   = np.maximum(b_mg + db * DELTA_T, 0.0)
        A_pioneer_arr = np.clip(A_pioneer_arr + dA_pioneer * DELTA_T, PIONEER_A_MIN, PIONEER_A_MAX)
        A_pioneer_arr[~is_pioneer_arr] = 0.0
        A_relay_arr = np.clip(A_relay_arr + dA_relay * DELTA_T, RELAY_A_MIN, RELAY_A_MAX)
        A_relay_arr[~relay_activated_arr] = 0.0
        A_relay_arr[is_pioneer_arr] = 0.0

        # Update attributes for optional snapshots/debugging
        for i, cell in enumerate(cells):
            cell.f0_AC = float(f0_arr[i])
            cell.r_T = r_T_mg[i]
            cell.b   = b_mg[i]
            cell.A_pioneer = A_pioneer_arr[i]
            cell.pulse_active = bool(pulse_active_arr[i])
            cell.pulse_timer = float(pulse_timer_arr[i])
            cell.relay_activated = bool(relay_activated_arr[i])
            cell.A_relay = float(A_relay_arr[i])

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # (d) Mouvement (forces + chimiotaxie)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if iteration % ratio_mouvement == 0:

            force_np = compute_forces_celllist(
                positions.cpu().numpy(), SPACE_SIZE,
                Req=R_EQ, R0=R_0, Frep=F_REP, Fadh=F_ADH, coeff_rep=COEFF_REP
            )
            force_field = torch.tensor(force_np, device=device, dtype=torch.float)

            fluctuations = (torch.rand_like(v0) - 0.5) * FLUCTUATION_FACTOR
            displacement = MU * force_field * delta_t_mvt + (v0 + fluctuations) * directions * delta_t_mvt

            positions = torch.remainder(positions + displacement, SPACE_SIZE)

            # Gradient cAMP — calculé une seule fois par pas de mouvement
            grad_x_np, grad_y_np = np.gradient(camp_grid.T, GRID_RESOLUTION)

            # --- Autovel + chimiotaxie vectorisés (P1) ---
            pos_np_mv  = positions.cpu().numpy()
            x_idx_arr  = np.clip((pos_np_mv[:, 0] / GRID_RESOLUTION).astype(int), 0, GRID_SIZE - 1)
            y_idx_arr  = np.clip((pos_np_mv[:, 1] / GRID_RESOLUTION).astype(int), 0, GRID_SIZE - 1)

            local_cAMP_mv = camp_grid[x_idx_arr, y_idx_arr].astype(np.float64)  # (N,)
            grad_x_cell   = grad_x_np[x_idx_arr, y_idx_arr]                     # (N,)
            grad_y_cell   = grad_y_np[x_idx_arr, y_idx_arr]                     # (N,)

            # Direction chimiotactique (gradient normalisé)
            norm_g    = np.sqrt(grad_x_cell**2 + grad_y_cell**2)
            has_grad  = norm_g > 0
            chem_dir_np = np.zeros((len(cells), 2))
            chem_dir_np[has_grad, 0] = grad_x_cell[has_grad] / norm_g[has_grad]
            chem_dir_np[has_grad, 1] = grad_y_cell[has_grad] / norm_g[has_grad]
            chem_dir_t = torch.tensor(chem_dir_np, device=device, dtype=torch.float)  # (N,2)

            # Sensibilité M2 (N,1)
            S_t = torch.tensor(
                CHI_CHEMO / (1.0 + ALPHA_CHEMO * local_cAMP_mv) ** 2,
                device=device, dtype=torch.float
            ).unsqueeze(1)

            # Dérivée temporelle du cAMP — (B4) utilise delta_t_mvt, pas DELTA_T
            last_cAMP_arr  = np.array([c.last_cAMP for c in cells])
            cAMP_deriv_arr = (local_cAMP_mv - last_cAMP_arr) / delta_t_mvt      # (N,)
            cAMP_deriv_t   = torch.tensor(
                cAMP_deriv_arr, device=device, dtype=torch.float
            ).unsqueeze(1)  # (N,1)

            # Batch autovel : θ + correction persistance + bruit
            dX_norm  = torch.nn.functional.normalize(displacement, dim=1) * 0.9999999
            theta    = torch.atan2(dX_norm[:, 1], dX_norm[:, 0])
            cross    = torch.clamp(
                directions[:, 0] * dX_norm[:, 1] - directions[:, 1] * dX_norm[:, 0],
                -0.9999999, 0.9999999
            )
            dtheta   = torch.arcsin(cross) * delta_t_mvt / tau_t
            rnd      = (2.0 * math.pi * (torch.rand(len(cells), device=device) - 0.5)) \
                       * noise_t * math.sqrt(delta_t_mvt)
            th_new   = theta + dtheta + rnd
            auto_dirs = torch.stack([torch.cos(th_new), torch.sin(th_new)], dim=1)  # (N,2)

            # Chimiotaxie (active seulement au-dessus du seuil)
            above_thresh = torch.tensor(
                local_cAMP_mv > MIN_CAMP_SENSITIVITY, device=device, dtype=torch.float
            ).unsqueeze(1)
            deriv_pos  = torch.tensor(cAMP_deriv_arr > 0, device=device, dtype=torch.float).unsqueeze(1)
            deriv_term = BETA_CHEMO_DERIV * cAMP_deriv_t * (chem_dir_t * deriv_pos)  # (N,2)
            chemo_term = LAMBDA_CHEMO * S_t * chem_dir_t + deriv_term                # (N,2)
            combined   = auto_dirs + above_thresh * chemo_term                        # (N,2)

            norm_comb  = torch.norm(combined, dim=1, keepdim=True)
            directions = torch.where(
                norm_comb > 0,
                torch.nn.functional.normalize(combined, dim=1),
                auto_dirs
            )  # (N,2)

            # Write-back (toujours) + logging sous-echantillonne
            # Le write-back doit etre fait a chaque pas (dynamique).
            # Le log au CSV peut etre saute pour reduire le volume sur disque.
            log_this_step = ((iteration // ratio_mouvement) % LOG_EVERY_MVT == 0)
            for i, cell in enumerate(cells):
                cell.position  = positions[i]
                cell.direction = directions[i]
                cell.last_cAMP = local_cAMP_mv[i]
                if log_this_step:
                    data_log.append({
                        'frame':   iteration,
                        'time':    time,
                        'cell_id': cell.id,
                        'pop_tag': cell.pop,
                        'x':       cell.position[0].item(),
                        'y':       cell.position[1].item(),
                        'dir_x':   cell.direction[0].item(),
                        'dir_y':   cell.direction[1].item(),
                        'b':       cell.b,
                        'r_T':     cell.r_T,
                        'is_pioneer': cell.is_pioneer,
                        'A_pioneer': cell.A_pioneer,
                        'pulse_active': cell.pulse_active,
                        'relay_activated': cell.relay_activated,
                        'A_relay': cell.A_relay,
                    })

            # Flush périodique du CSV pour éviter l'accumulation en RAM
            if len(data_log) >= flush_threshold:
                df_partial = pd.DataFrame(data_log)
                df_partial.to_csv(csv_path, mode='a',
                                  header=not csv_header_written, index=False)
                csv_header_written = True
                data_log = []

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Dump des champs (cadence dédiée, indépendante des PNG)
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if iteration % FIELD_DUMP_INTERVAL == 0:
            np.save(os.path.join(fields_dir, f"camp_{iteration}.npy"), camp_grid)
            np.save(os.path.join(fields_dir, f"pde_{iteration}.npy"),  pde_grid)
            pd.DataFrame([{"iteration": iteration, "time": time}]).to_csv(
                field_times_path, mode='a',
                header=not field_times_header_written, index=False
            )
            field_times_header_written = True

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Diagnostics réaction/diffusion
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if iteration % PLOT_INTERVAL == 0:
            pos_np_diag = positions.cpu().numpy()
            xi_diag = np.clip((pos_np_diag[:, 0] / GRID_RESOLUTION).astype(int), 0, GRID_SIZE - 1)
            yi_diag = np.clip((pos_np_diag[:, 1] / GRID_RESOLUTION).astype(int), 0, GRID_SIZE - 1)
            camp_at_cells = camp_grid[xi_diag, yi_diag].astype(np.float64)
            pde_at_cells = pde_grid[xi_diag, yi_diag].astype(np.float64)
            b_diag = np.array([c.b for c in cells], dtype=np.float64)
            r_T_diag = np.array([c.r_T for c in cells], dtype=np.float64)
            relay_activated_diag = np.array([c.relay_activated for c in cells], dtype=bool)
            A_relay_diag = np.array([c.A_relay for c in cells], dtype=np.float64)
            b_frac_diag = b_diag / (q_s / k_t)
            inhibition_diag = np.where(
                pde_at_cells > 0,
                1.0 / (1.0 + (pde_at_cells / PDE_inhibition_threshold) ** 2),
                1.0
            )
            prod_deg_ratio = last_camp_prod_rate_mean / (last_camp_deg_rate_mean + 1e-300)

            diagnostics_row = {
                "frame": iteration,
                "time": time,
                "camp_mean": float(camp_grid.mean()),
                "camp_max": float(camp_grid.max()),
                "camp_cells_mean": float(camp_at_cells.mean()),
                "camp_cells_max": float(camp_at_cells.max()),
                "pde_mean": float(pde_grid.mean()),
                "pde_max": float(pde_grid.max()),
                "pde_cells_mean": float(pde_at_cells.mean()),
                "pde_cells_max": float(pde_at_cells.max()),
                "camp_prod_rate_mean": last_camp_prod_rate_mean,
                "camp_deg_rate_mean": last_camp_deg_rate_mean,
                "camp_prod_deg_ratio": float(prod_deg_ratio),
                "pde_prod_rate_mean": last_pde_prod_rate_mean,
                "pde_decay_rate_mean": last_pde_decay_rate_mean,
                "b_frac_mean": float(b_frac_diag.mean()),
                "b_frac_max": float(b_frac_diag.max()),
                "r_T_mean": float(r_T_diag.mean()),
                "r_T_min": float(r_T_diag.min()),
                "pde_inhibition_mean": float(inhibition_diag.mean()),
                "frac_cells_camp_gt_K_h": float(np.mean(camp_at_cells > K_h)),
                "frac_grid_camp_gt_K_h": float(np.mean(camp_grid > K_h)),
                "frac_grid_camp_gt_PDE_threshold": float(np.mean(camp_grid > PDE_threshold)),
                "n_active_pioneer_pulses": int(np.sum(pulse_active_arr & is_pioneer_arr)),
                "n_active_relay_pulses": int(np.sum(pulse_active_arr & (~is_pioneer_arr))),
                "n_relay_activated": int(np.sum(relay_activated_diag)),
                "A_relay_mean": float(A_relay_diag[relay_activated_diag].mean()) if np.any(relay_activated_diag) else 0.0,
                "A_relay_max": float(A_relay_diag[relay_activated_diag].max()) if np.any(relay_activated_diag) else 0.0,
                "A_pioneer_mean": float(A_pioneer_arr[is_pioneer_arr].mean()) if np.any(is_pioneer_arr) else 0.0,
                "A_pioneer_max": float(A_pioneer_arr[is_pioneer_arr].max()) if np.any(is_pioneer_arr) else 0.0,
                "n_pioneer_cells": int(np.sum(is_pioneer_arr)),
            }
            pd.DataFrame([diagnostics_row]).to_csv(
                diagnostics_path,
                mode='a',
                header=not diagnostics_header_written,
                index=False
            )
            diagnostics_header_written = True
            print(
                "DIAG "
                f"t={time:.2f} min | "
                f"cAMP_mean={diagnostics_row['camp_mean'] * 1e9:.2f} nM | "
                f"cAMP_max={diagnostics_row['camp_max'] * 1e9:.2f} nM | "
                f"PDE_mean={diagnostics_row['pde_mean']:.2e} | "
                f"prod/deg={prod_deg_ratio:.3g} | "
                f"b/bmax={diagnostics_row['b_frac_mean']:.3g} | "
                f"r_T={diagnostics_row['r_T_mean']:.3g} | "
                f"pulses_pio={diagnostics_row['n_active_pioneer_pulses']} | "
                f"pulses_relay={diagnostics_row['n_active_relay_pulses']} | "
                f"Nrelay_on={diagnostics_row['n_relay_activated']} | "
                f"Npioneer={diagnostics_row['n_pioneer_cells']} | "
                f"Apio_max={diagnostics_row['A_pioneer_max']:.2f} | "
                f"Arelay_max={diagnostics_row['A_relay_max']:.2f}"
            )

        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        # Visualisation périodique
        # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        if iteration % PLOT_INTERVAL == 0:
            plot_cells_and_fields(
                cells, camp_grid, pde_grid,
                iteration=iteration, time_now=time,
                space_size=SPACE_SIZE, path_saving=output_path
            )

        iteration += 1
        time += DELTA_T

        if int(time) == 10 and save_snapshot_pending:
            save_snapshot(time, iteration, cells, camp_grid, pde_grid,
                          positions, directions, data_log,
                          path=SIMULATIONS_DIR, filename="snapshot.pkl")
            save_snapshot_pending = False

    # Fin de la boucle — flush des données restantes
    if data_log:
        df_partial = pd.DataFrame(data_log)
        df_partial.to_csv(csv_path, mode='a',
                          header=not csv_header_written, index=False)

    print("Simulation terminée. Résultats sauvegardés.")


if __name__ == "__main__":
    main()
