"""Marche, chimiotaxie et contacts du tapis mobile. Distances en µm et temps en min."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from biochimie import K_R

DIAMETER = 10
CONTACT_RATE = 3.0  # min⁻¹
ADHESION = .25  # µm/min au maximum
PERSISTENCE = 1.0  # min
MEMORY = .3  # min
CONTRAST = .02  # différence d'occupation sur un diamètre
SMOOTHING = 25  # µm, mesure de densité et témoin de compensation


def motion_parameters():
    return dict(contact_rate_min_inv=CONTACT_RATE, adhesion_um_min=ADHESION,
                persistence_min=PERSISTENCE, memory_min=MEMORY,
                contrast_scale=CONTRAST, density_smoothing_um=SMOOTHING)


def contacts(pos, size):
    """Vitesses de contact opposées par paire, avec convention de l'image minimale."""
    i, j = cKDTree(pos, boxsize=size).query_pairs(12, output_type="ndarray").T
    delta = pos[i] - pos[j]
    delta -= size * np.rint(delta / size)
    distance = np.hypot(delta[:, 0], delta[:, 1])
    gap = distance - DIAMETER
    strength = np.where(gap < 0, -CONTACT_RATE * gap, -ADHESION * gap * (2 - gap))
    pair = delta * (strength / np.maximum(distance, 1.e-12))[:, None]
    velocity = np.empty_like(pos)
    for axis in (0, 1):
        velocity[:, axis] = (np.bincount(i, pair[:, axis], minlength=len(pos))
                             - np.bincount(j, pair[:, axis], minlength=len(pos)))
    return velocity


def sensing(gamma, read, p):
    """Concentration locale et contraste de liaison sur un diamètre de cellule."""
    c = read @ gamma.ravel()
    k = p.K_activation_nM / (K_R * 1e9)
    bound = gamma / (k + gamma)
    contrast = np.column_stack([
        read @ (np.roll(bound, -1, ax) - np.roll(bound, 1, ax)).ravel()
        for ax in (0, 1)
    ]) * (DIAMETER / (2 * p.dx))
    return c, contrast


def density(read, p):
    """Densité relative à la confluence initiale, lissée en géométrie périodique."""
    n = p.size // p.dx
    mass = np.asarray(read.sum(axis=0)).reshape(n, n) * (DIAMETER / p.dx)**2
    return gaussian_filter(mass, SMOOTHING / p.dx, mode="wrap")


def compensate(source, relative):
    """Témoin numérique. Atténuer l'effet des concentrations de cellules à flux total égal."""
    scaled = source / np.maximum(relative, 1.e-12)
    total = scaled.sum()
    if total > 0:
        scaled *= source.sum() / total
    return scaled


class Migration:
    def __init__(self, p):
        self.p = p
        # Flux indépendant des tentatives. Même marche de base dans les témoins.
        self.rng = np.random.default_rng([p.seed, 3])
        self.angle = self.rng.uniform(-np.pi, np.pi, p.cells)
        self.previous = np.zeros(p.cells)
        self.drift = np.zeros((p.cells, 2))
        self.distance = np.zeros(p.cells)
        self.displacement = np.zeros((p.cells, 2))
        self.rows = []
        self.starts = []
        self.relative = np.ones((p.size // p.dx,) * 2)

    def advance(self, pos, gamma, read):
        p = self.p
        dt = p.move_dt
        c, contrast = sensing(gamma, read, p)
        norm = np.hypot(contrast[:, 0], contrast[:, 1])
        rising = c > self.previous
        target = p.chem_speed * contrast / np.sqrt(CONTRAST**2 + norm**2)[:, None]
        target[~rising] = 0
        self.drift += (target - self.drift) * (-np.expm1(-dt / MEMORY))
        self.previous = c

        self.angle += self.rng.normal(0, np.sqrt(2 * dt / PERSISTENCE), p.cells)
        random = p.walk_speed * np.column_stack((np.cos(self.angle), np.sin(self.angle)))
        velocity = random + self.drift + contacts(pos, p.size)
        delta = dt * velocity
        pos[:] = (pos + delta) % p.size

        speed = np.hypot(velocity[:, 0], velocity[:, 1])
        self.distance += speed * dt
        self.displacement += delta
        # Diagnostic sur la vitesse effective, après contacts. Ces seuils ne pilotent rien.
        front = rising & (c * K_R * 1e9 >= 10) & (norm >= .005)
        projection = np.sum(velocity[front] * contrast[front], axis=1) / norm[front]
        self.rows.append(((len(self.rows) + 1) * dt, speed.mean(), front.sum(),
                          projection.sum(), speed[front].sum()))

    def update_density(self, read):
        self.relative = density(read, self.p)
        self.rows[-1] += (self.relative.std(),)

    def summary(self):
        _, speed, count, projection, total, cv = np.asarray(self.rows).T
        result = dict(vitesse_cellules_um_min=float(speed.mean()),
                      chemin_moyen_um=float(self.distance.mean()),
                      deplacement_moyen_um=float(np.linalg.norm(self.displacement, axis=1).mean()),
                      cv_densite_moyen=float(cv.mean()), cv_densite_max=float(cv.max()),
                      observations_front=int(count.sum()))
        if count.sum():
            result["projection_front_um_min"] = float(projection.sum() / count.sum())
        if total.sum():
            result["indice_chimiotactique"] = float(projection.sum() / total.sum())
        return result
