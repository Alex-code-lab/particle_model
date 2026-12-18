"""Cinétique commune aux essais sur une cellule et au tapis de Dictyostelium."""

from dataclasses import asdict, dataclass, replace

import numpy as np

K_R = 1e-7  # mol/L, échelle de concentration et d'activation
R0 = 10 / 11  # fraction de récepteurs sensibles en l'absence de cAMP


@dataclass(frozen=True, kw_only=True)
class Kinetics:
    dt: float = 0.05  # Pas d’intégration de la biochimie et du champ (min).
    k_e: float = 3.6  # Taux de dégradation du cAMP extracellulaire par la PDE (min⁻¹).
    sigma: float = 0.55  # Activité de synthèse intracellulaire du cAMP (min⁻¹).
    h: float = 5  # Rapport du volume extracellulaire au volume cellulaire, sans unité.
    k_t: float = 0.9  # Taux d’export du cAMP intracellulaire vers le milieu (min⁻¹).
    k_i: float = 1.7  # Taux de dégradation du cAMP intracellulaire (min⁻¹).
    # Taux de désensibilisation sans cAMP (min⁻¹). Le retour à l’état sensible vaut alors 10 × k1.
    k1: float = 0.036
    k2: float | None = None  # Taux de désensibilisation à saturation (min⁻¹). None utilise 18,5 × k1.
    K_adapt_nM: float = K_R * 1e9  # Échelle de concentration externe qui règle l’adaptation des récepteurs (nM).
    # Concentration externe donnant une demi-occupation des récepteurs sensibles (nM).
    K_activation_nM: float = K_R * 1e9
    basal: float = 1e-4  # Terme sans unité qui maintient une synthèse basale en l’absence de stimulation.

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values() if v is not None):
            raise ValueError("Utiliser des paramètres finis.")
        if min(self.k_e, self.k1, self.off_bound, self.h, self.dt, self.K_adapt_nM, self.K_activation_nM) <= 0:
            raise ValueError("Les constantes d'adaptation, le volume, k_e et le pas doivent être positifs.")
        if min(self.sigma, self.k_t, self.k_i, self.basal) < 0:
            raise ValueError("Synthèse, export et dégradation interne doivent être positifs ou nuls.")
        if self.dt * max(self.k_i + self.k_t, self.off_bound + 10 * self.k1) > 0.5:
            raise ValueError("Réduire le pas de temps pour résoudre la cinétique cellulaire.")

    @property
    def off_bound(self):
        return 18.5 * self.k1 if self.k2 is None else self.k2


REFERENCE = Kinetics(dt=0.01, sigma=0.2365)  # cellules hors foyer du tapis confluent
CANDIDATE = replace(REFERENCE, k1=0.024, k2=REFERENCE.off_bound, K_adapt_nM=10)


def steps(interval, dt):
    n = round(interval / dt)
    if n < 1 or not np.isclose(n * dt, interval, rtol=1e-10):
        raise ValueError(f"{interval} min doit être un multiple positif de {dt} min.")
    return n


def synthesis(sigma, y, basal=1e-4):
    """Synthèse en unités de K_R par minute, y étant la fraction active liée."""
    y2 = y**2
    return 3000 * sigma * (basal + y2) / (0.2575 + y2)


def cell_step(r, beta, gamma, p, dt, sigma, active=None, *, relay=True):
    """Évolution à signal externe fixé. beta et gamma sont divisés par K_R.

    Une tentative spontanée sature transitoirement l'activation dans les
    cellules concernées. La sensibilité et les stocks restent dynamiques.
    """
    a = gamma * (K_R * 1e9 / p.K_adapt_nM)
    off = (p.k1 + p.off_bound * a) / (1 + a)
    on = (10 * p.k1 + 0.05 * p.off_bound * a) / (1 + 10 * a)
    delta = (on / (on + off) - r) * (-np.expm1(-(on + off) * dt))
    sensitive = r + delta / 2
    y = sensitive * gamma / (p.K_activation_nM / (K_R * 1e9) + gamma) if relay else np.zeros_like(gamma)
    if active is not None:
        y[active] = sensitive[active]
    loss = p.k_i + p.k_t
    integral = -np.expm1(-loss * dt) / loss if loss else dt
    return r + delta, beta + (synthesis(sigma, y, p.basal) - loss * beta) * integral


def medium_step_coefficients(p, rates):
    """Facteurs de décroissance et de sécrétion à source constante sur un pas."""
    decay = np.exp(-rates * p.dt)
    gain = -np.expm1(-rates * p.dt) / rates * (p.k_t / p.h)
    return decay, gain
