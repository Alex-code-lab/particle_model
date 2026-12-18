"""Fronts sans centre prédéfini sur un tapis périodique, avec ou sans champs sauvegardés."""

import numpy as np

COLUMNS = ("debut_min", "t50_min", "x_um", "y_um", "couverture",
           "retard_10_90_min", "radial", "r2", "vitesse_um_min")


class Fronts:
    """Suivre le premier franchissement local, puis attendre la fin de chaque épisode."""

    def __init__(self, p, threshold=20):
        self.p = p
        self.threshold = threshold  # nM, réservé à la mesure
        self.previous = None
        self.arrival = None
        self.episodes = []

    def add(self, t, field):
        """Le champ est en mol/L, les temps en minutes."""
        g = field * 1e9
        if g.max() >= self.threshold:
            if self.arrival is None:
                self.arrival = np.full(g.shape, np.nan)
            hit = np.isnan(self.arrival) & (g >= self.threshold)
            if self.previous is None:
                self.arrival[hit] = t
            else:
                before = self.previous[hit]
                self.arrival[hit] = t - self.p.sample * (g[hit] - self.threshold) / (g[hit] - before)
        elif self.arrival is not None:
            self.episodes.append(self.measure(self.arrival))
            self.arrival = None
        self.previous = g

    def measure(self, arrival):
        """Distance au premier site activé, avec image périodique la plus proche."""
        p = self.p
        ix, iy = np.unravel_index(np.nanargmin(arrival), arrival.shape)
        start = float(arrival[ix, iy])
        x, y = (float((i + .5) * p.dx) for i in (ix, iy))
        valid = np.isfinite(arrival)
        t10, t50, t90 = np.percentile(arrival[valid], (10, 50, 90))
        spread = float(t90 - t10)
        episode = dict(debut_min=start, t50_min=float(t50), x_um=x, y_um=y,
                       couverture=float(valid.mean()), retard_10_90_min=spread,
                       radial=False, r2=None, vitesse_um_min=None)
        if valid.mean() < .8 or spread < 2 * p.sample:
            return episode
        offsets = np.indices(arrival.shape) * p.dx + p.dx / 2
        offsets[0] -= x
        offsets[1] -= y
        radius = np.hypot(*((offsets + p.size/2) % p.size - p.size/2))
        mask = valid & (radius >= 2 * p.dx) & (radius < .45 * p.size)
        if mask.sum() < 4:
            return episode
        d, t = radius[mask], arrival[mask]
        slope, origin = np.polyfit(d, t, 1)
        if np.var(t) > 0:
            r2 = 1 - np.mean((t - slope*d - origin)**2) / np.var(t)
            episode["r2"] = float(r2)
            if slope > 0 and r2 >= .9:
                episode.update(radial=True, vitesse_um_min=float(1 / slope))
        return episode

    def summary(self):
        full = [e for e in self.episodes if e["couverture"] >= .8]
        radial = [e for e in full if e["radial"]]
        result = dict(seuil_nM=self.threshold, episodes_complets=len(self.episodes),
                      episode_en_cours=self.arrival is not None, reponses_etendues=len(full),
                      fronts=len(radial))
        if radial:
            result["vitesse_um_min"] = float(np.median([e["vitesse_um_min"] for e in radial]))
        if len(full) >= 4:
            intervals = np.diff([e["t50_min"] for e in full])
            result.update(periode_min=float(np.median(intervals)), ecart_type_min=float(intervals.std()),
                          intervalles_min=intervals.tolist())
        return result


def plot(folder, times, cuts, diagnostics, tracker, events, light):
    """Tracer une coupe fixe et agrandir une vague radiale complète."""
    from matplotlib.figure import Figure

    p = tracker.p
    result = tracker.summary()
    fig = Figure(figsize=(12, 7), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.3]})
    top.plot(times, np.array(diagnostics)[:, 2] * 1e9, color="#156788", lw=1.8, label="Moyenne du tapis")
    top.plot([i*p.dt for i, _ in events], np.full(len(events), .98), "|", color="#a06b2c",
             markersize=6, transform=top.get_xaxis_transform(), label="Tentatives individuelles")
    title = "Tapis mobile" if p.stage3 else "Tapis immobile"
    title += f"    /    Tentatives {len(events)}    /    Fronts radiaux confirmés {result['fronts']}"
    if "periode_min" in result:
        title += f"    /    Intervalle médian {result['periode_min']:.2f} min"
    top.set_title(title, loc="left", weight="bold", pad=15)
    top.set_ylabel("cAMP externe (nM)")
    top.set_ylim(0, max(1, max(top.lines[0].get_ydata()) * 1.35))
    top.grid(axis="y", alpha=.2)
    top.legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1, .95))
    top.spines[["top", "right"]].set_visible(False)
    half = p.sample / 2
    im = bottom.imshow(np.array(cuts).T, origin="lower", aspect="auto", cmap="inferno",
                       extent=[-half, times[-1]+half, 0, p.size], vmin=0)
    bottom.set(xlabel="Temps simulé (min)", ylabel="Position x (µm)")
    bottom.set_title("Coupe horizontale au milieu du tapis", loc="left")
    fig.colorbar(im, ax=bottom, label="cAMP externe (nM)", fraction=.025, pad=.015)
    fig.savefig(folder / "vagues.png", dpi=150)

    radial = [e for e in tracker.episodes if e["radial"]]
    if light or not radial:
        return
    episode = max(radial, key=lambda e: e["r2"])
    start = episode["debut_min"]
    length = max(5 * p.sample, 1.9 * episode["retard_10_90_min"])
    frames = np.rint(np.linspace(start, start+length, 6) / p.sample).astype(int)
    frames = frames[frames < len(times)]
    maps = [np.load(folder / "fields" / f"camp_{round(times[i]/p.dt)}.npy") * 1e9 for i in frames]
    fig = Figure(figsize=(12, 7.6), layout="constrained")
    axes = fig.subplots(2, 3)
    for ax, frame, field in zip(axes.flat, frames, maps):
        im = ax.imshow(field.T, origin="lower", extent=[0, p.size, 0, p.size],
                       cmap="inferno", vmin=0, vmax=np.max(maps))
        ax.set_title(f"{times[frame]:.1f} min")
        ax.set(xticks=[], yticks=[])
    for ax in list(axes.flat)[len(maps):]:
        ax.set_visible(False)
    fig.colorbar(im, ax=axes, label="cAMP externe (nM)", fraction=.035, pad=.015)
    fig.suptitle(f"Propagation sur {p.size} × {p.size} µm   ·   Bords périodiques   ·   "
                 f"Vitesse apparente {episode['vitesse_um_min']:.0f} µm/min", weight="bold", size=15)
    fig.savefig(folder / "front.png", dpi=155)
