"""Mesures radiales pour un foyer au centre. Les profils sont en nM."""

import numpy as np
from scipy.signal import find_peaks


def rings(n, dx):
    """Douze anneaux dans les 48 % centraux du côté, bords exclus."""
    radius = np.hypot(*((np.indices((n, n)) + 0.5 - n / 2) * dx))
    edges = np.linspace(0, 0.48 * n * dx, 13)
    bins = np.searchsorted(edges[1:], radius.ravel(), side="right")
    counts = np.bincount(bins, minlength=13)[:12]
    if np.any(counts == 0):
        raise ValueError("Grille trop petite pour 12 anneaux. Réduire dx ou agrandir le domaine.")

    def profile(camp):
        return 1e9 * np.bincount(bins, weights=camp.ravel())[:12] / counts

    return (edges[1:] + edges[:-1]) / 2, profile


def arrivals(times, trace):
    """Passage à mi-hauteur sur chaque montée, par interpolation linéaire."""
    peaks, _ = find_peaks(trace, prominence=5)  # nM, sans imposer de période
    crossings = []
    for left, peak in zip(np.r_[0, peaks[:-1]], peaks):
        trough = left + np.argmin(trace[left:peak])
        half = (trace[trough] + trace[peak]) / 2
        i = trough + np.flatnonzero(trace[trough:peak] < half)[-1]
        fraction = (half - trace[i]) / (trace[i + 1] - trace[i])
        crossings.append(times[i] + fraction * (times[i + 1] - times[i]))
    return np.array(crossings)


def measure(times, profiles, radii, focus_radius):
    """Périodes locales et vitesse des fronts sortants après le premier cycle."""
    times = np.asarray(times)
    profiles = np.asarray(profiles)
    events = [arrivals(times, signal) for signal in profiles.T]
    center, edge = events[0], events[-1]
    # Une diffusion passive peut aussi produire un retard. Mesurer l'atténuation.
    late = profiles[len(times)//2:]
    result = {"pics_centre": len(center), "pics_bord": len(edge), "fronts": 0,
              "pic_centre_nM": float(late[:, 0].max()), "pic_bord_nM": float(late[:, -1].max())}
    for name, peaks in (("centre", center), ("bord", edge)):
        if len(peaks) >= 4:
            periods = np.diff(peaks[1:])
            result[f"periode_{name}_min"] = float(np.median(periods))
            result[f"ecart_type_{name}_min"] = float(periods.std())

    if min(map(len, events)) < 4:
        return result

    # Associer à chaque montée centrale la plus proche sur chaque anneau.
    # Écarter les cycles incomplets et les montées quasi simultanées.
    mask = (radii >= focus_radius) & (radii < radii[-1])
    if mask.sum() < 4:
        return result
    speeds, delays = [], []
    for i, t in enumerate(center[1:-1], 1):
        arrival = np.array([ts[np.argmin(abs(ts - t))] for ts in events])
        lag = arrival - t
        if np.max(abs(lag)) >= min(center[i+1] - t, t - center[i-1]) / 2:
            continue
        x, y = radii[mask], lag[mask]
        if y[-1] - y[0] < 2 * np.median(np.diff(times)):
            continue
        slope, intercept = np.polyfit(x, y, 1)
        r2 = 1 - np.sum((y - slope*x - intercept)**2) / np.sum((y - y.mean())**2)
        if slope > 0 and r2 >= 0.9 and lag[-1] > 0:
            speeds.append(1 / slope)
            delays.append(lag[-1])
    result["fronts"] = len(speeds)
    if speeds:
        result["vitesse_um_min"] = float(np.median(speeds))
        result["retard_min"] = float(np.median(delays))
    return result


def plot(path, times, profiles, radii, cut, size, result):
    """Traces, coupe horizontale et décalage entre les anneaux."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 7.5), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.35]})
    period = result.get("periode_centre_min")
    speed = result.get("vitesse_um_min")
    subtitle = f"   ·   Période centrale {period:.2f} min" if period else ""
    if speed:
        subtitle += f"   ·   Fronts sortants {speed:.0f} µm/min"
    top.set_title("cAMP extracellulaire" + subtitle, loc="left", fontweight="bold", pad=12)
    for i, color in zip([0, 6, -1], ["#17538b", "#018576", "#c55220"]):
        top.plot(times, profiles[:, i], color=color, lw=1.5, label=f"r = {radii[i]:g} µm")
    top.set_ylabel("cAMP moyen (nM)")
    top.grid(axis="y", alpha=0.25)
    top.legend(frameon=False, loc="upper right", ncol=3)
    top.set_ylim(0, max(1, profiles.max()*1.23))
    top.spines[["top", "right"]].set_visible(False)
    dt = (times[1]-times[0]) / 2
    im = bottom.imshow(cut.T, origin="lower", aspect="auto", cmap="inferno",
                       extent=[-dt, times[-1]+dt, 0, size], vmin=0)
    bottom.set_xlabel("Temps simulé (min)")
    bottom.set_ylabel("Position sur la coupe (µm)")
    bottom.set_title("Coupe horizontale au milieu du domaine", loc="left")
    fig.colorbar(im, ax=bottom, label="cAMP (nM)", fraction=0.025, pad=0.015)
    fig.savefig(path, dpi=155)


def plot_front(folder, times, profiles, radii, size):
    """Suivre le deuxième front sur les grilles sauvegardées."""
    from matplotlib.figure import Figure

    center = arrivals(np.asarray(times), profiles[:, 0])
    if len(center) < 2:
        return
    frames = np.loadtxt(folder / "field_times.csv", skiprows=1, delimiter=",", usecols=0, dtype=int)
    offsets = np.linspace(-0.4, 1.6, 6)
    indices = [np.argmin(np.abs(times - t)) for t in center[1] + offsets]
    if len(set(indices)) != len(indices):
        return
    fields = [np.load(folder / "fields" / f"camp_{frames[i]}.npy") * 1e9 for i in indices]
    fig = Figure(figsize=(12, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 2])
    maps = [fig.add_subplot(grid[0, i]) for i in range(6)]
    for ax, i, g in zip(maps, indices, fields):
        im = ax.imshow(g.T, origin="lower", extent=[0, size, 0, size],
                       cmap="inferno", vmin=0, vmax=np.max(fields))
        ax.set_title(f"{times[i]:.1f} min", fontsize=11)
        ax.set(xticks=[], yticks=[])
    fig.colorbar(im, ax=maps, label="nM", fraction=0.02, pad=0.01)
    signal = fig.add_subplot(grid[1, :3])
    section = fig.add_subplot(grid[1, 3:])
    for i, color in zip([0, 6, -1], ["#17538b", "#018576", "#c55220"]):
        signal.plot(times, profiles[:, i], color=color, lw=2, label=f"r = {radii[i]:g} µm")
    t0 = center[1]
    signal.set(xlim=(t0-1, t0+4), xlabel="Temps (min)", ylabel="cAMP moyen (nM)")
    signal.set_title("Montée du cAMP du centre vers le bord", loc="left")
    signal.grid(alpha=0.2)
    signal.legend(frameon=False, loc="upper right")
    section.pcolormesh(times, radii, profiles.T, shading="nearest", cmap="inferno", vmin=0, vmax=np.max(fields))
    section.set(xlim=(t0-1, t0+4), xlabel="Temps (min)", ylabel="Rayon (µm)")
    section.set_title("Propagation radiale du deuxième signal", loc="left")
    fig.suptitle(f"Champ de cAMP sur un domaine de {size:g} × {size:g} µm", weight="bold", fontsize=15)
    fig.savefig(folder / "front.png", dpi=150)
