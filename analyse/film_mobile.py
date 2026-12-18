"""Rendu synchronisé des champs, des positions et de la densité de l'étape 3."""

from collections import deque

import numpy as np
from matplotlib import colormaps
from PIL import Image, ImageDraw

from analyse.exporter import INK, MUTED, font

WIDTH, HEIGHT = 2040, 880
SIDE, TOP = 460, 115


def template(folder, size, count, table, means, vmax):
    times = table["time"]
    data = np.genfromtxt(folder / "mouvement.csv", delimiter=",", names=True, ndmin=1)
    speeds = np.interp(times, data["t_min"], data["vitesse_um_min"], left=0.)
    zoom = min(size, 140)
    scale = 2 * SIDE / zoom
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#f6f8fb")
    draw = ImageDraw.Draw(canvas)
    small, label, clock = font(17), font(21, True), font(34, True)
    draw.text((40, 20), "Vagues de cAMP et migration", INK, font(31, True))
    draw.text((600, 33), f"{count:,} cellules    /    {size:g} × {size:g} µm".replace(",", " "), MUTED, small)
    for x, name in [(40, "cAMP extracellulaire"), (540, "Toutes les cellules"),
                    (1540, f"Zoom central  ·  {zoom:g} × {zoom:g} µm"),
                    (1040, "Densité relative au départ")]:
        draw.text((x, 76), name, INK, label)
    palettes = []
    for x, cmap, ticks in [(40, "inferno", ("0", f"{vmax/2:g}", f"{vmax:g} nM")),
                           (1040, "RdBu_r", ("−20 %", "0 %", "+20 %"))]:
        palette = colormaps[cmap](np.linspace(0, 1, 256), bytes=True)[:, :3]
        palettes.append(palette)
        canvas.paste(Image.fromarray(palette[None, :, :]).resize((SIDE, 12)), (x, 594))
        for j, tick in enumerate(ticks):
            draw.text((x + j*SIDE/2, 616), tick, MUTED, small, anchor=("la", "ma", "ra")[j])
    draw.text((540, 588), f"Domaine entier · {size:g} × {size:g} µm", INK, small)
    draw.text((540, 614), "Cadre blanc · zone agrandie à droite", INK, small)
    draw.text((1540, 588), "Point blanc · centre de la cellule", INK, small)
    draw.text((1540, 614), "Trace jaune · deux dernières minutes", INK, small)

    x = 245 + 1750 * times / times[-1]
    charts = []
    for title, y0, values, units, color in [
        ("cAMP moyen", 732, means, "nM", "#6341a3"),
        ("Vitesse moyenne", 820, speeds, "µm/min", "#00776f"),
    ]:
        ceiling = max(1, np.ceil(values.max()))
        y = y0 - values * 58 / ceiling
        draw.text((40, y0-59), title, INK, font(18, True))
        for yy in (y0, y0-29, y0-58):
            draw.line((245, yy, 1995, yy), "#dde4ed", 1)
        draw.text((229, y0-58), f"{ceiling:g}", MUTED, small, anchor="rm")
        draw.text((229, y0), "0", MUTED, small, anchor="rm")
        draw.line(list(zip(x, y)), color, 3)
        charts.append((y0, y, values, units, color))
    for j in range(7):
        draw.text((245 + 1750*j/6, 845), f"{times[-1]*j/6:g} min", MUTED, small, anchor="mm")

    history = deque()
    corner = (size - zoom) / 2
    radius = max(2, round(3.6 * scale))
    step = (times[1] - times[0])
    last = -1

    def render(field, i, with_zoom=False):
        nonlocal last
        # Reconstituer les trajectoires aussi pour un export sous-échantillonné.
        first = max(0, i - round(2 / step))
        while history and history[0][0] < first:
            history.popleft()
        for j in range(max(first, last+1), i+1):
            iteration = int(table["iteration"][j])
            with np.load(folder / "positions" / f"cellules_{iteration}.npz") as state:
                xy = state["xy"]
                if j == i:
                    rho = state["densite"].astype(float)
            history.append((j, xy))
        last = i
        frame = canvas.copy()
        for left, array, palette in [(40, field * (1e9/vmax), palettes[0]), (1040, (rho-.8)/.4, palettes[1])]:
            pixels = np.clip(array.T[::-1]*255, 0, 255).astype(np.uint8)
            frame.paste(Image.fromarray(palette[pixels]).resize((SIDE, SIDE), Image.Resampling.BILINEAR), (left, TOP))
        pen = ImageDraw.Draw(frame)
        # Centrer un disque sur chaque position, avec suréchantillonnage.
        n = 2 * SIDE
        mask = np.zeros((n, n), dtype=np.uint8)
        px, py = (xy * (n / size)).astype(int).T
        r = min(5, round(3 * n / size))
        for a in range(-r, r+1):
            for b in range(-r, r+1):
                if a*a + b*b <= r*r:
                    mask[(py+b) % n, (px+a) % n] = 255
        overview = Image.fromarray(mask[::-1]).resize((SIDE, SIDE), Image.Resampling.BILINEAR)
        frame.paste("#0e2239", (540, TOP, 540+SIDE, TOP+SIDE))
        frame.paste("#a6e3ff", (540, TOP, 540+SIDE, TOP+SIDE), overview)
        border = SIDE * corner / size
        for left in (40, 540, 1040):
            box = (left+border, TOP+border, left+SIDE-border, TOP+SIDE-border)
            pen.rectangle(box, outline="white", width=2)
        pen.text((2000, 16), f"{times[i]:.2f} min".replace(".", ","), INK, clock, anchor="ra")
        detail = Image.new("RGB", (n, n), "#0e2239")
        cells = ImageDraw.Draw(detail)
        visible = np.all(np.abs(xy-size/2) < zoom/2 + 5, axis=1)
        # Replacer les traces dans la copie périodique du centre actuel.
        tail = np.stack([pos[visible] for _, pos in history]) - xy[visible]
        tail -= size * np.rint(tail / size)
        tail = (tail + xy[visible] - corner) * scale
        tail[:, :, 1] = n - tail[:, :, 1]
        for u, v in tail[-1]:
            cells.ellipse((u-radius, v-radius, u+radius, v+radius), "#205578", "#4984a4")
        for path in tail.transpose(1, 0, 2):
            u, v = path[-1]
            if len(path) > 1:
                cells.line([tuple(point) for point in path], "#ffc857", 6)
            cells.ellipse((u-4, v-4, u+4, v+4), "white")
        frame.paste(detail.resize((SIDE, SIDE), Image.Resampling.LANCZOS), (1540, TOP))
        for y0, y, values, units, color in charts:
            pen.text((40, y0-31), f"{values[i]:.2f} {units}".replace(".", ","), color, label)
            pen.line((x[i], y0-61, x[i], y0+3), INK, 2)
            pen.ellipse((x[i]-5, y[i]-5, x[i]+5, y[i]+5), color, "white", 2)
        if with_zoom:
            close = Image.new("RGB", (960, 1060), "#f6f8fb")
            close.paste(detail, (20, 80))
            caption = ImageDraw.Draw(close)
            caption.text((20, 22), f"Zoom central · {zoom:g} × {zoom:g} µm", INK, clock)
            caption.text((940, 22), f"{times[i]:.2f} min".replace(".", ","), INK, clock, anchor="ra")
            caption.text((20, 1016), "Points blancs · centres cellulaires     /     Traces jaunes · deux dernières minutes", INK, label)
            return frame, close
        return frame

    return render
