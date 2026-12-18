"""Exporter les champs déjà calculés en séquence PNG et/ou vidéo MP4."""

import argparse
import csv
import shutil
import subprocess
from pathlib import Path

import numpy as np
from matplotlib import colormaps, get_data_path
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1280, 720
MAP = 600
INK, MUTED, ACCENT = "#132940", "#496075", "#00776f"


def font(px, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), px)


def template(size, count, times, means, vmax):
    """Dessiner une fois la légende et la courbe du champ moyen."""
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#f6f8fa")
    draw = ImageDraw.Draw(canvas)
    small = font(17)
    draw.text((48, 25), "cAMP extracellulaire", INK, font(25, True))
    draw.text((648, 32), f"{size:g} × {size:g} µm", MUTED, small, anchor="ra")
    draw.text((48, 683), f"{count:,} cellules".replace(",", " "), MUTED, small, anchor="lm")
    # Barre de longueur dans la marge, sans masquer le champ.
    draw.line((528, 682, 648, 682), INK, 4)
    draw.text((514, 682), f"{size/5:g} µm", INK, small, anchor="rm")

    draw.text((704, 72), "TEMPS SIMULÉ", MUTED, font(16, True))
    draw.text((704, 227), "Concentration locale (nM)", INK, font(21, True))
    cmap = colormaps["inferno"]
    bar = cmap(np.linspace(0, 1, 512), bytes=True)[None, :, :3]
    canvas.paste(Image.fromarray(bar).resize((512, 24)), (704, 272))
    for k in range(5):
        draw.text((704 + 128*k, 311), f"{vmax*k/4:g}", MUTED, small, anchor="mm")
    draw.text((704, 394), "Moyenne sur le domaine (nM)", INK, font(21, True))
    x = 711 + 498 * times / times[-1]
    ceiling = max(1, np.ceil(means.max() / 10) * 10)
    y = 618 - means / ceiling * 162
    for level in (456, 537, 618):
        draw.line((711, level, 1209, level), "#d8dfe6", 1)
    draw.text((711, 448), f"{ceiling:g}", MUTED, small, anchor="lb")
    draw.text((711, 628), "0", MUTED, small)
    draw.text((1209, 628), f"{times[-1]:g} min", MUTED, small, anchor="ra")
    draw.line(list(zip(x, y)), ACCENT, 3)
    clock_font, value_font = font(51, True), font(21, True)
    palette = cmap(np.arange(256), bytes=True)[:, :3]

    def render(field, i):
        # Le solveur range les valeurs par [x, y], le PNG par [ligne, colonne].
        pixels = np.clip(field.T[::-1] * (255e9 / vmax), 0, 255).astype(np.uint8)
        heatmap = Image.fromarray(palette[pixels])
        frame = canvas.copy()
        frame.paste(heatmap.resize((MAP, MAP), Image.Resampling.NEAREST), (48, 66))
        pen = ImageDraw.Draw(frame)
        pen.text((704, 106), f"{times[i]:.2f} min".replace(".", ","), INK, clock_font)
        pen.text((1216, 394), f"{means[i]:.1f}".replace(".", ","), ACCENT, value_font, anchor="ra")
        pen.line((x[i], 452, x[i], 619), INK, 2)
        pen.ellipse((x[i]-6, y[i]-6, x[i]+6, y[i]+6), ACCENT, "white", 2)
        return frame

    return render


def options(parser):
    group = parser.add_argument_group("Export du champ de cAMP")
    group.add_argument("--images", action="store_true", help="Suite de PNG numérotés")
    group.add_argument("--video", action="store_true", help="Film MP4 avec FFmpeg")
    group.add_argument("--pas-image", type=float, help="Intervalle en minutes simulées (par défaut chaque grille)")
    group.add_argument("--fps", type=int, default=12, help="Images par seconde de vidéo")
    group.add_argument("--max-nm", type=float, help="Maximum fixe de la palette en nM (sinon maximum global arrondi)")


def export(folder, args):
    with (folder / "simulation_parameters.txt").open() as f:
        params = dict(line.strip().split(" = ", 1) for line in f if " = " in line)
    size = float(params["SPACE_SIZE"])
    if "N_CELLS_PLACED" in params:
        count = int(params["N_CELLS_PLACED"])
    else:  # Les anciennes simulations ne notaient que l'effectif demandé.
        with (folder / "simulation_data.csv").open() as f:
            rows = csv.DictReader(f)
            first = next(rows)["frame"]
            count = 1
            for row in rows:
                if row["frame"] != first:
                    break
                count += 1

    table = np.genfromtxt(folder / "field_times.csv", delimiter=",", names=True, ndmin=1)
    times = table["time"]
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Il faut au moins deux grilles datées dans l'ordre.")
    dt = float(np.median(np.diff(times)))
    interval = dt if args.pas_image is None else args.pas_image
    stride = round(interval / dt)
    if stride < 1 or not np.isclose(stride * dt, interval):
        raise ValueError(f"--pas-image doit être un multiple positif de {dt:g} min.")
    if args.fps < 1:
        raise ValueError("--fps doit être positif.")
    if args.video and not shutil.which("ffmpeg"):
        raise ValueError("MP4 indisponible. Installer FFmpeg ou utiliser --images seul.")

    def field(i):
        step = int(table["iteration"][i])
        return np.load(folder / "fields" / f"camp_{step}.npy")

    diag = np.genfromtxt(folder / "field_diagnostics.csv", delimiter=",", names=True, ndmin=1)
    if len(diag) == len(times) and np.allclose(diag["time"], times):
        means, peak = diag["camp_mean"] * 1e9, diag["camp_max"].max() * 1e9
    else:
        stats = np.array([(g.mean(), g.max()) for g in map(field, range(len(times)))]) * 1e9
        means, peak = stats[:, 0], stats[:, 1].max()
    vmax = args.max_nm if args.max_nm is not None else max(100, np.ceil(peak / 100) * 100)
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("--max-nm doit être positif.")
    mobile = params.get("stage3") == "True"
    if mobile:
        from analyse import film_mobile
        width, height = film_mobile.WIDTH, film_mobile.HEIGHT
        render = film_mobile.template(folder, size, count, table, means, vmax)
    else:
        width, height = WIDTH, HEIGHT
        render = template(size, count, times, means, vmax)
    dest = folder / "evolution"
    number = 1
    while dest.exists():
        number += 1
        dest = folder / f"evolution_{number:02d}"
    dest.mkdir()
    if args.images:
        (dest / "images").mkdir()
    def encode(width, height, name):
        return subprocess.Popen([
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-framerate", str(args.fps), "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(dest / name),
        ], stdin=subprocess.PIPE)
    encoder = encode(width, height, "camp.mp4") if args.video else None
    zoom = encode(960, 1060, "zoom.mp4") if mobile and args.video else None
    indices = range(0, len(times), stride)
    try:
        with (dest / "images.csv").open("w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["image", "iteration", "temps_min", "moyenne_nM", "echelle_max_nM"])
            for index, i in enumerate(indices):
                if zoom:
                    frame, detail = render(field(i), i, with_zoom=True)
                    zoom.stdin.write(detail.tobytes())
                else:
                    frame = render(field(i), i)
                if args.images:
                    frame.save(dest / "images" / f"camp_{index:06d}.png", compress_level=2)
                if encoder:
                    encoder.stdin.write(frame.tobytes())
                out.writerow([index, int(table["iteration"][i]), round(times[i], 8), means[i], vmax])
    finally:
        for proc in (encoder, zoom):
            if proc:
                proc.stdin.close()
                proc.wait()
    if any(proc and proc.returncode for proc in (encoder, zoom)):
        raise RuntimeError("Échec de l'encodage vidéo.")
    print(f"{len(indices)} images, pas de {interval:g} min, échelle de 0 à {vmax:g} nM dans {dest}")
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dossier", type=Path)
    options(parser)
    args = parser.parse_args()
    if not (args.images or args.video):
        parser.error("Choisir --images et/ou --video.")
    try:
        export(args.dossier, args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
