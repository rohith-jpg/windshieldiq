"""Split the NEU Surface Defect images into data/defects/train and data/defects/val (80/20).

Works with both common NEU layouts: one folder per class, or all images in one
folder with the class name as the filename prefix (e.g. scratches_12.bmp / Sc_12.bmp).

Run:  python vision/prepare_neu.py "C:/Downloads/NEU-DET"
"""
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "defects"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SHORT = {"Cr": "crazing", "In": "inclusion", "Pa": "patches", "PS": "pitted_surface",
         "RS": "rolled-in_scale", "Sc": "scratches"}
EXTS = {".jpg", ".jpeg", ".bmp", ".png"}


def class_of(path):
    parts = [p.lower() for p in path.parts]
    for c in CLASSES:
        if c in parts:
            return c
    name = path.stem
    for c in CLASSES:
        if name.lower().startswith(c):
            return c
    for k, c in SHORT.items():
        if name.startswith(k + "_"):
            return c
    return None


def main():
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python vision/prepare_neu.py <path-to-NEU-folder>")
    src = Path(sys.argv[1])
    files = [p for p in src.rglob("*") if p.suffix.lower() in EXTS]
    by_class = {}
    for f in files:
        c = class_of(f)
        if c:
            by_class.setdefault(c, []).append(f)
    if not by_class:
        raise SystemExit("No NEU images recognised. Check the folder path.")
    random.seed(42)
    for c, fs in by_class.items():
        random.shuffle(fs)
        cut = int(len(fs) * 0.8)
        for split, items in (("train", fs[:cut]), ("val", fs[cut:])):
            d = OUT / split / c
            d.mkdir(parents=True, exist_ok=True)
            for f in items:
                shutil.copy(f, d / f.name)
        print(f"{c:16s} train {cut:4d}  val {len(fs) - cut:4d}")


if __name__ == "__main__":
    main()
