"""Build a glass defect patch dataset from the Glass Cover Defect Dataset (real glass images).

Dataset: "GlassCoverDefectDataset" by JohnHush, Guangdong Provincial Key Laboratory of
Precision Equipment and Manufacturing, South China University of Technology
(https://github.com/Johnhushwill/GlassCoverDefectDataset). 8,437 grayscale phone glass-cover
images with VOC boxes for 3 defect types: 0 = point, 1 = line, 2 = area. Credit the source
when you use it. The images are NOT redistributed in this repo.

What this script does
- Crops a square patch around every labelled defect -> classes point / line / area
- Crops random patches that touch no labelled box -> class good
- Keeps the dataset's own image-level train/val split, so no image appears in both

Steps
1. git clone https://github.com/Johnhushwill/GlassCoverDefectDataset
2. cd GlassCoverDefectDataset && zip -s 0 GlassCover_datset.zip --out full.zip && unzip full.zip
3. python vision/prepare_glass.py <path-to-GlassCover_datset>
Output: data/glass_patches/{train,val}/{point,line,area,good}/*.png
"""
import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "glass_patches"
NAMES = {0: "point", 1: "line", 2: "area"}
PATCH = 96          # saved patch size (px)
MIN_WIN = 64        # smallest crop window on the original image (px)


def boxes_of(xml_path):
    r = ET.parse(xml_path).getroot()
    out = []
    for o in r.findall("object"):
        b = o.find("bndbox")
        out.append((int(o.find("name").text),) + tuple(int(float(b.find(k).text))
                                                       for k in ("xmin", "ymin", "xmax", "ymax")))
    return out


def window(cx, cy, side, w, h):
    side = min(side, w, h)
    x1 = int(min(max(0, cx - side / 2), w - side))
    y1 = int(min(max(0, cy - side / 2), h - side))
    return x1, y1, x1 + side, y1 + side


def overlaps(win, boxes):
    x1, y1, x2, y2 = win
    return any(not (bx2 < x1 or bx1 > x2 or by2 < y1 or by1 > y2) for _, bx1, by1, bx2, by2 in boxes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--per-class-train", type=int, default=1500)
    ap.add_argument("--per-class-val", type=int, default=400)
    a = ap.parse_args()
    src = Path(a.src)
    random.seed(42)
    for split, cap in (("train", a.per_class_train), ("val", a.per_class_val)):
        ids = [x.strip() for x in (src / "ImageSets" / "Main" / f"{split}.txt").read_text().split() if x.strip()]
        random.shuffle(ids)
        counts = {n: 0 for n in list(NAMES.values()) + ["good"]}
        for c in counts:
            (OUT / split / c).mkdir(parents=True, exist_ok=True)
        for i in ids:
            if all(v >= cap for v in counts.values()):
                break
            boxes = boxes_of(src / "Annotations" / f"{i}.xml")
            img = Image.open(src / "JPEGImages" / f"{i}.jpg").convert("L")
            w, h = img.size
            for k, (cls, x1, y1, x2, y2) in enumerate(boxes):
                name = NAMES[cls]
                if counts[name] >= cap or x2 <= x1 or y2 <= y1:
                    continue
                side = max(MIN_WIN, int(1.5 * max(x2 - x1, y2 - y1)))
                win = window((x1 + x2) / 2, (y1 + y2) / 2, side, w, h)
                img.crop(win).resize((PATCH, PATCH)).save(OUT / split / name / f"{i}_{k}.png")
                counts[name] += 1
            for k in range(2):  # up to 2 clean patches per image
                if counts["good"] >= cap:
                    break
                side = random.randint(MIN_WIN, 160)
                win = window(random.uniform(0, w), random.uniform(0, h), side, w, h)
                if not overlaps(win, boxes):
                    img.crop(win).resize((PATCH, PATCH)).save(OUT / split / "good" / f"{i}_g{k}.png")
                    counts["good"] += 1
        print(split, counts)


if __name__ == "__main__":
    main()
