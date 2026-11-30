"""Image-level check of the whole-image scan on held-out validation images.

For each validation image (from the dataset's own val.txt, never used for training patches
from the train split): scan it window by window, as the app does, and record whether any
window is flagged as a defect. Reports how many defect images are caught and how many
defect-free images raise a false alarm.

Run:  python vision/eval_glass_images.py <path-to-GlassCover_datset> [--limit 300]
Output: output/vision/glass_image_level.json
"""
import argparse
import json
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.glass_model import GlassClassifier  # noqa: E402

THRESHOLDS = [0.70, 0.80, 0.90, 0.95, 0.98]


def max_defect_conf(model, img):
    w, h = img.size
    win = max(64, min(w, h) // 10)
    st = win // 2
    boxes = [(x, y, x + win, y + win) for y in range(0, h - win + 1, st) for x in range(0, w - win + 1, st)]
    p = model.predict([img.crop(b) for b in boxes])
    labels = [model.names[i] for i in p.argmax(1)]
    conf = [c for l, c in zip(labels, p.max(1)) if l != "good"]
    return float(max(conf)) if conf else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--limit", type=int, default=300, help="defect images to sample")
    a = ap.parse_args()
    src = Path(a.src)
    ids = [x for x in (src / "ImageSets" / "Main" / "val.txt").read_text().split() if x]
    has_def = {i: bool(ET.parse(src / "Annotations" / f"{i}.xml").getroot().findall("object")) for i in ids}
    random.seed(42)
    defect_ids = random.sample([i for i in ids if has_def[i]], a.limit)
    clean_ids = [i for i in ids if not has_def[i]]
    model = GlassClassifier()
    d = [max_defect_conf(model, Image.open(src / "JPEGImages" / f"{i}.jpg").convert("L")) for i in defect_ids]
    c = [max_defect_conf(model, Image.open(src / "JPEGImages" / f"{i}.jpg").convert("L")) for i in clean_ids]
    res = {"defect_images": len(d), "clean_images": len(c), "by_threshold": [
        {"threshold": t, "defect_images_caught": sum(x >= t for x in d),
         "clean_images_false_alarm": sum(x >= t for x in c)} for t in THRESHOLDS]}
    (ROOT / "output" / "vision" / "glass_image_level.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
