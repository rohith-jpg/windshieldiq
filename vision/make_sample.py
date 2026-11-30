"""Draw a SYNTHETIC glass-cover image with a scratch, point defects and a stain, for demos.

The real training images (GlassCoverDefectDataset) are not redistributed, so the app ships
with this generated sample instead. Run:  python vision/make_sample.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "assets" / "samples" / "synthetic_glass_sample.jpg"


def main(seed=7):
    rng = np.random.default_rng(seed)
    base = np.full((1000, 1000), 192, np.float32) + rng.normal(0, 1.6, (1000, 1000))
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    # line defect: a thin curved scratch
    t = np.linspace(0, 1, 120)
    pts = list(zip(380 + 260 * t + 40 * np.sin(6 * t), 60 + 520 * t))
    d.line(pts, fill=120, width=3)
    # point defects
    for x, y in [(760, 220), (820, 700), (210, 820)]:
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=95)
    # area defect: a soft stain
    stain = Image.new("L", img.size, 0)
    ImageDraw.Draw(stain).ellipse((180, 300, 330, 430), fill=60)
    stain = stain.filter(ImageFilter.GaussianBlur(18))
    img = Image.fromarray((np.asarray(img, np.float32) - np.asarray(stain, np.float32) * 0.6).clip(0, 255)
                          .astype(np.uint8))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.save(OUT, quality=92)
    print("Saved", OUT)


if __name__ == "__main__":
    main()
