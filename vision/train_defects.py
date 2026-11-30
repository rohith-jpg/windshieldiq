"""Glass defect vision inspection: train a YOLOv8 classifier on surface defect images.

Dataset: NEU Surface Defect Database (6 classes, 300 images each). Download it
(Kaggle mirror: "NEU Surface Defect Database"), then arrange it as:

    data/defects/train/<class>/*.jpg
    data/defects/val/<class>/*.jpg

Use  python vision/prepare_neu.py <path-to-unzipped-NEU>  to do that split automatically.

The NEU classes are steel defects. For the glass-plant story they are mapped to the
closest glass defect type (see CLASS_MAP). Say this clearly in the README.

Run:  python vision/train_defects.py          (CPU works; about 15 min)
Outputs: runs/classify/defects/ (weights, confusion matrix, results.csv)
"""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "defects"

CLASS_MAP = {           # NEU class -> glass-plant defect label used in the app
    "crazing": "Edge Crack",
    "inclusion": "Stone/Inclusion",
    "patches": "Print Defect",
    "pitted_surface": "Chip",
    "rolled-in_scale": "Bubble",
    "scratches": "Scratch",
}


def main():
    if not (DATA / "train").exists():
        raise SystemExit("Missing data/defects/train. Run vision/prepare_neu.py first.")
    model = YOLO("yolov8n-cls.pt")
    model.train(data=str(DATA), epochs=15, imgsz=200, batch=32, project=str(ROOT / "runs" / "classify"),
                name="defects", exist_ok=True)
    metrics = model.val()
    print("Top-1 accuracy:", round(float(metrics.top1), 4))
    print("Best weights: runs/classify/defects/weights/best.pt")


if __name__ == "__main__":
    main()
