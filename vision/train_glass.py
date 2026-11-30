"""Train the real-glass defect patch classifier (YOLOv8n-cls) and evaluate it on held-out images.

Run vision/prepare_glass.py first.
Run:  python vision/train_glass.py          (CPU: roughly 15-25 minutes)
Outputs:
  models/glass_defect_classifier.pt      PyTorch weights
  models/glass_defect_classifier.onnx    ONNX export used by the app (runs without PyTorch)
  output/vision/glass_metrics.json       accuracy, per-class precision/recall, confusion matrix
  output/vision/glass_confusion.png
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "glass_patches"
OUT = ROOT / "output" / "vision"
CLASSES = ["area", "good", "line", "point"]   # folder order (alphabetical, as YOLO reads it)


def evaluate(model):
    y_true, y_pred = [], []
    for ci, c in enumerate(CLASSES):
        files = sorted((DATA / "val" / c).glob("*.png"))
        for k in range(0, len(files), 64):
            for r in model([str(f) for f in files[k:k + 64]], imgsz=96, verbose=False):
                y_true.append(ci)
                y_pred.append(CLASSES.index(r.names[r.probs.top1]))
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    cm = np.zeros((4, 4), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    per = {}
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        per[c] = {"precision": round(tp / max(cm[:, i].sum(), 1), 3),
                  "recall": round(tp / max(cm[i].sum(), 1), 3), "support": int(cm[i].sum())}
    defect = np.array([CLASSES[i] != "good" for i in range(4)])
    t_def, p_def = defect[y_true], defect[y_pred]
    return {
        "dataset": "GlassCoverDefectDataset (real phone glass-cover images), 96 px patches",
        "val_patches": int(len(y_true)), "accuracy": round(float((y_true == y_pred).mean()), 4),
        "defect_vs_good": {"recall": round(float((t_def & p_def).sum() / t_def.sum()), 4),
                           "precision": round(float((t_def & p_def).sum() / max(p_def.sum(), 1)), 4)},
        "per_class": per, "classes": CLASSES, "confusion_matrix": cm.tolist(),
    }


def plot(cm):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Glass defect patches – validation", loc="left", fontsize=11)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > max(map(max, cm)) / 2 else "#14213D")
    fig.tight_layout()
    fig.savefig(OUT / "glass_confusion.png", dpi=140)
    plt.close(fig)


def main():
    if not (DATA / "train").exists():
        raise SystemExit("Missing data/glass_patches. Run vision/prepare_glass.py first.")
    OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n-cls.pt")
    model.train(data=str(DATA), epochs=20, imgsz=96, batch=64, project=str(ROOT / "runs" / "classify"),
                name="glass", exist_ok=True, plots=False, workers=2)
    best = ROOT / "runs" / "classify" / "glass" / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models" / "glass_defect_classifier.pt")
    YOLO(str(ROOT / "models" / "glass_defect_classifier.pt")).export(format="onnx", imgsz=96, simplify=True,
                                                                      dynamic=True)  # -> models/*.onnx for the app
    metrics = evaluate(YOLO(str(best)))
    (OUT / "glass_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot(metrics["confusion_matrix"])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
