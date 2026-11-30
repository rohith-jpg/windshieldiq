"""Lightweight glass defect classifier (ONNX Runtime, no PyTorch needed).

The YOLOv8n-cls model trained by vision/train_glass.py is exported to
models/glass_defect_classifier.onnx. This wrapper runs it with onnxruntime so the app
stays small enough for free hosting.
"""
import ast
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = ROOT / "models" / "glass_defect_classifier.onnx"
IMGSZ = 96


class GlassClassifier:
    def __init__(self, path=ONNX_PATH):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta["names"])          # {0: 'area', 1: 'good', ...}
        self.input = self.session.get_inputs()[0].name

    @staticmethod
    def _prep(img):
        img = img.convert("RGB").resize((IMGSZ, IMGSZ), Image.BILINEAR)
        return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0

    def predict(self, images, batch=128):
        """Return a (n, classes) array of class probabilities."""
        out = []
        for k in range(0, len(images), batch):
            x = np.stack([self._prep(i) for i in images[k:k + batch]])
            out.append(self.session.run(None, {self.input: x})[0])
        return np.concatenate(out) if out else np.zeros((0, len(self.names)))
