"""Furnace & equipment predictive maintenance with XGBoost on the AI4I 2020 dataset.

1. Download "AI4I 2020 Predictive Maintenance Dataset" from the UCI ML Repository
   (or Kaggle) and save it as  data/ai4i2020.csv
2. Run:  python maintenance/train_maintenance.py

Machine types are relabeled for the glass plant (L/M/H -> grinding head / bending
machine / tempering furnace). That is a framing choice; say so in the README.

Outputs: output/maintenance/metrics.json, feature_importance.png, risk_scores.csv, model.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ai4i2020.csv"
OUT = ROOT / "output" / "maintenance"
EQUIPMENT = {"L": "Grinding Head", "M": "Bending Machine", "H": "Tempering Furnace"}


def load():
    if not DATA.exists():
        raise SystemExit(f"Missing {DATA}. Download AI4I 2020 from UCI and save it there.")
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "Air temperature [K]": "air_temp_K",
        "Process temperature [K]": "process_temp_K",
        "Rotational speed [rpm]": "rpm",
        "Torque [Nm]": "torque_Nm",
        "Tool wear [min]": "tool_wear_min",
        "Machine failure": "failure",
    })
    df["equipment"] = df["Type"].map(EQUIPMENT)
    df["temp_diff_K"] = df.process_temp_K - df.air_temp_K
    df["power_W"] = df.torque_Nm * df.rpm * 2 * 3.14159 / 60
    return df


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    features = ["air_temp_K", "process_temp_K", "rpm", "torque_Nm", "tool_wear_min",
                "temp_diff_K", "power_W"]
    X = pd.concat([df[features], pd.get_dummies(df.equipment, prefix="eq", dtype=int)], axis=1)
    y = df.failure
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

    model = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
                          colsample_bytree=0.9, eval_metric="logloss",
                          scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum(), random_state=42)
    model.fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)

    metrics = {
        "rows": int(len(df)), "failure_rate": round(float(y.mean()), 4),
        "precision": round(precision_score(y_te, pred), 3),
        "recall": round(recall_score(y_te, pred), 3),
        "f1": round(f1_score(y_te, pred), 3),
        "roc_auc": round(roc_auc_score(y_te, prob), 3),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(classification_report(y_te, pred, digits=3))
    print(json.dumps(metrics, indent=2))

    nice = {"air_temp_K": "Air temperature", "process_temp_K": "Process temperature", "rpm": "Rotational speed",
            "torque_Nm": "Torque", "tool_wear_min": "Tool / wheel wear", "temp_diff_K": "Process – air temp gap",
            "power_W": "Power (torque × speed)", "eq_Bending Machine": "Equipment: bending machine",
            "eq_Grinding Head": "Equipment: grinding head", "eq_Tempering Furnace": "Equipment: tempering furnace"}
    imp = pd.Series(model.feature_importances_, index=[nice.get(c, c) for c in X.columns]).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(imp.index, imp.values, color="#1F7A8C")
    ax.set_title("What drives machine failure predictions", loc="left", fontsize=12, color="#14213D")
    ax.set_xlabel("Feature importance (XGBoost gain share)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=130)
    plt.close()

    risk = df[["UDI", "equipment", "tool_wear_min", "torque_Nm"]].copy() if "UDI" in df else df[["equipment"]].copy()
    risk["failure_risk"] = model.predict_proba(X)[:, 1].round(4)
    risk.sort_values("failure_risk", ascending=False).to_csv(OUT / "risk_scores.csv", index=False)
    model.save_model(str(OUT / "model.json"))


if __name__ == "__main__":
    run()
