"""WindshieldIQ operator & manager app (Streamlit).

Run:  streamlit run app/app.py

Tabs:
- Plant KPIs: first-pass yield, scrap, defects by line and shift
- Part lookup: scan/enter a barcode -> its route through the stages + inspection result
- Inspect image: upload a glass image -> defect class (needs trained weights from vision/train_defects.py)
- SPC alerts: out-of-control furnace readings and capability (Cpk)
- Maintenance: failure-prediction model metrics
- Packing & MRP: packing lists, exceptions, material plan, abnormal-data report
All production data is SIMULATED.
"""
import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "windshieldiq.db"
OUT = ROOT / "output"
TRAINED = ROOT / "runs" / "classify" / "defects" / "weights" / "best.pt"
WEIGHTS = TRAINED if TRAINED.exists() else ROOT / "models" / "defect_classifier.pt"
CLASS_MAP = {"crazing": "Edge Crack", "inclusion": "Stone/Inclusion", "patches": "Print Defect",
             "pitted_surface": "Chip", "rolled-in_scale": "Bubble", "scratches": "Scratch"}

st.set_page_config(page_title="WindshieldIQ", layout="wide")
st.title("WindshieldIQ – Automotive Glass Quality & Production")
st.caption("Portfolio project · all production data is simulated")


@st.cache_data
def q(sql):
    with sqlite3.connect(DB) as con:
        return pd.read_sql(sql, con)


def csv(path):
    p = OUT / path
    return pd.read_csv(p) if p.exists() else None


if not DB.exists():
    st.error("Database not found. Run:  python run_all.py")
    st.stop()

tabs = st.tabs(["Plant KPIs", "Part lookup", "Inspect image", "SPC alerts", "Maintenance", "Packing & MRP"])

with tabs[0]:
    kpi = csv("bi/kpi_daily_line_shift.csv")
    if kpi is None:
        st.warning("Run python run_all.py first.")
    else:
        tot = kpi[["units", "first_pass", "scrap", "rework"]].sum()
        c = st.columns(4)
        c[0].metric("Units inspected", f"{int(tot.units):,}")
        c[1].metric("First-pass yield", f"{tot.first_pass / tot.units:.2%}")
        c[2].metric("Scrap rate", f"{tot.scrap / tot.units:.2%}")
        c[3].metric("Rework rate", f"{tot.rework / tot.units:.2%}")
        by_day = kpi.groupby(["prod_date", "line"]).apply(
            lambda g: 100 * g.first_pass.sum() / g.units.sum()).unstack()
        st.subheader("First-pass yield by day and line (%)")
        st.line_chart(by_day)
        st.subheader("Defect rate by line and shift (%)")
        st.dataframe(csv("spc/defect_rate_by_line_shift_pct.csv"), width="stretch")
        pareto = OUT / "spc" / "pareto_defects.png"
        if pareto.exists():
            st.image(str(pareto), caption="Pareto of defect types")

with tabs[1]:
    bc = st.text_input("Scan or type a part barcode", value="FY100001")
    if bc:
        part = q(f"SELECT p.*, c.vehicle_model, c.glass_type, c.market FROM parts p "
                 f"JOIN part_catalog c ON c.part_number = p.part_number WHERE p.barcode = '{bc.strip()}'")
        if part.empty:
            st.warning("Barcode not found.")
        else:
            if len(part) > 1:
                st.error(f"Duplicate barcode: {len(part)} records share this ID.")
            st.write(part.iloc[0].to_dict())
            st.subheader("Route through the plant")
            st.dataframe(q(f"SELECT stage_no, stage, scan_ts FROM stage_scans WHERE barcode = '{bc.strip()}' "
                           f"ORDER BY stage_no"), width="stretch")
            st.subheader("Inspection")
            st.dataframe(q(f"SELECT * FROM inspections WHERE barcode = '{bc.strip()}'"), width="stretch")

with tabs[2]:
    up = st.file_uploader("Upload a glass/surface image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        st.image(up, width=260)
        if not WEIGHTS.exists():
            st.info("No model found. Install requirements-vision.txt and run python vision/train_defects.py")
        else:
            from PIL import Image
            from ultralytics import YOLO
            model = YOLO(str(WEIGHTS))
            res = model(Image.open(up).convert("RGB"), verbose=False)[0]
            top = res.names[res.probs.top1]
            conf = float(res.probs.top1conf)
            label = CLASS_MAP.get(top, top)
            result = "SCRAP" if label in ("Edge Crack", "Stone/Inclusion") else "REWORK"
            st.metric("Defect", label, f"{conf:.1%} confidence")
            st.write(f"Disposition: **{result}**")

with tabs[3]:
    ev = csv("spc/out_of_control_events.csv")
    if ev is not None:
        st.metric("Out-of-control furnace readings", len(ev))
        st.dataframe(ev.sort_values("ts", ascending=False), width="stretch")
    cap = csv("spc/capability_cp_cpk.csv")
    if cap is not None:
        st.subheader("Process capability (Cpk below 1.33 needs attention)")
        st.dataframe(cap.sort_values("Cpk"), width="stretch")
    for img in ["p_chart_daily_defect_rate.png", "imr_furnace_Tempering_PreAssembly_L2.png"]:
        p = OUT / "spc" / img
        if p.exists():
            st.image(str(p))

with tabs[4]:
    import json
    mfile = OUT / "maintenance" / "metrics.json"
    if not mfile.exists():
        st.info("Run: python maintenance/download_ai4i.py, then python maintenance/train_maintenance.py")
    else:
        m = json.loads(mfile.read_text())
        c = st.columns(4)
        c[0].metric("Recall (failures caught)", f"{m['recall']:.1%}")
        c[1].metric("Precision", f"{m['precision']:.1%}")
        c[2].metric("F1", f"{m['f1']:.3f}")
        c[3].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
        st.caption(f"XGBoost on AI4I 2020 ({m['rows']:,} machine records, {m['failure_rate']:.1%} failures)")
        fi = OUT / "maintenance" / "feature_importance.png"
        if fi.exists():
            st.image(str(fi))

with tabs[5]:
    st.subheader("Material plan (MRP)")
    st.dataframe(csv("mrp/material_plan.csv"), width="stretch")
    st.subheader("Abnormal data report")
    st.dataframe(csv("mrp/abnormal_data_report.csv"), width="stretch")
    st.subheader("Packing lists")
    pl = csv("packing/packing_lists.csv")
    if pl is not None:
        order = st.selectbox("Order", sorted(pl.order_id.unique()))
        st.dataframe(pl[pl.order_id == order], width="stretch")
