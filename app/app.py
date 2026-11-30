"""WindshieldIQ – plant quality app for managers and line operators (Streamlit).

Run:  streamlit run app/app.py

Pages (tabs):
- Overview: first-pass yield, scrap, rework, yield trend, defect Pareto, defect rate by line and shift
- Part lookup: scan/enter a barcode -> route through the stages + inspection result
- Inspect image: upload a glass/surface image -> defect class and disposition (YOLOv8 model)
- SPC: furnace control chart with limits, out-of-control readings, Cp/Cpk
- Maintenance: failure-prediction model metrics and drivers
- Packing & MRP: packing lists, exceptions, material plan, abnormal-data report
Production data is simulated (see README).
"""
import json
import sqlite3
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "windshieldiq.db"
OUT = ROOT / "output"
TRAINED = ROOT / "runs" / "classify" / "defects" / "weights" / "best.pt"
WEIGHTS = TRAINED if TRAINED.exists() else ROOT / "models" / "defect_classifier.pt"
CLASS_MAP = {"crazing": "Edge Crack", "inclusion": "Stone/Inclusion", "patches": "Print Defect",
             "pitted_surface": "Chip", "rolled-in_scale": "Bubble", "scratches": "Scratch"}

# Palette (checked for contrast on white): navy text, teal primary, red alert, grey secondary text
NAVY, TEAL, RED, GREY = "#14213D", "#1F7A8C", "#C0392B", "#5B6573"
LINE_DOMAIN = ["ARG Assembly L1", "Coating Connection L1", "Lamination Assembly L1", "Tempering Pre-Assembly L2"]
LINE_COLORS = ["#7FB7BE", "#14213D", "#1F7A8C", "#C0392B"]

st.set_page_config(page_title="WindshieldIQ", page_icon=":material/window:", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1280px; }}
  h1, h2, h3, h4 {{ color: {NAVY}; letter-spacing: -0.01em; }}
  .wiq-hero {{ background: linear-gradient(120deg, {NAVY} 0%, {TEAL} 100%); color: #fff;
              padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 1.1rem; }}
  .wiq-hero h1 {{ color: #fff; font-size: 1.7rem; margin: 0; padding: 0; }}
  .wiq-hero p {{ color: #E6F1F3; margin: .25rem 0 0 0; font-size: .95rem; }}
  .wiq-badge {{ display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.4);
               border-radius: 999px; padding: .1rem .6rem; font-size: .75rem; margin-left: .5rem; vertical-align: middle; }}
  div[data-testid="stMetric"] {{ background: #fff; border: 1px solid #E3E8EE; border-radius: 12px;
               padding: .8rem 1rem; box-shadow: 0 1px 2px rgba(20,33,61,.05); }}
  div[data-testid="stMetricLabel"] p {{ color: {GREY}; font-weight: 600; }}
  .wiq-note {{ color: {GREY}; font-size: .85rem; }}
  .wiq-pill {{ display:inline-block; padding:.15rem .6rem; border-radius:999px; font-weight:600; font-size:.85rem; }}
  .pass {{ background:#E3F2EC; color:#1E6B4A; }} .rework {{ background:#FDF1DE; color:#8A5A12; }}
  .scrap {{ background:#FBE4E1; color:#9B2C1F; }}
  .wiq-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:.75rem; margin:.4rem 0 .9rem 0; }}
  .wiq-card {{ background:#fff; border:1px solid #E3E8EE; border-radius:12px; padding:.7rem .9rem; }}
  .wiq-card .k {{ color:{GREY}; font-size:.8rem; font-weight:600; }}
  .wiq-card .v {{ color:{NAVY}; font-size:1.15rem; font-weight:600; margin-top:.15rem; }}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def q(sql, params=()):
    with sqlite3.connect(DB) as con:
        return pd.read_sql(sql, con, params=params)


def csv(path):
    p = OUT / path
    return pd.read_csv(p) if p.exists() else None


def short(line):
    """Short line name for cards, e.g. 'Tempering L2'."""
    return f"{line.split(' ')[0]} {line.split(' ')[-1]}"


def info_cards(items):
    """Small responsive info cards for text values that would be cut off in st.metric."""
    cells = "".join(f'<div class="wiq-card"><div class="k">{k}</div><div class="v">{v}</div></div>'
                    for k, v in items.items())
    st.markdown(f'<div class="wiq-grid">{cells}</div>', unsafe_allow_html=True)


def pill(result):
    return f'<span class="wiq-pill {result.lower()}">{result}</span>'


st.markdown(
    '<div class="wiq-hero"><h1>WindshieldIQ <span class="wiq-badge">simulated plant data</span></h1>'
    '<p>Automotive glass quality and production analytics: barcode tracking, defect inspection, '
    'SPC, predictive maintenance, packing and material planning.</p></div>',
    unsafe_allow_html=True)

if not DB.exists():
    st.error("Database not found. Run `python run_all.py` first.")
    st.stop()

with st.sidebar:
    st.markdown("### :material/factory: Plant")
    st.markdown("4 lines · 3 shifts · 30 days")
    st.markdown("**Process:** cutting → edge grinding → ceramic printing → bending & tempering → "
                "lamination → coating → assembly → inspection → packing")
    st.divider()
    st.markdown("### :material/help: How to use")
    st.markdown("1. **Overview** for yield and scrap\n2. **SPC** for process alerts\n"
                "3. **Part lookup** to trace a barcode\n4. **Inspect image** to classify a defect")
    st.caption("Production data is simulated. Defect images: NEU dataset. Machine data: AI4I 2020.")

tabs = st.tabs([":material/monitoring: Overview", ":material/qr_code_scanner: Part lookup",
                ":material/image_search: Inspect image", ":material/stacked_line_chart: SPC",
                ":material/build: Maintenance", ":material/inventory_2: Packing & MRP"])

# ---------------- Overview ----------------
with tabs[0]:
    kpi = csv("bi/kpi_daily_line_shift.csv")
    if kpi is None:
        st.warning("Run `python run_all.py` first.")
    else:
        tot = kpi[["units", "first_pass", "scrap", "rework"]].sum()
        c = st.columns(4)
        c[0].metric("Lites inspected", f"{int(tot.units):,}")
        c[1].metric("First-pass yield", f"{tot.first_pass / tot.units:.2%}")
        c[2].metric("Scrap rate", f"{tot.scrap / tot.units:.2%}")
        c[3].metric("Rework rate", f"{tot.rework / tot.units:.2%}")

        st.markdown("#### First-pass yield by day and line")
        by_day = kpi.groupby(["prod_date", "line"])[["first_pass", "units"]].sum().reset_index()
        by_day["fpy"] = by_day.first_pass / by_day.units * 100
        by_day["prod_date"] = pd.to_datetime(by_day.prod_date)
        chart = alt.Chart(by_day).mark_line(point=alt.OverlayMarkDef(size=18), strokeWidth=2).encode(
            x=alt.X("prod_date:T", title=None),
            y=alt.Y("fpy:Q", title="First-pass yield (%)", scale=alt.Scale(domain=[80, 100])),
            color=alt.Color("line:N", title="Line", scale=alt.Scale(domain=LINE_DOMAIN, range=LINE_COLORS),
                            legend=alt.Legend(orient="bottom", labelLimit=260, columns=2)),
            tooltip=[alt.Tooltip("prod_date:T", title="Date"), "line:N",
                     alt.Tooltip("fpy:Q", title="FPY %", format=".2f")],
        ).properties(height=300)
        st.altair_chart(chart, use_container_width=True)
        st.markdown('<p class="wiq-note">Tempering Pre-Assembly L2 dips on 19–23 Nov: the furnace ran hot '
                    '(see SPC).</p>', unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            st.markdown("#### Defect Pareto")
            par = csv("spc/pareto_defects.csv")
            par.columns = ["defect", "count", "cum_pct"]
            bars = alt.Chart(par).mark_bar(color=TEAL, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("defect:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelOverlap=False, labelFontSize=10)),
                y=alt.Y("count:Q", title="Defects"),
                tooltip=["defect", "count", alt.Tooltip("cum_pct", title="Cumulative %")])
            line = alt.Chart(par).mark_line(color=RED, point=alt.OverlayMarkDef(color=RED)).encode(
                x=alt.X("defect:N", sort=None),
                y=alt.Y("cum_pct:Q", title="Cumulative %", scale=alt.Scale(domain=[0, 100])))
            st.altair_chart(alt.layer(bars, line).resolve_scale(y="independent").properties(height=300),
                            use_container_width=True)
        with right:
            st.markdown("#### Defect rate by line and shift (%)")
            heat = csv("spc/defect_rate_by_line_shift_pct.csv").melt(
                id_vars="line", var_name="shift", value_name="rate")
            base = alt.Chart(heat).encode(
                x=alt.X("shift:N", title="Shift", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("line:N", title=None, axis=alt.Axis(labelLimit=220)))
            hm = base.mark_rect(cornerRadius=4).encode(
                color=alt.Color("rate:Q", title="%", scale=alt.Scale(scheme="tealblues")))
            txt = base.mark_text(fontSize=13, fontWeight="bold").encode(
                text=alt.Text("rate:Q", format=".1f"),
                color=alt.condition(alt.datum.rate > 6, alt.value("white"), alt.value(NAVY)))
            st.altair_chart((hm + txt).properties(height=300), use_container_width=True)

# ---------------- Part lookup ----------------
with tabs[1]:
    st.markdown("#### Trace a part by barcode")
    bc = st.text_input("Scan or type a part barcode", value="FY100001", max_chars=12).strip()
    if bc:
        part = q("SELECT p.*, c.vehicle_model, c.glass_type, c.market FROM parts p "
                 "JOIN part_catalog c ON c.part_number = p.part_number WHERE p.barcode = ?", (bc,))
        if part.empty:
            st.warning("Barcode not found.")
        else:
            if len(part) > 1:
                st.error(f"Duplicate barcode: {len(part)} records share this ID. Set the part aside.")
            p = part.iloc[0]
            insp = q("SELECT * FROM inspections WHERE barcode = ?", (bc,))
            info_cards({"Part number": p.part_number, "Vehicle": p.vehicle_model, "Glass type": p.glass_type,
                        "Line": p.line, "Shift": p["shift"], "Market": p.market, "Order": p.order_id or "—"})
            if not insp.empty:
                r = insp.iloc[0]
                detail = f" — {r.defect_type}" if isinstance(r.defect_type, str) else ""
                st.markdown(f"**Inspection:** {pill(r.result)}{detail} &nbsp; "
                            f'<span class="wiq-note">confidence {r.confidence:.1%}</span>',
                            unsafe_allow_html=True)
            route = q("SELECT stage_no AS step, stage, scan_ts AS scanned FROM stage_scans "
                      "WHERE barcode = ? ORDER BY stage_no", (bc,))
            route["scanned"] = pd.to_datetime(route.scanned).dt.strftime("%d %b %Y, %H:%M")
            missing = sorted(set(range(1, 10)) - set(route.step))
            if missing:
                st.error(f"Missing stage scan(s): step {', '.join(map(str, missing))}.")
            st.dataframe(route, hide_index=True, width="stretch",
                         column_config={"step": st.column_config.NumberColumn("Step", width="small"),
                                        "stage": "Stage", "scanned": "Scanned"})

# ---------------- Inspect image ----------------
with tabs[2]:
    st.markdown("#### Classify a surface defect")
    st.markdown('<p class="wiq-note">Model: YOLOv8n classifier trained on the NEU surface defect images '
                '(steel defects mapped to the closest glass defect type).</p>', unsafe_allow_html=True)
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        col_img, col_res = st.columns([1, 2])
        col_img.image(up, width=240)
        if not WEIGHTS.exists():
            col_res.info("No model found. Run `python vision/train_defects.py`.")
        else:
            try:
                from PIL import Image
                from ultralytics import YOLO
            except ImportError:
                col_res.info("Install the vision extras: `pip install -r requirements-vision.txt`")
            else:
                model = YOLO(str(WEIGHTS))
                res = model(Image.open(up).convert("RGB"), verbose=False)[0]
                label = CLASS_MAP.get(res.names[res.probs.top1], res.names[res.probs.top1])
                result = "SCRAP" if label in ("Edge Crack", "Stone/Inclusion") else "REWORK"
                col_res.metric("Predicted defect", label)
                col_res.caption(f"Model confidence: {float(res.probs.top1conf):.1%}")
                col_res.markdown(f"Disposition: {pill(result)}", unsafe_allow_html=True)
                probs = pd.DataFrame({"defect": [CLASS_MAP.get(res.names[i], res.names[i])
                                                 for i in range(len(res.names))],
                                      "probability": res.probs.data.tolist()})
                col_res.altair_chart(alt.Chart(probs).mark_bar(color=TEAL).encode(
                    x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    y=alt.Y("defect:N", sort="-x", title=None)).properties(height=180),
                    use_container_width=True)

# ---------------- SPC ----------------
with tabs[3]:
    ev = csv("spc/out_of_control_events.csv")
    cap = csv("spc/capability_cp_cpk.csv")
    c = st.columns(3)
    if ev is not None:
        c[0].metric("Out-of-control furnace readings", len(ev))
        c[1].metric("Line with most alerts", short(ev.line.value_counts().idxmax()))
    if cap is not None:
        worst = cap.sort_values("Cpk").iloc[0]
        c[2].metric("Lowest Cpk (target ≥ 1.33)", f"{worst.Cpk:.2f}", help=f"{worst.line}, {worst.variable}")

    st.markdown("#### Furnace temperature control chart")
    meas = q("SELECT ts, line, value FROM process_measurements WHERE variable = 'furnace_temp_C'")
    lines = sorted(meas.line.unique())
    line_pick = st.selectbox("Line", lines, index=lines.index("Tempering Pre-Assembly L2"))
    g = meas[meas.line == line_pick].sort_values("ts").copy()
    g["ts"] = pd.to_datetime(g.ts)
    mr = np.abs(np.diff(g.value.values)).mean()
    center = g.value.mean()
    ucl, lcl = center + 2.66 * mr, center - 2.66 * mr
    g["status"] = np.where((g.value > ucl) | (g.value < lcl), "Out of control", "In control")
    base = alt.Chart(g).encode(x=alt.X("ts:T", title=None))
    pts = base.mark_circle(size=14).encode(
        y=alt.Y("value:Q", title="Furnace temp (°C)", scale=alt.Scale(zero=False)),
        color=alt.Color("status:N", scale=alt.Scale(domain=["In control", "Out of control"], range=[TEAL, RED]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("ts:T", title="Time"), alt.Tooltip("value:Q", format=".1f")])
    limits = pd.DataFrame({"y": [ucl, center, lcl],
                           "label": [f"UCL {ucl:.1f}", f"CL {center:.1f}", f"LCL {lcl:.1f}"]})
    rules = alt.Chart(limits).mark_rule(strokeDash=[5, 4], color=GREY).encode(y="y:Q")
    labels = alt.Chart(limits).mark_text(align="left", dx=4, dy=-6, color=GREY).encode(
        y="y:Q", x=alt.value(0), text="label:N")
    st.altair_chart((pts + rules + labels).properties(height=320), use_container_width=True)

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Out-of-control readings")
        if ev is not None:
            evs = ev.sort_values("ts", ascending=False)[["ts", "line", "shift", "value", "UCL", "LCL"]]
            st.dataframe(evs, hide_index=True, width="stretch", height=260, column_config={
                "ts": "Time", "line": "Line", "shift": "Shift",
                "value": st.column_config.NumberColumn("Temp (°C)", format="%.1f"),
                "UCL": st.column_config.NumberColumn("UCL", format="%.1f"),
                "LCL": st.column_config.NumberColumn("LCL", format="%.1f")})
    with right:
        st.markdown("#### Process capability")
        if cap is not None:
            st.dataframe(cap.sort_values("Cpk")[["line", "variable", "Cpk"]].rename(
                columns={"line": "Line", "variable": "Variable"}), hide_index=True,
                         width="stretch", height=260,
                         column_config={"Cpk": st.column_config.NumberColumn("Cpk", format="%.2f")})
    st.markdown('<p class="wiq-note">Root cause and actions: docs/8D_report_tempering_L2.md</p>',
                unsafe_allow_html=True)

# ---------------- Maintenance ----------------
with tabs[4]:
    mfile = OUT / "maintenance" / "metrics.json"
    if not mfile.exists():
        st.info("Run `python maintenance/download_ai4i.py` then `python maintenance/train_maintenance.py`.")
    else:
        m = json.loads(mfile.read_text())
        c = st.columns(4)
        c[0].metric("Recall (failures caught)", f"{m['recall']:.1%}")
        c[1].metric("Precision", f"{m['precision']:.1%}")
        c[2].metric("F1 score", f"{m['f1']:.3f}")
        c[3].metric("ROC-AUC", f"{m['roc_auc']:.3f}")
        tn, fp = m["confusion_matrix"][0]
        fn, tp = m["confusion_matrix"][1]
        st.markdown(f"On the test set the model caught **{tp} of {tp + fn}** machine failures and raised "
                    f"**{fp}** false alarms out of {tn + fp:,} normal runs.")
        st.caption(f"XGBoost on AI4I 2020 ({m['rows']:,} machine records, {m['failure_rate']:.1%} failures). "
                   "Machine types are relabeled as glass-plant equipment.")
        fi = OUT / "maintenance" / "feature_importance.png"
        if fi.exists():
            st.image(str(fi), width=620)

# ---------------- Packing & MRP ----------------
with tabs[5]:
    plan = csv("mrp/material_plan.csv")
    ab = csv("mrp/abnormal_data_report.csv")
    pl = csv("packing/packing_lists.csv")
    c = st.columns(4)
    if pl is not None:
        c[0].metric("Lites packed", f"{len(pl):,}")
        c[1].metric("Racks", pl.rack_id.nunique())
        c[2].metric("Mixed-part racks", int((pl.groupby("rack_id").part_number.nunique() > 1).sum()))
    if plan is not None:
        c[3].metric("Materials to reorder", int((plan.action == "REORDER NOW").sum()))
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### Material plan (30 days)")
        if plan is not None:
            show = plan[["material", "unit", "on_hand", "daily_need", "reorder_point", "days_of_cover", "action"]].copy()
            show["action"] = show.action.map({"REORDER NOW": "Reorder", "OK": "OK"})
            st.dataframe(show, hide_index=True, width="stretch", column_config={
                "material": "Material", "unit": "Unit", "on_hand": "On hand", "daily_need": "Daily need",
                "reorder_point": "Reorder point", "days_of_cover": "Days of cover", "action": "Action"})
    with right:
        st.markdown("#### Abnormal data")
        if ab is not None:
            st.dataframe(ab, hide_index=True, width="stretch",
                         column_config={"issue": "Issue", "item": "Item", "detail": "Detail"})
    st.markdown("#### Packing list by order")
    if pl is not None:
        order = st.selectbox("Order", sorted(pl.order_id.unique()))
        st.dataframe(pl[pl.order_id == order].drop(columns="order_id"), hide_index=True, width="stretch",
                     column_config={"customer": "Customer", "market": "Market", "rack_id": "Rack",
                                    "barcode": "Part barcode", "part_number": "Part number"})
