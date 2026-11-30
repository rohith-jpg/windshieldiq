<p align="center">
  <img src="assets/banner.svg" alt="WindshieldIQ – automotive glass quality and production analytics" width="100%">
</p>

<p align="center">
  <a href="https://github.com/rohith-jpg/windshieldiq/actions/workflows/ci.yml"><img src="https://github.com/rohith-jpg/windshieldiq/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/SQLite-mini--MES-003B57?logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/XGBoost-maintenance-1F7A8C" alt="XGBoost">
  <img src="https://img.shields.io/badge/YOLOv8-defect%20vision-14213D" alt="YOLOv8">
  <img src="https://img.shields.io/badge/R-qcc%20SPC-276DC3?logo=r&logoColor=white" alt="R">
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

**WindshieldIQ** models an automotive glass plant end to end: it tracks every lite through nine
production stages by barcode, classifies surface defects with a vision model, runs statistical process
control (SPC), predicts machine failures, builds mixed packing orders, plans materials, and puts all of
it in one app for quality engineers, shift leads and line operators.

> [!NOTE]
> **About the data.** Production, process, order and inventory data are **simulated** from the general
> auto glass process. A furnace drift and a small number of data errors are injected on purpose so the
> analysis has real problems to find. The defect images (NEU Surface Defect Database) and machine data
> (AI4I 2020) are real public datasets. NEU images are steel-surface defects, mapped to the closest glass
> defect type.

## Contents

[What it does](#what-it-does) · [Screenshots](#screenshots) · [How it works](#how-it-works) ·
[Results](#results) · [Tech stack](#tech-stack) · [Setup](#setup) · [Try it](#try-the-core-features) ·
[Compared with alternatives](#compared-with-the-manual-process-and-alternatives) ·
[Implemented vs planned](#implemented-vs-planned) · [Project layout](#project-layout)

## What it does

**The problem.** In a glass plant, quality data is spread across stage scans, inspection logs, furnace
readings, packing sheets and inventory spreadsheets. When defects rise, someone has to pull those pieces
together by hand to find out which line, shift and process step caused it, often days later.

**Who it helps**

| Role | What they use it for |
|---|---|
| Quality engineer | SPC alerts, Cp/Cpk, defect Pareto, 8D root-cause work |
| Shift lead | Start-of-shift check of yield, scrap and out-of-control lines |
| Line operator | Tracing a barcode, checking a part's route and inspection result |
| Planner / logistics | Material reorder points, abnormal data, mixed packing for ARG orders |
| Maintenance | Which equipment conditions are most linked to failures |

**A realistic example.** At the start of third shift, the shift lead opens **Overview** and sees
first-pass yield on Tempering Pre-Assembly L2 has dropped from about 96% to about 85%. **SPC** shows the
L2 furnace running about 10 °C above target, with 38 readings over the upper control limit and Cpk 0.76.
The lead holds L2 output, an operator traces a suspect lite in **Part lookup** to confirm it went through
the hot furnace, and the quality engineer opens an 8D using the
[report template in docs](docs/8D_report_tempering_L2.md). Planning checks **Packing & MRP** to see
which ARG racks are affected and whether materials need reordering.

## Screenshots

All screenshots are taken from the running app (`streamlit run app/app.py`) with the data in this repo.

| Overview | SPC |
|---|---|
| ![Overview: KPIs, yield trend, Pareto, defect heatmap](assets/screenshots/01_overview.png) | ![SPC: furnace control chart, out-of-control readings, Cpk](assets/screenshots/04_spc.png) |
| **Part lookup** | **Inspect image** |
| ![Part lookup: barcode route through 9 stages](assets/screenshots/02_part_lookup.png) | ![Inspect image: defect classification and disposition](assets/screenshots/03_inspect_image.png) |
| **Maintenance** | **Packing & MRP** |
| ![Maintenance: failure model metrics and drivers](assets/screenshots/05_maintenance.png) | ![Packing & MRP: material plan, abnormal data, packing lists](assets/screenshots/06_packing_mrp.png) |

## How it works

```mermaid
flowchart LR
    subgraph IN["Data in"]
        SIM["Plant simulator<br/>src/simulate.py"]
        NEU["NEU defect images"]
        AI4I["AI4I 2020<br/>machine data"]
    end
    subgraph MES["Mini-MES (SQLite)"]
        DB[("parts · stage_scans<br/>inspections · process<br/>orders · BOM · inventory")]
    end
    subgraph AN["Analysis"]
        VAL["Data validation"]
        SPC["SPC · Cp/Cpk · Pareto"]
        PACK["Mixed packing"]
        MRP["MRP planning"]
        VIS["YOLOv8 defect model"]
        PM["XGBoost failure model"]
    end
    subgraph OUT["Outputs"]
        APP["Streamlit app"]
        RPT["Reports · charts · PDFs"]
        BI["CSV exports for<br/>Power BI / Tableau / Excel"]
    end
    SIM --> DB
    DB --> VAL & SPC & PACK & MRP
    NEU --> VIS
    AI4I --> PM
    VAL & SPC & PACK & MRP --> RPT
    VIS & PM --> APP
    RPT --> APP
    DB --> BI
```

1. `src/simulate.py` generates 30 days of plant data (4 lines, 3 shifts, 9 stages) and loads it into SQLite.
2. `src/validate.py` checks for duplicate barcodes, missing stage scans and out-of-order timestamps.
3. `spc/spc_python.py` builds I-MR charts, per-line p-charts, Cp/Cpk and a defect Pareto.
4. `packing/mixed_packing.py` packs only lites that passed inspection into racks and prints barcode slips.
5. `mrp/mrp.py` forecasts demand, explodes the bill of materials, and flags reorders and abnormal data.
6. The vision and maintenance models are trained from public datasets and read by the app.
7. `app/app.py` shows everything in six tabs.

## Results

These come from running the scripts in this repo.

| Area | Result |
|---|---|
| Volume (simulated) | 20,698 lites inspected across 4 lines and 3 shifts over 30 days |
| Quality | 95.73% first-pass yield, 1.16% scrap, 3.11% rework |
| Data integrity | Validation caught 41 duplicate barcodes and 82 missing stage scans |
| SPC | 41 out-of-control furnace readings, 38 on Tempering Pre-Assembly L2; p-chart flagged L2 on 19–23 Nov |
| Root cause | L2 defect rate 13.85% on 19–23 Nov vs 3.89% the rest of the month; furnace ran ~10 °C hot; Cpk 0.76 |
| Shift effect | Third shift has the highest defect rate on every line (L2: 6.39% vs 4.33% on first shift) |
| Packing | 3,221 lites packed into 180 racks (50 mixed-part racks for ARG orders) |
| MRP | 30-day plan; 2 materials flagged for reorder (Ceramic Ink, Molding); negative Molding inventory flagged |
| Defect model | YOLOv8n-cls on NEU (1,800 images, 6 classes, 80/20 split): 360 / 360 validation images correct |
| Maintenance model | XGBoost on AI4I 2020 (10,000 records, 25% test split): recall 83.5%, precision 67.0%, F1 0.743, ROC-AUC 0.978 — caught 71 of 85 test failures with 35 false alarms |

> [!IMPORTANT]
> NEU is a small, well-studied benchmark where near-perfect accuracy is common. Real glass images with
> lighting, reflections and fine defects would be much harder, and this model has not been tested on them.

## Tech stack

| Technology | Purpose here | Why it fits |
|---|---|---|
| **Python** (pandas, NumPy) | Simulation, validation, SPC, packing, MRP | One language for data work, models and the app |
| **SQLite** | Mini-MES database (`db/schema.sql`) | No server to install; the schema also works in PostgreSQL |
| **Matplotlib** | Static SPC and Pareto charts saved to `output/` | Charts that can go into reports and the README |
| **R + qcc** | Same SPC charts in R (`spc/spc_r.R`) | qcc is a standard R package for control charts |
| **SAS** | Summary stats and logistic regression (`spc/sas/`) | Common in manufacturing quality teams; runs free on SAS OnDemand |
| **scikit-learn** | Train/test split and evaluation metrics | Standard, well-documented metrics |
| **XGBoost** | Machine failure prediction | Strong on tabular sensor data; handles class imbalance with `scale_pos_weight` |
| **Ultralytics YOLOv8** | Defect image classification | Small model (1.4M parameters) that trains on a laptop CPU in about 15 minutes |
| **python-barcode + ReportLab** | Code 128 barcodes and PDF packing slips | Lightweight, no external services |
| **Streamlit + Altair** | The six-tab app and interactive charts | A data app in Python with no front-end build step |
| **pytest + GitHub Actions** | Pipeline tests on every push | Catches broken outputs automatically |
| **Docker** | Container for the app | Same environment on any machine |

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/rohith-jpg/windshieldiq.git
cd windshieldiq
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                  # simulate data, validate, SPC, packing, MRP, BI exports
python -m pytest -q                # 7 pipeline tests
streamlit run app/app.py           # opens http://localhost:8501
```

**Maintenance model** (metrics are already in `output/maintenance/`; this retrains it)

```bash
python maintenance/download_ai4i.py
python maintenance/train_maintenance.py
```

**Defect model** (a trained model is included at `models/defect_classifier.pt`)

```bash
pip install -r requirements-vision.txt     # adds ultralytics (needed for the Inspect image tab)
python vision/prepare_neu.py "<path to unzipped NEU dataset>"
python vision/train_defects.py
```

**Docker**

```bash
docker build -t windshieldiq .
docker run -p 8501:8501 windshieldiq
```

**R and SAS (optional):** `install.packages("qcc")`, then `Rscript spc/spc_r.R`. For SAS, upload
`output/bi/*.csv` to SAS OnDemand for Academics and run `spc/sas/spc_analysis.sas`.

## Try the core features

1. **Overview:** find the red Tempering L2 line dropping on 19–23 Nov, and the dark third-shift cells in the heatmap.
2. **SPC:** keep "Tempering Pre-Assembly L2" selected; the red points are readings above the UCL.
3. **Part lookup:** try `FY100001` (passed, full route). Barcodes listed in `output/data_integrity_report.csv` show the duplicate and missing-scan warnings.
4. **Inspect image:** upload any image from the NEU dataset (needs `requirements-vision.txt`).
5. **Packing & MRP:** pick an order to see its racks; check which materials need reordering.
6. **Files:** open a packing slip in `output/packing/slips/`, the EDI sample in `output/mrp/sample_edi_850.txt`, and the [8D report](docs/8D_report_tempering_L2.md).

## Compared with the manual process and alternatives

| | Paper travelers + spreadsheets | Commercial MES / QMS | WindshieldIQ |
|---|---|---|---|
| Part traceability | Manual lookup across sheets | Full, real-time | By barcode, from the SQLite database |
| SPC charts | Built by hand, after the fact | Built in, real-time | Generated by scripts, refreshed on each run |
| Data validation | Spot checks | Enforced at entry | Batch checks for duplicates, missing and out-of-order scans |
| Defect inspection | Visual, by inspector | Often a separate vision system | Image classifier trained on a public dataset |
| Cost and setup | Low cost, high effort | License, integration, IT support | Free, runs on a laptop |
| Scale and reliability | Breaks down with volume | Built for production use | Single-user demo; not production-hardened |

**Benefits:** one place for traceability, SPC, packing and planning; every number is reproducible from
the scripts; easy to read and change.

**Tradeoffs and limitations:** runs in batch, not live from plant equipment; uses SQLite with no user
accounts or audit trail; the vision model has only seen steel-surface images; the plant data is simulated.

**When something else is better:** a real plant with live equipment, many users, or regulatory traceability
needs a commercial MES/QMS (for example Plex or a dedicated SPC system). A team that only needs control
charts may be better served by Minitab or the R `qcc` package on its own.

## Implemented vs planned

| Status | Item |
|---|---|
| ✅ Implemented | Mini-MES schema, plant simulator, data validation |
| ✅ Implemented | SPC in Python (I-MR, p-charts, Cp/Cpk, Pareto), R script, SAS script, 8D report |
| ✅ Implemented | YOLOv8 defect classifier (trained), XGBoost failure model (trained) |
| ✅ Implemented | Mixed packing with barcode PDF slips, MRP plan, abnormal-data report, EDI 850 sample |
| ✅ Implemented | Streamlit app (6 tabs), operator SOP, CSV exports for BI tools, tests, CI, Dockerfile |
| 🔲 Planned | Power BI and Tableau dashboards built from `output/bi/` |
| 🔲 Planned | Minitab capability study (`spc/minitab/` is a placeholder) |
| 🔲 Planned | Defect model trained and tested on real glass images |
| 🔲 Planned | PostgreSQL backend and live data entry instead of batch simulation |
| 🔲 Planned | Public deployment of the app (for example Streamlit Community Cloud) |

The R and SAS scripts are included but were not run as part of the CI checks.

## Project layout

```
app/           app.py – Streamlit app
db/            schema.sql – mini-MES tables
src/           simulate.py, validate.py
spc/           spc_python.py, spc_r.R, sas/, minitab/
vision/        prepare_neu.py, train_defects.py
maintenance/   download_ai4i.py, train_maintenance.py
packing/       mixed_packing.py
mrp/           mrp.py
dashboards/    export_for_bi.py
models/        defect_classifier.pt
docs/          8D report, operator SOP
assets/        banner and screenshots
output/        charts, reports and metrics (regenerated by the scripts)
tests/         test_pipeline.py
```

## Data sources

- AI4I 2020 Predictive Maintenance Dataset — S. Matzka, UCI Machine Learning Repository (dataset 601), CC BY 4.0
- NEU Surface Defect Database — K. Song and Y. Yan, Northeastern University

## Author

Rohith Singhu · [GitHub](https://github.com/rohith-jpg) · rohithsinghu7@gmail.com
