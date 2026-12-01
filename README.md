<p align="center">
  <img src="assets/banner.svg" alt="WindshieldIQ – automotive glass quality and production analytics" width="100%">
</p>

<p align="center">
  <a href="https://windshieldiq.streamlit.app"><img src="https://static.streamlit.io/badges/streamlit_badge_black_white.svg" alt="Open the live app"></a>
</p>

<p align="center">
  <a href="https://github.com/rohith-jpg/windshieldiq/actions/workflows/ci.yml"><img src="https://github.com/rohith-jpg/windshieldiq/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/PostgreSQL%20%7C%20SQLite-database-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL or SQLite">
  <img src="https://img.shields.io/badge/YOLOv8%20%2B%20ONNX-glass%20defects-14213D" alt="YOLOv8 + ONNX">
  <img src="https://img.shields.io/badge/XGBoost-maintenance-1F7A8C" alt="XGBoost">
  <img src="https://img.shields.io/badge/R-qcc%20SPC-276DC3?logo=r&logoColor=white" alt="R">
  <img src="https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white" alt="Docker">
</p>

**WindshieldIQ** models an automotive glass plant end to end: it tracks every lite through nine production
stages by barcode, inspects glass images for defects, runs statistical process control (SPC) and capability
studies, predicts machine failures, builds mixed packing orders, plans materials, and lets operators record
scans and inspections live — all in one app for quality engineers, shift leads and line operators.

**Live app: [windshieldiq.streamlit.app](https://windshieldiq.streamlit.app)** (free hosting; it may take
about a minute to wake up, and data entered there resets when the app restarts).

> [!NOTE]
> **About the data.** Production, process, order and inventory data are **simulated** from the general
> auto glass process; a furnace drift and a few data errors are injected on purpose so the analysis has
> real problems to find. The defect model is trained on **real glass images** (phone glass covers, from the
> public GlassCoverDefectDataset), not windshields. Machine data is the public AI4I 2020 dataset.

## Contents

[What it does](#what-it-does) · [Screenshots](#screenshots) · [How it works](#how-it-works) ·
[Results](#results) · [Tech stack](#tech-stack) · [Setup](#setup) · [Deploy](#deploy-to-streamlit-community-cloud) ·
[Try it](#try-the-core-features) · [Compared with alternatives](#compared-with-the-manual-process-and-alternatives) ·
[Implemented vs planned](#implemented-vs-planned) · [Project layout](#project-layout)

## What it does

**The problem.** In a glass plant, quality data is spread across stage scans, inspection logs, furnace
readings, packing sheets and inventory spreadsheets. When defects rise, someone has to pull those pieces
together by hand to find out which line, shift and process step caused it, often days later.

**Who it helps**

| Role | What they use it for |
|---|---|
| Quality engineer | SPC alerts, Cp/Cpk and Pp/Ppk, defect Pareto, 8D root-cause work |
| Shift lead | Start-of-shift check of yield, scrap and out-of-control lines |
| Line operator | Recording scans and inspections, tracing a barcode, checking a glass image |
| Planner / logistics | Material reorder points, abnormal data, mixed packing for ARG orders |
| Maintenance | Which equipment conditions are most linked to failures |

**A realistic example.** At the start of third shift, the shift lead opens **Overview** and sees first-pass
yield on Tempering Pre-Assembly L2 has dropped from about 96% to about 85%. **SPC** shows the L2 furnace
running about 10 °C above target, 38 readings above the upper control limit, and Ppk 0.76 against a 1.33
target. The lead holds L2 output, an operator traces a suspect lite in **Part lookup**, uploads its camera
image in **Inspect image**, and records the result in **Log data**. The quality engineer opens an 8D using
the [report in docs](docs/8D_report_tempering_L2.md), and planning checks **Packing & MRP** for affected
ARG racks and materials to reorder.

## Screenshots

All screenshots are taken from the running app (`streamlit run app/app.py`) with the data in this repo.

| Overview | SPC and capability |
|---|---|
| ![Overview: KPIs, yield trend, Pareto, defect heatmap](assets/screenshots/01_overview.png) | ![SPC: control chart, out-of-control readings, Cp/Cpk/Pp/Ppk, capability report](assets/screenshots/04_spc.png) |
| **Inspect image** (synthetic sample) | **Log data** (live entry) |
| ![Inspect image: window-by-window glass scan with flagged defects](assets/screenshots/03_inspect_image.png) | ![Log data: register a part, record scans and inspections](assets/screenshots/07_log_data.png) |
| **Part lookup** | **Maintenance** |
| ![Part lookup: barcode route through 9 stages](assets/screenshots/02_part_lookup.png) | ![Maintenance: failure model metrics and drivers](assets/screenshots/05_maintenance.png) |
| **Packing & MRP** | |
| ![Packing & MRP: material plan, abnormal data, packing lists](assets/screenshots/06_packing_mrp.png) | |

## How it works

```mermaid
flowchart LR
    subgraph IN["Data in"]
        SIM["Plant simulator<br/>src/simulate.py"]
        LIVE["Live entry<br/>app · Log data tab"]
        GLASS["Real glass images<br/>GlassCoverDefectDataset"]
        AI4I["AI4I 2020<br/>machine data"]
    end
    subgraph MES["Mini-MES database"]
        DB[("SQLite or PostgreSQL<br/>parts · scans · inspections<br/>process · orders · BOM · stock")]
    end
    subgraph AN["Analysis"]
        VAL["Data validation"]
        SPC["SPC · capability study"]
        PACK["Mixed packing"]
        MRP["MRP planning"]
        VIS["YOLOv8 glass model<br/>→ ONNX"]
        PM["XGBoost failure model"]
    end
    subgraph OUT["Outputs"]
        APP["Streamlit app"]
        RPT["Reports · charts · PDFs"]
        BI["CSV exports for<br/>Power BI / Tableau"]
    end
    SIM --> DB
    LIVE --> DB
    DB --> VAL & SPC & PACK & MRP
    GLASS --> VIS
    AI4I --> PM
    VAL & SPC & PACK & MRP --> RPT
    VIS & PM --> APP
    RPT --> APP
    DB --> BI
```

1. `src/simulate.py` generates 30 days of plant data (4 lines, 3 shifts, 9 stages) into the database.
   `src/db.py` connects to SQLite by default or PostgreSQL when `DATABASE_URL` is set.
2. `src/validate.py` checks for duplicate barcodes, missing stage scans and out-of-order timestamps.
3. `spc/spc_python.py` builds I-MR charts, per-line p-charts and a defect Pareto;
   `spc/capability_study.py` computes Cp/Cpk (within-shift sigma), Pp/Ppk (overall sigma),
   an Anderson-Darling normality test and expected PPM out of spec.
4. `packing/mixed_packing.py` packs only lites that passed inspection into racks and prints barcode slips.
5. `mrp/mrp.py` forecasts demand, explodes the bill of materials, and flags reorders and abnormal data.
6. `vision/prepare_glass.py` + `vision/train_glass.py` train the glass defect model and export it to ONNX;
   the app scans a whole image window by window with `src/glass_model.py` (no PyTorch needed).
7. `app/app.py` shows everything in seven tabs. On first launch it builds the database itself.

## Results

All numbers come from running the scripts in this repo.

**Plant analytics (simulated data)**

| Area | Result |
|---|---|
| Volume | 20,698 lites inspected across 4 lines and 3 shifts over 30 days |
| Quality | 95.73% first-pass yield, 1.16% scrap, 3.11% rework |
| Data integrity | Validation caught 41 duplicate barcodes and 82 missing stage scans |
| SPC | 41 out-of-control furnace readings, 38 on Tempering Pre-Assembly L2; p-chart flagged L2 on 19–23 Nov |
| Capability | L2 furnace: Ppk 0.76 and Cpk 1.14 over the month (target 1.33); excluding 19–23 Nov, Ppk 1.23 and Cpk 1.31 |
| Root cause | L2 defect rate 13.85% on 19–23 Nov vs 3.89% the rest of the month; furnace ran ~10 °C hot ([8D report](docs/8D_report_tempering_L2.md)) |
| Shift effect | Third shift has the highest defect rate on every line (L2: 6.39% vs 4.33% on first shift) |
| Packing | 3,221 lites packed into 180 racks (50 mixed-part racks for ARG orders) |
| MRP | 30-day plan; 2 materials flagged for reorder (Ceramic Ink, Molding); negative Molding inventory flagged |

**Glass defect model (real images)**

Trained on 6,000 patches (96 px) from the dataset's training images and tested on 1,600 patches from its
separate validation images: 400 each of point, line and area defects and defect-free glass.

| Metric | Result |
|---|---|
| 4-class accuracy | **95.0%** (1,520 / 1,600) |
| Defect vs good | recall 99.9%, precision 99.8% |
| Per class (precision / recall) | point 0.98 / 0.97 · line 0.92 / 0.92 · area 0.90 / 0.92 · good 1.00 / 1.00 |
| Main confusion | line ↔ area (57 of the 80 errors) |
| ONNX vs PyTorch | identical predictions on all 1,600 patches |

**Whole-image scan** (300 defect images and all 75 defect-free images from the validation split):

| Confidence threshold | Defect images caught | Defect-free images flagged (false alarm) |
|---|---|---|
| 0.70 | 299 / 300 (99.7%) | 25 / 75 (33%) |
| 0.80 | 296 / 300 (98.7%) | 17 / 75 (23%) |
| **0.90 (app default)** | **288 / 300 (96.0%)** | **12 / 75 (16%)** |
| 0.95 | 261 / 300 (87.0%) | 11 / 75 (15%) |
| 0.98 | 229 / 300 (76.3%) | 4 / 75 (5%) |

![Glass model confusion matrix](output/vision/glass_confusion.png)

> [!IMPORTANT]
> These are phone glass-cover images, not windshields. A windshield line has different glass, lighting,
> curvature and defect sizes, so the model would need retraining on images from that line. The bundled
> sample image is **synthetic** (drawn by `vision/make_sample.py`): the model flags its scratch but misses
> its drawn dots and stain, which look unlike the real training images.

**Maintenance model (AI4I 2020)** — XGBoost, 25% test split: recall 83.5%, precision 67.0%, F1 0.743,
ROC-AUC 0.978; caught 71 of 85 test failures with 35 false alarms out of 2,415 normal runs.

## Tech stack

| Technology | Purpose here | Why it fits |
|---|---|---|
| **Python** (pandas, NumPy) | Simulation, validation, SPC, packing, MRP | One language for data work, models and the app |
| **SQLAlchemy** | One database layer for every script and the app (`src/db.py`) | Same code runs on SQLite and PostgreSQL |
| **SQLite** | Default mini-MES database | No server to install |
| **PostgreSQL** + psycopg | Optional multi-user database (`DATABASE_URL`) | What a real plant system would use; tested in CI |
| **SciPy** | Anderson-Darling test and normal fits in the capability study | Standard statistics library |
| **Matplotlib** | SPC, capability and Pareto charts for reports | Charts that go into reports and the README |
| **R + qcc** | Same SPC charts in R (`spc/spc_r.R`) | qcc is a standard R package for control charts |
| **SAS** | Summary stats and logistic regression (`spc/sas/`) | Common in quality teams; runs free on SAS OnDemand |
| **Ultralytics YOLOv8** | Trains the glass defect classifier | Small model (1.4M parameters) that trains on a laptop CPU |
| **ONNX Runtime** | Runs the glass model in the app | Small install, no PyTorch, fast on CPU |
| **XGBoost** + scikit-learn | Machine failure prediction and metrics | Strong on tabular sensor data; handles class imbalance |
| **python-barcode + ReportLab** | Code 128 barcodes and PDF packing slips | Lightweight, no external services |
| **Streamlit + Altair** | The seven-tab app and interactive charts | A data app in Python with no front-end build step |
| **pytest + GitHub Actions** | 12 tests, run against SQLite and PostgreSQL on every push | Catches broken outputs on both databases |
| **Docker / Compose** | App container, optionally with PostgreSQL | Same environment on any machine |

## Setup

Requires Python 3.10 or newer.

```bash
git clone https://github.com/rohith-jpg/windshieldiq.git
cd windshieldiq
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                  # simulate data, validate, SPC, capability, packing, MRP, BI exports
python -m pytest -q                # 12 tests
streamlit run app/app.py           # opens http://localhost:8501
```

**Use PostgreSQL instead of SQLite**

```bash
pip install -r requirements-postgres.txt
export DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/windshieldiq   # Windows: set DATABASE_URL=...
python run_all.py
streamlit run app/app.py
```

Or run the app and a PostgreSQL server together: `docker compose up --build`.

**Retrain the glass defect model** (the trained model is included in `models/`)

```bash
pip install -r requirements-vision.txt
git clone https://github.com/Johnhushwill/GlassCoverDefectDataset
cd GlassCoverDefectDataset && zip -s 0 GlassCover_datset.zip --out full.zip && unzip full.zip && cd ..
python vision/prepare_glass.py GlassCoverDefectDataset/GlassCover_datset
python vision/train_glass.py                                  # ~15–25 min on CPU, exports ONNX
python vision/eval_glass_images.py GlassCoverDefectDataset/GlassCover_datset
```

**Retrain the maintenance model:** `python maintenance/download_ai4i.py` then `python maintenance/train_maintenance.py`.

**Power BI / Tableau:** follow [docs/powerbi_tableau_guide.md](docs/powerbi_tableau_guide.md); the theme and
DAX measures are in `dashboards/powerbi/`.

**R and SAS (optional):** `install.packages("qcc")`, then `Rscript spc/spc_r.R`. For SAS, upload
`output/bi/*.csv` to SAS OnDemand for Academics and run `spc/sas/spc_analysis.sas`.

## Deploy to Streamlit Community Cloud

The live app runs at [windshieldiq.streamlit.app](https://windshieldiq.streamlit.app). The app is set up for free hosting: it needs only `requirements.txt`, runs the glass model with ONNX Runtime,
and builds its own database on first launch.

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repository `rohith-jpg/windshieldiq`, branch `main`, main file path `app/app.py`.
4. **Deploy**. The first load takes about a minute while the database is built.

On Community Cloud the SQLite file is reset when the app restarts. For data that persists, add
`DATABASE_URL = "postgresql+psycopg://..."` in the app's **Settings → Secrets** (top-level secrets are
also exposed as environment variables) and add `psycopg[binary]` to `requirements.txt`.

## Try the core features

1. **Overview:** find the red Tempering L2 line dropping on 19–23 Nov, and the dark third-shift cells in the heatmap.
2. **SPC:** keep "Tempering Pre-Assembly L2" selected; red points are above the UCL. Scroll to the capability
   report to compare the month with and without the drift.
3. **Inspect image:** pick the synthetic sample, or upload a glass image; move the threshold to see the trade-off.
4. **Log data:** create a barcode, record a stage scan and an inspection, then look it up in **Part lookup**.
   Try saving the same stage twice to see the duplicate check. Click **Refresh analytics** to update the charts.
5. **Packing & MRP:** pick an order to see its racks; check which materials need reordering.
6. **Files:** a packing slip in `output/packing/slips/`, the EDI sample in `output/mrp/sample_edi_850.txt`,
   and the [8D report](docs/8D_report_tempering_L2.md).

## Compared with the manual process and alternatives

| | Paper travelers + spreadsheets | Commercial MES / QMS | WindshieldIQ |
|---|---|---|---|
| Part traceability | Manual lookup across sheets | Full, real-time | By barcode, from the database |
| Data entry | Paper, typed in later | Scanners and terminals | Web forms in the app (no scanner integration) |
| SPC and capability | Built by hand, after the fact | Built in, real-time | Scripts; refreshed on demand from the app |
| Data validation | Spot checks | Enforced at entry | Duplicate-scan check at entry, plus batch checks |
| Defect inspection | Visual, by inspector | Often a separate vision system | Image model trained on public phone-glass images |
| Cost and setup | Low cost, high effort | License, integration, IT support | Free; laptop, Docker or free cloud hosting |
| Scale and reliability | Breaks down with volume | Built for production use | Demo scale; no user accounts or audit trail |

**Benefits:** one place for traceability, SPC, packing and planning; every number reproducible from the
scripts; runs on SQLite or PostgreSQL; easy to read and change.

**Tradeoffs and limitations:** analytics refresh in batch, not continuously; no logins, roles or audit trail;
no connection to plant equipment or barcode scanners; the vision model has not seen windshield images and
raises false alarms on about 1 in 6 clean images at the default threshold; the plant data is simulated.

**When something else is better:** a real plant with live equipment, many users or regulatory traceability
needs a commercial MES/QMS (for example Plex or a dedicated SPC system). A team that only needs control
charts and capability studies may be better served by Minitab or the R `qcc` package on its own.

## Implemented vs planned

| Status | Item |
|---|---|
| ✅ Implemented | Mini-MES schema, plant simulator, data validation |
| ✅ Implemented | SPC in Python (I-MR, p-charts, Pareto), R script, SAS script, 8D report |
| ✅ Implemented | Capability study: Cp/Cpk, Pp/Ppk, normality test, PPM, report chart (Python, same method as Minitab's normal capability analysis) |
| ✅ Implemented | Glass defect model trained and tested on real glass images; whole-image scan in the app; ONNX export |
| ✅ Implemented | PostgreSQL backend (SQLite still the default) and live data entry in the app |
| ✅ Implemented | XGBoost failure model, mixed packing with barcode PDF slips, MRP plan, EDI 850 sample |
| ✅ Implemented | Streamlit app (7 tabs), operator SOP, BI exports, 12 tests, CI on SQLite and PostgreSQL |
| ✅ Implemented | Public deployment on Streamlit Community Cloud: [windshieldiq.streamlit.app](https://windshieldiq.streamlit.app) |
| 🟡 Partial | Power BI / Tableau: theme, DAX measures and build guide included; the `.pbix` and Tableau workbook are not built yet |
| 🔲 Planned | Minitab version of the capability study (needs a Minitab licence) |
| 🔲 Planned | Defect model trained on windshield images from a real line |
| 🔲 Planned | User logins, audit trail and barcode-scanner input |

`docker-compose.yml` and the Dockerfile are included but were not built in this environment.

## Project layout

```
app/           app.py – Streamlit app (7 tabs)
db/            schema.sql – mini-MES tables (SQLite and PostgreSQL)
src/           db.py, simulate.py, validate.py, glass_model.py
spc/           spc_python.py, capability_study.py, spc_r.R, sas/
vision/        prepare_glass.py, train_glass.py, eval_glass_images.py, make_sample.py
               (prepare_neu.py, train_defects.py: earlier steel-defect baseline)
maintenance/   download_ai4i.py, train_maintenance.py
packing/       mixed_packing.py
mrp/           mrp.py
dashboards/    export_for_bi.py, powerbi/ (theme, DAX measures)
models/        glass_defect_classifier.onnx / .pt
docs/          8D report, operator SOP, Power BI / Tableau guide
assets/        banner, screenshots, synthetic sample image
output/        charts, reports and metrics (regenerated by the scripts)
tests/         test_pipeline.py, test_app.py
```

## Data sources

- GlassCoverDefectDataset — JohnHush, Guangdong Provincial Key Laboratory of Precision Equipment and
  Manufacturing, South China University of Technology ([GitHub](https://github.com/Johnhushwill/GlassCoverDefectDataset)).
  Images are not redistributed here.
- AI4I 2020 Predictive Maintenance Dataset — S. Matzka, UCI Machine Learning Repository (dataset 601), CC BY 4.0
- NEU Surface Defect Database — K. Song and Y. Yan, Northeastern University (earlier baseline only)

## Author

Rohith Singhu · [GitHub](https://github.com/rohith-jpg) · rohithsinghu7@gmail.com
