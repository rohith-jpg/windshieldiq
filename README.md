# WindshieldIQ – Automotive Glass Quality & Production Analytics

![CI](../../actions/workflows/ci.yml/badge.svg)

A portfolio project that models an automotive glass plant end to end: barcode tracking through every
production stage, AI defect inspection, SPC, predictive maintenance, mixed packing, material planning (MRP),
and an app for managers and line operators.

> **Data note.** Production, process, order and inventory data are **simulated** from the general auto glass
> process (cutting → edge grinding → ceramic printing → bending & tempering → lamination → coating →
> assembly → inspection → packing). A furnace drift and a few data errors are injected on purpose so the
> analysis has real problems to find. The defect images (NEU Surface Defect Database) and machine data
> (AI4I 2020) are public datasets. NEU images are steel-surface defects, mapped to the closest glass
> defect type for this project.

## Results

| Area | Result |
|---|---|
| Volume (simulated) | 20,698 lites inspected across 4 lines and 3 shifts over 30 days |
| Quality | 95.73% first-pass yield, 1.16% scrap, 3.11% rework |
| Data integrity | Validation caught 41 duplicate barcodes and 82 missing stage scans |
| SPC | 41 out-of-control furnace readings, 38 of them on Tempering Pre-Assembly L2; p-chart flagged L2 on 19–23 Nov |
| Root cause | L2 defect rate 13.85% on 19–23 Nov vs 3.89% the rest of the month; furnace ran ~10 °C hot; Cpk 0.76 → [8D report](docs/8D_report_tempering_L2.md) |
| Shift effect | Third shift has the highest defect rate on every line (L2: 6.39% vs 4.33% on first shift) |
| Packing | 3,221 lites packed into 180 racks (50 mixed-part racks for ARG orders) with barcode packing slips |
| MRP | 30-day material plan; Ceramic Ink flagged for reorder; negative Molding inventory flagged |
| Defect model | YOLOv8n-cls on NEU (1,800 images, 6 classes, 80/20 split): **360 / 360 validation images correct (100%)**. NEU is a small, well-studied benchmark where near-perfect accuracy is common; real glass images would be harder. |
| Maintenance model | XGBoost on AI4I 2020 (10,000 records, 3.4% failures, 25% test split): **recall 83.5%**, precision 67.0%, F1 0.743, ROC-AUC 0.978. Caught 71 of 85 test failures. |

![Furnace I-chart](output/spc/imr_furnace_Tempering_PreAssembly_L2.png)

| p-chart by line | Pareto of defects |
|---|---|
| ![p-chart](output/spc/p_chart_daily_defect_rate.png) | ![pareto](output/spc/pareto_defects.png) |

## Modules

| # | Module | Code | What it shows |
|---|---|---|---|
| 1 | Production Line Tracker (mini-MES) | `db/schema.sql`, `src/simulate.py`, `src/validate.py` | MES/Plex-style part tracking, barcodes, data integrity |
| 2 | Glass Defect Vision Inspection | `vision/prepare_neu.py`, `vision/train_defects.py` | YOLOv8 defect classification |
| 3 | Process Quality / SPC | `spc/spc_python.py`, `spc/spc_r.R`, `spc/sas/`, `docs/8D_report_tempering_L2.md` | I-MR, p-chart, Cp/Cpk, Pareto, 8D |
| 4 | Predictive Maintenance | `maintenance/download_ai4i.py`, `maintenance/train_maintenance.py` | XGBoost failure prediction |
| 5 | Mixed Packing Orders | `packing/mixed_packing.py` | Barcode packing slips (PDF), scan checks |
| 6 | Material Planning / MRP | `mrp/mrp.py` | Forecast, BOM explosion, safety stock, reorder point, abnormal-data report, EDI 850 sample |
| 7 | BI exports | `dashboards/export_for_bi.py` | Tidy CSVs for Power BI, Tableau and Excel |
| 8 | Operator App + SOP | `app/app.py`, `docs/operator_SOP.md` | Streamlit app, operator procedure |

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/rohith-jpg/windshieldiq.git
cd windshieldiq
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py              # simulate data, validate, BI exports, SPC, packing, MRP
python -m pytest -q            # pipeline checks
streamlit run app/app.py       # app at http://localhost:8501
```

**Maintenance model**

```bash
python maintenance/download_ai4i.py
python maintenance/train_maintenance.py
```

**Defect model** (optional; a trained model is included at `models/defect_classifier.pt`)

```bash
pip install -r requirements-vision.txt
# download the NEU Surface Defect Database and unzip it, then:
python vision/prepare_neu.py "<path to NEU folder>"
python vision/train_defects.py
```

The app's **Inspect image** tab needs `ultralytics` (from `requirements-vision.txt`) to run the model.

**R charts:** `install.packages("qcc")`, then `Rscript spc/spc_r.R` (after `run_all.py`).
**SAS:** upload `output/bi/*.csv` to SAS OnDemand for Academics and run `spc/sas/spc_analysis.sas`.

**Docker**

```bash
docker build -t windshieldiq .
docker run -p 8501:8501 windshieldiq
```

## Project layout

```
db/            schema.sql
src/           simulate.py, validate.py
spc/           spc_python.py, spc_r.R, sas/, minitab/
vision/        prepare_neu.py, train_defects.py
maintenance/   download_ai4i.py, train_maintenance.py
packing/       mixed_packing.py
mrp/           mrp.py
dashboards/    export_for_bi.py
app/           app.py (Streamlit)
models/        defect_classifier.pt
docs/          8D report, operator SOP
output/        charts, reports and metrics (regenerated by the scripts)
tests/         test_pipeline.py
```

## Tech stack

Python, pandas, NumPy, SQL (SQLite; schema is PostgreSQL-compatible), R (qcc), SAS, scikit-learn,
XGBoost, YOLOv8 (Ultralytics), python-barcode, ReportLab, Streamlit, Docker, GitHub Actions.

## Data sources

- AI4I 2020 Predictive Maintenance Dataset — S. Matzka, UCI Machine Learning Repository (dataset 601), CC BY 4.0
- NEU Surface Defect Database — K. Song and Y. Yan, Northeastern University
