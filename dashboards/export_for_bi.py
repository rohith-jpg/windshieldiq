"""Export tidy CSVs for Power BI, Tableau Public, Excel and R.

Run after simulate.py:  python dashboards/export_for_bi.py
Outputs: output/bi/*.csv  (load these into Power BI Desktop / Tableau Public / Excel for the web)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.db import get_engine  # noqa: E402
OUT = ROOT / "output" / "bi"


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    con = get_engine()
    insp = pd.read_sql("""SELECT i.barcode, i.result, i.defect_type, i.confidence, i.inspected_ts,
                                 p.part_number, p.line, p.shift, p.prod_date,
                                 c.vehicle_model, c.glass_type, c.market
                          FROM inspections i JOIN parts p ON p.barcode = i.barcode
                          JOIN part_catalog c ON c.part_number = p.part_number""", con)
    insp = insp.drop_duplicates("barcode")
    insp.to_csv(OUT / "inspections.csv", index=False)
    pd.read_sql("SELECT * FROM process_measurements", con).to_csv(OUT / "process_measurements.csv", index=False)

    kpi = insp.assign(is_pass=insp.result == "PASS", is_scrap=insp.result == "SCRAP",
                      is_rework=insp.result == "REWORK")
    daily = kpi.groupby(["prod_date", "line", "shift"]).agg(
        units=("barcode", "size"), first_pass=("is_pass", "sum"),
        scrap=("is_scrap", "sum"), rework=("is_rework", "sum")).reset_index()
    daily["first_pass_yield_pct"] = (daily.first_pass / daily.units * 100).round(2)
    daily["scrap_rate_pct"] = (daily.scrap / daily.units * 100).round(2)
    daily.to_csv(OUT / "kpi_daily_line_shift.csv", index=False)

    weekly = daily.assign(week=pd.to_datetime(daily.prod_date).dt.to_period("W").astype(str)) \
        .groupby(["week", "line"])[["units", "first_pass", "scrap", "rework"]].sum().reset_index()
    weekly["first_pass_yield_pct"] = (weekly.first_pass / weekly.units * 100).round(2)
    weekly.to_csv(OUT / "kpi_weekly_line.csv", index=False)   # for the Excel weekly report
    tot = daily[["units", "first_pass", "scrap"]].sum()
    print(f"Units {tot.units:,} | first-pass yield {tot.first_pass / tot.units:.2%} | "
          f"scrap {tot.scrap / tot.units:.2%}  -> files in {OUT}")


if __name__ == "__main__":
    run()
