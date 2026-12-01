"""Generate SIMULATED automotive glass plant data and load it into the mini-MES (SQLite).

All production, process, order and inventory data here is simulated from the general
auto glass process. It is not real plant data. A drift is injected on purpose
(Tempering Pre-Assembly L2, days 18-22) so SPC has something real to find, and a small
number of data errors are injected so the validation step has something to catch.

Run:  python src/simulate.py
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.db import describe, get_engine, reset_schema  # noqa: E402
SEED = 42
DAYS = 30
START = datetime(2026, 11, 1)

STAGES = ["Cutting", "Edge Grinding", "Ceramic Printing", "Bending & Tempering",
          "Lamination", "Coating", "Assembly", "Inspection", "Packing"]

LINES = ["ARG Assembly L1", "Lamination Assembly L1", "Tempering Pre-Assembly L2",
         "Coating Connection L1"]

DEFECTS = ["Scratch", "Bubble", "Stone/Inclusion", "Chip", "Edge Crack", "Print Defect"]

CATALOG = [
    ("FW-1001", "Sedan A", "Windshield", "OEM"),
    ("FW-1002", "SUV B", "Windshield", "OEM"),
    ("FW-1003", "Truck C", "Windshield", "OEM"),
    ("FS-2001", "Sedan A", "Sidelite", "OEM"),
    ("FB-3001", "SUV B", "Backlite", "OEM"),
    ("AW-5001", "Sedan A", "Windshield", "ARG"),
    ("AW-5002", "SUV B", "Windshield", "ARG"),
    ("AW-5003", "Truck C", "Windshield", "ARG"),
    ("AS-6001", "Compact D", "Sidelite", "ARG"),
]

PROCESS_SPECS = {  # variable: (target, sigma)
    "furnace_temp_C": (640.0, 3.0),
    "bend_time_s": (38.0, 0.8),
    "autoclave_pressure_bar": (12.0, 0.25),
    "coating_thickness_nm": (85.0, 1.5),
}


def build(rng):
    catalog = pd.DataFrame(CATALOG, columns=["part_number", "vehicle_model", "glass_type", "market"])

    # Customer orders
    customers_oem = ["OEM Plant North", "OEM Plant South"]
    customers_arg = ["ARG Distributor East", "ARG Distributor West", "ARG Distributor Central"]
    orders, order_lines = [], []
    for i in range(40):
        market = "ARG" if i % 3 else "OEM"
        cust = rng.choice(customers_arg if market == "ARG" else customers_oem)
        oid = f"SO-{26000 + i}"
        due = START + timedelta(days=int(rng.integers(5, DAYS + 5)))
        orders.append((oid, cust, market, due.date().isoformat()))
        parts = catalog[catalog.market == market].part_number.tolist()
        n_lines = int(rng.integers(2, 5)) if market == "ARG" else 1   # ARG orders are mixed
        for pn in rng.choice(parts, size=min(n_lines, len(parts)), replace=False):
            order_lines.append((oid, pn, int(rng.integers(10, 60))))
    orders = pd.DataFrame(orders, columns=["order_id", "customer", "market", "due_date"])
    order_lines = pd.DataFrame(order_lines, columns=["order_id", "part_number", "qty"])

    # Parts, stage scans, inspections, process measurements
    parts, scans, insp, meas = [], [], [], []
    serial = 100000
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for shift in (1, 2, 3):
            shift_start = day + timedelta(hours=6 + 8 * (shift - 1))
            for line in LINES:
                drift = (line == "Tempering Pre-Assembly L2") and (18 <= d <= 22)
                # process measurements: 8 readings per shift per variable
                for k in range(8):
                    ts = shift_start + timedelta(hours=k)
                    for var, (mu, sd) in PROCESS_SPECS.items():
                        shift_offset = 0.0
                        if drift and var == "furnace_temp_C":
                            shift_offset = 9.0          # furnace running hot
                        if shift == 3:
                            shift_offset += 0.3 * sd    # small night-shift effect
                        meas.append((ts.isoformat(), line, shift, var,
                                     round(rng.normal(mu + shift_offset, sd), 3)))
                n_parts = int(rng.integers(45, 70))
                for _ in range(n_parts):
                    serial += 1
                    bc = f"FY{serial}"
                    row = catalog.sample(1, random_state=int(rng.integers(1e9))).iloc[0]
                    cand = order_lines[order_lines.part_number == row.part_number].order_id.tolist()
                    oid = rng.choice(cand) if cand else None
                    parts.append((bc, row.part_number, line, shift, day.date().isoformat(), oid))
                    t = shift_start + timedelta(minutes=int(rng.integers(0, 400)))
                    for s_no, stage in enumerate(STAGES, start=1):
                        t += timedelta(minutes=int(rng.integers(4, 15)))
                        scans.append((bc, s_no, stage, t.isoformat()))
                    # defect probability
                    p_def = 0.035 + (0.012 if shift == 3 else 0.0) + (0.10 if drift else 0.0)
                    if rng.random() < p_def:
                        if drift:
                            dtype = rng.choice(["Edge Crack", "Chip", "Bubble"], p=[0.5, 0.35, 0.15])
                        else:
                            dtype = rng.choice(DEFECTS, p=[0.30, 0.18, 0.15, 0.17, 0.08, 0.12])
                        result = "SCRAP" if dtype in ("Edge Crack", "Stone/Inclusion") else "REWORK"
                        conf = round(float(rng.uniform(0.70, 0.99)), 3)
                    else:
                        dtype, result, conf = None, "PASS", round(float(rng.uniform(0.85, 0.999)), 3)
                    insp.append((bc, result, dtype, conf, t.isoformat()))

    parts = pd.DataFrame(parts, columns=["barcode", "part_number", "line", "shift", "prod_date", "order_id"])
    scans = pd.DataFrame(scans, columns=["barcode", "stage_no", "stage", "scan_ts"])
    insp = pd.DataFrame(insp, columns=["barcode", "result", "defect_type", "confidence", "inspected_ts"])
    meas = pd.DataFrame(meas, columns=["ts", "line", "shift", "variable", "value"])

    # Inject data errors for the validation step (about 0.2% of records)
    n_err = max(5, len(parts) // 500)
    dup = parts.sample(n_err, random_state=1).copy()
    parts = pd.concat([parts, dup], ignore_index=True)                 # duplicate barcodes
    drop_idx = scans[scans.stage == "Ceramic Printing"].sample(n_err, random_state=2).index
    scans = scans.drop(drop_idx)                                         # missing stage scans
    skip_idx = scans[scans.stage == "Lamination"].sample(n_err, random_state=3).index
    scans = scans.drop(skip_idx)                                         # skipped lamination

    # Bill of materials (per part)
    bom = []
    for pn, model, gtype, market in CATALOG:
        if gtype == "Windshield":
            bom += [(pn, "Float Glass", 2.0, "lite"), (pn, "PVB Interlayer", 1.6, "m2"),
                    (pn, "Ceramic Ink", 0.05, "kg"), (pn, "Mirror Bracket", 1, "ea"),
                    (pn, "Molding", 1, "ea")]
        else:
            bom += [(pn, "Float Glass", 1.0, "lite"), (pn, "Ceramic Ink", 0.02, "kg"),
                    (pn, "Molding", 1, "ea")]
    bom = pd.DataFrame(bom, columns=["part_number", "material", "qty_per", "unit"])

    inventory = pd.DataFrame([
        ("Float Glass", 20000, 10, "lite"),
        ("PVB Interlayer", 22000, 21, "m2"),
        ("Ceramic Ink", 150, 7, "kg"),
        ("Mirror Bracket", 9000, 14, "ea"),
        ("Molding", -15, 12, "ea"),          # injected abnormal: negative inventory
    ], columns=["material", "on_hand", "lead_time_days", "unit"])

    return dict(part_catalog=catalog, parts=parts, stage_scans=scans, inspections=insp,
                process_measurements=meas, customer_orders=orders, order_lines=order_lines,
                bom=bom, inventory=inventory)


def main():
    rng = np.random.default_rng(SEED)
    tables = build(rng)
    engine = get_engine()
    reset_schema(engine)
    # PostgreSQL: multi-row INSERTs are fastest. SQLite: plain executemany, because older SQLite
    # builds (as on Streamlit Community Cloud) cap the number of values in one statement.
    multi = dict(method="multi", chunksize=2000) if engine.dialect.name == "postgresql" else dict(chunksize=5000)
    for name, df in tables.items():
        df.to_sql(name, engine, if_exists="append", index=False, **multi)
    for name, df in tables.items():
        print(f"{name:22s} {len(df):>8,} rows")
    print(f"Saved SIMULATED data to {describe()}")


if __name__ == "__main__":
    main()
