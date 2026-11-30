"""Pipeline checks. Run after `python run_all.py`:  python -m pytest -q"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spc"))
from spc_python import cp_cpk  # noqa: E402

DB = ROOT / "data" / "windshieldiq.db"
OUT = ROOT / "output"


def test_database_has_all_tables():
    con = sqlite3.connect(DB)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    con.close()
    assert {"parts", "stage_scans", "inspections", "process_measurements", "customer_orders",
            "order_lines", "bom", "inventory", "part_catalog"} <= names


def test_validation_catches_injected_errors():
    rep = pd.read_csv(OUT / "data_integrity_report.csv")
    assert (rep.issue == "Duplicate barcode").sum() > 0
    assert (rep.issue == "Missing stage scan").sum() > 0


def test_spc_flags_tempering_drift():
    ev = pd.read_csv(OUT / "spc" / "out_of_control_events.csv")
    top_line = ev.line.value_counts().idxmax()
    assert top_line == "Tempering Pre-Assembly L2"


def test_cp_cpk_math():
    x = pd.Series(np.random.default_rng(0).normal(50, 1, 5000))
    cp, cpk = cp_cpk(x, 44, 56)
    assert abs(cp - 2.0) < 0.1 and abs(cpk - 2.0) < 0.1


def test_packing_only_uses_passed_parts():
    packed = pd.read_csv(OUT / "packing" / "packing_lists.csv")
    con = sqlite3.connect(DB)
    bad = pd.read_sql("SELECT barcode FROM inspections WHERE result != 'PASS'", con)
    con.close()
    assert not packed.barcode.isin(bad.barcode).any()
    assert packed.barcode.is_unique


def test_mrp_flags_negative_inventory():
    ab = pd.read_csv(OUT / "mrp" / "abnormal_data_report.csv")
    assert "Negative inventory" in set(ab.issue)
    plan = pd.read_csv(OUT / "mrp" / "material_plan.csv")
    assert set(plan.action) <= {"OK", "REORDER NOW"}


def test_out_of_control_events_have_valid_shifts():
    ev = pd.read_csv(OUT / "spc" / "out_of_control_events.csv")
    assert set(ev["shift"].unique()) <= {1, 2, 3}
