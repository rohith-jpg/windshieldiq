"""Pipeline checks. Run after `python run_all.py`:  python -m pytest -q

Uses the same database as the scripts (SQLite, or PostgreSQL when DATABASE_URL is set)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "spc"))
from spc_python import cp_cpk  # noqa: E402

sys.path.insert(0, str(ROOT))
from src.db import get_engine  # noqa: E402
from sqlalchemy import inspect  # noqa: E402

OUT = ROOT / "output"


def test_database_has_all_tables():
    names = set(inspect(get_engine()).get_table_names())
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
    bad = pd.read_sql("SELECT barcode FROM inspections WHERE result != 'PASS'", get_engine())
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


def test_capability_study_outputs():
    cap = pd.read_csv(OUT / "spc" / "capability_study.csv")
    worst = cap.sort_values("Ppk").iloc[0]
    assert worst.line == "Tempering Pre-Assembly L2" and worst.variable == "furnace_temp_C"
    assert (cap.Cpk >= cap.Ppk - 0.25).all()   # within-shift sigma is never much larger than overall


def test_database_helpers():
    from src.db import has_data
    assert has_data()


def test_glass_classifier_runs():
    import pytest
    pytest.importorskip("onnxruntime")
    from PIL import Image
    from src.glass_model import GlassClassifier
    model = GlassClassifier()
    probs = model.predict([Image.open(ROOT / "assets" / "samples" / "synthetic_glass_sample.jpg").crop((0, 0, 96, 96))])
    assert probs.shape == (1, 4) and abs(float(probs.sum()) - 1) < 1e-3
    assert set(model.names.values()) == {"area", "good", "line", "point"}
