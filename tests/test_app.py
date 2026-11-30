"""App smoke test + live data entry (writes to the configured database). Run after run_all.py."""
import sys
from pathlib import Path

from sqlalchemy import text
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.db import get_engine  # noqa: E402

APP = str(ROOT / "app" / "app.py")


def test_app_loads_without_errors():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert len(at.metric) > 10


def test_live_data_entry_round_trip():
    at = AppTest.from_file(APP, default_timeout=180).run()
    e = get_engine()
    with e.connect() as c:
        last = c.execute(text("SELECT MAX(CAST(SUBSTR(barcode, 3) AS INTEGER)) FROM parts")).scalar()
    new_bc = f"FY{last + 1}"
    next(b for b in at.button if b.label == "Create barcode").click().run()
    at.text_input(key="scan_bc").input(new_bc)
    next(b for b in at.button if b.label == "Save scan").click().run()
    at.text_input(key="scan_bc").input(new_bc)                      # same stage again -> rejected
    next(b for b in at.button if b.label == "Save scan").click().run()
    assert any("already has" in x.value for x in at.error)
    at.text_input(key="insp_bc").input(new_bc)
    next(b for b in at.button if b.label == "Save inspection").click().run()
    with e.connect() as c:
        assert c.execute(text("SELECT COUNT(*) FROM stage_scans WHERE barcode = :b"), {"b": new_bc}).scalar() == 1
        assert c.execute(text("SELECT result FROM inspections WHERE barcode = :b"), {"b": new_bc}).scalar() == "PASS"
