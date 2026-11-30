"""Data-integrity checks on the mini-MES (the kind of checking done on Plex data).

Checks: duplicate barcodes, missing stage scans, skipped stages, parts with no
inspection, and out-of-order timestamps. Writes output/data_integrity_report.csv.

Run:  python src/validate.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "windshieldiq.db"
OUT = ROOT / "output"
N_STAGES = 9


def run():
    con = sqlite3.connect(DB)
    issues = []

    dups = pd.read_sql("SELECT barcode, COUNT(*) n FROM parts GROUP BY barcode HAVING n > 1", con)
    issues += [(b, "Duplicate barcode", f"{n} records") for b, n in dups.itertuples(index=False)]

    scans = pd.read_sql("SELECT barcode, stage_no, stage, scan_ts FROM stage_scans", con)
    per_part = scans.groupby("barcode").stage_no.apply(set)
    for bc, got in per_part.items():
        missing = sorted(set(range(1, N_STAGES + 1)) - got)
        if missing:
            names = scans.drop_duplicates("stage_no").set_index("stage_no").stage
            issues.append((bc, "Missing stage scan", ", ".join(names.get(m, str(m)) for m in missing)))

    scans = scans.sort_values(["barcode", "stage_no"])
    scans["prev_ts"] = scans.groupby("barcode").scan_ts.shift()
    bad_order = scans[scans.prev_ts.notna() & (scans.scan_ts < scans.prev_ts)]
    issues += [(r.barcode, "Out-of-order timestamp", r.stage) for r in bad_order.itertuples()]

    no_insp = pd.read_sql("""SELECT DISTINCT p.barcode FROM parts p
                             LEFT JOIN inspections i ON p.barcode = i.barcode
                             WHERE i.barcode IS NULL""", con)
    issues += [(b, "No inspection record", "") for b in no_insp.barcode]
    con.close()

    report = pd.DataFrame(issues, columns=["barcode", "issue", "detail"])
    OUT.mkdir(exist_ok=True)
    report.to_csv(OUT / "data_integrity_report.csv", index=False)
    summary = report.issue.value_counts()
    print("Data integrity issues found:")
    print(summary.to_string() if len(summary) else "  none")
    return report


if __name__ == "__main__":
    run()
