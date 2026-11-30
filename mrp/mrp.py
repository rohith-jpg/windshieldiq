"""Material planning (MRP) for the glass plant, Logistics-Planning style.

1. Demand forecast per part (moving average of daily production, simulated)
2. BOM explosion -> material requirements for the next 30 days
3. Safety stock, reorder point, shortage flag per material
4. Weekly abnormal-data report (negative inventory, overdue orders, order/production gaps)
5. Sample EDI 850-style purchase order text file for one ARG order

Outputs: output/mrp/*.csv, output/mrp/sample_edi_850.txt
Run:  python mrp/mrp.py
"""
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.db import get_engine  # noqa: E402
OUT = ROOT / "output" / "mrp"
HORIZON_DAYS = 30
Z_95 = 1.65          # service level 95%
TODAY = date(2026, 12, 1)   # planning date for the simulated data


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    con = get_engine()
    parts = pd.read_sql("SELECT DISTINCT barcode, part_number, prod_date FROM parts", con)
    bom = pd.read_sql("SELECT * FROM bom", con)
    inv = pd.read_sql("SELECT * FROM inventory", con)
    orders = pd.read_sql("SELECT * FROM customer_orders", con)
    lines = pd.read_sql("SELECT * FROM order_lines", con)

    # 1) forecast: 7-day moving average of daily output per part
    daily = parts.groupby(["prod_date", "part_number"]).size().unstack(fill_value=0).sort_index()
    ma7 = daily.rolling(7).mean().iloc[-1]
    sd = daily.tail(14).std()
    fc = pd.DataFrame({"daily_forecast": ma7.round(1), "daily_std": sd.round(2)})
    fc["forecast_30d"] = (fc.daily_forecast * HORIZON_DAYS).round(0)
    fc.to_csv(OUT / "demand_forecast.csv")

    # 2) BOM explosion
    req = bom.merge(fc[["daily_forecast", "daily_std"]], left_on="part_number", right_index=True)
    req["daily_need"] = req.qty_per * req.daily_forecast
    req["daily_need_var"] = (req.qty_per * req.daily_std) ** 2
    mat = req.groupby(["material", "unit"]).agg(daily_need=("daily_need", "sum"),
                                                 var=("daily_need_var", "sum")).reset_index()
    mat["need_30d"] = mat.daily_need * HORIZON_DAYS

    # 3) safety stock + reorder point
    mat = mat.merge(inv[["material", "on_hand", "lead_time_days"]], on="material")
    mat["safety_stock"] = Z_95 * np.sqrt(mat["var"]) * np.sqrt(mat.lead_time_days)
    mat["reorder_point"] = mat.daily_need * mat.lead_time_days + mat.safety_stock
    mat["days_of_cover"] = (mat.on_hand / mat.daily_need).round(1)
    mat["action"] = np.where(mat.on_hand <= mat.reorder_point, "REORDER NOW", "OK")
    mat = mat.drop(columns="var").round(1)
    mat.to_csv(OUT / "material_plan.csv", index=False)

    # 4) abnormal data report
    ab = []
    for r in inv[inv.on_hand < 0].itertuples():
        ab.append(("Negative inventory", r.material, f"on_hand = {r.on_hand}"))
    produced = parts.drop_duplicates("barcode").groupby("part_number").size()
    packed_file = ROOT / "output" / "packing" / "packing_lists.csv"
    packed = pd.read_csv(packed_file).groupby("order_id").size() if packed_file.exists() else pd.Series(dtype=int)
    for o in orders.itertuples():
        need = lines[lines.order_id == o.order_id].qty.sum()
        have = int(packed.get(o.order_id, 0))
        if date.fromisoformat(o.due_date) < TODAY and have < need:
            ab.append(("Overdue order not fully packed", o.order_id, f"due {o.due_date}, packed {have}/{need}"))
    for pn, q in lines.groupby("part_number").qty.sum().items():
        if q > produced.get(pn, 0):
            ab.append(("Ordered > produced", pn, f"ordered {q}, produced {produced.get(pn, 0)}"))
    ab = pd.DataFrame(ab, columns=["issue", "item", "detail"])
    ab.to_csv(OUT / "abnormal_data_report.csv", index=False)

    # 5) sample EDI 850-style file
    arg = orders[orders.market == "ARG"].iloc[0]
    ol = lines[lines.order_id == arg.order_id]
    seg = [f"ST*850*0001", f"BEG*00*SA*{arg.order_id}**{arg.due_date.replace('-', '')}",
           f"N1*BY*{arg.customer}"]
    for i, l in enumerate(ol.itertuples(), 1):
        seg.append(f"PO1*{i}*{l.qty}*EA***BP*{l.part_number}")
    seg += [f"CTT*{len(ol)}", f"SE*{len(seg) + 1}*0001"]
    (OUT / "sample_edi_850.txt").write_text("~\n".join(seg) + "~\n")

    print(mat[["material", "on_hand", "reorder_point", "days_of_cover", "action"]].to_string(index=False))
    print("Abnormal data issues:", ab.issue.value_counts().to_dict())


if __name__ == "__main__":
    run()
