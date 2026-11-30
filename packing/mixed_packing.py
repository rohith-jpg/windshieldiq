"""Mixed packing orders from the barcode system (ARG Assembly style).

For each customer order, picks parts that PASSED inspection, packs them into racks
(mixed part numbers allowed for ARG orders), assigns a rack barcode, checks every
scanned part against the order, and writes a packing slip PDF with barcodes.

Outputs: output/packing/packing_lists.csv, packing_exceptions.csv, slips/*.pdf
Run:  python packing/mixed_packing.py
"""
import sqlite3
from io import BytesIO
from pathlib import Path

import barcode
from barcode.writer import ImageWriter
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "windshieldiq.db"
OUT = ROOT / "output" / "packing"
RACK_CAPACITY = 20   # lites per rack (simulated)


def barcode_png(code):
    buf = BytesIO()
    barcode.get("code128", code, writer=ImageWriter()).write(buf, options={"module_height": 8, "font_size": 8})
    buf.seek(0)
    return ImageReader(buf)


def slip_pdf(order, racks, path):
    c = canvas.Canvas(str(path), pagesize=letter)
    w, h = letter
    for rack_id, items in racks.items():
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, h - 50, f"PACKING SLIP  -  {order.order_id}")
        c.setFont("Helvetica", 10)
        c.drawString(50, h - 68, f"Customer: {order.customer}   Market: {order.market}   Due: {order.due_date}")
        c.drawString(50, h - 82, f"Rack: {rack_id}   Lites: {len(items)}   (SIMULATED DATA - portfolio project)")
        c.drawImage(barcode_png(rack_id), 380, h - 110, width=180, height=55)
        y = h - 130
        c.setFont("Helvetica-Bold", 9)
        c.drawString(50, y, "Part barcode")
        c.drawString(180, y, "Part number")
        c.drawString(290, y, "Vehicle")
        c.drawString(390, y, "Type")
        c.setFont("Helvetica", 9)
        for it in items.itertuples():
            y -= 14
            c.drawString(50, y, it.barcode)
            c.drawString(180, y, it.part_number)
            c.drawString(290, y, it.vehicle_model)
            c.drawString(390, y, it.glass_type)
        c.showPage()
    c.save()


def run(max_slips=5):
    (OUT / "slips").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB)
    orders = pd.read_sql("SELECT * FROM customer_orders", con)
    lines = pd.read_sql("SELECT * FROM order_lines", con)
    passed = pd.read_sql("""SELECT DISTINCT p.barcode, p.part_number, p.order_id, c.vehicle_model, c.glass_type
                            FROM parts p JOIN inspections i ON p.barcode = i.barcode
                            JOIN part_catalog c ON c.part_number = p.part_number
                            WHERE i.result = 'PASS'""", con)
    con.close()
    passed = passed.drop_duplicates("barcode")

    packed, exceptions, slips = [], [], 0
    used = set()
    for order in orders.itertuples():
        ol = lines[lines.order_id == order.order_id]
        picked = []
        for l in ol.itertuples():
            pool = passed[(passed.part_number == l.part_number) & (~passed.barcode.isin(used))]
            take = pool.head(l.qty)
            if len(take) < l.qty:
                exceptions.append((order.order_id, l.part_number, "Short", f"needed {l.qty}, have {len(take)}"))
            used.update(take.barcode)
            picked.append(take)
        picked = pd.concat(picked) if picked else pd.DataFrame()
        if picked.empty:
            continue
        # scan check: every picked part number must be on the order
        bad = picked[~picked.part_number.isin(ol.part_number)]
        for b in bad.itertuples():
            exceptions.append((order.order_id, b.part_number, "Wrong part scanned", b.barcode))
        racks = {}
        for i in range(0, len(picked), RACK_CAPACITY):
            rid = f"RK-{order.order_id[3:]}-{i // RACK_CAPACITY + 1:02d}"
            racks[rid] = picked.iloc[i:i + RACK_CAPACITY]
            for it in racks[rid].itertuples():
                packed.append((order.order_id, order.customer, order.market, rid, it.barcode, it.part_number))
        if order.market == "ARG" and slips < max_slips:
            slip_pdf(order, racks, OUT / "slips" / f"{order.order_id}.pdf")
            slips += 1

    packed = pd.DataFrame(packed, columns=["order_id", "customer", "market", "rack_id", "barcode", "part_number"])
    exc = pd.DataFrame(exceptions, columns=["order_id", "part_number", "issue", "detail"])
    packed.to_csv(OUT / "packing_lists.csv", index=False)
    exc.to_csv(OUT / "packing_exceptions.csv", index=False)
    mixed = packed.groupby("rack_id").part_number.nunique()
    print(f"Packed {len(packed):,} lites into {packed.rack_id.nunique()} racks; "
          f"{(mixed > 1).sum()} mixed racks; {len(exc)} exceptions; {slips} PDF slips")


if __name__ == "__main__":
    run()
