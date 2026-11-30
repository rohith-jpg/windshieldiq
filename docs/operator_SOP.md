# SOP – Logging inspections in WindshieldIQ (line operators)

*Portfolio exercise. Applies to the WindshieldIQ demo app.*

**Purpose:** make sure every lite is scanned at each stage and every inspection is recorded, so quality data is complete and accurate.

**Steps**

1. Open the WindshieldIQ app and go to **Part lookup**.
2. Scan the lite's barcode (or type it). Check the route table shows every stage up to Inspection.
3. If a stage is missing, stop and tell the shift lead. Do not inspect a part with a missing scan.
4. If a red **Duplicate barcode** message appears, set the part aside and tell the shift lead.
5. Go to **Inspect image** and upload the inspection camera image.
6. Read the result:
    - **PASS** → send to packing.
    - **REWORK** (scratch, bubble, chip, print defect) → move to the rework rack.
    - **SCRAP** (edge crack, stone/inclusion) → move to the scrap bin.
7. Check **SPC alerts** at the start of each shift. If any line shows out-of-control readings, tell the shift lead before starting.

**Data rules**

- One scan per stage per part. Never re-use a barcode label.
- Never skip a stage scan, even when the line is behind.
- Report scanner faults right away.
