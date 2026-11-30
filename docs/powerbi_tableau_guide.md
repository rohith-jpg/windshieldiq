# Building the WindshieldIQ dashboards in Power BI and Tableau

The pipeline writes tidy CSVs to `output/bi/` (run `python run_all.py` first). This guide builds the
same three pages as the app's Overview and SPC tabs. Power BI Desktop is free on Windows;
Tableau Public is free on Windows and Mac.

## Files

| File | Rows | What it holds |
|---|---|---|
| `output/bi/kpi_daily_line_shift.csv` | 360 | Units, first-pass, scrap, rework per day × line × shift |
| `output/bi/kpi_weekly_line.csv` | per week × line | Weekly totals and first-pass yield (for a weekly report) |
| `output/bi/inspections.csv` | 20,698 | One row per inspected lite: result, defect type, line, shift, part |
| `output/bi/process_measurements.csv` | 11,520 | Furnace temp, bend time, autoclave pressure, coating thickness readings |

## Power BI Desktop

1. **Get Data → Text/CSV**, load the three files above. Rename the tables `KPI`, `Inspections`, `Process`.
2. **View → Themes → Browse for themes**, pick `dashboards/powerbi/windshieldiq_theme.json`.
3. **Modeling → New measure**, paste each measure from `dashboards/powerbi/measures.dax`.
4. Set `KPI[prod_date]` and `Inspections[prod_date]` to data type **Date**; `Process[ts]` to **Date/Time**.

**Page 1 – Plant KPIs**
- 4 **Card** visuals: Units, First Pass Yield %, Scrap Rate %, Rework Rate % (format as %, 2 decimals).
- **Line chart:** X = `KPI[prod_date]`, Y = First Pass Yield %, Legend = `KPI[line]`.
- **Matrix:** Rows = `KPI[line]`, Columns = `KPI[shift]`, Values = `1 - First Pass Yield %` with
  conditional formatting (background color scale).
- **Slicer** on `KPI[line]`.

**Page 2 – Defects**
- **Clustered column chart:** X = `Inspections[defect_type]` (sorted by Defects, descending), Y = Defects.
  Add a line for cumulative share with a **Line and clustered column chart** for a Pareto.
- **Donut:** Legend = `Inspections[result]`, Values = count of `barcode`.
- **Table:** line, shift, Defects, Defect Rate %.

**Page 3 – Process / SPC**
- **Line chart:** X = `Process[ts]`, Y = average of `value`, filter `variable = furnace_temp_C`,
  slicer on `line`. In **Analytics**, add constant lines at 651.0 (UCL) and 632.6 (LCL) for
  Tempering L2 (values from `output/spc/out_of_control_events.csv`) and 628 / 652 for the spec limits.
- **Card:** Furnace Readings Over 651 C.

Save as `dashboards/powerbi/WindshieldIQ.pbix`, then **File → Export → PDF** for a shareable copy.

## Tableau Public

1. **Connect → Text file**, open `kpi_daily_line_shift.csv`; add `inspections.csv` and
   `process_measurements.csv` as separate data sources.
2. Calculated fields on the KPI source:
   - `First Pass Yield` = `SUM([first_pass]) / SUM([units])`
   - `Scrap Rate` = `SUM([scrap]) / SUM([units])`
3. **Sheet "Yield trend":** Columns = `DAY(prod_date)`, Rows = `First Pass Yield`, Color = `line`.
4. **Sheet "Heatmap":** Columns = `shift`, Rows = `line`, Color and Label = `1 - [First Pass Yield]`, mark = Square.
5. **Sheet "Pareto":** from inspections, filter `result ≠ PASS`; Columns = `defect_type` sorted by count;
   Rows = `CNT(barcode)`; add a dual axis `RUNNING_SUM(CNT(barcode)) / TOTAL(CNT(barcode))` as a line.
6. **Sheet "Furnace":** from process measurements, filter `variable = furnace_temp_C`; Columns = `ts`
   (exact date), Rows = `value`; add reference lines at 651.0 and 632.6.
7. **Dashboard:** drag the four sheets in, add a `line` filter applied to all sheets, then
   **File → Save to Tableau Public** to get a public link.
