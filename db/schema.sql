-- WindshieldIQ mini-MES schema. Works unchanged in SQLite and PostgreSQL (see src/db.py)
CREATE TABLE IF NOT EXISTS part_catalog (
    part_number   TEXT PRIMARY KEY,
    vehicle_model TEXT NOT NULL,
    glass_type    TEXT NOT NULL,      -- Windshield / Sidelite / Backlite
    market        TEXT NOT NULL       -- OEM / ARG
);
CREATE TABLE IF NOT EXISTS parts (
    barcode       TEXT,               -- not PRIMARY KEY on purpose: validation must catch duplicates
    part_number   TEXT REFERENCES part_catalog(part_number),
    line          TEXT NOT NULL,      -- department line, e.g. "Lamination Assembly L1"
    shift         INTEGER NOT NULL,   -- 1, 2, 3
    prod_date     TEXT NOT NULL,
    order_id      TEXT
);
CREATE TABLE IF NOT EXISTS stage_scans (
    barcode   TEXT NOT NULL,
    stage_no  INTEGER NOT NULL,
    stage     TEXT NOT NULL,
    scan_ts   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inspections (
    barcode     TEXT NOT NULL,
    result      TEXT NOT NULL,        -- PASS / REWORK / SCRAP
    defect_type TEXT,                 -- NULL when PASS
    confidence  REAL,
    inspected_ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS process_measurements (
    ts        TEXT NOT NULL,
    line      TEXT NOT NULL,
    shift     INTEGER NOT NULL,
    variable  TEXT NOT NULL,          -- furnace_temp_C, bend_time_s, autoclave_pressure_bar, coating_thickness_nm
    value     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS customer_orders (
    order_id    TEXT PRIMARY KEY,
    customer    TEXT NOT NULL,
    market      TEXT NOT NULL,
    due_date    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS order_lines (
    order_id    TEXT REFERENCES customer_orders(order_id),
    part_number TEXT REFERENCES part_catalog(part_number),
    qty         INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS bom (
    part_number TEXT REFERENCES part_catalog(part_number),
    material    TEXT NOT NULL,
    qty_per     REAL NOT NULL,
    unit        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS inventory (
    material      TEXT PRIMARY KEY,
    on_hand       REAL NOT NULL,
    lead_time_days INTEGER NOT NULL,
    unit          TEXT NOT NULL
);
