"""Database connection for WindshieldIQ.

SQLite by default (data/windshieldiq.db, no setup needed). Set DATABASE_URL to use
PostgreSQL instead, for example:

    export DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/windshieldiq

(needs `pip install -r requirements-postgres.txt`). Every script and the app read this.
"""
import os
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, inspect, text

ROOT = Path(__file__).resolve().parents[1]
SQLITE_PATH = ROOT / "data" / "windshieldiq.db"
TABLES = ["part_catalog", "parts", "stage_scans", "inspections", "process_measurements",
          "customer_orders", "order_lines", "bom", "inventory"]


def database_url():
    return os.environ.get("DATABASE_URL") or f"sqlite:///{SQLITE_PATH}"


@lru_cache(maxsize=None)
def get_engine(url=None):
    return create_engine(url or database_url(), future=True)


def is_postgres(engine=None):
    return (engine or get_engine()).dialect.name == "postgresql"


def has_data(engine=None):
    """True when the schema exists and the parts table has rows."""
    engine = engine or get_engine()
    try:
        if "parts" not in inspect(engine).get_table_names():
            return False
        with engine.connect() as c:
            return c.execute(text("SELECT COUNT(*) FROM parts")).scalar() > 0
    except Exception:  # noqa: BLE001 - missing file / server down -> treat as no data
        return False


def reset_schema(engine=None):
    """Drop and recreate all tables from db/schema.sql."""
    engine = engine or get_engine()
    if not is_postgres(engine):
        SQLITE_PATH.parent.mkdir(exist_ok=True)
    sql = "\n".join(line.split("--")[0] for line in (ROOT / "db" / "schema.sql").read_text().splitlines())
    statements = [s.strip() for s in sql.split(";") if s.strip()]
    with engine.begin() as c:
        for t in reversed(TABLES):
            c.execute(text(f"DROP TABLE IF EXISTS {t}" + (" CASCADE" if is_postgres(engine) else "")))
        for s in statements:
            c.execute(text(s))


def describe():
    url = get_engine().url
    return f"PostgreSQL ({url.host}/{url.database})" if is_postgres() else f"SQLite ({SQLITE_PATH.name})"
