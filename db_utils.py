"""One private SQLite database per analysis."""
import re
import sqlite3
import time
from pathlib import Path

import pandas as pd

SAMPLE = Path(__file__).parent / "sample_data" / "sales_sample.csv"


def load_csv(source):
    frame = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
    used = set()
    names = []
    for raw in frame.columns:
        base = re.sub(r"\W+", "_", raw.strip().lower()).strip("_") or "column"
        if base[0].isdigit():
            base = "col_" + base
        name = base
        suffix = 2
        while name in used:
            name = f"{base}_{suffix}"
            suffix += 1
        names.append(name)
        used.add(name)
    frame.columns = names
    return frame


def authorize(action, arg, function, database, trigger):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and arg == "data":
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and function.lower() not in {
        "load_extension", "writefile", "readfile"
    }:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def prepare(frame):
    db = sqlite3.connect(":memory:")
    frame.to_sql("data", db, index=False)
    columns = db.execute("PRAGMA table_info(data)").fetchall()
    sample = db.execute("SELECT * FROM data LIMIT 3").fetchall()
    schema = {"table": "data", "columns": {c[1]: c[2] for c in columns},
              "sample_rows": sample}
    db.execute("PRAGMA query_only=ON")
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 8_000_000)
    db.set_authorizer(authorize)
    return db, schema


def execute(db, sql):
    deadline = time.monotonic() + 5
    db.set_progress_handler(lambda: time.monotonic() > deadline, 10000)
    try:
        cursor = db.execute(sql)
        if not cursor.description:
            raise sqlite3.OperationalError("Expected a SELECT returning columns")
        names = [col[0] for col in cursor.description]
        if len(set(names)) != len(names):
            raise sqlite3.OperationalError("Use unique output aliases")
        rows = cursor.fetchmany(5001)
        if len(rows) > 5000:
            raise sqlite3.OperationalError("Over 5000 rows. Aggregate or filter the result.")
        return pd.DataFrame(rows, columns=names)
    finally:
        db.set_progress_handler(None, 0)
