"""SQLite storage of the reference dataset (tables of the project plan:
reference_invoices, invoice_pairs, dataset_info). Kept apart from the web app's own database."""
import json
import sqlite3
from contextlib import closing

from app.config import REFERENCE_DB_PATH

SCHEMA = """
CREATE TABLE reference_invoices (
    id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('original','variant')),
    file_name TEXT NOT NULL,
    rel_path TEXT NOT NULL,
    sha256 TEXT,
    split TEXT NOT NULL CHECK (split IN ('train','test')),
    source_id INTEGER,
    variant_kind TEXT,
    variant_type TEXT,
    edits TEXT,
    invoice_number TEXT,
    invoice_date TEXT,
    seller TEXT,
    client TEXT,
    total REAL,
    tax REAL
);
CREATE TABLE invoice_pairs (
    pair_id INTEGER PRIMARY KEY AUTOINCREMENT,
    a_id INTEGER NOT NULL REFERENCES reference_invoices(id),
    b_id INTEGER NOT NULL REFERENCES reference_invoices(id),
    label TEXT NOT NULL CHECK (label IN ('U','D','M')),
    pair_type TEXT,
    split TEXT NOT NULL CHECK (split IN ('train','test')),
    group_id INTEGER NOT NULL,
    UNIQUE (a_id, b_id)
);
CREATE TABLE dataset_info (key TEXT PRIMARY KEY, value TEXT);
CREATE INDEX idx_pairs_split ON invoice_pairs(split, label);
"""


def connect(path=None):
    con = sqlite3.connect(path or REFERENCE_DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def write_dataset(invoices, pairs, info, path=None):
    """Rebuild the three tables from scratch (the build is deterministic, so this is safe to repeat)."""
    path = path or REFERENCE_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect(path)) as con, con:        # closing(): release the file (needed on Windows); "with con": commit
        for table in ("invoice_pairs", "reference_invoices", "dataset_info"):
            con.execute(f"DROP TABLE IF EXISTS {table}")
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT INTO reference_invoices VALUES (:id,:kind,:file_name,:rel_path,:sha256,:split,:source_id,"
            ":variant_kind,:variant_type,:edits,:invoice_number,:invoice_date,:seller,:client,:total,:tax)",
            [{**i, "edits": json.dumps(i.get("edits")) if i.get("edits") is not None else None} for i in invoices])
        con.executemany(
            "INSERT INTO invoice_pairs(a_id,b_id,label,pair_type,split,group_id) VALUES (:a_id,:b_id,:label,:pair_type,:split,:group_id)",
            pairs)
        con.executemany("INSERT INTO dataset_info VALUES (?,?)", [(k, json.dumps(v)) for k, v in info.items()])
    return path