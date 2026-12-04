import sqlite3, json
from contextlib import closing, contextmanager
from app.config import DB_PATH

def connect():
    con=sqlite3.connect(DB_PATH); con.row_factory=sqlite3.Row; return con

@contextmanager
def session():
    """A database connection that commits on success, rolls back on error and is ALWAYS closed.
    (sqlite3's own `with connect() as con` only commits; it leaves the file open, which on Windows
    locks it until the garbage collector runs.)"""
    con = connect()
    try:
        with con:
            yield con
    finally:
        con.close()

def ensure_columns(con, table, columns):
    """Add missing columns to an existing table (safe to run on every start)."""
    existing={r['name'] for r in con.execute(f'PRAGMA table_info({table})').fetchall()}
    for name, ddl in columns.items():
        if name not in existing:
            con.execute(f'ALTER TABLE {table} ADD COLUMN {name} {ddl}')

def init_db():
    with session() as con:
        con.execute('''CREATE TABLE IF NOT EXISTS invoices (
        id INTEGER PRIMARY KEY AUTOINCREMENT, file_name TEXT NOT NULL, file_hash TEXT NOT NULL UNIQUE,
        invoice_no TEXT, invoice_date TEXT, seller TEXT, client TEXT, tax_id TEXT, total REAL, total_raw TEXT,
        status TEXT NOT NULL, reasons TEXT NOT NULL, duplicate_status TEXT, anomaly_status TEXT,
        ocr_text TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
        con.execute('CREATE INDEX IF NOT EXISTS idx_invoices_invoice_no ON invoices(invoice_no)')
        con.execute('CREATE INDEX IF NOT EXISTS idx_invoices_seller_invoice ON invoices(seller, invoice_no)')
        # Columns added after the first version
        # quality = Step 2 image-quality report, ocr_conf = Step 3 OCR confidence per field
        # fingerprint = Step 4 feature vector [I,V,D,A,P] as JSON, fp_id = hash of I|V|D|A
        # duplicate_detail = Step 5 full duplicate analysis (score, per-feature similarities) as JSON
        ensure_columns(con, 'invoices', {'quality': 'TEXT', 'ocr_conf': 'TEXT', 'fingerprint': 'TEXT', 'fp_id': 'TEXT', 'duplicate_detail': 'TEXT'})
        con.execute('CREATE INDEX IF NOT EXISTS idx_invoices_fp_id ON invoices(fp_id)')
        # Step 10: every action of the app is written to the audit log
        con.execute('''CREATE TABLE IF NOT EXISTS audit_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT DEFAULT CURRENT_TIMESTAMP, action TEXT NOT NULL,
        file_name TEXT, record_id INTEGER, decision TEXT, score REAL, status TEXT, details TEXT)''')

def get_all():
    with session() as con: return [dict(r) for r in con.execute('SELECT * FROM invoices ORDER BY id DESC').fetchall()]

def get_by_hash(value):
    with session() as con:
        row=con.execute('SELECT * FROM invoices WHERE file_hash=?',(value,)).fetchone()
        return dict(row) if row else None

def insert(fields, decision, duplicate, anomaly, file_hash, file_name, quality=None, ocr_report=None, fingerprint=None):
    with session() as con:
        cur=con.execute('''INSERT INTO invoices(file_name,file_hash,invoice_no,invoice_date,seller,client,tax_id,total,total_raw,status,reasons,duplicate_status,anomaly_status,ocr_text,quality,ocr_conf,fingerprint,fp_id,duplicate_detail)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',(file_name,file_hash,fields.get('invoice_no'),fields.get('invoice_date'),fields.get('seller'),fields.get('client'),fields.get('tax_id'),fields.get('total'),fields.get('total_raw'),decision['status'],json.dumps(decision['reasons']),duplicate.get('status'),anomaly.get('status'),fields.get('ocr_text',''),json.dumps(quality) if quality else None,json.dumps(ocr_report) if ocr_report else None,json.dumps(fingerprint) if fingerprint else None,fingerprint.get('id') if fingerprint else None,json.dumps(duplicate)))
        return cur.lastrowid

def update_fingerprint(record_id, fingerprint):
    with session() as con:
        con.execute('UPDATE invoices SET fingerprint=?, fp_id=? WHERE id=?',(json.dumps(fingerprint),fingerprint.get('id'),record_id))


def log_event(action, file_name=None, record_id=None, decision=None, score=None, status=None, details=None):
    """Write one line of the audit log (who/what/when/result). Never raises: logging must not break the app."""
    try:
        with session() as con:
            con.execute('INSERT INTO audit_logs(action,file_name,record_id,decision,score,status,details) VALUES(?,?,?,?,?,?,?)',
                        (action, file_name, record_id, decision, score, status, json.dumps(details) if details is not None else None))
    except sqlite3.Error:
        pass

def get_audit_logs(limit=500):
    with session() as con:
        return [dict(r) for r in con.execute('SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?', (limit,)).fetchall()]