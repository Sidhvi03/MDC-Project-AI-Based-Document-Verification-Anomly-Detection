"""The database must never keep its file open (on Windows an open file cannot be deleted)."""
import gc
import os
import tempfile
import unittest
from pathlib import Path

import app.database.database as dbm


class ConnectionsAreClosedTests(unittest.TestCase):
    def test_the_database_file_can_be_deleted_after_normal_use(self):
        tmp = tempfile.mkdtemp()
        saved, dbm.DB_PATH = dbm.DB_PATH, Path(tmp) / "t.db"
        gc.disable()                                    # a forgotten connection must not be rescued by the garbage collector
        try:
            dbm.init_db()
            fields = {"invoice_no": "1", "invoice_date": "2020-01-01", "seller": "S", "total": 1.0}
            rid = dbm.insert(fields, {"status": "VALID", "reasons": ["ok"]}, {"status": "NO_MATCH"}, {"status": "NOT_SCORED"}, "h1", "a.jpg")
            dbm.get_all(); dbm.get_by_hash("h1"); dbm.update_fingerprint(rid, {"id": "x"})
            dbm.log_event("processed", "a.jpg", rid); dbm.get_audit_logs()
            if os.path.isdir("/proc/self/fd"):          # Linux: look at the open files directly
                open_files = [os.readlink(f"/proc/self/fd/{fd}") for fd in os.listdir("/proc/self/fd") if os.path.exists(f"/proc/self/fd/{fd}")]
                self.assertFalse([x for x in open_files if x.endswith("t.db")])
            (Path(tmp) / "t.db").unlink()               # Windows: raises PermissionError if the file is still open
        finally:
            gc.enable()
            dbm.DB_PATH = saved

    def test_a_failed_write_is_rolled_back_and_the_connection_still_closed(self):
        tmp = tempfile.mkdtemp()
        saved, dbm.DB_PATH = dbm.DB_PATH, Path(tmp) / "t.db"
        try:
            dbm.init_db()
            with self.assertRaises(RuntimeError):
                with dbm.session() as con:
                    con.execute("INSERT INTO audit_logs(action) VALUES('must be rolled back')")
                    raise RuntimeError("boom")
            self.assertEqual(dbm.get_audit_logs(), [])
            (Path(tmp) / "t.db").unlink()
        finally:
            dbm.DB_PATH = saved


if __name__ == "__main__":
    unittest.main()