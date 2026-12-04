"""The whole web app on real invoice images, with a throw-away database (nothing of the real data is touched)."""
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import app.database.database as dbm
import app.main as web
from app.config import BASE_DIR
from app.ml.comparison import RandomForestModel
from app.ml.inference import MlEngine
from app.ml.training import FEATURE_SETS

SAMPLE = BASE_DIR / "data" / "reference" / "images" / "batch1_1" / "batch1-0001.jpg"
SIX = FEATURE_SETS["6"]


def toy_engine():
    """A small forest trained on rule-based pair features (the real model is trained by scripts/train_random_forest.py)."""
    rng = np.random.RandomState(0)
    rows = []
    for i in range(450):
        label = "UDM"[i % 3]
        if label == "U":
            f = dict(I=rng.uniform(.3, .7), V=rng.uniform(0, .4), D=rng.uniform(0, .3), A=rng.uniform(0, .6), P=rng.uniform(.3, .7), T=rng.uniform(0, .6))
        else:
            f = dict(I=1.0, V=rng.uniform(.85, 1), D=1.0, A=1.0, P=rng.uniform(.8, 1), T=1.0)
            if label == "M":
                f[["A", "D", "T"][i // 3 % 3]] = rng.uniform(.5, .95)
        rows.append({**f, "label": label})
    model = RandomForestModel(SIX, {"n_estimators": 60, "max_depth": 6}).fit(pd.DataFrame(rows))
    return MlEngine(model, SIX, {"id": "T1", "name": "Toy forest", "features": SIX})


def jpeg_copy(path, quality=40):
    buf = io.BytesIO()
    Image.open(path).convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


@unittest.skipUnless(SAMPLE.exists(), "reference image not available")
class AppFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = toy_engine()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self.tmp.name)
        (root / "up").mkdir(); (root / "conv").mkdir()
        self.saved = (dbm.DB_PATH, web.UPLOAD_DIR, web.CONVERTED_DIR, web._ENGINE, web._ENGINE_TRIED)
        dbm.DB_PATH, web.UPLOAD_DIR, web.CONVERTED_DIR = root / "t.db", root / "up", root / "conv"
        web._ENGINE, web._ENGINE_TRIED = self.engine, True
        dbm.init_db()
        self.client = web.app.test_client()
        with self.client.session_transaction() as sess:
            sess["authenticated"] = True
            sess["username"] = "test_admin"
            sess["_csrf_token"] = "test-csrf-token"

    def tearDown(self):
        dbm.DB_PATH, web.UPLOAD_DIR, web.CONVERTED_DIR, web._ENGINE, web._ENGINE_TRIED = self.saved
        self.tmp.cleanup()

    def upload(self, content, name):
        return self.client.post(
            "/upload",
            data={
                "invoice": (io.BytesIO(content), name),
                "_csrf_token": "test-csrf-token",
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
    def test_first_invoice_is_unique(self):
        page = self.upload(SAMPLE.read_bytes(), "first.jpg").get_data(as_text=True)
        self.assertIn("First Invoice", page)
        self.assertIn("No History", page)
        log = dbm.get_audit_logs()[0]
        self.assertEqual((log["action"], log["decision"]), ("processed", None))

    def test_a_rescanned_copy_is_a_duplicate_with_both_images_and_an_explanation(self):
        self.upload(SAMPLE.read_bytes(), "first.jpg")
        page = self.upload(jpeg_copy(SAMPLE), "copy.jpg").get_data(as_text=True)
        self.assertIn("Duplicate Invoice", page)
        self.assertIn("Why this decision", page); self.assertIn("compare-images", page)
        self.assertIn('src="/image/1"', page); self.assertIn("✓ Match", page)
        record = dbm.get_all()[0]
        self.assertEqual(record["status"], "SUSPICIOUS")
        detail = json.loads(record["duplicate_detail"])
        self.assertEqual((detail["engine"], detail["decision"], detail["match_id"]), ("random_forest", "D", 1))
        log = dbm.get_audit_logs()[0]
        self.assertEqual((log["action"], log["decision"], log["record_id"]), ("processed", "D", 2))

    def test_the_same_file_again_shows_the_old_result_and_is_logged(self):
        data = SAMPLE.read_bytes()
        self.upload(data, "first.jpg")
        page = self.upload(data, "again.jpg").get_data(as_text=True)
        self.assertIn("already verified earlier", page)
        self.assertEqual(len(dbm.get_all()), 1)
        self.assertEqual(dbm.get_audit_logs()[0]["action"], "exact_file_duplicate")

    def test_a_bad_file_is_rejected_and_logged(self):
        page = self.upload(b"this is not an image", "fake.jpg").get_data(as_text=True)
        self.assertIn("not a valid image", page)
        self.assertEqual(dbm.get_all(), [])
        self.assertEqual(dbm.get_audit_logs()[0]["action"], "rejected")

    def test_image_route_serves_the_picture_and_404s_for_unknown_records(self):
        self.upload(SAMPLE.read_bytes(), "first.jpg")
        r = self.client.get("/image/1")
        self.assertEqual((r.status_code, r.mimetype), (200, "image/jpeg"))
        r.close()                                                       # a Windows file cannot be deleted while the response holds it open
        self.assertEqual(self.client.get("/image/99").status_code, 404)

    def test_audit_page_and_csv(self):
        self.upload(SAMPLE.read_bytes(), "first.jpg")
        self.upload(b"nope", "fake.jpg")
        page = self.client.get("/audit").get_data(as_text=True)
        self.assertIn("processed", page); self.assertIn("rejected", page)
        csv = self.client.get("/audit.csv")
        self.assertEqual(csv.mimetype, "text/csv")
        lines = csv.get_data(as_text=True).strip().splitlines()
        self.assertEqual(lines[0], "id,time,action,file,record_id,decision,score,status,details"); self.assertEqual(len(lines), 3)

    def test_printable_report(self):
        self.upload(SAMPLE.read_bytes(), "first.jpg")
        page = self.client.get("/result/1/report").get_data(as_text=True)
        self.assertIn("Invoice verification report", page); self.assertIn("Print / save as PDF", page)
        self.assertEqual(self.client.get("/result/99/report").status_code, 404)

    def test_dashboard_shows_the_decision(self):
        self.upload(SAMPLE.read_bytes(), "first.jpg")
        self.assertIn("Unique", self.client.get("/").get_data(as_text=True))

    def test_without_a_model_the_rules_of_step_5_are_used(self):
        web._ENGINE = None
        self.upload(SAMPLE.read_bytes(), "first.jpg")
        page = self.upload(jpeg_copy(SAMPLE), "copy.jpg").get_data(as_text=True)
        self.assertIn("Duplicate Invoice", page)
        self.assertEqual(json.loads(dbm.get_all()[0]["duplicate_detail"])["engine"], "rules")

    def test_a_failing_model_falls_back_to_the_rules(self):
        class Broken(MlEngine):
            def analyse(self, *a, **k):
                raise RuntimeError("model file damaged")
        web._ENGINE = Broken(self.engine.model, SIX)
        self.upload(SAMPLE.read_bytes(), "first.jpg")
        with self.assertLogs("app.main", level="ERROR"):                 # the error is logged (and kept out of the test output)
            page = self.upload(jpeg_copy(SAMPLE), "copy.jpg").get_data(as_text=True)
        self.assertIn("Duplicate Invoice", page)
        self.assertEqual(json.loads(dbm.get_all()[0]["duplicate_detail"])["engine"], "rules")


if __name__ == "__main__":
    unittest.main()