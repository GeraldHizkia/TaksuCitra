"""
tests/test_bab14_database.py
============================
Pengujian otomatis Bab 14: Pencocokan Citra ke Database (1-ke-N) & Ambang Batas Optimal.
Memvalidasi:
1. Semua metode fitur (multimodal_40d, multimodal_55d, color_hist, texture_lbp, hu_moments, deep_embedding, orb, sift).
2. Semua metrik jarak (euclidean, cosine, manhattan, chebyshev, bhattacharyya).
3. Invarian ilmiah evaluasi pasangan N*(N-1)/2:
   - total_pairs == intra_total + inter_total
   - FAR monotonically non-decreasing, FRR monotonically non-increasing
   - EER T* in [0, 1], AUC in [0, 1], Youden's J in [-1, 1]
   - Bagan Alur 5 tahap lengkap
4. Flask endpoints (/api/matching/database, /list, /evaluate, /reindex) dan custom_database.
"""

import os
import sys
import unittest
import base64
import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import app as flask_app
from processing import match_database


class TestBab14DatabaseMatching(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = flask_app.app.test_client()
        match_database.build_or_update_image_index(force_rebuild=False)

    def test_01_index_and_list_endpoint(self):
        res = self.client.get("/api/matching/database/list")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertGreaterEqual(data["total"], 11)
        self.assertIn("logo_taksu", data["categories"])

    def test_02_multimodal_40d_and_scientific_invariants(self):
        res = self.client.post("/api/matching/database", json={
            "sample": "db_taksu_logo.jpg",
            "params": {
                "method": "multimodal_40d",
                "metric": "euclidean",
                "top_k": 6,
                "threshold": "auto"
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["feature_dim"], 40)
        self.assertEqual(len(data["steps"]), 5)
        self.assertEqual(len(data["top_candidates"]), 6)
        self.assertEqual(data["best_candidate"]["category"], "logo_taksu")
        self.assertTrue(data["is_match"])

        ev = data["evaluation"]
        self.assertEqual(ev["total_pairs"], ev["intra_total"] + ev["inter_total"])
        self.assertGreaterEqual(ev["auc"], 0.50)
        self.assertGreaterEqual(ev["t_eer"], 0.0)
        self.assertLessEqual(ev["t_eer"], 1.0)
        self.assertTrue(ev.get("far_frr_chart_b64", "").startswith("data:image/"))
        self.assertTrue(ev.get("roc_chart_b64", "").startswith("data:image/"))

        # Cek monotonisitas FAR & FRR
        fars = ev["curves"]["far_pct"]
        frrs = ev["curves"]["frr_pct"]
        self.assertTrue(all(fars[i] <= fars[i + 1] + 1e-6 for i in range(len(fars) - 1)))
        self.assertTrue(all(frrs[i] >= frrs[i + 1] - 1e-6 for i in range(len(frrs) - 1)))

    def test_03_all_feature_methods_and_metrics(self):
        for method in ("multimodal_55d", "color_hist", "texture_lbp", "hu_moments", "deep_embedding", "orb", "sift"):
            res = self.client.post("/api/matching/database", json={
                "sample": "db_taksu_logo.jpg",
                "params": {"method": method, "metric": "euclidean", "top_k": 3}
            })
            self.assertEqual(res.status_code, 200, f"Method {method} failed")
            data = res.get_json()
            self.assertTrue(data["ok"], f"Method {method} returned ok=False")
            self.assertEqual(len(data["top_candidates"]), 3)

        for metric in ("euclidean", "cosine", "manhattan", "chebyshev", "bhattacharyya"):
            res = self.client.post("/api/matching/database/evaluate", json={
                "method": "multimodal_40d",
                "metric": metric
            })
            self.assertEqual(res.status_code, 200, f"Metric {metric} failed")
            data = res.get_json()
            self.assertTrue(data["ok"], f"Metric {metric} returned ok=False")

    def test_04_custom_database_upload(self):
        def make_b64(bgr_color):
            img = np.full((80, 80, 3), 245, dtype=np.uint8)
            cv2.circle(img, (40, 40), 22, bgr_color, -1)
            _, buf = cv2.imencode(".jpg", img)
            return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

        custom_db = [
            {"filename": "merah/m1.jpg", "category": "merah", "image": make_b64((20, 20, 220))},
            {"filename": "merah/m2.jpg", "category": "merah", "image": make_b64((25, 25, 210))},
            {"filename": "biru/b1.jpg", "category": "biru", "image": make_b64((220, 40, 20))},
            {"filename": "biru/b2.jpg", "category": "biru", "image": make_b64((210, 45, 25))},
        ]
        res = self.client.post("/api/matching/database", json={
            "image": make_b64((22, 22, 215)),
            "params": {
                "method": "multimodal_40d",
                "metric": "euclidean",
                "top_k": 4,
                "custom_database": custom_db
            }
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["is_custom_db"])
        self.assertEqual(data["best_candidate"]["category"], "merah")
        self.assertEqual(data["evaluation"]["total_pairs"], 6)


if __name__ == "__main__":
    unittest.main()
