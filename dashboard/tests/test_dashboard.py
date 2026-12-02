"""Integration checks for real project records, local HTTP, and checkpoint inference."""
import base64
import importlib.util
import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pneumonia_classifier_server", ROOT / "server.py")
server = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = server
spec.loader.exec_module(server)


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.httpd.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def request(self, path, payload=None, origin=None):
        headers = {"Content-Type": "application/json"}
        if origin:
            headers["Origin"] = origin
        request = urllib.request.Request(self.url + path,
                                         data=json.dumps(payload).encode() if payload is not None else None,
                                         headers=headers)
        try:
            return urllib.request.urlopen(request, timeout=60)
        except urllib.error.HTTPError as error:
            return error

    def test_saved_results_match_reported_metrics_and_images(self):
        data = server.dashboard_data()
        self.assertEqual(len(data["samples"]), 624)
        self.assertEqual(len({sample["id"] for sample in data["samples"]}), 624)
        annotations = server.read_csv(server.PROJECT / "data/raw/pneumonia/annotations.csv")
        for key in server.MODELS:
            correct = 0
            for sample in data["samples"]:
                result = sample["predictions"][key]
                correct += result["is_correct"]
                self.assertEqual(annotations[sample["id"]]["split"], "test")
                self.assertEqual(annotations[sample["id"]]["disease class"], sample["ground_truth"])
                self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=5)
            self.assertAlmostEqual(correct / 624, data["models"][key]["metrics"]["accuracy"])

    def test_local_http_assets_api_and_image(self):
        for path in ("/", "/app.js", "/styles.css", "/favicon.svg", "/api/dashboard"):
            with self.subTest(path=path), self.request(path) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        with self.request("/api/images/0") as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers["Content-Type"], "image/png")
            with Image.open(io.BytesIO(response.read())) as image:
                self.assertGreater(image.width, 0)

    def test_arbitrary_files_and_invalid_images_are_not_served(self):
        for path in ("/../README.md", "/server.py", "/.git/config", "/api/images/-1", "/api/images/999999", "/api/images/nope"):
            with self.subTest(path=path), self.request(path) as response:
                self.assertEqual(response.status, 404)

    def test_upload_validation_and_cross_origin_rejection(self):
        cases = [([], 400), ({}, 400), ({"model": "bad", "image": "a"}, 400),
                 ({"ground_truth": "bad", "image": "a"}, 400),
                 ({"image": "not-base64!"}, 400),
                 ({"image": base64.b64encode(b"not an image").decode()}, 400)]
        for payload, status in cases:
            with self.subTest(payload=payload), self.request("/api/predict", payload) as response:
                self.assertEqual(response.status, status)
                self.assertIn("error", json.load(response))
        with self.request("/api/predict", {}, origin="http://another-site.example") as response:
            self.assertEqual(response.status, 403)

    def test_missing_checkpoint_never_uses_random_weights(self):
        server.load_model.cache_clear()
        with patch.object(server, "PROJECT", ROOT / "nonexistent"):
            with self.assertRaises(FileNotFoundError):
                server.load_model("proposed")

    def test_real_checkpoint_inference_and_unknown_correctness(self):
        encoded = base64.b64encode(server.sample_image(0)).decode()
        for key in server.MODELS:
            with self.subTest(model=key):
                with self.request("/api/predict", {"model": key, "image": encoded}) as response:
                    self.assertEqual(response.status, 200)
                    result = json.load(response)
                self.assertIsNone(result["is_correct"])
                self.assertIsNone(result["ground_truth"])
                self.assertEqual(result["source"], "live")
                self.assertGreater(result["inference_latency_ms"], 0)
                saved = server.dashboard_data()["samples"][0]["predictions"][key]
                self.assertEqual(result["predicted_class"], saved["predicted_class"])
                for cls in server.CLASSES:
                    self.assertAlmostEqual(result["probabilities"][cls], saved["probabilities"][cls], places=4)
                labelled = server.predict_upload({"model": key, "image": encoded, "ground_truth": "NORMAL"})
                self.assertEqual(labelled["is_correct"], labelled["predicted_class"] == "NORMAL")
                wrong_truth = next(c for c in server.CLASSES if c != labelled["predicted_class"])
                mismatched = server.predict_upload({"model": key, "image": encoded, "ground_truth": wrong_truth})
                self.assertFalse(mismatched["is_correct"])


if __name__ == "__main__":
    unittest.main()
