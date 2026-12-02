"""Local browser dashboard. Run from anywhere with: python dashboard/server.py."""
from __future__ import annotations

import argparse
import base64
import copy
import csv
import io
import json
import logging
import sys
import threading
import time
import warnings
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "p06-pneumonia-limited-data"
sys.path.insert(0, str(PROJECT))
CLASSES = ("NORMAL", "BACTERIA", "VIRUS")
MODELS = {"proposed": "ResNet-18", "baseline": "Baseline CNN"}
MAX_BODY = 16 * 1024 * 1024
INFERENCE_LOCK = threading.Lock()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def prediction(row):
    truth = row["true_class"]
    label = row["predicted_class"]
    return {"predicted_class": label, "ground_truth": truth,
            "is_correct": truth == label, "confidence": float(row["confidence"]),
            "probabilities": {c: float(row[f"prob_{c}"]) for c in CLASSES},
            "source": "saved", "inference_latency_ms": None}


@lru_cache(maxsize=1)
def dashboard_data():
    models = {}
    records = {}
    annotations_path = PROJECT / "data/raw/pneumonia/annotations.csv"
    annotations = read_csv(annotations_path) if annotations_path.exists() else []
    for key, title in MODELS.items():
        folder = PROJECT / f"results/{key}/seed42"
        with (folder / "metrics_test.json").open(encoding="utf-8") as handle:
            metrics = json.load(handle)
        history = [{k: (v if k == "stage" else float(v)) for k, v in row.items()}
                   for row in read_csv(folder / "history.csv")]
        models[key] = {"name": title, "metrics": metrics, "history": history,
                       "checkpoint_available": (PROJECT / f"checkpoints/{key}_seed42.pt").exists()}
        for row in read_csv(folder / "predictions_test.csv"):
            index = int(row["image_index"])
            if index not in records:
                # The prediction registry uses the global MedIMeta annotation index.
                annotation = annotations[index] if index < len(annotations) else {}
                filepath = annotation.get("filepath", f"images/{index:06d}.tiff")
                raw_root = (PROJECT / "data/raw/pneumonia").resolve()
                image_path = (raw_root / filepath).resolve()
                available = image_path.is_relative_to(raw_root) and image_path.is_file()
                records[index] = {"id": index, "name": f"CXR-{index:04d}",
                                  "ground_truth": row["true_class"],
                                  "image_url": f"/api/images/{index}" if available else None,
                                  "predictions": {}}
            records[index]["predictions"][key] = prediction(row)
    return {"models": models, "samples": list(records.values()), "seed": 42,
            "classes": list(CLASSES)}


@lru_cache(maxsize=128)
def sample_image(index):
    from PIL import Image
    data = dashboard_data()
    sample = next((s for s in data["samples"] if s["id"] == index), None)
    if not sample or not sample["image_url"]:
        raise FileNotFoundError("Sample image is not available in the local dataset.")
    annotations = read_csv(PROJECT / "data/raw/pneumonia/annotations.csv")
    raw_root = (PROJECT / "data/raw/pneumonia").resolve()
    path = (raw_root / annotations[index]["filepath"]).resolve()
    if not path.is_relative_to(raw_root):
        raise FileNotFoundError("Invalid sample image path.")
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((900, 900))
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()


@lru_cache(maxsize=2)
def load_model(key):
    import torch
    from src.models.proposed import build_model
    from src.data.dataset import build_transform
    checkpoint = PROJECT / f"checkpoints/{key}_seed42.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Place {checkpoint.name} in the project's checkpoints folder to analyze uploads.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    # Only load trusted checkpoints shipped with this local project.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = copy.deepcopy(saved["config"])
    config["model"]["pretrained"] = False  # All trained weights are in the checkpoint; no downloads.
    model = build_model(config)
    model.load_state_dict(saved["model_state"])
    model.eval()
    return model, build_transform(config, train=False)


def predict_upload(payload):
    key = payload.get("model", "proposed")
    truth = payload.get("ground_truth") or None
    if not isinstance(key, str) or key not in MODELS or (truth is not None and truth not in CLASSES):
        raise ValueError("Choose a valid model and reference label.")
    encoded = payload.get("image")
    if not isinstance(encoded, str):
        raise ValueError("Choose an image to analyze.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as error:
        raise ValueError("The image data is invalid.") from error
    if not raw or len(raw) > 10 * 1024 * 1024:
        raise ValueError("Images must be smaller than 10 MB.")
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in {"PNG", "JPEG", "TIFF", "WEBP"}:
                    raise ValueError("Use a PNG, JPEG, TIFF, or WebP image.")
                image.load()
                image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("This file could not be decoded as an image. Choose a smaller, valid X-ray image.") from error
    import torch
    with INFERENCE_LOCK:
        model, transform = load_model(key)
        started = time.perf_counter()
        with torch.inference_mode():
            probabilities = torch.softmax(model(transform(image).unsqueeze(0)).float(), dim=1)[0].tolist()
        elapsed = (time.perf_counter() - started) * 1000
    label = CLASSES[max(range(3), key=lambda i: probabilities[i])]
    image.thumbnail((900, 900))
    preview = io.BytesIO()
    image.save(preview, format="PNG")
    return {"predicted_class": label, "ground_truth": truth,
            "is_correct": label == truth if truth is not None else None,
            "confidence": max(probabilities), "probabilities": dict(zip(CLASSES, probabilities)),
            "source": "live", "inference_latency_ms": round(elapsed, 1), "model": key,
            "preview": "data:image/png;base64," + base64.b64encode(preview.getvalue()).decode()}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/dashboard":
                return self.respond(200, dashboard_data())
            if path.startswith("/api/images/"):
                try:
                    index = int(path.rsplit("/", 1)[1])
                except ValueError:
                    raise FileNotFoundError("Unknown sample.")
                return self.respond(200, sample_image(index), "image/png")
            assets = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/index.html": ("index.html", "text/html; charset=utf-8"),
                      "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                      "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                      "/favicon.svg": ("favicon.svg", "image/svg+xml")}
            if path not in assets:
                raise FileNotFoundError("Page not found.")
            name, mime = assets[path]
            return self.respond(200, (HERE / name).read_bytes(), mime)
        except FileNotFoundError as error:
            self.respond(404, {"error": str(error)})
        except Exception:
            logging.exception("Dashboard request failed")
            self.respond(500, {"error": "Could not load project results. Check the server terminal for details."})

    def do_POST(self):
        if self.path != "/api/predict":
            return self.respond(404, {"error": "Endpoint not found."})
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            return self.respond(403, {"error": "Open this dashboard on its local browser address."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self.respond(413, {"error": "Choose an image smaller than 10 MB."})
            if self.headers.get_content_type() != "application/json":
                return self.respond(415, {"error": "Expected a JSON image request."})
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected an image request object.")
            self.respond(200, predict_upload(payload))
        except (ValueError, KeyError) as error:
            self.respond(400, {"error": str(error)})
        except (FileNotFoundError, ImportError) as error:
            self.respond(503, {"error": str(error)})
        except Exception:
            logging.exception("Inference failed")
            self.respond(500, {"error": "Analysis failed. Check the server terminal and installed project dependencies."})


def main():
    parser = argparse.ArgumentParser(description="Launch the local Pneumonia Classifier dashboard")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    address = f"http://127.0.0.1:{args.port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as error:
        parser.exit(1, f"Could not start dashboard: {error}\nTry --port 8001.\n")
    print(f"\nPneumonia Classifier dashboard: {address}\nKeep this terminal open. Press Ctrl+C to stop.\n", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
