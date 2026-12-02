# Pneumonia Classifier browser dashboard

A light-themed HTML, CSS, and JavaScript dashboard connected to the project's saved evaluations and trained PyTorch models. Everything runs locally; no Node packages, API key, or cloud service is required. The optional Google Fonts stylesheet falls back to system fonts offline.

From the repository root:

```powershell
python dashboard/server.py
```

Or double-click **Start Dashboard.cmd** on Windows. The dashboard opens at **http://127.0.0.1:8000** in your default browser. Keep the terminal open; press Ctrl+C to stop. If port 8000 is in use, run `python dashboard/server.py --port 8001`. To avoid automatically opening a browser, add `--no-browser`.

The existing project Python environment supplies Pillow, torch, torchvision, and the other project dependencies. If you need a new environment, follow the setup in `p06-pneumonia-limited-data/README.md` and install its requirements. Opening `index.html` directly does not start the model API; use the launcher.

## Features

- Actual local chest X-rays and saved predictions, with reference labels, model probabilities, and correct/incorrect results.
- A searchable, paginated library of all 624 test samples; filter by reference class or correctness and export the filtered records as CSV.
- Switch between proposed ResNet-18 and baseline CNN. Metrics consistently use **seed 42**, rather than mixing per-seed predictions with three-seed averages.
- Compare model metrics, per-class precision/recall/F1, confusion matrices, and actual validation training curves.
- Upload PNG, JPEG, TIFF, or WebP X-rays (up to 10 MB). The active model's `*_seed42.pt` checkpoint runs inference with the same transform as project evaluation. Model initialization disables pretrained-weight downloads.
- Optionally supply a reference label on upload. Without one, correctness is **unknown**; confidence alone does not establish correctness.
- Adjust display brightness, enlarge the image, download a JSON prediction report, and export session history.

Saved sample results are labelled **Saved evaluation**. Uploaded predictions are labelled **Live model prediction**. The first upload takes longer because weights are loaded; subsequent requests reuse the model. Uploads are decoded and processed in memory and are not written to disk. Session history clears when the page reloads.

The server binds only to `127.0.0.1`, serves a fixed list of dashboard files, and exposes dataset images only by known prediction ID. Missing images show a clear placeholder; missing checkpoints disable live inference with an error while saved results remain available. This dashboard is for the project demonstration and research; model outputs are not clinical diagnoses.

## Verification

```powershell
python -m unittest discover -s dashboard/tests -v
node --check dashboard/app.js
```

Tests cover saved-data alignment, metrics, image serving, missing images, inference with actual checkpoint weights, unlabelled/reference-labelled correctness, request validation, and restricted static serving.
