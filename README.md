# Pediatric Pneumonia Classification with Limited Labeled Data (Project P06)
**CS320: Artificial Neural Networks & Deep Learning — Term Project (BSAI-2k24, Fall 2026)**  
**National University of Sciences & Technology (NUST), SEECS**  
**Team Members:** Sharjeel Farooq, Affan Ahmad, Mohammad Asef

All source code, configuration files, trained evaluation outputs, executed notebooks, live demonstration tools, and technical reports are located inside the main project directory:

👉 **[`p06-pneumonia-limited-data/`](./p06-pneumonia-limited-data/)**

---

### Quick Start & Demonstration
Launch the local **Pneumonia Classifier browser dashboard** (light theme, X-ray gallery, real model predictions, correctness checks, performance charts, and exports):
```powershell
python dashboard/server.py
```
Or double-click **Start Dashboard.cmd**. Your browser opens at **http://127.0.0.1:8000**. See [dashboard/README.md](dashboard/README.md) for setup and features.

To launch the interactive model demonstration from this root directory:
```powershell
python p06-pneumonia-limited-data/scripts/demo.py --class-name VIRUS
```
Or open the executed demonstration notebook:
[`p06-pneumonia-limited-data/notebooks/06_working_demonstration.ipynb`](./p06-pneumonia-limited-data/notebooks/06_working_demonstration.ipynb)

---

### Key Deliverables Directory Map
- **Technical Report:** [`p06-pneumonia-limited-data/report/final_report.md`](./p06-pneumonia-limited-data/report/final_report.md)
- **AI Tool & Contribution Statement:** [`p06-pneumonia-limited-data/report/ai_usage_and_contributions.md`](./p06-pneumonia-limited-data/report/ai_usage_and_contributions.md)
- **Experimental Decisions & Protocol:** [`p06-pneumonia-limited-data/logs/DECISIONS.md`](./p06-pneumonia-limited-data/logs/DECISIONS.md)
- **Results & Figures:** [`p06-pneumonia-limited-data/results/`](./p06-pneumonia-limited-data/results/)
- **Executed Jupyter Notebooks:** [`p06-pneumonia-limited-data/notebooks/`](./p06-pneumonia-limited-data/notebooks/)
  - `01_data_exploration.ipynb`
  - `02_baseline_training.ipynb`
  - `03_proposed_finetuning.ipynb`
  - `04_ablations.ipynb`
  - `05_error_analysis.ipynb`
  - `06_working_demonstration.ipynb`

---

### Trained Model Checkpoints
The trained weights (about 180 MB) are kept out of git and shared here: **[Google Drive checkpoints folder](https://drive.google.com/drive/folders/1xDM0Bq1OovDwM0-DR35BRcGbasEtsVca?usp=sharing)**. Download them into `p06-pneumonia-limited-data/checkpoints/` with these names:
- `p06-pneumonia-limited-data/checkpoints/baseline_seed42.pt` (and seeds 43, 44)
- `p06-pneumonia-limited-data/checkpoints/proposed_seed42.pt` (and seeds 43, 44)
