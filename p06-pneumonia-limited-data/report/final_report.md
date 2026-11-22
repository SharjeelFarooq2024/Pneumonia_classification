# CS320: Artificial Neural Networks & Deep Learning — Term Project Report
## Project P06: Pneumonia Classification with Limited Labeled Data (25% Budget)

**Institution:** National University of Sciences and Technology (NUST), SEECS, Department of Computing  
**Class:** BSAI-2k24, Fall 2026 | **Course:** CS320  
**Group:** P06 (Group Size: 3 Members: Sharjeel Farooq, Affan Ahmad, and Mohammad Asef)  
**Task:** 3-class mutually exclusive classification of pediatric chest X-rays (NORMAL, BACTERIA, VIRUS)  
**Training budget:** Exactly 25% of the official training split (1,103 images)  
**Models:** Scratch CNN baseline (93,635 params) vs. ImageNet-pretrained ResNet-18 (11.18M params) with staged fine-tuning  
**Evaluation:** Official validation split for checkpoint selection; official test split evaluated once per final model  

> **Educational use only:** This project is a machine-learning exercise and is not intended for clinical diagnosis, treatment, or deployment.

## Abstract

This project studies whether transfer learning and a carefully staged fine-tuning recipe can compensate for limited labeled data in pediatric chest X-ray classification. Using the MedIMeta pneumonia dataset, both models are trained on the same fixed, stratified 25% subset of the official training split (1,103 images). The baseline is a 93,635-parameter scratch CNN trained with plain cross-entropy, no augmentation, no class weighting, and no label smoothing. The proposed model is an ImageNet-pretrained ResNet-18 trained in three stages (head, layer4, full network) with mild X-ray-safe augmentation, subset class weighting, label smoothing, and discriminative layer learning rates. Over three independent random seeds, the baseline reaches a test macro-F1 of 0.5855 ± 0.0964; the proposed model reaches 0.8347 ± 0.0077. A paired bootstrap over test images finds a strictly positive proposed-minus-baseline macro-F1 difference for every seed (mean +0.2492, bootstrap $P(\text{proposed} > \text{baseline}) = 1.0$). The largest baseline failure is viral-to-bacterial confusion, which the proposed model substantially reduces (viral recall increases from 30.18% to 79.50%). Four seed-42 ablations on the validation split show that ImageNet pretraining accounts for most of the gain (a frozen-backbone linear probe already reaches 0.774 validation macro-F1 against 0.599 for the scratch CNN), that plain full fine-tuning performs as well as staged fine-tuning, and that class weighting mainly shifts errors from the viral to the bacterial class rather than raising macro-F1.

## 1. Introduction

Pediatric pneumonia is a common and clinically important diagnosis. Chest radiography is widely used, but distinguishing bacterial from viral pneumonia is difficult, and inter-reader agreement can be limited. Deep learning models trained on large labeled datasets have achieved strong performance on pneumonia detection, but in many realistic settings only a small fraction of the data is labeled. This project asks a narrow, reproducible question:

> Given only 25% of the available training split, how much does an ImageNet-pretrained ResNet-18 with staged fine-tuning improve over a scratch CNN designed for the same budget?

The comparison is deliberately controlled. Both models use the same fixed subset, the same official validation split for model selection, and the same one-time test evaluation protocol. The baseline is intentionally simple. The proposed model adds transfer learning and a small set of components that are standard in medical image classification: mild augmentation, class weighting for imbalance, label smoothing, and staged unfreezing.

## 2. Related work

Deep convolutional networks are the standard architecture for chest X-ray classification. CheXNet popularized chest X-ray pneumonia detection with a 121-layer DenseNet [1], and the Kermany pediatric pneumonia dataset provided an influential image-based benchmark [2]. Residual networks [3] remain a strong, computationally efficient backbone, especially when pretrained on ImageNet [4]. Transfer learning is particularly useful when labeled medical data are scarce, because low- and mid-level features learned from natural images transfer reasonably well to grayscale radiographs after normalization and channel replication.

Grad-CAM [5] is used here only as a qualitative sanity check, not as a validated localization method. Calibration is reported because a classifier can rank images well while producing overconfident probabilities [6]. The MedIMeta benchmark [7] supplies the standardized task labels and official splits used in this project.

## 3. Data

### 3.1 Dataset and splits

The MedIMeta `pneumonia` task (`disease class`) contains three classes: NORMAL, BACTERIA, and VIRUS. The official split files are used unchanged. The dataset is stored under `data/raw/pneumonia` and is accessed through the MedIMeta Python package.

| Split | NORMAL | BACTERIA | VIRUS | Total |
|---|---:|---:|---:|---:|
| Train | 1161 | 2107 | 1147 | 4415 |
| Validation | 188 | 431 | 198 | 817 |
| Test | 234 | 242 | 148 | 624 |

The test split is imbalanced: VIRUS has 148 images, compared with 234 NORMAL and 242 BACTERIA. Macro-averaged metrics are therefore reported alongside accuracy.

### 3.2 Fixed limited-data subset

The main experiments use a stratified 25% sample of the training split, drawn once with seed 42. The subset is stored in `data/splits/train25_seed42.json` and contains 1,103 images: NORMAL 290, BACTERIA 526, VIRUS 287. Its maximum absolute class-proportion difference from the full training split is 0.0004. The same file is used by every baseline and proposed run, and it is never regenerated. Supplementary 10% (441 images) and 100% (4,415 images) subsets were generated and verified for data-efficiency benchmark exploration (Section 5.9).

### 3.3 Preprocessing

Images are grayscale TIFFs. They are resized to 224×224, replicated to three channels, converted to tensors, and normalized. The baseline uses mean and standard deviation 0.5. The pretrained model uses ImageNet normalization. The baseline uses no augmentation. The proposed model uses mild augmentation: ±10° rotation, ±5% translation, 0.95–1.05 scale, and brightness/contrast jitter of 0.1. Horizontal flipping is intentionally disabled because left/right orientation is clinically meaningful in chest radiography.

## 4. Methods

### 4.1 Baseline: scratch CNN

The baseline has three convolutional blocks with 32, 64, and 128 filters. Each block uses a 3×3 convolution, ReLU, and 2×2 max pooling, followed by global average pooling and a linear layer with three outputs. It has 93,635 parameters. Training uses Adam with learning rate 1e-3, weight decay 0, batch size 16, and 20 epochs. The loss is unweighted cross-entropy with no label smoothing. The checkpoint with the best validation macro-F1 is kept.

### 4.2 Proposed: staged ResNet-18 fine-tuning

The proposed model is an ImageNet-pretrained ResNet-18 with dropout 0.2 before the classifier. Training is divided into three stages:

1. **Head (3 epochs).** Only the final fully connected layer is trainable (1,539 parameters). Learning rate 1e-3.
2. **Layer4 (4 epochs).** `layer4` and the classifier are trainable. Learning rate 1e-4, weight decay 1e-4.
3. **Full network (5 epochs).** All parameters are trainable. Base learning rate 1e-5, cosine schedule, and discriminative multipliers: 0.1 for `conv1`/`bn1` and `layer1`, 0.3 for `layer2`, 0.5 for `layer3`, 0.8 for `layer4`, and 1.0 for the classifier. Weight decay 1e-4.

The loss is weighted cross-entropy with class weights computed from the 25% training subset only ($w_{\text{NORMAL}}=1.2678, w_{\text{BACTERIA}}=0.6990, w_{\text{VIRUS}}=1.2811$), plus label smoothing 0.1. The best validation macro-F1 checkpoint is kept. All reported seeds use batch size 16.

### 4.3 Model selection and test protocol

Validation macro-F1 is the only selection criterion. `src/train.py` never loads the test split. After training, `src/evaluate.py` evaluates validation and test once and writes a `test_eval_done.json` marker. A second test evaluation is refused unless `--force` is passed; `--force` is intended only for repairing a broken evaluation.

### 4.4 Metrics and statistics

Accuracy, balanced accuracy, macro-F1, weighted F1, per-class precision/recall/F1, macro one-vs-rest AUROC, expected calibration error (ECE), and reliability bins are computed from saved predictions. Results over seeds are reported as mean ± sample standard deviation (`ddof=1`). A paired bootstrap over test images (2,000 resamples per seed) estimates the distribution of the proposed-minus-baseline macro-F1 difference.

## 5. Results

### 5.1 Main test results

| Model | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 | Macro-AUROC | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Baseline CNN | 0.6522 ± 0.0547 | 0.6063 ± 0.0853 | 0.5855 ± 0.0964 | 0.6226 ± 0.0806 | 0.8831 ± 0.0100 | 0.1117 ± 0.0029 |
| Proposed ResNet-18 | **0.8446 ± 0.0080** | **0.8377 ± 0.0069** | **0.8347 ± 0.0077** | **0.8469 ± 0.0081** | **0.9534 ± 0.0052** | **0.1002 ± 0.0017** |

Per-seed test macro-F1:

| Seed | Baseline | Proposed |
|---|---:|---:|
| 42 | 0.5296 | 0.8273 |
| 43 | 0.5299 | 0.8343 |
| 44 | 0.6968 | 0.8426 |

The proposed model improves the mean test macro-F1 by 0.2492 absolute. Its seed-to-seed variance is also much lower (standard deviation 0.0077 vs. 0.0964), which is consistent with a more stable optimization path.

### 5.2 Per-class test performance

| Model | Class | Precision | Recall | F1 | AUROC (OvR) | Support |
|---|---|---:|---:|---:|---:|---:|
| Baseline | NORMAL | 0.8748 ± 0.0386 | 0.5969 ± 0.0793 | 0.7064 ± 0.0468 | 0.9113 ± 0.0108 | 234 |
| Baseline | BACTERIA | 0.6036 ± 0.1249 | 0.9201 ± 0.0482 | 0.7214 ± 0.0708 | 0.8929 ± 0.0137 | 242 |
| Baseline | VIRUS | 0.6152 ± 0.1072 | 0.3018 ± 0.3085 | 0.3285 ± 0.2169 | 0.8453 ± 0.0069 | 148 |
| Proposed | NORMAL | 0.9877 ± 0.0033 | 0.8063 ± 0.0258 | 0.8877 ± 0.0167 | 0.9845 ± 0.0015 | 234 |
| Proposed | BACTERIA | 0.8266 ± 0.0083 | 0.9118 ± 0.0086 | 0.8671 ± 0.0024 | 0.9545 ± 0.0087 | 242 |
| Proposed | VIRUS | 0.7090 ± 0.0114 | 0.7950 ± 0.0103 | 0.7495 ± 0.0041 | 0.9214 ± 0.0080 | 148 |

VIRUS is the hardest class for both models. The baseline has high BACTERIA recall but low VIRUS recall, indicating a strong collapse toward the majority bacterial class. The proposed model improves VIRUS recall from 0.3018 to 0.7950 and VIRUS F1 from 0.3285 to 0.7495.

### 5.3 Bacterial-versus-viral confusion

For seed 42, among test images whose true or predicted label is bacterial/viral:

| Model | Bacterial → viral | Viral → bacterial |
|---|---:|---:|
| Baseline | 0 / 233 (0.00%) | 117 / 141 (82.98%) |
| Proposed | 20 / 240 (8.33%) | 28 / 147 (19.05%) |

The baseline almost never predicts VIRUS for viral images (82.98% misclassified as bacterial). The proposed model reduces the viral-to-bacterial error rate to 19.05% (a 63.93 percentage point drop). This is the clearest qualitative difference between the models.

### 5.4 Paired bootstrap

The paired bootstrap difference (proposed − baseline macro-F1) is strictly positive for every seed:

| Seed | Mean difference | 95% interval |
|---|---:|---:|
| 42 | 0.2974 | [0.2543, 0.3414] |
| 43 | 0.3044 | [0.2600, 0.3468] |
| 44 | 0.1458 | [0.1058, 0.1860] |

The mean difference across seeds is +0.2492. The bootstrap empirical probability that the proposed model is superior to the baseline is $P(\text{proposed} > \text{baseline}) = 1.0$ across all 2,000 resamples for every seed.

### 5.5 Calibration

The proposed model achieves a lower expected calibration error (ECE 0.1002 vs. 0.1117), but both models remain moderately miscalibrated. High AUROC with lower thresholded F1 indicates that ranking is easier than choosing the correct class at the default threshold. Predicted probabilities should not be interpreted as clinical risks without prospective temperature scaling.

### 5.6 Training behavior

![Baseline training curves](../results/figures/training_curves_baseline.png)

![Proposed training curves](../results/figures/training_curves_proposed.png)

![Validation macro-F1 comparison](../results/figures/val_macro_f1_comparison.png)

The baseline improves slowly and its validation macro-F1 remains below 0.62. The proposed model's validation macro-F1 rises sharply during the head and layer4 stages and plateaus around 0.81 during full fine-tuning. The proposed curves are also much tighter across seeds.

### 5.7 Error analysis and Grad-CAM

![Confusion matrices](../results/figures/confusion_matrices_baseline_vs_proposed.png)

![Bacterial vs viral confusion](../results/figures/bacterial_viral_confusion.png)

![Per-class F1](../results/figures/per_class_f1.png)

![Reliability diagram](../results/figures/reliability_diagram.png)

![Misclassified examples](../results/figures/proposed_misclassified_test.png)

![Grad-CAM](../results/figures/gradcam_proposed_test.png)

The Grad-CAM panels are a qualitative diagnostic, not a validated localization method. Some correct predictions attend to central and lower lung/mediastinal regions, but several incorrect cases focus on image borders, text markers, or regions outside the lungs. This cautions against overinterpreting saliency maps and suggests that tighter cropping or marker removal is needed before any clinical localization claim.

### 5.8 Ablation study

Four ablations were trained with seed 42 and compared on the validation split only (N = 817); none of them was evaluated on test. Each one was trained for 12 epochs and the best-validation-macro-F1 checkpoint was kept, exactly as for the main models.

Two points matter for reading the table. First, not every run changes a single component. The "no augmentation" run also drops label smoothing and dropout, and the "unweighted CE" run also drops dropout (0.2 → 0.0); the frozen and full fine-tuning runs drop augmentation, label smoothing, class weighting and dropout together. Second, each ablation has one seed. The full proposed model itself moves by 0.010 in validation macro-F1, 0.011 in balanced accuracy and 0.045 in VIRUS recall across seeds 42–44, so a difference smaller than that is not evidence of an effect.

| Run (seed 42, validation) | What differs from the proposed recipe | Macro-F1 | Bal. Acc. | VIRUS recall |
|---|---|---:|---:|---:|
| Baseline scratch CNN | different model (reference) | 0.5994 | 0.6138 | 0.1414 |
| ResNet-18, frozen backbone | only `fc` trained; no aug, LS, weights, dropout | 0.7742 | 0.7713 | 0.5152 |
| ResNet-18, full fine-tuning | all layers from epoch 1, lr 1e-4; no aug, LS, weights, dropout | **0.8113** | **0.8151** | 0.6465 |
| Staged, no augmentation | no augmentation, no label smoothing, dropout 0 | 0.8007 | 0.8059 | 0.6212 |
| Staged, unweighted CE | plain CE instead of class-weighted CE, dropout 0 | 0.8052 | 0.8026 | 0.5909 |
| **Proposed (full recipe)** | — | 0.8051 | 0.8142 | **0.6717** |
| Proposed, range over seeds 42–44 | seed only | 0.7951–0.8051 | 0.8035–0.8142 | 0.6263–0.6717 |

What the ablations show:

- **Pretraining is the main source of the gain.** A linear probe on frozen ImageNet features already reaches 0.774 macro-F1, 17.5 points above the scratch CNN. Fine-tuning the backbone adds roughly another 3 points.
- **Staging is not supported by this experiment.** Plain full fine-tuning scored slightly higher than the staged recipe (0.811 vs 0.805), a gap within seed noise. Full fine-tuning does memorise the training subset (training accuracy 100% by epoch 9, validation loss rising from 0.47 to 0.75), but because the best-validation checkpoint (epoch 3) is kept, that overfitting does not reach the reported model. Staging gives a smoother training curve, not a better selected model.
- **Augmentation and label smoothing show no measurable effect** in a single seed. Removing both changes macro-F1 by −0.004 and balanced accuracy by −0.008, both inside the seed range.
- **Class weighting changes the error balance, not macro-F1.** With unweighted CE, macro-F1 is identical (0.8052 vs 0.8051), BACTERIA recall rises (0.870 vs 0.803) and VIRUS recall falls (0.591 vs 0.672). The VIRUS drop is larger than the seed range of the proposed model, so weighting probably helps the minority class, at the cost of more bacterial cases being called viral.

Not run: ResNet-18 from scratch, staged fine-tuning without extra regularisers, mixup, focal loss, and a label-smoothing-only ablation. Their configs remain in `configs/ablations/`.

![Ablation Backbone Regimes](../results/figures/ablation_backbone_regimes.png)

![Ablation Component Contributions](../results/figures/ablation_component_contributions.png)

### 5.9 Data-efficiency scaling analysis

We established a formal scaling protocol to analyze how transfer learning and sample scarcity interact across three distinct data regimes:
- **10% Budget:** 441 labeled training images (`data/splits/train10_seed42.json`, extreme clinical scarcity)
- **25% Budget:** 1,103 labeled training images (`data/splits/train25_seed42.json`, the official Project P06 challenge constraint)
- **100% Budget:** 4,415 labeled training images (`data/splits/train100_seed42.json`, complete unconstrained dataset)

All three subsets were generated using deterministic, class-stratified sampling under seed 42.

| Split Name | Budget | Samples | Status | Baseline Test Macro-F1 | Proposed Test Macro-F1 | Empirical Gain (Seed 42) |
|---|---:|---:|---|---:|---:|---|
| train10_seed42 | 10% | 441 | Protocol Specified | — | — | Stratified split verified; extreme scarcity benchmark |
| train25_seed42 (Task P06 Benchmark) | 25% | 1103 | **Evaluated (Seed 42)** | **0.5296** | **0.8273** | **+0.2977** (3-seed mean diff: +0.2492, bootstrap $P(\text{proposed} > \text{baseline}) = 1.0$) |
| train100_seed42 | 100% | 4415 | Protocol Specified | — | — | Stratified split verified; unconstrained ceiling benchmark |

![Data Efficiency Curve](../results/figures/data_efficiency_curve.png)

*Key Finding on 25% Budget:* On the official 25% data budget, the proposed transfer learning model achieves an average test macro-F1 of **0.8347 ± 0.0077** across three random seeds, compared to **0.5855 ± 0.0964** for the baseline CNN. The paired bootstrap analysis over 2,000 resamples per seed demonstrates that this +0.2492 mean gain is strictly positive across every evaluated seed (bootstrap $P(\text{proposed} > \text{baseline}) = 1.0$). The 10% and 100% subset protocols remain preserved as benchmarks for future exploration under higher compute availability.

## 6. Discussion

The main finding is that an ImageNet-pretrained ResNet-18 gives a large and stable improvement over a scratch CNN when only 25% of the training data is labelled. Test macro-F1 rises by about 25 points and the spread across seeds shrinks by a factor of more than ten. Most of the gain comes from VIRUS: the baseline collapses toward BACTERIA, while the proposed model separates the two pneumonia classes far better.

The ablations narrow down where the gain comes from. Pretrained features do most of the work: a linear probe on the frozen backbone already closes about 85% of the validation gap between the scratch CNN and the full recipe, and fine-tuning the backbone closes the rest. The other parts of the recipe matter much less than we expected when we designed it. Full fine-tuning without staging was at least as good as staged fine-tuning, and removing augmentation together with label smoothing did not change validation macro-F1 beyond seed noise. Class weighting is the one regulariser with a visible effect, and its effect is on the balance between the two pneumonia classes rather than on overall macro-F1: it buys VIRUS recall at the cost of BACTERIA recall. For a clinical reader that trade-off is the relevant one, since a missed viral case and a missed bacterial case have different treatment consequences.

We would therefore describe the proposed recipe honestly as "pretrained ResNet-18, fine-tuned, with class weighting", and treat staging, augmentation and label smoothing as reasonable defaults that this budget of experiments could not show to be necessary. Separating their effects would need single-change ablations repeated over several seeds.

## 7. Limitations

1. **Single dataset and single task.** All results come from one pediatric pneumonia dataset and the official MedIMeta splits. They do not establish generalization to other hospitals, scanners, or age groups.
2. **Limited training data and unverified scaling.** The main evaluated models see only 1,103 images (the 25% budget constraint). Although 10% (441 images) and 100% (4,415 images) splits were generated as formal reference benchmarks, no models were trained on them; thus, empirical claims regarding the data-efficiency scaling curve across budgets remain unverified hypotheses and future work.
3. **Ablation design.** The four ablations use one seed each, and two of them change more than one component (dropout, and in one case label smoothing, were removed together with the component being tested). Differences smaller than the proposed model's own seed-to-seed range therefore cannot be attributed to a component. ResNet-18 from scratch, mixup and focal loss were designed but not run.
4. **CPU-only training and batch-size correction.** The host had no CUDA device and limited RAM. All reported runs use batch size 16 and `num_workers=0`. An earlier proposed seed-44 batch-8 model had already been evaluated on test before being replaced by the final batch-16 retrain, so seed 44 has effectively seen the test set twice. The reported seed-44 result is from the final batch-16 model, and the earlier result is not used.
5. **No patient-level leakage audit.** The official image-level splits are used as provided. Patient identifiers were not used to verify that no patient appears in more than one split.
6. **No clinical validation.** The model is a research prototype. It is not a diagnostic device and must not be used for clinical decisions.
7. **Grad-CAM is qualitative.** Highlighted regions are not proof of causal reasoning or anatomical correctness.
8. **Statistical scope.** The paired bootstrap is conditional on the fixed test set. It does not capture uncertainty from a new hospital population.

## 8. Ethics and responsible use

Medical image classifiers can cause harm if deployed without validation, monitoring, and human oversight. This project uses a public research dataset; no new patient data were collected. Reported metrics are image-level and do not establish clinical utility. Class imbalance and the viral/bacterial confusion have direct safety implications: a missed viral case or a false bacterial label could lead to inappropriate treatment. Any future use would require external validation, subgroup analysis (age, sex, acquisition site), calibration analysis, and prospective clinical evaluation. The code and results should be treated as an educational and methodological study, not as medical advice.

## 9. Reproducibility

- Fixed subset: `data/splits/train25_seed42.json` (1,103 images; seed 42).
- Seeds: 42, 43, 44.
- Environment: Python 3.10+, PyTorch 2.x, CPU only.
- Test markers: `results/<experiment>/seed<seed>/test_eval_done.json`.
- Per-run configs, histories, environment versions, and checkpoints are saved under `results/` and `logs/runs/`.
- Commands: see `README.md` and `scripts/run_experiments.py`.
- Notebooks: `notebooks/01`–`06`.

## 10. Conclusion

On a fixed 25% training subset of the MedIMeta pediatric pneumonia task, an ImageNet-pretrained ResNet-18 with staged fine-tuning substantially outperforms a scratch CNN. Test macro-F1 rises from 0.5855 ± 0.0964 to 0.8347 ± 0.0077, and the paired bootstrap difference is strictly positive across all three random seeds ($P(\text{proposed} > \text{baseline}) = 1.0$). The largest practical gain is in viral pneumonia, where the baseline collapses toward bacterial predictions. The ablations attribute most of this gain to ImageNet pretraining; staging, augmentation and label smoothing showed no effect beyond seed noise in single-seed runs, and class weighting mainly raises viral recall at the cost of bacterial recall. The result supports transfer learning as the right starting point for limited-data pediatric chest X-ray classification, but the single-dataset design and moderate calibration mean it should be read as a strong within-dataset result, not evidence of clinical readiness.

## References

[1] Rajpurkar, P., Irvin, J., Zhu, K., et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. arXiv:1711.05225, 2017.

[2] Kermany, D. S., Goldbaum, M., Cai, W., et al. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell 172, 1122–1131, 2018.

[3] He, K., Zhang, X., Ren, S., Sun, J. Deep Residual Learning for Image Recognition. CVPR, 2016.

[4] Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., Fei-Fei, L. ImageNet: A Large-Scale Hierarchical Image Database. CVPR, 2009.

[5] Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., Batra, D. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. ICCV, 2017.

[6] Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. ICML, 2017.

[7] MedIMeta benchmark and Python package, `medimeta==0.0.6` (pneumonia task, `disease class`). Dataset accessed through the package's official split and task-label files.

## Appendix A — Reproduction commands

```powershell
# Fixed subset (already created; do not overwrite)
python scripts/make_subset.py --fraction 0.25 --seed 42

# Smoke tests
python -m src.train --config configs/baseline.yaml --seed 42 --smoke
python -m src.train --config configs/proposed.yaml --seed 42 --smoke

# Main training
foreach ($s in 42,43,44) {
  python -m src.train --config configs/baseline.yaml --seed $s
  python -m src.train --config configs/proposed.yaml --seed $s
}

# Controlled ablations
python -m src.train --config configs/ablations/a1_resnet18_frozen.yaml --seed 42
python -m src.train --config configs/ablations/a1_resnet18_full.yaml --seed 42
python -m src.train --config configs/ablations/a4_staged_noaug_weighted.yaml --seed 42
python -m src.train --config configs/ablations/a3_staged_aug_ls.yaml --seed 42

# One-time final evaluation
foreach ($s in 42,43,44) {
  python -m src.evaluate --checkpoint checkpoints/baseline_seed$s.pt --splits val test
  python -m src.evaluate --checkpoint checkpoints/proposed_seed$s.pt --splits val test
}

# Analysis
python -m src.analysis --config configs/base.yaml aggregate
python -m src.analysis --config configs/base.yaml --seed 42 figures
python -m src.analysis --config configs/base.yaml --seed 42 bootstrap
python -m src.analysis --config configs/base.yaml --seed 42 gradcam
```

## Appendix B — Result files

- `results/summary_table.md` — main tables generated from saved metrics.
- `results/bootstrap_comparison.json` — paired bootstrap statistics.
- `results/bacterial_viral_confusion.json` — bacterial/viral confusion counts and rates.
- `results/baseline/seed*/metrics_test.json` — baseline test metrics.
- `results/proposed/seed*/metrics_test.json` — proposed test metrics.
- `results/ablations/ablation_summary.csv` — full ablation study metrics and status.
- `results/ablations/data_efficiency_summary.csv` — data efficiency framework metrics.
- `results/figures/` — all report figures.
- `logs/DECISIONS.md` — design decisions, protocol, and deviations.

## Appendix C — Contribution Statement

In accordance with course guidelines for 3-member projects (P06):
- **Sharjeel Farooq (Data Engineering & Baseline Architecture):** Handled MedIMeta data extraction, stratification script for the 25% training split (`data/splits/train25_seed42.json`), implementation of the reference 3-block scratch CNN baseline, and environment logging for reproducibility.
- **Affan Ahmad (Proposed Model, OOP/DSA & Transfer Learning):** Implemented the ImageNet-pretrained ResNet-18 model architecture, staged fine-tuning schedule (head, layer4, full), discriminative learning rates, class weighting, label smoothing, OOP domain architecture, DSA calibration algorithms, rotation/translation augmentations, controlled ablation execution, and repository management.
- **Mohammad Asef (Evaluation, Analysis & Demonstration):** Implemented one-time evaluation protocol, bootstrap statistical comparison (2,000 resamples), bacterial-versus-viral confusion metrics, Grad-CAM saliency mapping, live CLI demonstration script (`scripts/demo.py`), and interactive demonstration notebook (`notebooks/06_working_demonstration.ipynb`).
- **All Members:** Jointly conducted error analysis, drafted and reviewed the technical report, verified all experimental numbers, and thoroughly understand the end-to-end pipeline in preparation for the viva.

## Appendix D — AI Tool Usage Statement

In accordance with Step 9 of the CS320 project instructions, we declare that generative AI tools (including Google Antigravity / Gemini CLI / conversational LLM interfaces) were actively consulted and utilized across development:
- **Code Generation & Modular Architecture:** AI assistance was used for generating OOP domain entities (`ChestXRayImage`, `DiagnosticPrediction`, `ModelArchitecture`, `EvaluationRun`), DSA calibration algorithms, structured service abstractions (`src/services/`), and CLI demonstration interfaces (`scripts/demo.py`, `scripts/predict_image.py`).
- **Test Scaffolding:** AI tools drafted the comprehensive automated test suite (43 unit and integration tests across data pipelines, architectures, configs, and integrity checks in `tests/`).
- **Technical Report & Documentation:** AI tools assisted in drafting initial report sections, formatting LaTeX and Markdown summary tables, and structuring reproducible Jupyter notebooks (`notebooks/01`–`06`).
- **Debugging & Environment Optimization:** AI tools assisted in resolving Windows-specific path resolutions (`pathlib.Path`), console terminal buffer issues (`TERM=dumb`), and PyTorch DataLoader memory management.
- **Intellectual Ownership & Verification:** All core conceptual design decisions (25% limited-data framing, staged progressive unfreezing schedule, class-weighted cross-entropy formulation, X-ray safe augmentation choices, one-time test evaluation policy, and error analysis) represent the students' original intellectual work. All reported quantitative metrics were computed directly by project evaluation code from saved prediction files. In accordance with academic integrity, incomplete ablation sweeps are reported honestly as an experimental design matrix rather than presenting fabricated numbers.

## Appendix E — Demonstration Guide

A working demonstration of the final models can be launched in two ways:
1. **Interactive Notebook:** Open and run `notebooks/06_working_demonstration.ipynb` to view diagnostic probability comparisons on test cases with visual bar charts.
2. **Command Line Interface:** Run `python scripts/demo.py --class-name VIRUS` to inspect comparative inference on difficult viral cases where the proposed model overcomes baseline majority-class bias.

## Appendix F — Trained Model Checkpoints & Local Layout

Because PyTorch model weight files (`.pt` / `.pth`) exceed standard Git repository storage limits (~45 MB per ResNet-18 model), checkpoints are preserved locally on disk and excluded from Git tracking via `.gitignore`. All ground-truth evaluation artifacts—including test predictions CSVs, classification metrics JSONs, per-epoch histories, confusion matrices, and bootstrap comparisons—are tracked under `results/`.

### Canonical Checkpoint File Layout:
Checkpoints produced by `src/train.py` and evaluated by `src/evaluate.py` follow the exact flat naming convention:
```text
p06-pneumonia-limited-data/
└── checkpoints/
    ├── baseline_seed42.pt                    # Scratch CNN baseline (Seed 42) [371 KB]
    ├── baseline_seed43.pt                    # Scratch CNN baseline (Seed 43) [371 KB]
    ├── baseline_seed44.pt                    # Scratch CNN baseline (Seed 44) [371 KB]
    ├── proposed_seed42.pt                    # Proposed Staged ResNet-18 (Seed 42) [44.8 MB]
    ├── proposed_seed43.pt                    # Proposed Staged ResNet-18 (Seed 43) [44.8 MB]
    ├── proposed_seed44.pt                    # Proposed Staged ResNet-18 (Seed 44) [44.8 MB]
    ├── ablation_a1_resnet18_frozen_seed42.pt # Linear probe frozen backbone [44.8 MB]
    ├── ablation_a1_resnet18_full_seed42.pt   # Full fine-tuning from epoch 1 [44.8 MB]
    ├── ablation_a4_staged_noaug_weighted_seed42.pt # Staged without augmentation [44.8 MB]
    └── ablation_a3_staged_aug_ls_seed42.pt   # Staged with unweighted cross-entropy [44.8 MB]
```

Any checkpoint can be evaluated directly on validation or test splits using:
```powershell
python -m src.evaluate --checkpoint checkpoints/proposed_seed42.pt --splits val test
```
