# Pediatric Pneumonia Classification with Limited Labeled Data

**CS320 Artificial Neural Networks and Deep Learning, Term Project P06**  
NUST SEECS, BSAI-2k24, Fall 2026  
Group: Muhammad Sharjeel Farooq (CMS ID: 520464), Affan Ahmad (CMS ID: 502151), Mohammad Asef (CMS ID: 534545)

## Abstract

Labelled chest X-rays are expensive to produce, so we asked how far a model can get with only a quarter of the training labels. We trained two models on the same fixed 25% subset (1,103 images) of the MedIMeta pediatric pneumonia dataset, which has three classes: normal, bacterial pneumonia and viral pneumonia. The baseline is a small CNN trained from scratch. The proposed model is an ImageNet-pretrained ResNet-18 fine-tuned in three stages with class weighting, label smoothing and mild augmentation. Over three seeds, test macro-F1 rose from 0.586 ± 0.096 for the baseline to 0.835 ± 0.008 for the proposed model, and a paired bootstrap favoured the proposed model in every resample for every seed. Most of the gain is on viral pneumonia, where recall went from 30% to 80%. Four ablations on the validation set show that pretraining is responsible for most of the improvement. Staged fine-tuning, augmentation and label smoothing had no measurable effect at our scale, and class weighting mainly moved errors from the viral class to the bacterial one. A local browser dashboard lets the saved predictions be explored image by image.

## 1. Introduction

Pneumonia is one of the most common reasons children are admitted to hospital, and a chest X-ray is usually part of the work-up. Separating bacterial from viral pneumonia on the image is hard even for radiologists, yet the distinction matters because only bacterial pneumonia is treated with antibiotics.

Deep networks have done well on chest X-ray tasks when trained on tens of thousands of labelled images [1, 2]. Most hospitals cannot label at that scale. Project P06 simulates this situation by allowing only 25% of the official training split to be used, and it asks for a comparison against a fixed scratch-CNN baseline. Our research question was:

> With only 25% of the training labels, how much does an ImageNet-pretrained ResNet-18 improve over a scratch CNN built for the same budget, and which parts of the training recipe are responsible for the difference?

We kept the comparison controlled. Both models train on the same subset file, choose their checkpoint on the same validation split, and are evaluated on the test split once. We report three seeds per model, look closely at where the errors fall, and run ablations to check which components actually help.

## 2. Background

CheXNet [1] showed that a 121-layer DenseNet could detect pneumonia on adult chest X-rays at roughly radiologist level, and Kermany et al. [2] released the pediatric dataset from which our benchmark is derived. Residual networks [3] pretrained on ImageNet [4] are a common starting point when medical labels are scarce, because their early filters (edges, textures, blobs) transfer reasonably well to grayscale radiographs. We use ResNet-18 rather than a larger network because all our training ran on a CPU. Grad-CAM [5] is used only as a sanity check on what the model looks at, and we report calibration because a classifier can rank cases well while still being overconfident [6].

## 3. Data

We use the `pneumonia` task (label `disease class`) from the MedIMeta benchmark [7] with its official train, validation and test splits, unchanged. Table 1 gives the class counts. BACTERIA is the largest class in every split, which is why we report macro-averaged metrics and not only accuracy.

Table 1. Class counts per split. The bold row is the subset all models were trained on.

| Split | NORMAL | BACTERIA | VIRUS | Total |
|---|---:|---:|---:|---:|
| Train (full) | 1,161 | 2,107 | 1,147 | 4,415 |
| **Train, 25% subset** | **290** | **526** | **287** | **1,103** |
| Validation | 188 | 431 | 198 | 817 |
| Test | 234 | 242 | 148 | 624 |

The 25% subset was drawn once by stratified sampling with seed 42 and saved as `data/splits/train25_seed42.json`. Its class proportions are within 0.0004 of the full training split. Every run in this report, including the ablations, reads this same file, and it was never regenerated.

The images are grayscale TIFFs. We resize them to 224 × 224 pixels and copy the single channel three times so that the ImageNet weights can be used. The baseline is normalised with mean and standard deviation 0.5, the pretrained model with the ImageNet statistics. For the proposed model we added mild augmentation: rotation up to 10°, translation up to 5%, scaling between 0.95 and 1.05, and small brightness and contrast changes. We deliberately left out horizontal flips, since a flipped chest X-ray puts the heart on the wrong side and is not a realistic image.

## 4. Method

### 4.1 Baseline

The baseline follows the reference model suggested in the project brief. It has three convolutional blocks with 32, 64 and 128 filters, each made of a 3 × 3 convolution, ReLU and 2 × 2 max pooling, followed by global average pooling and a linear layer with three outputs (93,635 parameters in total). It is trained for 20 epochs with Adam at learning rate 10⁻³ and batch size 16, using plain cross-entropy, no augmentation and no class weighting. We did not tune it, because the point of the baseline is to show what the proposed recipe adds.

### 4.2 Proposed model

The proposed model is a ResNet-18 initialised with ImageNet weights, with dropout 0.2 before the final layer (11.18 million parameters). Our worry with only 1,103 images was that large gradients from a randomly initialised head would damage the pretrained filters early in training, so we unfreeze the network in three stages:

1. Head only, 3 epochs: only the final linear layer trains (1,539 parameters), learning rate 10⁻³.
2. Layer 4 and head, 4 epochs: learning rate 10⁻⁴, weight decay 10⁻⁴.
3. Whole network, 5 epochs: base learning rate 10⁻⁵ with a cosine schedule, scaled down for earlier layers (0.1 for the stem and layer 1, rising to 1.0 for the head).

The loss is cross-entropy weighted by inverse class frequency in the training subset (NORMAL 1.268, BACTERIA 0.699, VIRUS 1.281) with label smoothing of 0.1. The weights come from the subset only, so nothing from the validation or test sets enters training. Table 2 summarises the two set-ups.

Table 2. Training set-up of the two models.

|  | Baseline | Proposed |
|---|---|---|
| Initialisation | Random | ImageNet-pretrained ResNet-18 |
| Parameters | 93,635 | 11.18 M |
| Epochs | 20 | 12 (3 + 4 + 5, staged) |
| Loss | Cross-entropy | Class-weighted cross-entropy, label smoothing 0.1 |
| Augmentation | None | Rotation, translation, scale, brightness/contrast; no flips |
| Optimiser | Adam, lr 10⁻³, batch 16 | Adam, staged learning rates, batch 16 |

### 4.3 Model selection and evaluation

For every run we keep the epoch with the highest validation macro-F1; no other criterion was used. The training script never loads the test split. A separate evaluation script scores each final model on validation and test once and writes a marker file, and it refuses a second test evaluation unless forced. We set it up this way so that no decision could be tuned on the test set, even by accident.

We report accuracy, balanced accuracy, macro-F1, per-class precision, recall and F1, one-vs-rest AUROC and expected calibration error (ECE), all computed from saved prediction files. Each model was trained with seeds 42, 43 and 44, and results are given as mean ± sample standard deviation. To test whether the improvement is reliable, we ran a paired bootstrap over the 624 test images with 2,000 resamples per seed.

## 5. Results

### 5.1 Overall performance

The proposed model is better on every metric (Table 3). Macro-F1 improves by about 25 points, and the spread between seeds drops from 0.096 to 0.008.

Table 3. Test results, mean ± standard deviation over three seeds.

| Model | Accuracy | Balanced acc. | Macro-F1 | Macro-AUROC | ECE |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.652 ± 0.055 | 0.606 ± 0.085 | 0.586 ± 0.096 | 0.883 ± 0.010 | 0.112 ± 0.003 |
| Proposed ResNet-18 | **0.845 ± 0.008** | **0.838 ± 0.007** | **0.835 ± 0.008** | **0.953 ± 0.005** | **0.100 ± 0.002** |

Per seed, the baseline reached test macro-F1 of 0.530, 0.530 and 0.697, and the proposed model 0.827, 0.834 and 0.843. The baseline's large standard deviation comes almost entirely from seed 44, which happened to learn to predict the viral class; the other two seeds hardly predicted it at all. Figure 1 shows the same pattern during training. The proposed model climbs quickly in the first two stages and levels off near 0.80 on validation, while the baseline improves slowly and stays below 0.62.

![Figure 1. Validation macro-F1 per epoch, mean and range over seeds 42 to 44. The proposed model trains for 12 epochs in three stages, the baseline for 20.](../results/figures/val_macro_f1_comparison.png)

*Figure 1. Validation macro-F1 per epoch, mean and range over seeds 42 to 44. The proposed model trains for 12 epochs in three stages, the baseline for 20.*

### 5.2 Per-class results

The gain is concentrated in the viral class (Table 4). The baseline sends most pneumonia cases to BACTERIA, which keeps its bacterial recall high (0.92) but leaves viral recall at 0.30. The proposed model keeps bacterial recall at the same level and raises viral recall to 0.80. VIRUS remains the hardest class for both models.

Table 4. Per-class test recall and F1, mean over three seeds.

| Class | Baseline recall | Proposed recall | Baseline F1 | Proposed F1 |
|---|---:|---:|---:|---:|
| NORMAL | 0.597 | 0.806 | 0.706 | 0.888 |
| BACTERIA | 0.920 | 0.912 | 0.721 | 0.867 |
| VIRUS | 0.302 | **0.795** | 0.329 | **0.750** |

The confusion matrices for seed 42 (Figure 2) make this concrete. The baseline labelled 117 of the 148 viral images as bacterial and never made the opposite mistake. The proposed model cut viral-to-bacterial errors to 28 and labelled 20 bacterial images as viral.

![Figure 2. Test confusion matrices for seed 42: counts (left) and row-normalised (right), baseline on top and proposed below.](../results/figures/confusion_matrices_baseline_vs_proposed.png)

*Figure 2. Test confusion matrices for seed 42: counts (left) and row-normalised (right), baseline on top and proposed below.*

### 5.3 Is the improvement reliable?

Table 5 shows the paired bootstrap. In all 2,000 resamples, for all three seeds, the proposed model had the higher macro-F1. The smallest gain belongs to seed 44, where the baseline happened to do well. The bootstrap resamples test images, not hospitals, so it tells us the result is stable on this test set but says nothing about other populations.

Table 5. Paired bootstrap of the test macro-F1 difference (proposed minus baseline), 2,000 resamples per seed.

| Seed | Mean difference | 95% interval | Resamples favouring proposed |
|---|---:|---:|---:|
| 42 | +0.297 | [0.254, 0.341] | 2,000 / 2,000 |
| 43 | +0.304 | [0.260, 0.347] | 2,000 / 2,000 |
| 44 | +0.146 | [0.106, 0.186] | 2,000 / 2,000 |

### 5.4 Calibration

The proposed model is slightly better calibrated (ECE 0.100 against 0.112), but both are noticeably overconfident, so their output probabilities should not be read as clinical risk. AUROC is well above macro-F1 for both models, meaning they rank cases better than they classify them at the default decision rule. Temperature scaling on the validation set would be a cheap next step that we did not have time to try.

## 6. Ablation study

We ran four ablations to find out which parts of the recipe matter. Each was trained once with seed 42, kept its best-validation checkpoint like the main models, and was compared on the validation set only, never on test. Since every ablation has a single seed, we needed a sense of how much the result moves by chance. Training the full proposed model with seeds 42, 43 and 44 gave validation macro-F1 between 0.795 and 0.805, and VIRUS recall between 0.626 and 0.672. We treat any difference smaller than that as noise.

Two of the runs change more than one thing, which limits what they can show. The run without augmentation also had label smoothing and dropout switched off, and the unweighted run also had dropout switched off. The frozen and full fine-tuning runs are plain transfer-learning set-ups with none of our regularisers. Table 6 lists exactly what differs in each.

Table 6. Ablations on the validation set (seed 42, 817 images). The last row is the seed-to-seed range of the full model.

| Run | What differs from the proposed recipe | Macro-F1 | Bal. acc. | VIRUS recall |
|---|---|---:|---:|---:|
| Scratch CNN (baseline) | Different model, for reference | 0.599 | 0.614 | 0.141 |
| Frozen backbone | Only the head trains; no augmentation, smoothing, weights or dropout | 0.774 | 0.771 | 0.515 |
| Full fine-tuning | All layers from epoch 1, lr 10⁻⁴; no augmentation, smoothing, weights or dropout | 0.811 | 0.815 | 0.647 |
| Staged, no augmentation | No augmentation, no label smoothing, dropout 0 | 0.801 | 0.806 | 0.621 |
| Staged, unweighted loss | Plain cross-entropy, dropout 0 | 0.805 | 0.803 | 0.591 |
| **Proposed** | None | **0.805** | **0.814** | **0.672** |
| Proposed, seeds 42 to 44 | Seed only | 0.795 to 0.805 | 0.804 to 0.814 | 0.626 to 0.672 |

![Figure 3. Validation macro-F1 of each ablation (seed 42). The grey band is the range of the full proposed model over three seeds.](../results/figures/ablation_component_contributions.png)

*Figure 3. Validation macro-F1 of each ablation (seed 42). The grey band is the range of the full proposed model over three seeds.*

Pretraining explains most of the improvement. A linear classifier on frozen ImageNet features already reaches 0.774, which is about 85% of the way from the scratch CNN (0.599) to the full model (0.805). Fine-tuning the backbone adds the remaining three points.

Staged fine-tuning did not give a better model, which surprised us. Plain full fine-tuning scored 0.811, slightly above the staged model. It did overfit badly: training accuracy reached 100% by epoch 9 and validation loss rose from 0.47 to 0.75. But the best validation score came at epoch 3, and that is the checkpoint we keep, so the overfitting never reaches the reported model. In our set-up, staging mainly made training smoother.

Removing augmentation together with label smoothing lowered macro-F1 by only 0.004, inside the noise band. Because that run also dropped dropout, we cannot say anything about any one of these three components on its own.

Class weighting is the one component with a visible effect, and it is not on macro-F1. Without weights macro-F1 was the same (0.805), but VIRUS recall fell from 0.672 to 0.591 and BACTERIA recall rose from 0.803 to 0.870. The drop in viral recall is larger than the seed range, so the weights do help the minority class, but they do it by moving errors to the bacterial class rather than by removing them.

We had also planned ResNet-18 trained from scratch, mixup, focal loss and runs at 10% and 100% of the data, but these did not fit into our CPU time and were not run.

## 7. Error analysis

The proposed model almost never misses pneumonia. For seed 42, only 3 of the 390 pneumonia images in the test set were called normal. Nearly all remaining errors fall into two groups of about equal size: normal images labelled as pneumonia (51, most of them as viral) and swaps between the two pneumonia classes (48). Clinically the first kind is the safer mistake, because it leads to a second look rather than a missed infection. Seeds 43 and 44 show the same pattern.

Figure 4 shows Grad-CAM maps for some correct and incorrect test predictions. For the correct normal cases the maps sit mostly over the upper mediastinum and trachea, not over the lung fields where pneumonia would be visible. For the errors they are worse: they land on the shoulders, on the black padding bands that some images carry above and below the chest, and on areas outside the body. Some test images are letterboxed in this way and some are not, so the model may be partly reacting to how an image was acquired or stored rather than to the lungs.

![Figure 4. Grad-CAM for the proposed model (test, seed 42). Top row: correct predictions. Bottom row: errors.](../results/figures/gradcam_proposed_test.png)

*Figure 4. Grad-CAM for the proposed model (test, seed 42). Top row: correct predictions. Bottom row: errors.*

We read this as a warning, not a finding. Grad-CAM is a rough tool, and eight images are not a study. Still, two fixes follow directly: crop images to the lung region before training, and remove padding bands and burned-in markers such as the "R" side label. We would not claim the model looks at the right anatomy without doing both.

## 8. Working demonstration

To make the results easy to inspect we built a small browser dashboard. It runs on the local machine (`python dashboard/server.py`, or double-click `Start Dashboard.cmd`) and reads the same saved predictions and metric files used in this report, so every number it shows can be traced back to Section 5. It has four views: an overview of one X-ray and its prediction, a searchable library of all 624 test images, a model-performance page and a session history.

![Figure 5. Dashboard overview for test X-ray CXR-0368 (proposed model, seed 42).](figures/dashboard_overview.png)

*Figure 5. Dashboard overview for test X-ray CXR-0368 (proposed model, seed 42).*

Figure 5 shows the overview for test image CXR-0368, a viral pneumonia case. The proposed model gives it a viral probability of 86.9% and is correct, while the baseline calls it bacterial. This is the error pattern from Section 5.2 seen on a single child's X-ray. Below this panel the overview offers one correct and one incorrect example per class, so the failures are as easy to open as the successes.

Figure 6 shows the performance page for the proposed model. The confusion matrix is the seed-42 test matrix from Figure 2, and the per-class table gives the precision, recall and F1 behind Table 4 for that seed. The dashboard works with one seed throughout (macro-F1 0.827), which is why its figures differ slightly from the three-seed means in Table 3.

![Figure 6. Dashboard performance page for the proposed model (test set, seed 42).](figures/dashboard_performance.png)

*Figure 6. Dashboard performance page for the proposed model (test set, seed 42).*

The dashboard can also run a trained checkpoint on an uploaded X-ray, using the same preprocessing as our evaluation. It reports correctness only when the user supplies a reference label, because a confident prediction is not the same as a correct one. Like the rest of the project, its output is for demonstration and is not a clinical diagnosis.

## 9. Discussion

Under a 25% label budget, a pretrained ResNet-18 is clearly the better starting point than a small CNN trained from scratch. It is more accurate, much more stable across seeds, and far better at recognising viral pneumonia. The ablations change how we would describe our own method, though. When we designed it, we expected staging, augmentation and label smoothing to each contribute something. The evidence shows that pretraining does almost all of the work, that a simpler full fine-tuning schedule would have done as well, and that class weighting decides how the remaining viral and bacterial errors are split.

That last point is the one we would discuss with a clinician. Calling a viral pneumonia bacterial and calling a bacterial pneumonia viral lead to different treatment mistakes (unnecessary antibiotics in one case, untreated infection in the other), so the class weights, or a decision threshold, should be chosen with those costs in mind and not only to maximise macro-F1.

A cleaner study would change one component at a time and repeat each ablation over several seeds. With about 20 minutes per run on our machine that was not possible in the time we had, but it would be the first thing to do before claiming that any single regulariser helps.

## 10. Limitations

1. All results come from one pediatric dataset and its official splits. Nothing here shows that the model would work at another hospital or with other X-ray equipment.
2. The official splits are image-level. We could not check whether the same child appears in more than one split, which could make the test results optimistic.
3. Each ablation was run with one seed, and two of them change more than one component, so small differences cannot be attributed to a specific choice.
4. An earlier version of proposed seed 44 (batch size 8, used after the batch-16 run failed with memory errors) was evaluated on the test set before we retrained it at batch size 16. The reported seed-44 result is from the retrained model, but that seed has effectively seen the test set twice. Its score (0.843) is in line with the other two seeds.
5. All training ran on a CPU with batch size 16, which limited how many experiments we could run.
6. Both models are overconfident (ECE about 0.10), so their probabilities are not reliable risk estimates.

## 11. Ethical considerations

We used a public, de-identified research dataset and collected no new patient data. A model like this could cause harm if used without external validation, checks across age, sex and hospital, proper calibration and a clinician making the final decision. The error analysis above also suggests that the model may rely partly on image artefacts. This project is a study of learning from limited labels and should not be used to diagnose patients.

## 12. Conclusion

With only 1,103 labelled images, an ImageNet-pretrained ResNet-18 raised test macro-F1 from 0.586 to 0.835 compared with a scratch CNN, with a consistent advantage over three seeds and in every bootstrap resample. The improvement comes mainly from pretraining, and the biggest practical change is that viral pneumonia is no longer absorbed into the bacterial class. Our more elaborate training recipe did not beat a simpler one, which we consider a useful result in its own right. Before any practical use, the next steps would be lung cropping, multi-seed single-change ablations, calibration and testing on data from a different hospital.

## References

[1] P. Rajpurkar, J. Irvin, K. Zhu et al., "CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning," arXiv:1711.05225, 2017.

[2] D. S. Kermany, M. Goldbaum, W. Cai et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, vol. 172, no. 5, pp. 1122–1131, 2018.

[3] K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," in *Proc. CVPR*, 2016.

[4] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. CVPR*, 2009.

[5] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proc. ICCV*, 2017.

[6] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017.

[7] MedIMeta: A multi-domain multi-task meta-dataset for medical imaging. Python package `medimeta` 0.0.6, pneumonia task; data from Zenodo record 7884735.

External code: PyTorch and torchvision (ResNet-18 and its ImageNet weights), scikit-learn (metrics) and the MedIMeta data loader. No other public implementation was copied.

## Appendix A. Code, checkpoints and reproduction

All code, configuration files, per-epoch logs, saved predictions and figures are in the project repository: https://github.com/SharjeelFarooq2024/Pneumonia_classification. Design decisions and deviations from the plan are logged in `logs/DECISIONS.md`.

The trained checkpoints are about 180 MB in total and are kept out of git. They can be downloaded from Google Drive: https://drive.google.com/drive/folders/1xDM0Bq1OovDwM0-DR35BRcGbasEtsVca?usp=sharing. Place the `.pt` files in `checkpoints/` (for example `proposed_seed42.pt`). The command-line demo (`scripts/demo.py`), notebook 06 and the dashboard's saved results work without them, because they read the saved test predictions; only live analysis of uploaded images needs a checkpoint.

The main commands are:

```powershell
python -m src.train --config configs/baseline.yaml --seed 42
python -m src.train --config configs/proposed.yaml --seed 42
python -m src.evaluate --checkpoint checkpoints/proposed_seed42.pt --splits val test
python scripts/run_experiments.py ablations --seeds 42
python scripts/generate_ablation_study.py
python dashboard/server.py        (from the repository root)
```

Environment: Python 3.10.11, PyTorch 2.13.0 (CPU), torchvision 0.28.0, `medimeta` 0.0.6.

Figure 7 shows the dashboard's X-ray library, where the test images can be searched by ID, filtered by reference class and by whether the active model was correct, and exported as CSV.

![Figure 7. Dashboard X-ray library: search, class and result filters, CSV export, and each test image with its prediction confidence and outcome.](figures/dashboard_library.png)

*Figure 7. Dashboard X-ray library: search, class and result filters, CSV export, and each test image with its prediction confidence and outcome.*

## Appendix B. Contribution statement

Table 7. Main responsibilities of each group member.

| Member | Main responsibilities |
|---|---|
| Muhammad Sharjeel Farooq | Data pipeline and MedIMeta access, the 25% stratified subset, baseline CNN, environment logging, browser dashboard |
| Affan Ahmad | Proposed ResNet-18 and staged fine-tuning, class weighting, augmentation, ablation runs, repository maintenance |
| Mohammad Asef | Evaluation protocol, bootstrap comparison, viral and bacterial error analysis, Grad-CAM, demonstration, report |

All three of us took part in the error analysis, wrote and checked the report, and can explain every part of the pipeline.

## Appendix C. Use of AI tools

We used AI assistants (Gemini CLI, Google Antigravity and Claude) to scaffold parts of the code and the unit tests, to debug Windows path and DataLoader memory problems, and to help draft and edit this report. Claude was also used to review the repository against the project brief. That review found that an early version of our ablation table contained numbers that had not come from training runs. We removed them, trained the ablations reported in Section 6, and corrected how they are interpreted.

The research question, the 25% design, the choice of models and training recipe, and the test protocol were our own decisions. Every number in this report was produced by the project code from saved prediction files, and we checked them against those files.
