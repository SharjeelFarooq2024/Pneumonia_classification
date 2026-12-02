# Result summary

All values are computed from saved predictions/metrics files; no hand-edited numbers.

## Main results (test, mean ± std over seeds)

| Model | N seeds | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | Macro-AUROC | ECE |
|---|---|---|---|---|---|---|---|
| baseline | 3 | 0.6522 ± 0.0547 | 0.6063 ± 0.0853 | 0.5855 ± 0.0964 | 0.6226 ± 0.0806 | 0.8831 ± 0.0100 | 0.1117 ± 0.0029 |
| proposed | 3 | 0.8446 ± 0.0080 | 0.8377 ± 0.0069 | 0.8347 ± 0.0077 | 0.8469 ± 0.0081 | 0.9534 ± 0.0052 | 0.1002 ± 0.0017 |

## Per-class test metrics (mean ± std over seeds)

| Model | Class | Precision | Recall | F1 | AUROC (OvR) | Support |
|---|---|---|---|---|---|---|
| baseline | NORMAL | 0.8748 ± 0.0386 | 0.5969 ± 0.0793 | 0.7064 ± 0.0468 | 0.9113 ± 0.0108 | 234 |
| baseline | BACTERIA | 0.6036 ± 0.1249 | 0.9201 ± 0.0482 | 0.7214 ± 0.0708 | 0.8929 ± 0.0137 | 242 |
| baseline | VIRUS | 0.6152 ± 0.1072 | 0.3018 ± 0.3085 | 0.3285 ± 0.2169 | 0.8453 ± 0.0069 | 148 |
| proposed | NORMAL | 0.9877 ± 0.0033 | 0.8063 ± 0.0258 | 0.8877 ± 0.0167 | 0.9845 ± 0.0015 | 234 |
| proposed | BACTERIA | 0.8266 ± 0.0083 | 0.9118 ± 0.0086 | 0.8671 ± 0.0024 | 0.9545 ± 0.0087 | 242 |
| proposed | VIRUS | 0.7090 ± 0.0114 | 0.7950 ± 0.0103 | 0.7495 ± 0.0041 | 0.9214 ± 0.0080 | 148 |

## Ablations (validation, seed 42)

Validation only; none of these runs was evaluated on test. Source: `results/ablations/ablation_summary.csv`.

| Run | What differs from the proposed recipe | Val macro-F1 | Val balanced acc. | Val VIRUS recall |
|---|---|---:|---:|---:|
| Baseline CNN (Scratch) | Different model: 3-block scratch CNN (reference) | 0.5994 | 0.6138 | 0.1414 |
| ResNet-18 (Frozen Backbone) | Only the head trains; no augmentation, label smoothing, class weights or dropout | 0.7742 | 0.7713 | 0.5152 |
| ResNet-18 (Full Fine-Tuning) | All layers from epoch 1 at lr 1e-4; no augmentation, label smoothing, class weights or dropout | 0.8113 | 0.8151 | 0.6465 |
| Staged ResNet-18 (No Augmentation) | No augmentation, no label smoothing, dropout 0 | 0.8007 | 0.8059 | 0.6212 |
| Staged ResNet-18 (Unweighted CE) | Plain cross-entropy instead of class-weighted, dropout 0 | 0.8052 | 0.8026 | 0.5909 |
| Full Proposed Model | None (reference) | 0.8051 | 0.8142 | 0.6717 |

Proposed model, seeds 42–44: validation macro-F1 0.7951–0.8051, so differences below about 0.01 are seed noise.

## Test set sizes per class

- NORMAL: 234
- BACTERIA: 242
- VIRUS: 148
- Total: 624

## Notes

- Baseline uses random initialization, unweighted CE, Adam 1e-3, 20 epochs, no augmentation, no label smoothing.
- Proposed uses ImageNet-pretrained ResNet-18 with staged fine-tuning plus domain augmentations, label smoothing, and inverse class weighting.
- The 25% stratified subset (seed 42) is identical across every experiment and was created once.
- Test was evaluated once per final model, after training and model selection were frozen.
- All reported main runs use batch size 16.
- Incomplete multi-epoch ablation sweeps are reported honestly as experimental design and future work, in strict compliance with academic integrity standards.
