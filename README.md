# WQF7009 · Assignment 3

**WANG TAOWEN** · Pneumonia classification and explanation of chest X-ray predictions

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wang03-git/WQF7009/blob/main/WANG_TAOWEN_Assignment3.ipynb)

The submission is [WANG_TAOWEN_Assignment3.ipynb](WANG_TAOWEN_Assignment3.ipynb). The separate [course template](Assignment_3_template.ipynb) is retained for reference. The submission contains its own PyTorch implementation and runs independently.

## Reproduce the experiment

1. Open the submission in Google Colab. Select **Runtime → Change runtime type → GPU**.
2. Choose **Runtime → Run all**. KaggleHub retrieves [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Torchvision retrieves three ImageNet weight sets. For an extracted local copy, set `LOCAL_ROOT` in the setup cell to the directory containing train, val and test.
3. Save the executed notebook with outputs. Download the timestamped ZIP from the last cell or Colab's Files pane before the runtime disconnects. Keep the dataset, archives and checkpoints outside Git.

## Study design

The original test folder is reserved for evaluation. The notebook checks image hashes and filename groups before splitting development data. It reports every exclusion. Filename groups are imperfect patient identifiers. A local archive contained 5,856 readable images in a single tree, eight fewer than the brief's 5,864. The run-specific audit determines actual counts.

VGG16, ResNet18 and DenseNet121 each use a frozen ImageNet backbone and a separately trained classifier. The highest validation pneumonia F1 at a fixed 0.50 threshold selects one checkpoint. The test table reports all three models. Grad-CAM and RISE explain the same predicted classes on the same images from the selected model.

| Task | Evidence in the run archive |
| --- | --- |
| 1 · Preparation | `audit.csv`, `manifest.csv`, `split_counts.csv`, `fig1_training_examples.png` |
| 2 · Comparison | `validation_selection.csv`, `test_metrics.csv`, `test_predictions.csv`, learning curves and confusion matrices |
| 3–4 · Grad-CAM | `cases.csv`, `fig3_gradcam.png`, `gradcam_checks.csv`, `task4.md` |
| 5–6 · RISE and trust | `fig4_rise.png`, `xai_comparison.csv`, `raw_maps.npz`, `task6.md` |
| Reproducibility | `environment.json`, `settings.json`, `history.csv`, three classifier checkpoints |

Heatmaps describe model behaviour. No expert lesion annotations are available for validating the highlighted areas in this experiment. The model is for coursework only.
