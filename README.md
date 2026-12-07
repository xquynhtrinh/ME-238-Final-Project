# Visual Inspection of Cast Components with YOLO11

ME 238 Final Project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xquynhtrinh/ME-238-Final-Project/blob/main/Visual_Inspection_of_Cast_Components.ipynb)

This project trains a YOLO11n object detector to find surface flaws (crack, pit, scratch, stain) and whole-part conditions (polished, unpolished, casting with burr) on cast components. It then turns the detections into an accept/reject decision for each part. Two models are compared:

- **Baseline:** default Ultralytics augmentation
- **Factory-augmented:** stronger brightness/exposure variation, ±15° rotation and vertical flips, meant to simulate factory lighting and part orientation

The decision threshold is chosen on the validation set to minimize expected inspection cost. Rejecting a good part costs $15, and shipping a defective one costs $250. The model is then evaluated on the held-out test set.

## Key results (test set)

| Metric | Baseline | Augmented |
|---|---|---|
| mAP50, all classes | 0.881 | **0.935** |
| mAP50, surface flaws only | 0.800 | **0.894** |
| mAP50-95, surface flaws only | 0.393 | **0.424** |
| Worst-case surface-flaw mAP50 under simulated lighting | 0.748 | **0.802** |

Part-level decision at threshold 0.04 (chosen on validation), 255 test parts:

| Method | Defect escape rate | False alarm rate | Estimated cost |
|---|---|---|---|
| Reject every part (reference) | 0.000 | 1.000 | $675 |
| YOLO11n baseline | 0.000 | 0.267 | $180 |
| YOLO11n augmented | **0.000** | **0.222** | **$150** |

Median end-to-end latency at batch size 1 is **12.7 ms on a Tesla T4 GPU** (about 79 FPS) and 125 ms on the Colab CPU.

Scratch is the hardest class (augmented mAP50 0.72). Stain has only 4 test instances, so its score should be read with caution. The threshold is low because a missed defect costs about 17× more than a false alarm. The cost-sensitivity table shows the same threshold is chosen for FN/FP cost ratios from 5 to 50.

<p align="center">
  <img src="figures/figure_3_per_class_comparison.png" width="48%">
  <img src="figures/figure_9_part_level_confusion_matrix.png" width="40%">
</p>
<p align="center">
  <img src="figures/figure_8_threshold_cost_analysis.png" width="48%">
  <img src="figures/figure_12_lighting_robustness.png" width="48%">
</p>

## Repository layout

```
Visual_Inspection_of_Cast_Components.ipynb   # full pipeline (Colab), saved with outputs
figures/                                     # report figures 1–13 (PNG, 300 dpi)
tables/                                      # result tables (CSV)
```

| Figure | Content |
|---|---|
| 1 | Dataset class distribution |
| 2–3 | Baseline vs augmented, overall and per class |
| 4–5 | Box-level confusion matrices (raw, normalized) |
| 6–7 | Training loss and mAP curves |
| 8 | Threshold vs expected cost (validation) |
| 9 | Part-level confusion matrix (test) |
| 10–11 | False-positive examples and missed surface flaws |
| 12 | Robustness to simulated exposure and contrast changes |
| 13 | Inference latency |
| E1 | Example training images with labeled boxes |
| E2 | Bounding-box size by class |
| E3 | Flaws per defective part, image brightness and contrast |
| E4 | Defect co-occurrence heatmap |

EDA tables: `table_E1_box_geometry.csv` (box size and shape per class), `table_E2_split_summary.csv` (part-level summary per split) and `table_E3_cooccurrence.csv` (co-occurrence percentages). The EDA figures were exported from the notebook's display output, so they are lower resolution than the 300 dpi result figures.

## How to run

1. Open the notebook in Google Colab with the badge above and select a GPU runtime (T4 was used).
2. Add a Colab Secret named `ROBOFLOW_API_KEY` (key icon in the left sidebar) with your Roboflow API key. The notebook downloads version 10 of the `casting` dataset from Roboflow.
3. Run all cells. Training both models takes about an hour on a T4. If a run's `best.pt` already exists in the session, training is skipped.
4. Figures and tables are written to `/content/ME238_report_figures/` and downloaded as a ZIP at the end.

Results were produced with Ultralytics 8.4.220, Python 3.13 and PyTorch 2.14. The install cell pins that Ultralytics version.
