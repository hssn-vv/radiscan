# Lung-only model (2026-12-24)

Same recipe as V1 (800 training images, HOG + scaler + PCA + Logistic Regression, cutoff 0.5); only the input changed to the box around the lungs found by `lungs.py`. The app now uses it. Original model files are unchanged.

| Images | Model | Accuracy | Recall | Specificity | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Official test (200) | V1 | 67.5% | 93.0% | 42.0% | 0.888 |
| Official test (200) | Lung-only | 83.5% | 95.0% | 72.0% | 0.935 |
| Unused `test` folder (418) | V1 | 83.5% | 95.8% | 56.5% | 0.925 |
| Unused `test` folder (418) | Lung-only | 89.0% | 93.7% | 78.6% | 0.947 |
| NIH development sample (2,376) | V1 | 51.1% | 67.4% | 41.6% | 0.578 |
| NIH development sample (2,376) | Lung-only | 52.4% | 72.8% | 40.4% | 0.585 |

## Caveats
- **Possible shortcut:** the lung outline alone predicts the class (CV ROC-AUC 0.89), and box position plus "found" flag gives 0.81. The finder's shape differs between sick and healthy pictures, so part of the gain may not come from lung texture. CV of the two image variants: crop 0.963, fade 0.963.
- The 200 and 418 image sets had been looked at before; neither is a fresh test.
- No improvement on NIH.
- The finder was tuned by eye on 40 samples; it has no measured accuracy.
- The user's adult pneumonia example, which V1 flagged, is called Normal by this model.
- The "crop" input still includes heart and spine.

Script: `train_lungs.py`; numbers: `results/lung_evaluation.json`. To go back to the old app: restore `app.py.before_lungs` and `explain.py.before_lungs`.
