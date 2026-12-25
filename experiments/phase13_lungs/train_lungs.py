"""Retrain the original V1 recipe on lung-only pictures. The original model is not touched.

Only the input changes: same 800 training images, folds, scaler + PCA + Logistic
Regression and 0.5 cutoff.

Rules fixed before any score was seen:
  * Variant "crop" (box around the lungs) is used unless "fade" (also greying out
    non-lung pixels) beats its cross-validation ROC-AUC by more than 0.005 AND the
    mask outline alone predicts the class with ROC-AUC below 0.75.
  * The app switches to the new model only if its balanced accuracy on the unused
    `test`-folder images is no more than 0.02 below the original's. Otherwise ask.
The official NIH test images are not used.
"""
import csv
import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
import lungs  # noqa: E402
from features import extract_image_features, feature_settings  # noqa: E402
from predict import predict_xray  # noqa: E402
from preprocessing import build_model_pipeline  # noqa: E402
from train_models import build_folds, classifiers, load_training  # noqa: E402

WORK = Path(r'C:\Users\hassa\RadiScan_Work')
OUT = WORK / 'phase13_lungs'
AUDIT = WORK / 'RadiScan_Audit_20261222_212148'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def features(paths, name):
    """HOG of both variants, plus the finder's mask, box and success flag."""
    X = {'crop': [], 'fade': []}
    masks, boxes, found = [], [], []
    for i, path in enumerate(paths, 1):
        with Image.open(path) as image:
            image.load()
            located = lungs.find_lungs(image)
            for variant in X:
                picture, box, ok = lungs.lung_only(image, fade=variant == 'fade', found_mask=located)
                X[variant].append(extract_image_features(picture))
        masks.append(located[0][::8, ::8].ravel())
        boxes.append(box)
        found.append(ok)
        if i % 500 == 0:
            print(f'{name}: {i}', flush=True)
    return {k: np.stack(v) for k, v in X.items()}, np.array(masks, float), np.array(boxes), np.array(found)


def cv_auc(make, X, y, folds):
    out = []
    for fit, validation in folds:
        model = make().fit(X[fit], y[fit])
        out.append(roc_auc_score(y[validation], model.predict_proba(X[validation])[:, 1]))
    return float(np.mean(out))


def measure(y, score):
    predicted = score > 0.5
    tp, fn = int((predicted & (y == 1)).sum()), int((~predicted & (y == 1)).sum())
    fp, tn = int((predicted & (y == 0)).sum()), int((~predicted & (y == 0)).sum())
    return {'images': len(y), 'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn, 'recall': tp / (tp + fn),
            'specificity': tn / (tn + fp), 'accuracy': (tp + tn) / len(y),
            'balanced_accuracy': (tp / (tp + fn) + tn / (tn + fp)) / 2, 'roc_auc': float(roc_auc_score(y, score))}


def main():
    OUT.mkdir(exist_ok=True)
    data = load_training()
    y = data['y']
    folds, _, _ = build_folds(y, data['patient_ids'])
    X, masks, boxes, found = features([PROJECT / p for p in data['image_paths']], 'train')
    pipeline = lambda: build_model_pipeline(classifiers()['Logistic Regression'])
    simple = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    cv = {v: cv_auc(pipeline, X[v], y, folds) for v in X}
    leak = {'mask_outline_only': cv_auc(simple, masks, y, folds),
            'box_and_found_only': cv_auc(simple, np.c_[boxes, found], y, folds)}
    not_found = {'normal': int((~found[y == 0]).sum()), 'pneumonia': int((~found[y == 1]).sum())}
    chosen = 'fade' if cv['fade'] - cv['crop'] > 0.005 and leak['mask_outline_only'] < 0.75 else 'crop'
    print(json.dumps({'cv_roc_auc': cv, 'leakage_auc': leak, 'not_found_of_400': not_found, 'chosen': chosen},
                     indent=2), flush=True)

    model = pipeline().fit(X[chosen], y)
    model_path = PROJECT / 'models/lung_model.pkl'
    joblib.dump(model, model_path, compress=3)
    (PROJECT / 'models/lung_model.json').write_text(json.dumps(
        {'variant': chosen, 'threshold': 0.5, 'training_samples': len(y), 'cv_roc_auc': cv,
         'leakage_auc': leak, 'not_found_of_400': not_found,
         'hog_settings': json.loads(json.dumps(feature_settings()))}, indent=2), encoding='utf-8')

    manifest = read(PROJECT / 'results/dataset_manifest.csv')
    unused = read(WORK / 'phase12_unused/scores.csv')
    nih_dev = read(WORK / 'phase11_merged/dev_rows.csv')
    labels = {r['image_path']: r for r in read(AUDIT / 'experiments/phase10b/finalized_eligible_manifest.csv')}
    assert all(labels[r['image_path']]['split'] == 'train_val' for r in nih_dev)
    column = next(c for c in ('label', 'target', 'class_name') if c in labels[nih_dev[0]['image_path']])
    is_positive = lambda r: int('pneumonia' in str(labels[r['image_path']][column]).lower()
                                or str(labels[r['image_path']][column]) == '1')
    positives = [r for r in nih_dev if is_positive(r)]
    negatives = random.Random(42).sample([r for r in nih_dev if not is_positive(r)], 1500)
    sets = {
        'official_200_test': [(PROJECT / r['image_path'], int(r['label'])) for r in manifest if r['split'] == 'test'],
        'unused_test_folder': [(PROJECT / r['image_path'], int(r['label'])) for r in unused if r['split'] == 'test'],
        'nih_development_sample': [(AUDIT / r['image_path'], is_positive(r)) for r in positives + negatives],
    }
    results = {}
    for name, items in sets.items():
        paths, truth = [p for p, _ in items], np.array([label for _, label in items])
        Xs, _, _, ok = features(paths, name)
        new = model.predict_proba(Xs[chosen])[:, 1]
        old = []
        for path in paths:
            with Image.open(path) as image:
                old.append(predict_xray(image)['pneumonia_probability'])
        results[name] = {'original': measure(truth, np.array(old)), 'lungs': measure(truth, new),
                         'lungs_not_found': int((~ok).sum())}
        print(name, json.dumps(results[name]), flush=True)
    gap = (results['unused_test_folder']['lungs']['balanced_accuracy']
           - results['unused_test_folder']['original']['balanced_accuracy'])
    summary = {'chosen': chosen, 'cv_roc_auc': cv, 'leakage_auc': leak, 'not_found_of_400': not_found,
               'sets': results, 'balanced_accuracy_gap_unused_test': gap, 'switch_app': bool(gap >= -0.02)}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f"gap {gap:+.4f}; switch app: {summary['switch_app']}", flush=True)


if __name__ == '__main__':
    main()
