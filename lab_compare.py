"""Lab evaluation: three classifiers on the same lung-area HOG features.

Run:  .venv\\Scripts\\python.exe lab_compare.py
Writes tables and plots to results/lab/. The saved app model is not changed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)

import lungs
from features import extract_image_features
from preprocessing import build_model_pipeline
from train_models import build_folds, classifiers

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "lab"
NAMES = ["Logistic Regression", "SVM", "Random Forest"]


def hog_of_lungs(path):
    with Image.open(ROOT / path) as image:
        return extract_image_features(lungs.lung_only(image, fade=False)[0])


def score(model, X):
    """A ranking score for the ROC curve."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(ROOT / "results" / "dataset_manifest.csv", keep_default_na=False, dtype={"patient_id": str})
    split = {name: table[table["split"] == name] for name in ("train", "test")}
    X = {name: np.stack([hog_of_lungs(p) for p in rows["image_path"]]) for name, rows in split.items()}
    y = {name: rows["label"].to_numpy(int) for name, rows in split.items()}
    folds = build_folds(y["train"], split["train"]["patient_id"].to_numpy(str))[0]
    definitions = classifiers()

    results, fig_cm, fig_roc = [], plt.figure(figsize=(11, 3.6)), plt.figure(figsize=(6.4, 5))
    roc_axis = fig_roc.add_subplot()
    for number, name in enumerate(NAMES, 1):
        cv = []
        for fit, check in folds:
            model = build_model_pipeline(definitions[name]).fit(X["train"][fit], y["train"][fit])
            cv.append(f1_score(y["train"][check], model.predict(X["train"][check])))
        model = build_model_pipeline(definitions[name]).fit(X["train"], y["train"])
        predicted, scores = model.predict(X["test"]), score(model, X["test"])
        tn, fp, fn, tp = confusion_matrix(y["test"], predicted).ravel()
        auc = roc_auc_score(y["test"], scores)
        results.append({"model": name, "cv_f1": np.mean(cv), "accuracy": accuracy_score(y["test"], predicted),
                        "precision": precision_score(y["test"], predicted), "recall": recall_score(y["test"], predicted),
                        "specificity": tn / (tn + fp), "f1": f1_score(y["test"], predicted), "roc_auc": auc,
                        "tp": tp, "fp": fp, "tn": tn, "fn": fn})
        axis = fig_cm.add_subplot(1, 3, number)
        ConfusionMatrixDisplay(np.array([[tn, fp], [fn, tp]]), display_labels=["Normal", "Pneumonia"]).plot(
            ax=axis, cmap="Blues", colorbar=False)
        axis.set_title(name)
        false_rate, true_rate, _ = roc_curve(y["test"], scores)
        roc_axis.plot(false_rate, true_rate, label=f"{name} (AUC {auc:.3f})")

    roc_axis.plot([0, 1], [0, 1], "--", color="grey", label="Guessing")
    roc_axis.set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves, 200 test images")
    roc_axis.legend(loc="lower right")
    fig_cm.tight_layout()
    fig_cm.savefig(OUT / "confusion_matrices.png", dpi=200)
    fig_roc.tight_layout()
    fig_roc.savefig(OUT / "roc_curves.png", dpi=200)
    results = pd.DataFrame(results)
    results.to_csv(OUT / "model_comparison.csv", index=False)
    print(results.round(4).to_string(index=False))


if __name__ == "__main__":
    plt.rcParams["font.family"] = "Times New Roman"
    main()
