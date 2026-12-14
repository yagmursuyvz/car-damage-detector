import csv
import json
from pathlib import Path

import mlflow
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
LABEL = {"real": 0, "ai": 1}


def load_split(name):
    manifest = ROOT / "data" / "splits" / f"{name}.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    features, labels, hashes = [], [], set()
    for row in rows:
        path = ROOT / row["resolved_path"]
        if row["split_60_20_20"] != name or row["set"] != "development":
            raise ValueError(f"Beklenmeyen bölüm: {path}")
        if not row["md5"].strip():
            raise ValueError(f"CSV'de MD5 eksik: {path}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            hist = np.asarray(rgb.histogram(), dtype=float).reshape(3, 16, 16)
            # Kanal başına 256 tonu 16 gruba topla, piksel sayısına böl.
            features.append((hist.sum(axis=2) / (rgb.width * rgb.height)).ravel())
        labels.append(LABEL[row["label"]])
        hashes.add(row["md5"].strip().lower())

    if set(labels) != {0, 1}:
        raise ValueError(f"{name}.csv içinde hem real hem ai örneği gerekli.")
    print(f"{name}: real={labels.count(0)}, ai={labels.count(1)}")
    return np.asarray(features), np.asarray(labels), hashes


def main():
    x_train, y_train, train_hashes = load_split("train")
    x_val, y_val, val_hashes = load_split("val")
    if train_hashes & val_hashes:
        raise ValueError("Train ve val listelerinde aynı MD5 var. Eğitim durduruldu.")

    mlflow.set_experiment("yagmursu/baseline")
    with mlflow.start_run(run_name="rgb-histogram-logreg"):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(x_train, y_train)
        score = model.predict_proba(x_val)[:, 1]
        pred = (score >= 0.50).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_val, pred),
            "precision_ai": precision_score(y_val, pred, zero_division=0),
            "recall_ai": recall_score(y_val, pred, zero_division=0),
            "f1_ai": f1_score(y_val, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, score),
        }
        matrix = confusion_matrix(y_val, pred, labels=[0, 1]).tolist()
        mlflow.log_params(
            {
                "threshold": 0.50,
                "bins_per_channel": 16,
                "train_count": len(y_train),
                "val_count": len(y_val),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"label_order": ["real", "ai"], "matrix": matrix}, "confusion_matrix.json")
        print("\nDoğrulama sonuçları (val):")
        print(json.dumps(metrics, indent=2))
        print("Karışıklık matrisi (satır=gerçek, sütun=tahmin; sıra=real, ai):")
        print(matrix)


if __name__ == "__main__":
    main()
