import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parent
LABELS = {"real": 0, "ai": 1}
BATCH = 16

MODEL_DIR = ROOT / "artifacts" / "resnet18" / "73744160b09c48acae6a09e75b3d66e9"
WEIGHTS_PATH = MODEL_DIR / "best_resnet18.pt"
TEST_CSV = ROOT / "data" / "splits" / "test.csv"
LOCKED_THRESHOLD = 0.4947


class TestImages(Dataset):
    def __init__(self, csv_path: Path, transform):
        self.transform = transform
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            self.rows = list(csv.DictReader(f))
        if not self.rows:
            raise ValueError(f"Test CSV bos: {csv_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img_path = ROOT / row["resolved_path"]
        with Image.open(img_path) as im:
            x = self.transform(im.convert("RGB"))
        label_str = row["label"].strip().lower()
        if label_str not in LABELS:
            raise ValueError(f"Bilinmeyen etiket: {row['label']}")
        return x, LABELS[label_str], row["file"]


def build_model(device: torch.device, weights: ResNet18_Weights) -> nn.Module:
    model = resnet18(weights=weights)
    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    state_dict = torch.load(WEIGHTS_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def main():
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Model agirlik dosyasi bulunamadi: {WEIGHTS_PATH}")
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Test CSV bulunamadi: {TEST_CSV}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.DEFAULT
    dataset = TestImages(TEST_CSV, weights.transforms())
    loader = DataLoader(dataset, batch_size=BATCH, shuffle=False)

    model = build_model(device, weights)

    truth, scores, files = [], [], []
    for x, y, batch_files in loader:
        logits = model(x.to(device))
        p_ai = logits.softmax(dim=1)[:, 1]
        scores.extend(p_ai.cpu().tolist())
        truth.extend(y.tolist())
        files.extend(batch_files)

    y_true = np.array(truth, dtype=int)
    y_prob = np.array(scores, dtype=float)
    y_pred = (y_prob >= LOCKED_THRESHOLD).astype(int)

    out_csv = MODEL_DIR / "test_scores.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "p_ai", "pred_ai"])
        for fname, t_val, p_val, pr_val in zip(files, y_true, y_prob, y_pred):
            lbl_name = "ai" if t_val == 1 else "real"
            writer.writerow([fname, lbl_name, f"{p_val:.6f}", int(pr_val)])

    auc = float(roc_auc_score(y_true, y_prob))
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("=== RESNET18 TEST SETI DEGERLENDIRMESI ===")
    print(f"Cihaz             : {device}")
    print(f"Test Ornek Sayisi : {len(y_true)} (AI: {tp + fn}, Gercek: {tn + fp})")
    print(f"Kilitlenen Esik   : {LOCKED_THRESHOLD:.4f}")
    print(f"ROC-AUC           : {auc:.4f}")
    print(f"Accuracy          : {acc * 100:.2f}% ({acc:.4f})")
    print(f"Precision (AI)    : {prec * 100:.2f}% ({prec:.4f})")
    print(f"Recall (AI)       : {rec * 100:.2f}% ({rec:.4f})")
    print(f"F1-Score (AI)     : {f1:.4f}")
    print("-" * 45)
    print("KARMASIKLIK MATRISI [Satir: Gercek (0:real, 1:ai), Sutun: Tahmin]:")
    print(cm)
    print(f"  Dogru AI (TP)     : {tp} / {tp + fn}  (Kacan AI [FN]: {fn})")
    print(f"  Dogru Gercek (TN) : {tn} / {tn + fp}  (Yanlis Alarm [FP]: {fp})")
    print("-" * 45)
    print(f"Tahmin dosyasina kaydedildi: {out_csv}")

    errors = [
        (fname, t_val, pr_val, p_val)
        for fname, t_val, pr_val, p_val in zip(files, y_true, y_pred, y_prob)
        if t_val != pr_val
    ]
    print(f"\nHatali Tahmin Edilen Gorseller ({len(errors)} adet):")
    for fname, t_val, pr_val, p_val in errors:
        g_str = "AI" if t_val == 1 else "REAL"
        t_str = "AI" if pr_val == 1 else "REAL"
        print(f"  - {fname} | Gercek: {g_str} -> Tahmin: {t_str} (p_ai={p_val:.4f})")

    summary_json = {
        "model": "resnet18",
        "run_id": "73744160b09c48acae6a09e75b3d66e9",
        "split": "test.csv",
        "threshold": LOCKED_THRESHOLD,
        "roc_auc": auc,
        "accuracy": acc,
        "precision_ai": prec,
        "recall_ai": rec,
        "f1_ai": f1,
        "confusion_matrix": cm.tolist(),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }
    out_json = MODEL_DIR / "test_metrics.json"
    out_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"Metrik ozeti kaydedildi: {out_json}")


if __name__ == "__main__":
    main()
