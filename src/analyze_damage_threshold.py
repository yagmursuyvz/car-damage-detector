from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader

DATA_DIR = Path("data/damage_labels")
MODEL_PATH = Path("artifacts/damage_classifier_efficientnet_b0_best.pt")
DEVICE = torch.device("cpu")


def load_model(num_classes: int) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)
    model.to(DEVICE)
    model.eval()
    return model


def evaluate_split(model: nn.Module, split: str, tfm) -> list[dict]:
    ds = datasets.ImageFolder(DATA_DIR / split, transform=tfm)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    rows = []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(DEVICE))
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)
            for c, p, t in zip(confs.tolist(), preds.tolist(), y.tolist()):
                rows.append({"conf": c, "pred": p, "true": t, "correct": p == t})
    return rows


def summarize(rows: list[dict], name: str) -> None:
    print(f"\n=== {name.upper()} SET ({len(rows)} görsel) ===")
    correct_confs = [r["conf"] for r in rows if r["correct"]]
    wrong_confs = [r["conf"] for r in rows if not r["correct"]]
    print(f"Doğru tahmin sayısı: {len(correct_confs)} | Ortalama güven: {sum(correct_confs)/len(correct_confs):.4f} | En düşük: {min(correct_confs):.4f}")
    if wrong_confs:
        print(f"Yanlış tahmin sayısı: {len(wrong_confs)} | Güven puanları: {[round(w, 4) for w in sorted(wrong_confs)]}")
    else:
        print("Yanlış tahmin sayısı: 0")

    print("\nEşik | Karar Verilen | Elle İnceleme (Belirsiz) | Kalanlarda Doğruluk | Kalan Hata")
    print("-" * 82)
    for thr in [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95]:
        accepted = [r for r in rows if r["conf"] >= thr]
        uncertain = len(rows) - len(accepted)
        acc = (sum(1 for r in accepted if r["correct"]) / len(accepted)) if accepted else 0.0
        errs = sum(1 for r in accepted if not r["correct"])
        print(f"{thr:0.2f} | {len(accepted):>13} | {uncertain:>24} | {acc:>19.4f} | {errs:>10}")


def main() -> None:
    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_ds = datasets.ImageFolder(DATA_DIR / "val")
    model = load_model(len(val_ds.classes))

    val_rows = evaluate_split(model, "val", tfm)
    test_rows = evaluate_split(model, "test", tfm)

    summarize(val_rows, "val")
    summarize(test_rows, "test")

    out = {"model": str(MODEL_PATH), "classes": val_ds.classes, "val": val_rows, "test": test_rows}
    out_path = Path("artifacts/damage_classifier_threshold_analysis.json")
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRapor kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
