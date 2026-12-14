import csv
import json
from pathlib import Path

import mlflow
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
EPOCHS = 5
BATCH = 16
SEED = 42


class Images(Dataset):
    def __init__(self, split, transform):
        self.transform = transform
        with (ROOT / "data" / "splits" / f"{split}.csv").open(
            encoding="utf-8-sig", newline=""
        ) as f:
            self.rows = list(csv.DictReader(f))
        for row in self.rows:
            if row["set"] != "development" or row["split_60_20_20"] != split:
                raise ValueError(f"Beklenmeyen bölüm: {row['resolved_path']}")
            if not row["md5"].strip():
                raise ValueError(f"Eksik MD5: {row['resolved_path']}")
        if {r["label"] for r in self.rows} != set(LABELS):
            raise ValueError(f"{split}: real ve ai etiketlerini kontrol et.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(ROOT / row["resolved_path"]) as im:
            x = self.transform(im.convert("RGB"))
        return x, LABELS[row["label"]]


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    truth, scores = [], []
    for x, y in loader:
        p_ai = model(x.to(device)).softmax(dim=1)[:, 1]
        scores.extend(p_ai.cpu().tolist())
        truth.extend(y.tolist())
    pred = [int(p >= 0.50) for p in scores]
    metrics = {
        "accuracy": float(accuracy_score(truth, pred)),
        "precision_ai": float(precision_score(truth, pred, zero_division=0)),
        "recall_ai": float(recall_score(truth, pred, zero_division=0)),
        "f1_ai": float(f1_score(truth, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(truth, scores)),
    }
    matrix = confusion_matrix(truth, pred, labels=[0, 1]).tolist()
    return metrics, matrix, scores


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = ResNet18_Weights.DEFAULT
    train = Images("train", weights.transforms())
    val = Images("val", weights.transforms())
    train_hashes = {r["md5"].strip().lower() for r in train.rows}
    if any(r["md5"].strip().lower() in train_hashes for r in val.rows):
        raise ValueError("Train ve val arasında aynı MD5 var; eğitim durduruldu.")

    print(f"Cihaz: {device} | Eğitim: {len(train)} | Doğrulama: {len(val)}", flush=True)
    train_dl = DataLoader(train, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val, batch_size=BATCH, shuffle=False)

    model = resnet18(weights=weights)
    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 0.0001},
            {"params": model.fc.parameters(), "lr": 0.001},
        ]
    )
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_experiment("yagmursu/resnet18")
    with mlflow.start_run(run_name="resnet18-layer4-finetune") as run:
        out = ROOT / "artifacts" / "resnet18" / run.info.run_id
        out.mkdir(parents=True, exist_ok=True)
        mlflow.log_params(
            {
                "weights": weights.name,
                "trainable": "layer4+fc",
                "epochs": EPOCHS,
                "batch_size": BATCH,
                "seed": SEED,
                "lr_layer4": 0.0001,
                "lr_fc": 0.001,
                "threshold": 0.50,
                "train_count": len(train),
                "val_count": len(val),
                "selection": "highest_val_roc_auc",
                "device": str(device),
            }
        )
        best_auc = -1.0
        for epoch in range(1, EPOCHS + 1):
            # Donmuş katmanların BatchNorm istatistikleri de sabit kalsın.
            model.eval()
            model.layer4.train()
            model.fc.train()
            for x, y in train_dl:
                optimizer.zero_grad()
                loss = loss_fn(model(x.to(device)), y.to(device))
                loss.backward()
                optimizer.step()

            metrics, matrix, scores = validate(model, val_dl, device)
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()}, step=epoch)
            print(
                f"Tur {epoch}/{EPOCHS} | ROC-AUC: {metrics['roc_auc']:.4f}"
                f" | AI recall: {metrics['recall_ai']:.4f}",
                flush=True,
            )

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best = {
                    "epoch": epoch,
                    "threshold": 0.50,
                    **metrics,
                    "label_order": ["real", "ai"],
                    "matrix": matrix,
                }
                torch.save(model.state_dict(), out / "best_resnet18.pt")
                with (out / "val_scores.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["file", "label", "p_ai"])
                    for row, score in zip(val.rows, scores):
                        writer.writerow([row["file"], row["label"], score])

        report = json.dumps(best, indent=2)
        (out / "best_val.json").write_text(report, encoding="utf-8")
        mlflow.log_artifact(str(out / "best_val.json"))
        mlflow.log_artifact(str(out / "val_scores.csv"))
        print("\nEn iyi doğrulama sonucu:\n" + report)
        print(f"\nModel ve sonuçların konumu: {out}")


if __name__ == "__main__":
    main()
