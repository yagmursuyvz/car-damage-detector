import argparse
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import optuna
import pandas as pd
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
from torchvision import models, transforms


class SplitImageDataset(Dataset):
    """data/splits/*.csv varsa oradan, yoksa data/{real,ai}/{split} klasorlerinden okur."""

    def __init__(self, split: str, transform: transforms.Compose) -> None:
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []

        csv_path = Path("data/splits") / f"{split}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            path_col = next(
                (c for c in ["path", "filepath", "image_path", "file"] if c in df.columns), None
            )
            label_col = next(
                (c for c in ["label", "target", "class", "is_ai"] if c in df.columns), None
            )
            if path_col and label_col:
                for _, row in df.iterrows():
                    p = Path(str(row[path_col]))
                    if not p.exists():
                        p = Path("data") / str(row[path_col])
                    raw_lbl = str(row[label_col]).strip().lower()
                    lbl = 1 if raw_lbl in {"1", "ai", "fake", "synthetic", "true"} else 0
                    if p.exists():
                        self.samples.append((p, lbl))

        if not self.samples:
            for cls_name, lbl in [("real", 0), ("ai", 1)]:
                folder = Path("data") / cls_name / split
                if folder.exists():
                    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                        for p in sorted(folder.rglob(ext)):
                            self.samples.append((p, lbl))

        if not self.samples:
            raise FileNotFoundError(
                f"'{split}' icin gorsel bulunamadi (data/splits/{split}.csv veya data/{{real,ai}}/{split})."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as raw_img:
            rgb_img = raw_img.convert("RGB")
            tensor = self.transform(rgb_img)
        return tensor, label


def get_transforms(train: bool) -> transforms.Compose:
    steps = [transforms.Resize((224, 224))]
    if train:
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(steps)


def build_model(arch: str, dropout: float, num_classes: int = 2) -> nn.Module:
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    else:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
    return model


def collect_probs_and_targets(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[list[float], list[int]]:
    model.eval()
    probs_ai: list[float] = []
    targets: list[int] = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            p1 = torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist()
            probs_ai.extend(p1)
            targets.extend(y.numpy().tolist())
    return probs_ai, targets


def compute_metrics(probs: list[float], targets: list[int], threshold: float) -> dict[str, float]:
    preds = [1 if p >= threshold else 0 for p in probs]
    tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(targets, probs))
    except ValueError:
        auc = 0.0
    return {
        "accuracy": float(accuracy_score(targets, preds)),
        "precision": float(precision_score(targets, preds, zero_division=0)),
        "recall": float(recall_score(targets, preds, zero_division=0)),
        "f1": float(f1_score(targets, preds, zero_division=0)),
        "roc_auc": auc,
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--experiment", type=str, default="car-damage-optuna")
    args = parser.parse_args()

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    train_ds = SplitImageDataset("train", get_transforms(train=True))
    val_ds = SplitImageDataset("val", get_transforms(train=False))

    mlflow.set_experiment(args.experiment)
    best_score = -1.0
    best_state = None
    best_meta: dict = {}

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_score, best_state, best_meta

        lr = trial.suggest_float("lr", 1e-5, 2e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        batch_size = trial.suggest_categorical("batch_size", [16, 32])
        arch = trial.suggest_categorical("arch", ["resnet18", "efficientnet_b0"])

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
            mlflow.log_params(
                {
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "dropout": dropout,
                    "batch_size": batch_size,
                    "arch": arch,
                    "threshold": args.threshold,
                }
            )
            model = build_model(arch=arch, dropout=dropout).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            criterion = nn.CrossEntropyLoss()

            trial_best_metrics = None
            for epoch in range(args.epochs):
                model.train()
                for x, y in train_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(x), y)
                    loss.backward()
                    optimizer.step()

                probs, targets = collect_probs_and_targets(model, val_loader, device)
                m = compute_metrics(probs, targets, args.threshold)
                for k, v in m.items():
                    mlflow.log_metric(f"val_{k}", v, step=epoch)
                if trial_best_metrics is None or m["recall"] > trial_best_metrics["recall"]:
                    trial_best_metrics = m
                    if m["recall"] > best_score:
                        best_score = m["recall"]
                        best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                        best_meta = {"arch": arch, "dropout": dropout, "metrics": m}

            assert trial_best_metrics is not None
            return trial_best_metrics["recall"]

    with mlflow.start_run(run_name="optuna_study"):
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=args.trials)

        mlflow.log_metric("best_val_recall", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

        if best_state is not None:
            ckpt_path = Path("src/models/best_model.pt")
            torch.save({"state_dict": best_state, "meta": best_meta}, ckpt_path)
            mlflow.log_artifact(str(ckpt_path))
            print("Saved best model:", ckpt_path, json.dumps(best_meta["metrics"], indent=2))


if __name__ == "__main__":
    main()
