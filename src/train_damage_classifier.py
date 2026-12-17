from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    ResNet34_Weights,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_transforms(img_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf


class SimpleBaselineCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def set_backbone_trainable(model: nn.Module, model_name: str, trainable: bool) -> None:
    if model_name == "baseline":
        return  # Baseline sıfırdan eğitildiği için dondurulmaz
    head_prefix = "classifier." if model_name == "efficientnet_b0" else "fc."
    for name, param in model.named_parameters():
        if not name.startswith(head_prefix):
            param.requires_grad = trainable


def build_model(model_name: str, num_classes: int, freeze_backbone: bool) -> nn.Module:
    if model_name == "baseline":
        return SimpleBaselineCNN(num_classes=num_classes)
    elif model_name == "resnet18":
        model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "resnet34":
        model = models.resnet34(weights=ResNet34_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Desteklenmeyen model: {model_name}")

    set_backbone_trainable(model, model_name=model_name, trainable=not freeze_backbone)
    return model


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    acc = float(
        sum(p == t for p, t in zip(all_preds, all_targets)) / max(total_samples, 1)
    )
    return avg_loss, acc, macro_f1, all_targets, all_preds


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 4-class vehicle damage classifier")
    parser.add_argument(
        "--model",
        type=str,
        default="resnet34",
        choices=["baseline", "resnet18", "resnet34", "efficientnet_b0"],
        help="Model architecture to train",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/damage_labels"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--freeze-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--experiment-name", type=str, default="yagmursu/damage-classifier")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tf, eval_tf = get_transforms(args.img_size)

    train_ds = datasets.ImageFolder(args.data_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.data_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(args.data_dir / "test", transform=eval_tf)

    if not (train_ds.class_to_idx == val_ds.class_to_idx == test_ds.class_to_idx):
        raise ValueError(
            f"Class mapping mismatch across splits: "
            f"train={train_ds.class_to_idx}, val={val_ds.class_to_idx}, test={test_ds.class_to_idx}"
        )

    class_names = train_ds.classes
    print(f"Model: {args.model} | Device: {device} | Classes ({len(class_names)}): {class_names}")
    print(
        f"Samples -> train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    freeze_initial = (args.freeze_epochs > 0) and (args.model != "baseline")
    model = build_model(
        model_name=args.model,
        num_classes=len(class_names),
        freeze_backbone=freeze_initial,
    ).to(device)
    criterion = nn.CrossEntropyLoss()

    initial_lr = args.lr * 5 if freeze_initial else args.lr
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=initial_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / f"damage_classifier_{args.model}_best.pt"
    metrics_path = args.output_dir / f"damage_classifier_{args.model}_test_metrics.json"

    mlflow.set_experiment(args.experiment_name)

    best_val_f1 = -1.0
    best_val_loss = float("inf")

    with mlflow.start_run(run_name=f"{args.model}_damage_4class"):
        mlflow.log_params(
            {
                "backbone": args.model,
                "num_classes": len(class_names),
                "classes": ",".join(class_names),
                "epochs": args.epochs,
                "freeze_epochs": args.freeze_epochs if args.model != "baseline" else 0,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "img_size": args.img_size,
                "seed": args.seed,
                "device": str(device),
            }
        )

        for epoch in range(1, args.epochs + 1):
            if freeze_initial and epoch == args.freeze_epochs + 1:
                set_backbone_trainable(model, model_name=args.model, trainable=True)
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                )
                remaining_epochs = max(args.epochs - epoch + 1, 1)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=remaining_epochs
                )
                print(f"--- Epoch {epoch}: Backbone unfrozen for fine-tuning ---")

            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_f1, _, _ = evaluate(
                model, val_loader, criterion, device
            )
            scheduler.step()

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "lr": optimizer.param_groups[0]["lr"],
                },
                step=epoch,
            )

            print(
                f"Epoch [{epoch:02d}/{args.epochs:02d}] "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
            )

            is_better = (val_f1 > best_val_f1) or (
                np.isclose(val_f1, best_val_f1) and val_loss < best_val_loss
            )
            if is_better:
                best_val_f1 = val_f1
                best_val_loss = val_loss
                torch.save(
                    {
                        "model_name": args.model,
                        "model_state_dict": model.state_dict(),
                        "classes": class_names,
                        "class_to_idx": train_ds.class_to_idx,
                        "img_size": args.img_size,
                        "best_val_macro_f1": best_val_f1,
                        "best_val_loss": best_val_loss,
                    },
                    model_path,
                )

        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        test_loss, test_acc, test_f1, y_true, y_pred = evaluate(
            model, test_loader, criterion, device
        )
        cm = confusion_matrix(y_true, y_pred)
        report_dict = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
        )
        report_text = classification_report(
            y_true, y_pred, target_names=class_names, digits=4, zero_division=0
        )

        mlflow.log_metrics(
            {
                "best_val_macro_f1": best_val_f1,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "test_macro_f1": test_f1,
            }
        )

        metrics_summary = {
            "model": args.model,
            "best_val_macro_f1": best_val_f1,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_macro_f1": test_f1,
            "confusion_matrix": cm.tolist(),
            "classes": class_names,
            "classification_report": report_dict,
        }
        metrics_path.write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(metrics_path))

        print(f"\n=== Test Set Evaluation ({args.model}, {len(test_ds)} images) ===")
        print(f"test_loss={test_loss:.4f} | test_acc={test_acc:.4f} | test_macro_f1={test_f1:.4f}")
        print("\nConfusion Matrix (rows=true, cols=pred):")
        print(cm)
        print("\nClassification Report:")
        print(report_text)


if __name__ == "__main__":
    main()