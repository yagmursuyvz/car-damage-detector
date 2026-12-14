import csv
import json

import mlflow
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

# Aynı CSV okuyucusu, sınıf sırası ve doğrulama hesabı.
from train_resnet18 import BATCH, EPOCHS, ROOT, SEED, Images, validate


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = EfficientNet_B0_Weights.DEFAULT

    train = Images("train", weights.transforms())
    val = Images("val", weights.transforms())
    train_hashes = {r["md5"].strip().lower() for r in train.rows}
    if any(r["md5"].strip().lower() in train_hashes for r in val.rows):
        raise ValueError("Train ve val arasında aynı MD5 var; eğitim durduruldu.")

    print(f"Cihaz: {device} | Eğitim: {len(train)} | Doğrulama: {len(val)}", flush=True)
    train_dl = DataLoader(train, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val, batch_size=BATCH, shuffle=False)

    model = efficientnet_b0(weights=weights)
    model.requires_grad_(False)

    # Yalnızca son özellik bloklarını ve sınıflandırıcıyı eğit.
    last_blocks = model.features[-2:]
    last_blocks.requires_grad_(True)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": last_blocks.parameters(), "lr": 0.0001},
            {"params": model.classifier.parameters(), "lr": 0.001},
        ]
    )
    loss_fn = nn.CrossEntropyLoss()

    mlflow.set_experiment("yagmursu/efficientnet_b0")
    with mlflow.start_run(run_name="efficientnet-b0-finetune") as run:
        out = ROOT / "artifacts" / "efficientnet_b0" / run.info.run_id
        out.mkdir(parents=True, exist_ok=True)
        mlflow.log_params(
            {
                "weights": weights.name,
                "trainable": "features[-2:]+classifier",
                "epochs": EPOCHS,
                "batch_size": BATCH,
                "seed": SEED,
                "lr_features": 0.0001,
                "lr_classifier": 0.001,
                "train_count": len(train),
                "val_count": len(val),
                "threshold": 0.50,
                "selection": "highest_val_roc_auc",
                "device": str(device),
            }
        )

        best_auc = -1.0
        for epoch in range(1, EPOCHS + 1):
            # Donmuş katmanların istatistikleri değişmesin.
            model.eval()
            last_blocks.train()
            model.classifier.train()

            for x, y in train_dl:
                optimizer.zero_grad()
                loss = loss_fn(model(x.to(device)), y.to(device))
                loss.backward()
                optimizer.step()

            metrics, matrix, scores = validate(model, val_dl, device)
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()}, step=epoch)
            print(
                f"Tur {epoch}/{EPOCHS} | ROC-AUC: {metrics['roc_auc']:.4f}"
                f" | AI recall: {metrics['recall_ai']:.4f}"
                f" | Kaçan AI: {matrix[1][0]} | Yanlış alarm: {matrix[0][1]}",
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
                torch.save(model.state_dict(), out / "best_efficientnet_b0.pt")

                # Nihai eşik seçimini daha sonra bu skorlarla yapabiliriz.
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
