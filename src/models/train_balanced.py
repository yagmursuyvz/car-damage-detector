from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class SplitDataset(Dataset):
    def __init__(self, split: str, transform: transforms.Compose) -> None:
        self.items: list[tuple[Path, int]] = []
        self.transform = transform
        csv_path = Path("data/splits") / f"{split}.csv"
        df = pd.read_csv(csv_path)
        if "split" in df.columns:
            filtered = df[df["split"].astype(str).str.strip().str.lower() == split.lower()]
            if len(filtered) > 0:
                df = filtered
        p_cols = [
            c
            for c in ["resolved_path", "path", "filepath", "image_path", "file"]
            if c in df.columns
        ]
        l_col = next((c for c in ["label", "target", "class", "is_ai"] if c in df.columns), None)
        for _, r in df.iterrows():
            chosen = None
            for pc in p_cols:
                val = r[pc]
                if pd.isna(val):
                    continue
                s = str(val).strip()
                for cand in [Path(s), Path("data") / s, Path(s.replace("data/", "", 1))]:
                    if cand.exists() and cand.is_file():
                        chosen = cand
                        break
                if chosen is not None:
                    break
            if chosen is not None and l_col is not None:
                lbl = (
                    1
                    if str(r[l_col]).strip().lower() in {"1", "ai", "fake", "synthetic", "true"}
                    else 0
                )
                self.items.append((chosen, lbl))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        p, lbl = self.items[idx]
        with Image.open(p) as img:
            t = self.transform(img.convert("RGB"))
        return t, lbl


def main() -> None:
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = SplitDataset("train", train_tf)
    val_ds = SplitDataset("val", val_tf)

    labels = np.array([y for _, y in train_ds.items])
    n0 = max(1, int((labels == 0).sum()))
    n1 = max(1, int((labels == 1).sum()))
    total = n0 + n1
    class_weights = torch.tensor(
        [total / (2.0 * n0), total / (2.0 * n1)], dtype=torch.float32, device=device
    )

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    arch = "efficientnet_b0"
    dropout = 0.3
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier = nn.Sequential(
        nn.Dropout(dropout), nn.Linear(model.classifier[1].in_features, 2)
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_score = -1.0
    best_state = None
    for epoch in range(1, 6):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total_v = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                preds = model(x.to(device)).argmax(dim=1).cpu()
                correct += int((preds == y).sum())
                total_v += len(y)
        val_acc = correct / max(1, total_v)
        print(f"Epoch {epoch}/5 - val_acc: {val_acc:.4f}")
        if val_acc >= best_score:
            best_score = val_acc
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    out_path = Path("src/models/best_model.pt")
    torch.save({"state_dict": best_state, "meta": {"arch": arch, "dropout": dropout}}, out_path)
    print("Saved balanced model to:", out_path)


if __name__ == "__main__":
    main()
