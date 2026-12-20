import argparse
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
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


class EvalImageDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int, str]], transform: transforms.Compose) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str, str]:
        p, lbl, src = self.items[idx]
        with Image.open(p) as img:
            t = self.transform(img.convert("RGB"))
        return t, lbl, str(p), src


def get_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def build_model(arch: str, dropout: float, num_classes: int = 2) -> nn.Module:
    if arch == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    else:
        model = models.efficientnet_b0(weights=None)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.classifier[1].in_features, num_classes)
        )
    return model


def resolve_img_path(raw_val: object) -> Path | None:
    if pd.isna(raw_val):
        return None
    s = str(raw_val).strip()
    if not s:
        return None
    candidates = [
        Path(s),
        Path("data") / s,
        Path(s.replace("data/", "", 1)),
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def gather_samples(split: str) -> list[tuple[Path, int, str]]:
    samples: list[tuple[Path, int, str]] = []
    csv_path = Path("data/splits") / f"{split}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "split" in df.columns:
            filtered = df[df["split"].astype(str).str.strip().str.lower() == split.lower()]
            if len(filtered) > 0:
                df = filtered
        l_col = next((c for c in ["label", "target", "class", "is_ai"] if c in df.columns), None)
        g_col = next(
            (c for c in ["generator", "source", "model", "ai_type"] if c in df.columns), None
        )
        p_cols = [
            c
            for c in ["resolved_path", "path", "filepath", "image_path", "file"]
            if c in df.columns
        ]
        if p_cols and l_col:
            for _, r in df.iterrows():
                chosen: Path | None = None
                for pc in p_cols:
                    chosen = resolve_img_path(r[pc])
                    if chosen is not None:
                        break
                if chosen is None:
                    continue
                lbl = (
                    1
                    if str(r[l_col]).strip().lower() in {"1", "ai", "fake", "synthetic", "true"}
                    else 0
                )
                src = (
                    str(r[g_col]).strip().lower()
                    if g_col and pd.notna(r[g_col]) and str(r[g_col]).strip()
                    else ("ai" if lbl == 1 else "real")
                )
                samples.append((chosen, lbl, src))
    if not samples:
        for cls_name, lbl in [("real", 0), ("ai", 1)]:
            folder = Path("data") / cls_name / split
            if folder.exists():
                for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                    for p in sorted(folder.rglob(ext)):
                        gen = (
                            "gemini"
                            if "gemini" in p.name.lower()
                            else (
                                "chatgpt"
                                if ("gpt" in p.name.lower() or "chatgpt" in p.name.lower())
                                else cls_name
                            )
                        )
                        samples.append((p, lbl, gen))
    return samples


def predict_all(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    model.eval()
    probs, targets, paths, sources = [], [], [], []
    with torch.no_grad():
        for x, y, p, s in loader:
            p1 = torch.softmax(model(x.to(device)), dim=1)[:, 1].cpu().numpy()
            probs.append(p1)
            targets.append(y.numpy())
            paths.extend(p)
            sources.extend(s)
    return np.concatenate(probs), np.concatenate(targets), paths, sources


def threshold_report(
    probs: np.ndarray, targets: np.ndarray, low_unc: float, high_unc: float
) -> dict:
    rows = []
    for th in [0.3, 0.4, 0.5, 0.6, 0.7]:
        preds = (probs >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(targets, preds, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": th,
                "recall": float(recall_score(targets, preds, zero_division=0)),
                "precision": float(precision_score(targets, preds, zero_division=0)),
                "f1": float(f1_score(targets, preds, zero_division=0)),
                "accuracy": float(accuracy_score(targets, preds)),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    uncertain_mask = (probs >= low_unc) & (probs <= high_unc)
    certain_mask = ~uncertain_mask
    certain_preds = (probs[certain_mask] >= ((low_unc + high_unc) / 2.0)).astype(int)
    certain_targets = targets[certain_mask]
    certain_acc = (
        float(accuracy_score(certain_targets, certain_preds)) if len(certain_targets) > 0 else 0.0
    )
    return {
        "total_samples": len(targets),
        "roc_auc": float(roc_auc_score(targets, probs)) if len(np.unique(targets)) > 1 else 0.0,
        "thresholds": rows,
        "uncertain_band": [low_unc, high_unc],
        "uncertain_count": int(uncertain_mask.sum()),
        "uncertain_ratio": float(uncertain_mask.mean()),
        "certain_accuracy": certain_acc,
    }


def run_shap_sample(model: nn.Module, x_batch: torch.Tensor, out_dir: Path) -> None:
    try:
        import shap

        background = x_batch[: min(8, len(x_batch))]
        test_imgs = x_batch[: min(4, len(x_batch))]
        explainer = shap.GradientExplainer(model, background)
        shap_vals = explainer.shap_values(test_imgs)
        np.save(out_dir / "shap_values.npy", np.array(shap_vals, dtype=object), allow_pickle=True)
    except (RuntimeError, ValueError, OSError) as exc:
        (out_dir / "shap_note.txt").write_text(f"SHAP skipped/note: {exc}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=Path("src/models/best_model.pt"))
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--low-uncertain", type=float, default=0.35)
    parser.add_argument("--high-uncertain", type=float, default=0.65)
    parser.add_argument("--register-name", type=str, default="car-damage-ai-detector")
    parser.add_argument("--experiment", type=str, default="car-damage-phase3-eval")
    args = parser.parse_args()

    out_dir = Path("reports/phase3")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    meta = ckpt.get("meta", {})
    arch = meta.get("arch", "efficientnet_b0")
    dropout = float(meta.get("dropout", 0.2))

    model = build_model(arch=arch, dropout=dropout).to(device)
    model.load_state_dict(ckpt["state_dict"])

    samples = gather_samples(args.split)
    if not samples:
        raise FileNotFoundError(f"'{args.split}' spliti icin gorsel bulunamadi.")
    ds = EvalImageDataset(samples, get_transform())
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    probs, targets, paths, sources = predict_all(model, loader, device)

    report = threshold_report(probs, targets, args.low_uncertain, args.high_uncertain)

    df_pred = pd.DataFrame(
        {
            "path": paths,
            "source": sources,
            "y_true": targets,
            "prob_ai": probs,
            "decision_3way": np.where(
                probs >= args.high_uncertain,
                "ai",
                np.where(probs <= args.low_uncertain, "real", "uncertain_review"),
            ),
        }
    )
    df_pred.to_csv(out_dir / f"predictions_{args.split}.csv", index=False)

    errors = df_pred[
        ((df_pred["y_true"] == 1) & (df_pred["prob_ai"] < 0.5))
        | ((df_pred["y_true"] == 0) & (df_pred["prob_ai"] >= 0.5))
    ].copy()
    errors["abs_err"] = (errors["y_true"] - errors["prob_ai"]).abs()
    errors = errors.sort_values("abs_err", ascending=False)
    errors.to_csv(out_dir / f"error_analysis_{args.split}.csv", index=False)

    gen_summary = {}
    for src_name, grp in df_pred.groupby("source"):
        if len(grp) > 0:
            gen_summary[src_name] = {
                "count": len(grp),
                "mean_prob_ai": float(grp["prob_ai"].mean()),
                "ai_flagged_at_0_5": int((grp["prob_ai"] >= 0.5).sum()),
            }
    report["by_source"] = gen_summary
    report["error_count_at_0_5"] = len(errors)
    (out_dir / f"metrics_{args.split}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    sample_batch, _, _, _ = next(iter(loader))
    run_shap_sample(model, sample_batch.to(device), out_dir)

    mlflow.set_experiment(args.experiment)
    with mlflow.start_run(run_name=f"eval_{args.split}"):
        mlflow.log_params(
            {
                "arch": arch,
                "dropout": dropout,
                "split": args.split,
                "low_unc": args.low_uncertain,
                "high_unc": args.high_uncertain,
            }
        )
        mlflow.log_metric("roc_auc", report["roc_auc"])
        mlflow.log_metric("uncertain_ratio", report["uncertain_ratio"])
        mlflow.log_metric("certain_accuracy", report["certain_accuracy"])
        mlflow.log_metric("error_count_at_0_5", float(len(errors)))
        mlflow.log_artifacts(str(out_dir))
        try:
            mlflow.pytorch.log_model(
                model, artifact_path="model", registered_model_name=args.register_name
            )
        except (RuntimeError, ValueError, OSError) as exc:
            (out_dir / "registry_note.txt").write_text(f"Registry note: {exc}\n", encoding="utf-8")
            mlflow.pytorch.log_model(model, artifact_path="model")

    print(json.dumps(report, indent=2))
    print("Top errors saved to:", out_dir / f"error_analysis_{args.split}.csv")


if __name__ == "__main__":
    main()
