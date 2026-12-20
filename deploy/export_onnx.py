from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

DEPLOY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEPLOY_DIR))

from src.api.main import ROOT, load_models  # noqa: E402


class CamWrapper(nn.Module):
    def __init__(self, model: nn.Module, backbone: str) -> None:
        super().__init__()
        self.model = model
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.model
        if self.backbone == "resnet":
            x = m.conv1(x)
            x = m.bn1(x)
            x = m.relu(x)
            x = m.maxpool(x)
            x = m.layer1(x)
            x = m.layer2(x)
            x = m.layer3(x)
            feat = m.layer4(x)
            pooled = m.avgpool(feat)
            logits = m.fc(torch.flatten(pooled, 1))
            return logits, feat

        if self.backbone == "efficientnet":
            feat = m.features(x)
            pooled = m.avgpool(feat)
            logits = m.classifier(torch.flatten(pooled, 1))
            return logits, feat

        raise ValueError(f"Unsupported backbone: {self.backbone}")


def _extract_last_linear(model: nn.Module, backbone: str) -> tuple[np.ndarray, np.ndarray]:
    if backbone == "resnet":
        layer = model.fc
    elif backbone == "efficientnet":
        layer = (
            model.classifier[-1]
            if isinstance(model.classifier, nn.Sequential)
            else model.classifier
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    weight = layer.weight.detach().cpu().numpy().astype(np.float32)
    bias = (
        layer.bias.detach().cpu().numpy().astype(np.float32)
        if layer.bias is not None
        else np.zeros(weight.shape[0], dtype=np.float32)
    )
    return weight, bias


def _detect_backbone(model: nn.Module) -> str:
    if hasattr(model, "layer4") and hasattr(model, "fc"):
        return "resnet"
    if hasattr(model, "features") and hasattr(model, "classifier"):
        return "efficientnet"
    raise ValueError(f"Unknown model architecture: {type(model)}")


def main() -> None:
    out_dir = ROOT / "artifacts" / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224)

    ai_model, dmg_model, _ = load_models()  # type: ignore[misc]

    cam_weights: dict[str, np.ndarray] = {}
    for name, model in [("ai_detector", ai_model), ("damage_classifier", dmg_model)]:
        model = model.cpu().eval()
        backbone = _detect_backbone(model)
        w, b = _extract_last_linear(model, backbone)
        cam_weights[f"{name}_weight"] = w
        cam_weights[f"{name}_bias"] = b

        wrapped = CamWrapper(model, backbone).eval()
        onnx_path = out_dir / f"{name}.onnx"
        torch.onnx.export(
            wrapped,
            dummy,
            str(onnx_path),
            input_names=["input"],
            output_names=["logits", "feat_map"],
            opset_version=17,
            dynamo=False,
        )

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        onnx_logits, onnx_feat = sess.run(None, {"input": dummy.numpy()})
        with torch.inference_mode():
            t_logits, _t_feat = wrapped(dummy)

        print(
            f"{name} ({backbone}): {onnx_path.stat().st_size / 1e6:.1f} MB | "
            f"logits diff={np.abs(onnx_logits - t_logits.numpy()).max():.2e} | "
            f"feat={tuple(onnx_feat.shape)}"
        )

    np.savez(out_dir / "cam_weights.npz", **cam_weights)
    print(f"Saved CAM weights -> {out_dir / 'cam_weights.npz'}")


if __name__ == "__main__":
    main()
