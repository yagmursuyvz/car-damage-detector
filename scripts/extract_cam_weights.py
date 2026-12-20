"""ONNX modellerinin son lineer (Gemm) katmanindan CAM agirliklarini cikarir."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ONNX_DIR = Path("deploy/artifacts/onnx")
MODELS = {"ai_detector": 2, "damage_classifier": 4}


def last_linear(path: Path) -> tuple[np.ndarray, np.ndarray]:
    graph = onnx.load(str(path)).graph
    inits = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    gemms = [n for n in graph.node if n.op_type == "Gemm"]
    if not gemms:
        raise RuntimeError(f"{path.name}: Gemm dugumu yok")
    node = gemms[-1]
    weight = inits[node.input[1]].astype(np.float32)
    bias = inits[node.input[2]].astype(np.float32)
    trans_b = next((a.i for a in node.attribute if a.name == "transB"), 0)
    if not trans_b:
        weight = weight.T
    return np.ascontiguousarray(weight), bias


def main() -> None:
    out: dict[str, np.ndarray] = {}
    for name, n_classes in MODELS.items():
        w, b = last_linear(ONNX_DIR / f"{name}.onnx")
        if w.shape[0] != n_classes:
            raise SystemExit(f"{name}: beklenen {n_classes} sinif, bulunan {w.shape[0]}")
        out[f"{name}_weight"] = w
        out[f"{name}_bias"] = b
        print(f"{name}: weight={w.shape} bias={b.shape}")
    np.savez(ONNX_DIR / "cam_weights.npz", **out)
    print("Kaydedildi:", ONNX_DIR / "cam_weights.npz")


if __name__ == "__main__":
    main()
