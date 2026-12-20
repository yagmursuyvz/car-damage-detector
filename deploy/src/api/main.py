from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = ROOT / "artifacts" / "onnx"
AI_THRESHOLD = 0.4947
DAMAGE_CONFIG_PATH = ROOT / "artifacts" / "damage_classifier_config.json"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
STATE: dict[str, Any] = {}


def _session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False  # RAM tasarrufu
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def load_models() -> tuple[ort.InferenceSession, ort.InferenceSession, dict[str, Any]]:
    config = json.loads(DAMAGE_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    ai_sess = _session(ONNX_DIR / "ai_detector.onnx")
    dmg_sess = _session(ONNX_DIR / "damage_classifier.onnx")
    return ai_sess, dmg_sess, config


def _to_input(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return ((arr - MEAN) / STD)[None].astype(np.float32)


def prep_ai(img: Image.Image) -> np.ndarray:
    # ResNet18_Weights.DEFAULT.transforms(): resize(256) + center crop(224)
    w, h = img.size
    if w <= h:
        ow, oh = 256, int(256 * h / w)
    else:
        oh, ow = 256, int(256 * w / h)
    img = img.resize((ow, oh), Image.BILINEAR)
    top = int(round((oh - 224) / 2.0))
    left = int(round((ow - 224) / 2.0))
    return _to_input(img.crop((left, top, left + 224, top + 224)))


def prep_damage(img: Image.Image) -> np.ndarray:
    return _to_input(img.resize((224, 224), Image.BILINEAR))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def run_ai(sess: ort.InferenceSession, img: Image.Image) -> tuple[float, float]:
    probs = _softmax(sess.run(None, {"input": prep_ai(img)})[0][0])
    return float(probs[0]), float(probs[1])  # p_real, p_ai


def run_damage(sess: ort.InferenceSession, img: Image.Image) -> np.ndarray:
    return _softmax(sess.run(None, {"input": prep_damage(img)})[0][0])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["ai"], STATE["dmg"], STATE["cfg"] = load_models()
    yield
    STATE.clear()


app = FastAPI(title="Car Damage Detector API", version="1.0.0", lifespan=lifespan)

@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")
@app.get("/health")
def health() -> dict[str, Any]:
    cfg = STATE["cfg"]
    return {
        "status": "ok",
        "runtime": "onnxruntime",
        "ai_threshold": AI_THRESHOLD,
        "damage_threshold": cfg["confidence_threshold"],
        "damage_classes": cfg["classes"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    raw_bytes = await file.read()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    p_real, p_ai = run_ai(STATE["ai"], rgb_img)
    ai_info = {
        "is_ai": p_ai >= AI_THRESHOLD,
        "p_ai": round(p_ai, 4),
        "p_real": round(p_real, 4),
        "threshold": AI_THRESHOLD,
    }
    if ai_info["is_ai"]:
        return {
            "filename": file.filename,
            "status": "rejected_ai",
            "ai_detector": ai_info,
            "damage_classifier": None,
        }

    cfg = STATE["cfg"]
    classes: list[str] = cfg["classes"]
    dmg_threshold: float = cfg["confidence_threshold"]
    probs = run_damage(STATE["dmg"], rgb_img)
    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    predicted_class = classes[top_idx]
    is_confident = confidence >= dmg_threshold

    return {
        "filename": file.filename,
        "status": "classified" if is_confident else cfg["uncertain_label"],
        "ai_detector": ai_info,
        "damage_classifier": {
            "label": predicted_class if is_confident else cfg["uncertain_label"],
            "raw_prediction": predicted_class,
            "confidence": round(confidence, 4),
            "threshold": dmg_threshold,
            "scores": {c: round(float(probs[i]), 4) for i, c in enumerate(classes)},
        },
    }
