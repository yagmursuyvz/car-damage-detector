from __future__ import annotations

import base64
import io
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = ROOT / "artifacts" / "onnx"
CAM_WEIGHTS_PATH = ONNX_DIR / "cam_weights.npz"
LOG_PATH = Path(
    os.getenv("PREDICTION_LOG_PATH", str(ROOT / "artifacts" / "logs" / "predictions.jsonl"))
)

AI_THRESHOLD = 0.4947
DAMAGE_CONFIG_PATH = ROOT / "artifacts" / "damage_classifier_config.json"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
STATE: dict[str, Any] = {}

REQUESTS = Counter("car_damage_requests_total", "Total prediction requests")
ERRORS = Counter("car_damage_errors_total", "Invalid or failed requests")
OUTCOMES = Counter("car_damage_outcomes_total", "Predictions by outcome", ["status"])
CLASS_PREDICTIONS = Counter(
    "car_damage_class_predictions_total",
    "Confident predictions per damage class",
    ["damage_class"],
)
LATENCY = Histogram(
    "car_damage_request_latency_seconds",
    "End-to-end /predict latency",
    ["status"],
    buckets=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, 5.0),
)
P_AI = Histogram(
    "car_damage_p_ai",
    "Distribution of AI-image probability",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
CONFIDENCE = Histogram(
    "car_damage_confidence",
    "Distribution of damage classifier top-class confidence",
    buckets=(0.25, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0),
)


def _session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def load_models() -> tuple[
    ort.InferenceSession, ort.InferenceSession, dict[str, Any], dict[str, np.ndarray]
]:
    config = json.loads(DAMAGE_CONFIG_PATH.read_text(encoding="utf-8-sig"))
    ai_sess = _session(ONNX_DIR / "ai_detector.onnx")
    dmg_sess = _session(ONNX_DIR / "damage_classifier.onnx")
    weights: dict[str, np.ndarray] = {}
    if CAM_WEIGHTS_PATH.exists():
        npz = np.load(CAM_WEIGHTS_PATH)
        weights = {k: npz[k] for k in npz.files}
    return ai_sess, dmg_sess, config, weights


def _to_input(img: Image.Image) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    return ((arr - MEAN) / STD)[None].astype(np.float32)


def crop_ai(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w <= h:
        ow, oh = 256, int(256 * h / w)
    else:
        oh, ow = 256, int(256 * w / h)
    resized = img.resize((ow, oh), Image.BILINEAR)
    top = round((oh - 224) / 2.0)
    left = round((ow - 224) / 2.0)
    return resized.crop((left, top, left + 224, top + 224))


def prep_ai(img: Image.Image) -> np.ndarray:
    return _to_input(crop_ai(img))


def prep_damage(img: Image.Image) -> np.ndarray:
    return _to_input(img.resize((224, 224), Image.BILINEAR))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def _colormap_jet_like(norm_map: np.ndarray) -> np.ndarray:
    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def _compute_cam_base64(
    feat_map: np.ndarray,
    class_weights: np.ndarray,
    class_idx: int,
    base_img: Image.Image,
    alpha: float = 0.45,
) -> str:
    fm = feat_map[0] if feat_map.ndim == 4 else feat_map
    w = class_weights[class_idx]
    cam = np.maximum(np.tensordot(w, fm, axes=(0, 0)), 0.0)
    denom = float(cam.max() - cam.min())
    norm = (cam - cam.min()) / denom if denom > 1e-8 else np.zeros_like(cam)

    heat_224 = Image.fromarray(_colormap_jet_like(norm), mode="RGB").resize(
        (224, 224), Image.BILINEAR
    )
    bg_224 = base_img.resize((224, 224), Image.BILINEAR)
    overlay = Image.blend(bg_224, heat_224, alpha=alpha)

    buf = io.BytesIO()
    overlay.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _cam_region(
    feat_map: np.ndarray,
    class_weights: np.ndarray,
    class_idx: int,
    level: float = 0.5,
    grid: int = 56,
) -> dict[str, float] | None:
    """CAM zirvesini iceren baglantili sicak bolgenin kutusunu (0-1 oran) dondurur."""
    fm = feat_map[0] if feat_map.ndim == 4 else feat_map
    cam = np.maximum(np.tensordot(class_weights[class_idx], fm, axes=(0, 0)), 0.0)
    span = float(cam.max() - cam.min())
    if span <= 1e-8:
        return None
    norm = (cam - cam.min()) / span
    big = (
        np.asarray(
            Image.fromarray((norm * 255).astype(np.uint8)).resize((grid, grid), Image.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    mask = big >= level
    start = np.unravel_index(int(np.argmax(big)), big.shape)
    seen = np.zeros_like(mask)
    seen[start] = True
    stack = [(int(start[0]), int(start[1]))]
    ys: list[int] = []
    xs: list[int] = []
    while stack:
        y, x = stack.pop()
        ys.append(y)
        xs.append(x)
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < grid and 0 <= nx < grid and mask[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    x0, x1 = min(xs), max(xs) + 1
    y0, y1 = min(ys), max(ys) + 1
    return {
        "x": round(x0 / grid, 4),
        "y": round(y0 / grid, 4),
        "w": round((x1 - x0) / grid, 4),
        "h": round((y1 - y0) / grid, 4),
    }


def _run_sess(sess: ort.InferenceSession, inp: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    outputs = sess.run(None, {"input": inp})
    logits = outputs[0][0]
    feat_map = outputs[1] if len(outputs) > 1 else None
    return logits, feat_map


def _append_prediction_log(record: dict[str, Any]) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    STATE["ai"], STATE["dmg"], STATE["cfg"], STATE["weights"] = load_models()
    yield
    STATE.clear()


app = FastAPI(title="Car Damage Detector API", version="1.1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "gradcam.html")


@app.get("/classic", include_in_schema=False)
def classic_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/gradcam", include_in_schema=False)
def gradcam_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "gradcam.html")


@app.get("/health")
def health() -> dict[str, Any]:
    cfg = STATE["cfg"]
    return {
        "status": "ok",
        "runtime": "onnxruntime",
        "cam_enabled": bool(STATE.get("weights")),
        "ai_threshold": AI_THRESHOLD,
        "damage_threshold": cfg["confidence_threshold"],
        "damage_classes": cfg["classes"],
    }


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:  # noqa: B008
    start = time.perf_counter()
    REQUESTS.inc()

    if not file.content_type or not file.content_type.startswith("image/"):
        ERRORS.inc()
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    raw_bytes = await file.read()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
    except (OSError, UnidentifiedImageError) as exc:
        ERRORS.inc()
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc

    weights: dict[str, np.ndarray] = STATE.get("weights", {})
    ai_view = crop_ai(rgb_img)
    ai_logits, ai_feat = _run_sess(STATE["ai"], _to_input(ai_view))
    ai_probs = _softmax(ai_logits)
    p_real, p_ai = float(ai_probs[0]), float(ai_probs[1])
    is_ai = p_ai >= AI_THRESHOLD
    P_AI.observe(p_ai)

    ai_cam_b64: str | None = None
    if ai_feat is not None and "ai_detector_weight" in weights:
        ai_cam_b64 = _compute_cam_base64(
            ai_feat, weights["ai_detector_weight"], 1 if is_ai else 0, ai_view
        )

    ai_info = {
        "is_ai": is_ai,
        "p_ai": round(p_ai, 4),
        "p_real": round(p_real, 4),
        "threshold": AI_THRESHOLD,
        "cam_base64": ai_cam_b64,
    }

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    if is_ai:
        OUTCOMES.labels(status="rejected_ai").inc()
        LATENCY.labels(status="rejected_ai").observe(latency_ms / 1000.0)
        payload = {
            "filename": file.filename,
            "status": "rejected_ai",
            "latency_ms": latency_ms,
            "ai_detector": ai_info,
            "damage_classifier": None,
        }
        _append_prediction_log(
            {
                "ts": datetime.now(UTC).isoformat(),
                "filename": file.filename,
                "status": "rejected_ai",
                "p_ai": ai_info["p_ai"],
                "damage_class": None,
                "confidence": None,
                "latency_ms": latency_ms,
            }
        )
        return payload

    cfg = STATE["cfg"]
    classes: list[str] = cfg["classes"]
    dmg_threshold: float = cfg["confidence_threshold"]
    dmg_logits, dmg_feat = _run_sess(STATE["dmg"], prep_damage(rgb_img))
    probs = _softmax(dmg_logits)
    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    predicted_class = classes[top_idx]
    is_confident = confidence >= dmg_threshold

    dmg_region: dict[str, float] | None = None
    if dmg_feat is not None and "damage_classifier_weight" in weights:
        dmg_region = _cam_region(dmg_feat, weights["damage_classifier_weight"], top_idx)

    dmg_cam_b64: str | None = None
    if dmg_feat is not None and "damage_classifier_weight" in weights:
        dmg_cam_b64 = _compute_cam_base64(
            dmg_feat, weights["damage_classifier_weight"], top_idx, rgb_img
        )

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    status = "classified" if is_confident else cfg["uncertain_label"]
    OUTCOMES.labels(status=status).inc()
    LATENCY.labels(status=status).observe(latency_ms / 1000.0)
    CONFIDENCE.observe(confidence)
    if is_confident:
        CLASS_PREDICTIONS.labels(damage_class=predicted_class).inc()

    payload = {
        "filename": file.filename,
        "status": status,
        "latency_ms": latency_ms,
        "ai_detector": ai_info,
        "damage_classifier": {
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "threshold": dmg_threshold,
            "is_confident": is_confident,
            "probabilities": {
                cls: round(float(p), 4) for cls, p in zip(classes, probs, strict=False)
            },
            "cam_base64": dmg_cam_b64,
            "region": dmg_region,
        },
    }
    _append_prediction_log(
        {
            "ts": datetime.now(UTC).isoformat(),
            "filename": file.filename,
            "status": status,
            "p_ai": ai_info["p_ai"],
            "damage_class": predicted_class,
            "confidence": payload["damage_classifier"]["confidence"],
            "latency_ms": latency_ms,
        }
    )
    return payload
