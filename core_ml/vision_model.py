from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.router import compute_routing_decision
from schemas import FreshnessLabel, VisionOutput

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_VISION_MODEL_PATH = ROOT_DIR / "models" / "produce_vision.onnx"
DEFAULT_LABELS_PATH = ROOT_DIR / "models" / "vision_labels.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_INNER_CROP_FRACTION = 0.65

# Baseline post-harvest shelf life (hours) and ideal storage temp (°C) by produce class
_PRODUCE_THERMAL_SPEC: Dict[str, Tuple[float, float]] = {
    "apple": (168.0, 2.0),
    "banana": (120.0, 13.5),
    "bitter_gourd": (96.0, 10.0),
    "capsicum": (120.0, 8.0),
    "orange": (168.0, 6.0),
    "tomato": (120.0, 12.0),
    "leafy_greens": (72.0, 3.0),
}


def is_vision_model_available(
    model_path: Path = DEFAULT_VISION_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
) -> bool:
    """Return True if the ONNX vision model and label manifest exist on disk."""
    return model_path.is_file() and labels_path.is_file()


@lru_cache(maxsize=2)
def _load_vision_bundle(model_path_str: str, labels_path_str: str) -> Dict[str, Any]:
    """Load and cache the ONNX Runtime CPU session and label configuration."""
    manifest = json.loads(Path(labels_path_str).read_text(encoding="utf-8"))
    classes: List[str] = list(manifest["classes"])
    img_size: int = int(manifest.get("img_size", 224))

    session = ort.InferenceSession(model_path_str, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return {
        "session": session,
        "input_name": input_name,
        "classes": classes,
        "img_size": img_size,
    }


def get_vision_model_status(
    model_path: Path = DEFAULT_VISION_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
) -> str:
    """Return human-readable vision inference backend label for UI diagnostics."""
    if not is_vision_model_available(model_path, labels_path):
        return "Heuristic Color/Texture Stub (Missing models/produce_vision.onnx)"
    bundle = _load_vision_bundle(str(model_path.resolve()), str(labels_path.resolve()))
    return f"ONNX Runtime CPU (produce_vision.onnx, {len(bundle['classes'])} classes)"


def _center_square_crop(img: Image.Image, crop_fraction: float = 1.0) -> Image.Image:
    """Crop a centered square region (optionally scaled by crop_fraction) without distortion."""
    width, height = img.size
    side = min(width, height)
    crop_side = max(1, int(round(side * crop_fraction)))
    left = (width - crop_side) // 2
    top = (height - crop_side) // 2
    return img.crop((left, top, left + crop_side, top + crop_side))


def _image_to_chw(img: Image.Image, img_size: int, crop_fraction: float) -> np.ndarray:
    """Center-crop, resize to img_size x img_size, and apply ImageNet normalization."""
    cropped = _center_square_crop(img, crop_fraction=crop_fraction)
    resized = cropped.resize((img_size, img_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    normalized = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(normalized, (2, 0, 1))


def _preprocess_image(
    image_bytes: bytes,
    img_size: int = 224,
    crop_fraction: float = 1.0,
) -> np.ndarray:
    """Convert image bytes to RGB, center-crop square, resize, and ImageNet-normalize."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    chw = _image_to_chw(img, img_size=img_size, crop_fraction=crop_fraction)
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)


def _preprocess_ensemble_crops(image_bytes: bytes, img_size: int = 224) -> np.ndarray:
    """Build a 2-crop batch: full center-square (1.0) + tight 65% inner crop (0.65)."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    full_crop = _image_to_chw(img, img_size=img_size, crop_fraction=1.0)
    inner_crop = _image_to_chw(img, img_size=img_size, crop_fraction=_INNER_CROP_FRACTION)
    return np.ascontiguousarray(np.stack([full_crop, inner_crop], axis=0), dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities from 1D logits."""
    flat = np.asarray(logits, dtype=np.float64).ravel()
    shifted = flat - np.max(flat)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores)


def _parse_class_label(class_name: str) -> Tuple[str, str]:
    """Split '<fresh|stale>_<produce_name>' into (state, produce_key)."""
    if "_" in class_name:
        state, produce = class_name.split("_", 1)
        if state in {"fresh", "stale"}:
            return state, produce
    return "fresh", class_name


def _map_freshness_and_hours(
    produce_key: str,
    stale_prob: float,
    storage_temp_c: float,
) -> Tuple[FreshnessLabel, float]:
    """Map stale probability and storage temp to FreshnessLabel and remaining shelf-life hours."""
    base_hours, ideal_temp_c = _PRODUCE_THERMAL_SPEC.get(produce_key, (110.0, 8.0))
    temp_factor = max(0.32, 1.0 - max(0.0, storage_temp_c - ideal_temp_c) * 0.025)

    if stale_prob >= 0.70:
        label: FreshnessLabel = "Spoiled / Rotten"
        visual_hours = 1.5 + 5.0 * max(0.0, 1.0 - stale_prob)
    elif stale_prob >= 0.45:
        label = "Stale / Ripe"
        visual_hours = 18.0 + 26.0 * ((0.70 - stale_prob) / 0.25)
    else:
        label = "Fresh"
        visual_hours = base_hours * (0.45 + 0.45 * (1.0 - stale_prob))

    remaining_hours = max(0.0, round(visual_hours * temp_factor, 1))
    return label, remaining_hours


def _resolve_constrained_produce(
    product_hint: Optional[str],
    classes: List[str],
) -> Optional[str]:
    """Return normalized produce key if hint matches a fresh/stale pair in classes."""
    if not product_hint:
        return None
    normalized = product_hint.strip().lower().replace(" ", "_")
    if normalized in {"", "auto", "auto-detect", "auto_detect"}:
        return None
    if f"fresh_{normalized}" in classes and f"stale_{normalized}" in classes:
        return normalized
    return None


def predict_produce_image(
    image_bytes: bytes,
    product_hint: Optional[str] = None,
    storage_temp_c: float = 24.0,
    batch_weight_kg: float = 100.0,
    model_path: Path = DEFAULT_VISION_MODEL_PATH,
    labels_path: Path = DEFAULT_LABELS_PATH,
    unit_price_override: Optional[float] = None,
) -> VisionOutput:
    """Run ONNX Runtime CPU inference on center + 65% inner crops and map to VisionOutput."""
    bundle = _load_vision_bundle(str(model_path.resolve()), str(labels_path.resolve()))
    session: ort.InferenceSession = bundle["session"]
    input_name: str = bundle["input_name"]
    classes: List[str] = bundle["classes"]
    img_size: int = bundle["img_size"]

    batch_tensor = _preprocess_ensemble_crops(image_bytes, img_size=img_size)
    raw_logits = np.asarray(session.run(None, {input_name: batch_tensor})[0], dtype=np.float64)

    constrained_key = _resolve_constrained_produce(product_hint, classes)
    runner_summary: Optional[str] = None

    if constrained_key is not None:
        fresh_idx = classes.index(f"fresh_{constrained_key}")
        stale_idx = classes.index(f"stale_{constrained_key}")

        pair_probs_0 = _softmax(np.array([raw_logits[0, fresh_idx], raw_logits[0, stale_idx]]))
        pair_probs_1 = _softmax(np.array([raw_logits[1, fresh_idx], raw_logits[1, stale_idx]]))
        avg_pair = 0.5 * (pair_probs_0 + pair_probs_1)

        fresh_prob = float(avg_pair[0])
        stale_prob = float(avg_pair[1])
        produce_key = constrained_key
        confidence_pct = round(float(np.clip(max(fresh_prob, stale_prob) * 100.0, 0.0, 100.0)), 1)
    else:
        probs_0 = _softmax(raw_logits[0])
        probs_1 = _softmax(raw_logits[1])
        probs = 0.5 * (probs_0 + probs_1)

        produce_totals: Dict[str, float] = {}
        for idx, lbl in enumerate(classes):
            _, item_key = _parse_class_label(lbl)
            produce_totals[item_key] = produce_totals.get(item_key, 0.0) + float(probs[idx])

        produce_key = max(produce_totals, key=lambda k: produce_totals[k])
        p_fresh_raw = float(probs[classes.index(f"fresh_{produce_key}")])
        p_stale_raw = float(probs[classes.index(f"stale_{produce_key}")])
        pair_total = max(p_fresh_raw + p_stale_raw, 1e-6)

        fresh_prob = p_fresh_raw / pair_total
        stale_prob = p_stale_raw / pair_total
        confidence_pct = round(float(np.clip(max(p_fresh_raw, p_stale_raw) * 100.0, 0.0, 100.0)), 1)

        sorted_indices = np.argsort(probs)[::-1]
        if len(sorted_indices) > 1:
            runner_idx = int(sorted_indices[1])
            runner_prob = float(probs[runner_idx]) * 100.0
            if runner_prob >= 1.0:
                runner_summary = (
                    f"Secondary match: {classes[runner_idx].replace('_', ' ')} ({runner_prob:.1f}%)"
                )

    detected_item = produce_key.replace("_", " ").title()
    freshness_score_pct = round(float(np.clip(fresh_prob * 100.0, 1.0, 99.5)), 1)

    freshness_label, estimated_remaining_hours = _map_freshness_and_hours(
        produce_key=produce_key,
        stale_prob=stale_prob,
        storage_temp_c=storage_temp_c,
    )

    _, ideal_temp_c = _PRODUCE_THERMAL_SPEC.get(produce_key, (110.0, 8.0))
    display_state = (
        "Stale"
        if freshness_label == "Spoiled / Rotten"
        else ("Aging/Markdown" if freshness_label == "Stale / Ripe" else "Fresh")
    )

    visual_cues: List[str] = []
    if constrained_key is not None:
        visual_cues.append(
            f"Locked to {detected_item}: {display_state} ({stale_prob * 100:.1f}% stale vs {fresh_prob * 100:.1f}% fresh across center + 65% inner crops)"
        )
    else:
        visual_cues.append(
            f"Auto-detected {detected_item} as {display_state} ({confidence_pct:.1f}% ensemble confidence; {stale_prob * 100:.1f}% stale vs {fresh_prob * 100:.1f}% fresh)"
        )

    if runner_summary:
        visual_cues.append(runner_summary)

    if storage_temp_c > ideal_temp_c + 4.0:
        visual_cues.append(
            f"Warm display/storage temp ({storage_temp_c:.0f}°C vs {ideal_temp_c:.0f}°C ideal) shortens remaining window"
        )
    else:
        visual_cues.append(
            f"Storage temp ({storage_temp_c:.0f}°C near {ideal_temp_c:.0f}°C target) supports steady shelf life"
        )

    if product_hint and constrained_key is None:
        normalized_hint = product_hint.strip().lower().replace(" ", "_")
        if normalized_hint not in {"", "auto", "auto-detect", "auto_detect"} and normalized_hint != produce_key:
            visual_cues.append(
                f"Hint '{product_hint}' has no binary ONNX head; ran Auto-Detect ({detected_item})"
            )

    decision = compute_routing_decision(
        product_type=produce_key,
        batch_weight_kg=batch_weight_kg,
        remaining_shelf_life_hours=estimated_remaining_hours,
        unit_price_override=unit_price_override,
    )

    return VisionOutput(
        detected_item=detected_item,
        freshness_label=freshness_label,
        freshness_score_pct=freshness_score_pct,
        confidence_pct=confidence_pct,
        estimated_remaining_hours=estimated_remaining_hours,
        visual_cues=visual_cues[:3],
        decision=decision,
    )
