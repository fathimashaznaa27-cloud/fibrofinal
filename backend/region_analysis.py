"""OpenCV connected-component instance analysis on real model spatial outputs.

Identifies separate disconnected foreground regions in a binary segmentation mask
(or, when the loaded model outputs binary classification only, a thresholded
Grad-CAM saliency activation map), assigns unique IDs (Fibroid 1, Fibroid 2, ...),
generates individual binary masks and a colour-coded instance overlay, and computes
pixel-space geometry (area, centroid, bounding box, width, height) with a
configurable minimum-area noise filter.

Important limitations:
- Connected components represent disconnected predicted regions, not confirmed
  individual biological fibroids.
- Touching regions are never arbitrarily split.
- All measurements are strictly in pixel units (never mm or cm).
- The original mask/heatmap is preserved unmodified.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


# High-contrast RGB palette (distinct from background and readable over ultrasound)
REGION_COLOR_PALETTE_RGB: list[tuple[int, int, int]] = [
    (220, 38, 90),    # Crimson / Burgundy accent
    (20, 184, 166),   # Teal
    (245, 158, 11),   # Amber
    (99, 102, 241),   # Indigo
    (34, 197, 94),    # Emerald
    (236, 72, 153),   # Rose Pink
    (56, 189, 248),   # Sky Blue
    (168, 85, 247),   # Violet
    (249, 115, 22),   # Orange
    (132, 204, 22),   # Lime
]

CONNECTED_COMPONENT_LIMITATION_NOTE = (
    "Connected component analysis identifies separate disconnected predicted foreground "
    "regions rather than confirmed individual biological fibroids. Touching or overlapping "
    "lesions remain merged in a single component and are not arbitrarily split. All geometric "
    "measurements (area, centroid, bounding box, width, height) are reported strictly in "
    "image pixels without physical calibration (mm/cm)."
)

SALIENCY_PROXY_LIMITATION_NOTE = (
    "Note: Hybrid_UNet_Swin_Final.keras outputs a binary classification score rather than a "
    "pixel-wise segmentation mask. Accordingly, these foreground regions are derived by "
    "thresholding the real TensorFlow GradientTape Grad-CAM activation map from the U-Net "
    "encoder branch (saliency proxy), not an anatomical segmentation decoder."
)


@dataclass
class DetectedRegionData:
    id: str
    index: int
    pixel_area: int
    area_percentage: float
    centroid: dict[str, float]
    bounding_box: dict[str, int]
    width: int
    height: int
    color_hex: str
    binary_mask: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "index": self.index,
            "pixel_area": self.pixel_area,
            "area_percentage": self.area_percentage,
            "centroid": self.centroid,
            "bounding_box": self.bounding_box,
            "width": self.width,
            "height": self.height,
            "color_hex": self.color_hex,
            "binary_mask": self.binary_mask,
        }


@dataclass
class RegionAnalysisData:
    available: bool
    source_type: str
    is_saliency_proxy: bool
    activation_threshold: float
    min_area_px: int
    image_width: int = 0
    image_height: int = 0
    total_regions: int = 0
    raw_component_count: int = 0
    filtered_out_count: int = 0
    measurement_unit: str = "pixels"
    original_mask: str | None = None
    instance_mask: str | None = None
    instance_overlay: str | None = None
    regions: list[DetectedRegionData] = field(default_factory=list)
    message: str = ""
    limitation_note: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "source_type": self.source_type,
            "is_saliency_proxy": self.is_saliency_proxy,
            "activation_threshold": self.activation_threshold,
            "min_area_px": self.min_area_px,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "total_regions": self.total_regions,
            "raw_component_count": self.raw_component_count,
            "filtered_out_count": self.filtered_out_count,
            "measurement_unit": self.measurement_unit,
            "original_mask": self.original_mask,
            "instance_mask": self.instance_mask,
            "instance_overlay": self.instance_overlay,
            "regions": [r.to_dict() for r in self.regions],
            "message": self.message,
            "limitation_note": self.limitation_note,
            "error": self.error,
        }


def encode_rgb_png_data_url(rgb_array: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("OpenCV failed to encode RGB PNG image.")
    return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"


def encode_gray_png_data_url(gray_array: np.ndarray) -> str:
    ok, encoded = cv2.imencode(".png", gray_array)
    if not ok:
        raise RuntimeError("OpenCV failed to encode grayscale PNG image.")
    return f"data:image/png;base64,{base64.b64encode(encoded.tobytes()).decode('ascii')}"


def encode_float_map_png_data_url(float_map: np.ndarray) -> str:
    clipped = np.clip(np.asarray(float_map, dtype=np.float32), 0.0, 1.0)
    uint8_map = np.round(clipped * 255.0).astype(np.uint8)
    return encode_gray_png_data_url(uint8_map)


def decode_data_url_to_rgb(data_url: str) -> np.ndarray:
    if not data_url or "," not in data_url:
        raise ValueError("Invalid image data URL.")
    _, encoded = data_url.split(",", 1)
    raw = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode RGB image data URL.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_data_url_to_float_map(data_url: str) -> np.ndarray:
    if not data_url or "," not in data_url:
        raise ValueError("Invalid activation map data URL.")
    _, encoded = data_url.split(",", 1)
    raw = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    gray = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Could not decode grayscale activation map data URL.")
    return (gray.astype(np.float32) / 255.0)


def extract_spatial_mask_from_model_output(raw_prediction: Any) -> np.ndarray | None:
    """Inspect a Keras model prediction for a real 2D spatial segmentation mask.

    Returns a 2D float32 array (H, W) when an actual spatial mask head exists
    (shape (B, H, W) or (B, H, W, C) with H>=4 and W>=4). Returns None for
    scalar/vector classification-only models.
    """
    candidates = list(raw_prediction) if isinstance(raw_prediction, (list, tuple)) else [raw_prediction]
    for item in candidates:
        arr = np.asarray(item)
        if arr.ndim == 4 and arr.shape[1] >= 4 and arr.shape[2] >= 4:
            mask = arr[0]
            if mask.shape[-1] == 1:
                return mask[..., 0].astype(np.float32)
            # Multi-class mask: take foreground probability (channel 1 if binary-2ch, else max fg)
            if mask.shape[-1] == 2:
                return mask[..., 1].astype(np.float32)
            return np.max(mask[..., 1:], axis=-1).astype(np.float32)
        if arr.ndim == 3 and arr.shape[1] >= 4 and arr.shape[2] >= 4:
            return arr[0].astype(np.float32)
    return None


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _normalize_spatial_map(raw_map: Any) -> np.ndarray:
    if raw_map is None:
        raise ValueError("Prediction mask or activation map is missing (None).")

    arr = np.asarray(raw_map, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Prediction mask or activation map is empty.")

    arr = np.squeeze(arr)
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[-1] == 2:
            arr = arr[..., 1]
        elif arr.shape[-1] in {3, 4}:
            arr = arr[..., 0]
        else:
            raise ValueError(f"Unsupported 3D mask shape after squeeze: {arr.shape}")

    if arr.ndim != 2:
        raise ValueError(f"Mask must be 2D after squeezing singleton dimensions; got shape {arr.shape}.")

    h, w = arr.shape
    if h < 2 or w < 2:
        raise ValueError(f"Invalid mask spatial dimensions ({h}x{w}); minimum 2x2 required.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Mask contains NaN or infinite values.")

    # Handle 0..255 uint8-scaled masks cleanly without mutating the caller's array
    max_val = float(np.max(arr))
    min_val = float(np.min(arr))
    if min_val >= 0.0 and max_val > 1.0 and max_val <= 255.0:
        arr = arr / 255.0
    elif min_val < 0.0 or max_val > 1.0:
        # Sigmoid/logit fallback if unnormalized
        arr = 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0)))

    return np.array(arr, dtype=np.float32, copy=True)


def analyze_connected_regions(
    *,
    prediction_map: np.ndarray | None,
    base_rgb: np.ndarray | None,
    source_type: str = "gradcam_saliency_proxy",
    activation_threshold: float = 0.5,
    min_area_px: int = 100,
    overlay_alpha: float = 0.48,
) -> RegionAnalysisData:
    """Run OpenCV connected component analysis on a prediction mask or activation map."""
    is_saliency_proxy = source_type != "segmentation_mask"
    limitation_note = CONNECTED_COMPONENT_LIMITATION_NOTE
    if is_saliency_proxy:
        limitation_note = f"{SALIENCY_PROXY_LIMITATION_NOTE} {CONNECTED_COMPONENT_LIMITATION_NOTE}"

    if not (0.0 < float(activation_threshold) < 1.0):
        return RegionAnalysisData(
            available=False,
            source_type=source_type,
            is_saliency_proxy=is_saliency_proxy,
            activation_threshold=float(activation_threshold),
            min_area_px=int(min_area_px),
            limitation_note=limitation_note,
            error="activation_threshold must be strictly between 0.0 and 1.0.",
        )

    if int(min_area_px) < 0:
        return RegionAnalysisData(
            available=False,
            source_type=source_type,
            is_saliency_proxy=is_saliency_proxy,
            activation_threshold=float(activation_threshold),
            min_area_px=int(min_area_px),
            limitation_note=limitation_note,
            error="min_area_px must be zero or greater.",
        )

    try:
        norm_map = _normalize_spatial_map(prediction_map)
    except ValueError as exc:
        return RegionAnalysisData(
            available=False,
            source_type=source_type,
            is_saliency_proxy=is_saliency_proxy,
            activation_threshold=float(activation_threshold),
            min_area_px=int(min_area_px),
            limitation_note=limitation_note,
            error=str(exc),
        )

    map_h, map_w = norm_map.shape

    # Validate or construct RGB canvas without mutating caller's image
    if base_rgb is not None:
        base_arr = np.asarray(base_rgb)
        if base_arr.ndim != 3 or base_arr.shape[2] != 3 or base_arr.shape[0] < 2 or base_arr.shape[1] < 2:
            return RegionAnalysisData(
                available=False,
                source_type=source_type,
                is_saliency_proxy=is_saliency_proxy,
                activation_threshold=float(activation_threshold),
                min_area_px=int(min_area_px),
                limitation_note=limitation_note,
                error=f"Invalid base RGB image dimensions: {base_arr.shape}. Expected (H, W, 3).",
            )
        disp_rgb = np.array(base_arr, dtype=np.uint8, copy=True)
        target_h, target_w = disp_rgb.shape[:2]
        if (map_h, map_w) != (target_h, target_w):
            interp = cv2.INTER_NEAREST if source_type == "segmentation_mask" else cv2.INTER_CUBIC
            norm_map = cv2.resize(norm_map, (target_w, target_h), interpolation=interp)
            norm_map = np.clip(norm_map, 0.0, 1.0)
    else:
        target_h, target_w = map_h, map_w
        gray_bg = np.round(norm_map * 120.0).astype(np.uint8)
        disp_rgb = np.stack([gray_bg, gray_bg, gray_bg], axis=-1)

    # Preserve original binary mask untouched
    original_binary = np.where(norm_map >= float(activation_threshold), 255, 0).astype(np.uint8)
    original_mask_url = encode_gray_png_data_url(original_binary)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        original_binary, connectivity=8
    )
    raw_component_count = max(0, int(num_labels) - 1)

    candidates: list[tuple[int, int, int, int, int, float, float, int]] = []
    filtered_out_count = 0

    for label_idx in range(1, int(num_labels)):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < int(min_area_px):
            filtered_out_count += 1
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[label_idx][0]), float(centroids[label_idx][1])
        candidates.append((area, x, y, w, h, cx, cy, label_idx))

    # Deterministic order: largest region first, then top-to-bottom, left-to-right
    candidates.sort(key=lambda item: (-item[0], item[2], item[1]))

    instance_mask_rgb = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    color_layer_rgb = disp_rgb.copy()
    regions: list[DetectedRegionData] = []
    total_pixels = float(target_h * target_w)

    for idx, (area, x, y, w, h, cx, cy, label_idx) in enumerate(candidates, start=1):
        color_rgb = REGION_COLOR_PALETTE_RGB[(idx - 1) % len(REGION_COLOR_PALETTE_RGB)]
        region_id = f"Fibroid {idx}"

        component_mask_bool = labels == label_idx
        component_mask_u8 = np.where(component_mask_bool, 255, 0).astype(np.uint8)

        instance_mask_rgb[component_mask_bool] = color_rgb
        color_layer_rgb[component_mask_bool] = color_rgb

        regions.append(
            DetectedRegionData(
                id=region_id,
                index=idx,
                pixel_area=area,
                area_percentage=round((100.0 * area) / total_pixels, 2),
                centroid={"x": round(cx, 2), "y": round(cy, 2)},
                bounding_box={"x": x, "y": y, "width": w, "height": h},
                width=w,
                height=h,
                color_hex=_rgb_to_hex(color_rgb),
                binary_mask=encode_gray_png_data_url(component_mask_u8),
            )
        )

    clamped_alpha = min(max(float(overlay_alpha), 0.1), 0.85)
    overlay_rgb = cv2.addWeighted(
        disp_rgb, 1.0 - clamped_alpha, color_layer_rgb, clamped_alpha, 0
    )

    # Draw crisp contours, centroids, and Fibroid N labels on the overlay
    for idx, (_, x, y, w, h, cx, cy, label_idx) in enumerate(candidates, start=1):
        color_rgb = REGION_COLOR_PALETTE_RGB[(idx - 1) % len(REGION_COLOR_PALETTE_RGB)]
        component_mask_u8 = np.where(labels == label_idx, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(
            component_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay_rgb, contours, -1, color_rgb, 2)
        cv2.circle(overlay_rgb, (int(round(cx)), int(round(cy))), 3, (255, 255, 255), -1)

        label_text = f"Fibroid {idx}"
        text_x = max(4, min(x, target_w - 88))
        text_y = y - 6 if y > 20 else min(target_h - 6, y + h + 16)
        cv2.putText(
            overlay_rgb,
            label_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay_rgb,
            label_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            color_rgb,
            1,
            cv2.LINE_AA,
        )

    if raw_component_count == 0:
        message = (
            "No foreground pixels exceeded the configured activation threshold; "
            "0 connected regions detected."
        )
    elif not regions:
        message = (
            f"All {raw_component_count} raw connected component(s) were smaller than the "
            f"minimum-area noise filter ({int(min_area_px)} px); 0 regions retained."
        )
    else:
        message = (
            f"Detected {len(regions)} connected foreground region(s) "
            f"(filtered out {filtered_out_count} component(s) below {int(min_area_px)} px)."
        )

    return RegionAnalysisData(
        available=True,
        source_type=source_type,
        is_saliency_proxy=is_saliency_proxy,
        activation_threshold=round(float(activation_threshold), 4),
        min_area_px=int(min_area_px),
        image_width=int(target_w),
        image_height=int(target_h),
        total_regions=len(regions),
        raw_component_count=raw_component_count,
        filtered_out_count=filtered_out_count,
        measurement_unit="pixels",
        original_mask=original_mask_url,
        instance_mask=encode_rgb_png_data_url(instance_mask_rgb),
        instance_overlay=encode_rgb_png_data_url(overlay_rgb),
        regions=regions,
        message=message,
        limitation_note=limitation_note,
    )
