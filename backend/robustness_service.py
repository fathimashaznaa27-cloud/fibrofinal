"""AI Segmentation & Spatial Activation Robustness Testing service.

Evaluates prediction and spatial consistency of the existing loaded Hybrid
U-Net + Swin-inspired model when the uploaded ultrasound image undergoes five
reproducible, controlled image-quality perturbations:
  1. Brightness adjustment (+20 intensity shift)
  2. Contrast adjustment (1.20x around midpoint 128)
  3. Mild Gaussian noise (sigma=8.0, fixed seed=42)
  4. Mild Gaussian blur (5x5 kernel, sigma=1.0)
  5. Reduced resolution (0.5x) followed by bilinear restoration to original size

Important scope note:
- Uses the existing loaded model instance (`model_service`) and its real
  `run_hybrid_spatial_inference()` output for both baseline and perturbations.
- Never modifies the original image or original prediction.
- Metrics measure prediction consistency, NOT diagnostic accuracy or clinical validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import settings
from model_service import UNSUITABLE_REJECTION_MESSAGE, model_service
from region_analysis import (
    _normalize_spatial_map,
    encode_gray_png_data_url,
    encode_rgb_png_data_url,
)

ROBUSTNESS_CONSISTENCY_DISCLAIMER = (
    "These robustness metrics measure prediction and spatial activation consistency under "
    "controlled image perturbations. They do NOT establish diagnostic accuracy or clinical "
    "validation."
)

SALIENCY_PROXY_ROBUSTNESS_NOTE = (
    "Note: Hybrid_UNet_Swin_Final.keras outputs a binary classification score rather than a "
    "pixel-wise segmentation mask. Spatial Dice and IoU values compare thresholded GradientTape "
    "Grad-CAM activation regions (saliency proxy) alongside raw classification score stability."
)


@dataclass(frozen=True)
class PerturbationSpec:
    key: str
    label: str
    description: str
    perturbed_image: Image.Image


def _resize_rgb_for_display(rgb: np.ndarray, max_dim: int = 480) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(h, w) <= max_dim:
        return rgb
    scale = max_dim / float(max(h, w))
    disp_w = max(1, int(round(w * scale)))
    disp_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (disp_w, disp_h), interpolation=cv2.INTER_AREA)


def _render_binary_mask_overlay(
    disp_rgb: np.ndarray, binary_mask: np.ndarray, color_rgb: tuple[int, int, int] = (220, 38, 90)
) -> str:
    h, w = disp_rgb.shape[:2]
    mask = binary_mask
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(
            mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
        )
    fg = mask > 0
    layer = disp_rgb.copy()
    layer[fg] = color_rgb
    blended = cv2.addWeighted(disp_rgb, 0.62, layer, 0.38, 0)
    mask_u8 = np.where(fg, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blended, contours, -1, color_rgb, 2)
    return encode_rgb_png_data_url(_resize_rgb_for_display(blended))


def generate_controlled_variations(
    original_image: Image.Image, *, noise_seed: int = 42
) -> list[PerturbationSpec]:
    """Create 5 reproducible controlled perturbations without mutating original_image."""
    base_rgb = np.array(original_image.convert("RGB"), dtype=np.uint8, copy=True)
    h, w = base_rgb.shape[:2]

    # 1. Brightness adjustment (+20 intensity units)
    bright_rgb = np.clip(base_rgb.astype(np.int16) + 20, 0, 255).astype(np.uint8)

    # 2. Contrast adjustment (alpha=1.20 centered at 128)
    contrast_rgb = np.clip(
        128.0 + 1.20 * (base_rgb.astype(np.float32) - 128.0), 0.0, 255.0
    ).astype(np.uint8)

    # 3. Mild Gaussian noise (reproducible RNG seed, sigma=8.0)
    rng = np.random.default_rng(noise_seed)
    noise = rng.normal(loc=0.0, scale=8.0, size=base_rgb.shape).astype(np.float32)
    noisy_rgb = np.clip(base_rgb.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    # 4. Mild Gaussian blur (5x5 kernel, sigma=1.0)
    blurred_rgb = cv2.GaussianBlur(base_rgb, (5, 5), sigmaX=1.0, sigmaY=1.0)

    # 5. Reduced resolution (0.5x) followed by bilinear restoration to original (w, h)
    down_w = max(2, w // 2)
    down_h = max(2, h // 2)
    downscaled = cv2.resize(base_rgb, (down_w, down_h), interpolation=cv2.INTER_AREA)
    restored_rgb = cv2.resize(downscaled, (w, h), interpolation=cv2.INTER_LINEAR)

    return [
        PerturbationSpec(
            key="brightness",
            label="Brightness Adjustment (+20)",
            description="Uniform +20 intensity shift clipped to [0, 255].",
            perturbed_image=Image.fromarray(bright_rgb, mode="RGB"),
        ),
        PerturbationSpec(
            key="contrast",
            label="Contrast Adjustment (×1.20)",
            description="Linear 1.20× contrast scaling around luminance midpoint 128.",
            perturbed_image=Image.fromarray(contrast_rgb, mode="RGB"),
        ),
        PerturbationSpec(
            key="gaussian_noise",
            label="Mild Gaussian Noise (σ=8)",
            description="Deterministic zero-mean Gaussian noise (σ=8.0, seed=42).",
            perturbed_image=Image.fromarray(noisy_rgb, mode="RGB"),
        ),
        PerturbationSpec(
            key="gaussian_blur",
            label="Mild Gaussian Blur (5×5, σ=1.0)",
            description="Low-pass Gaussian smoothing with 5×5 kernel and σ=1.0.",
            perturbed_image=Image.fromarray(blurred_rgb, mode="RGB"),
        ),
        PerturbationSpec(
            key="resolution_restored",
            label="Reduced Resolution (0.5× → Restored)",
            description="Downsampled 50% via area interpolation and restored to original size.",
            perturbed_image=Image.fromarray(restored_rgb, mode="RGB"),
        ),
    ]


def compute_dice_and_iou(
    baseline_binary: np.ndarray, perturbed_binary: np.ndarray
) -> dict[str, Any]:
    """Compute Dice Similarity Coefficient and IoU after aligning mask dimensions."""
    base_arr = np.asarray(baseline_binary)
    pert_arr = np.asarray(perturbed_binary)

    if base_arr.ndim != 2 or base_arr.size == 0:
        raise ValueError(f"Invalid baseline mask shape: {base_arr.shape}")
    if pert_arr.ndim != 2 or pert_arr.size == 0:
        raise ValueError(f"Invalid perturbed mask shape: {pert_arr.shape}")

    base_h, base_w = base_arr.shape
    if pert_arr.shape != (base_h, base_w):
        pert_arr = cv2.resize(
            (pert_arr > 0).astype(np.uint8),
            (base_w, base_h),
            interpolation=cv2.INTER_NEAREST,
        )

    mask_a = base_arr > 0
    mask_b = pert_arr > 0

    area_a = int(np.sum(mask_a))
    area_b = int(np.sum(mask_b))
    intersection = int(np.sum(np.logical_and(mask_a, mask_b)))
    union = int(np.sum(np.logical_or(mask_a, mask_b)))

    if area_a == 0 and area_b == 0:
        return {
            "dice_score": 1.0,
            "iou_score": 1.0,
            "baseline_pixel_area": 0,
            "perturbed_pixel_area": 0,
            "intersection_pixels": 0,
            "union_pixels": 0,
            "both_empty": True,
            "empty_mask_note": "Both baseline and perturbed masks contain 0 foreground pixels.",
        }

    if area_a == 0 or area_b == 0:
        return {
            "dice_score": 0.0,
            "iou_score": 0.0,
            "baseline_pixel_area": area_a,
            "perturbed_pixel_area": area_b,
            "intersection_pixels": 0,
            "union_pixels": union,
            "both_empty": False,
            "empty_mask_note": (
                "Baseline mask has 0 foreground pixels while perturbed mask is non-empty."
                if area_a == 0
                else "Perturbed mask has 0 foreground pixels while baseline mask is non-empty."
            ),
        }

    dice = (2.0 * intersection) / float(area_a + area_b)
    iou = intersection / float(union)
    return {
        "dice_score": round(float(dice), 4),
        "iou_score": round(float(iou), 4),
        "baseline_pixel_area": area_a,
        "perturbed_pixel_area": area_b,
        "intersection_pixels": intersection,
        "union_pixels": union,
        "both_empty": False,
        "empty_mask_note": None,
    }


def interpret_consistency(
    *,
    dice_score: float | None,
    iou_score: float | None,
    label_consistent: bool,
    both_empty: bool,
) -> str:
    if dice_score is None or iou_score is None:
        return "Inference Failed"
    if both_empty:
        return (
            "Both Masks Empty (Label Stable)"
            if label_consistent
            else "Both Masks Empty (Label Changed)"
        )
    if not label_consistent:
        return "Low Consistency (Label Changed)"
    if dice_score >= 0.85 and iou_score >= 0.75:
        return "High Consistency"
    if dice_score >= 0.65 and iou_score >= 0.50:
        return "Moderate Consistency"
    return "Low Consistency"


def _extract_binary_mask_from_spatial(
    spatial_map: np.ndarray | None,
    *,
    target_shape: tuple[int, int] | None,
    activation_threshold: float,
) -> np.ndarray:
    norm_map = _normalize_spatial_map(spatial_map)
    if target_shape is not None and norm_map.shape != target_shape:
        norm_map = cv2.resize(
            norm_map, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_CUBIC
        )
        norm_map = np.clip(norm_map, 0.0, 1.0)
    return np.where(norm_map >= float(activation_threshold), 255, 0).astype(np.uint8)


def run_robustness_test(
    file_bytes: bytes,
    filename: str,
    *,
    activation_threshold: float | None = None,
) -> dict[str, Any]:
    """Run baseline + 5 controlled perturbations through the existing loaded model instance."""
    if not model_service.models_ready:
        missing = []
        if not model_service.suitability_meta.loaded:
            missing.append(model_service.suitability_meta.error or "Suitability model not loaded")
        if not model_service.hybrid_meta.loaded:
            missing.append(model_service.hybrid_meta.error or "Hybrid model not loaded")
        raise RuntimeError(" | ".join(missing))

    eff_threshold = (
        settings.REGION_ACTIVATION_THRESHOLD
        if activation_threshold is None
        else float(activation_threshold)
    )
    if not (0.0 < eff_threshold < 1.0):
        raise ValueError("activation_threshold must be strictly between 0.0 and 1.0.")

    original_image = model_service.validate_and_decode_image(file_bytes, filename)
    suit_res = model_service.check_suitability(original_image)
    if not suit_res["suitable"]:
        raise ValueError(
            suit_res["domain_reason"]
            or f"{UNSUITABLE_REJECTION_MESSAGE} Robustness testing requires a suitable uterine ultrasound image."
        )

    # Baseline prediction using existing loaded model instance
    baseline_inf = model_service.run_hybrid_spatial_inference(original_image)
    baseline_score = round(float(baseline_inf["model_score"]), 6)
    baseline_label = str(baseline_inf["classification"])
    baseline_source_type = str(baseline_inf["source_type"])
    baseline_disp_rgb = baseline_inf["display_rgb"]
    baseline_gradcam = baseline_inf["gradcam_res"]

    if baseline_inf["spatial_map"] is None:
        raise RuntimeError(
            baseline_gradcam.error
            or "Baseline spatial prediction mask or Grad-CAM activation map could not be computed."
        )

    baseline_h, baseline_w = baseline_disp_rgb.shape[:2]
    baseline_binary = _extract_binary_mask_from_spatial(
        baseline_inf["spatial_map"],
        target_shape=(baseline_h, baseline_w),
        activation_threshold=eff_threshold,
    )
    baseline_area = int(np.sum(baseline_binary > 0))
    baseline_preview = encode_rgb_png_data_url(_resize_rgb_for_display(baseline_disp_rgb))
    baseline_overlay = (
        baseline_gradcam.overlay_data_url
        if baseline_source_type == "gradcam_saliency_proxy" and baseline_gradcam.overlay_data_url
        else _render_binary_mask_overlay(baseline_disp_rgb, baseline_binary)
    )
    baseline_mask_url = encode_gray_png_data_url(baseline_binary)

    is_saliency_proxy = baseline_source_type != "segmentation_mask"
    limitation_note = ROBUSTNESS_CONSISTENCY_DISCLAIMER
    if is_saliency_proxy:
        limitation_note = f"{SALIENCY_PROXY_ROBUSTNESS_NOTE} {ROBUSTNESS_CONSISTENCY_DISCLAIMER}"

    variations = generate_controlled_variations(original_image)
    variation_results: list[dict[str, Any]] = []
    valid_dice_scores: list[float] = []
    valid_iou_scores: list[float] = []
    consistent_label_count = 0

    for spec in variations:
        pert_rgb_disp = _resize_rgb_for_display(
            np.asarray(spec.perturbed_image, dtype=np.uint8)
        )
        pert_preview_url = encode_rgb_png_data_url(pert_rgb_disp)

        try:
            var_inf = model_service.run_hybrid_spatial_inference(spec.perturbed_image)
            var_score = round(float(var_inf["model_score"]), 6)
            var_label = str(var_inf["classification"])
            var_gradcam = var_inf["gradcam_res"]
            label_consistent = var_label == baseline_label

            if var_inf["spatial_map"] is None:
                variation_results.append(
                    {
                        "key": spec.key,
                        "label": spec.label,
                        "description": spec.description,
                        "available": False,
                        "classification": var_label,
                        "model_score": var_score,
                        "score_delta": round(var_score - baseline_score, 6),
                        "label_consistent": label_consistent,
                        "dice_score": None,
                        "iou_score": None,
                        "perturbed_pixel_area": 0,
                        "stability_interpretation": "Spatial Map Unavailable",
                        "empty_mask_note": None,
                        "perturbed_image": pert_preview_url,
                        "prediction_overlay": None,
                        "binary_mask": None,
                        "error": var_gradcam.error
                        or "Spatial map could not be computed for this variation.",
                    }
                )
                continue

            var_binary = _extract_binary_mask_from_spatial(
                var_inf["spatial_map"],
                target_shape=(baseline_h, baseline_w),
                activation_threshold=eff_threshold,
            )
            metrics = compute_dice_and_iou(baseline_binary, var_binary)
            stability = interpret_consistency(
                dice_score=metrics["dice_score"],
                iou_score=metrics["iou_score"],
                label_consistent=label_consistent,
                both_empty=metrics["both_empty"],
            )

            var_overlay = (
                var_gradcam.overlay_data_url
                if baseline_source_type == "gradcam_saliency_proxy"
                and var_gradcam.overlay_data_url
                else _render_binary_mask_overlay(var_inf["display_rgb"], var_binary)
            )

            valid_dice_scores.append(float(metrics["dice_score"]))
            valid_iou_scores.append(float(metrics["iou_score"]))
            if label_consistent:
                consistent_label_count += 1

            variation_results.append(
                {
                    "key": spec.key,
                    "label": spec.label,
                    "description": spec.description,
                    "available": True,
                    "classification": var_label,
                    "model_score": var_score,
                    "score_delta": round(var_score - baseline_score, 6),
                    "label_consistent": label_consistent,
                    "dice_score": metrics["dice_score"],
                    "iou_score": metrics["iou_score"],
                    "perturbed_pixel_area": metrics["perturbed_pixel_area"],
                    "stability_interpretation": stability,
                    "empty_mask_note": metrics["empty_mask_note"],
                    "perturbed_image": pert_preview_url,
                    "prediction_overlay": var_overlay,
                    "binary_mask": encode_gray_png_data_url(var_binary),
                    "error": None,
                }
            )
        except Exception as exc:
            variation_results.append(
                {
                    "key": spec.key,
                    "label": spec.label,
                    "description": spec.description,
                    "available": False,
                    "classification": None,
                    "model_score": None,
                    "score_delta": None,
                    "label_consistent": False,
                    "dice_score": None,
                    "iou_score": None,
                    "perturbed_pixel_area": 0,
                    "stability_interpretation": "Inference Failed",
                    "empty_mask_note": None,
                    "perturbed_image": pert_preview_url,
                    "prediction_overlay": None,
                    "binary_mask": None,
                    "error": f"Inference failed safely: {exc}",
                }
            )

    completed_count = len(valid_dice_scores)
    return {
        "available": True,
        "filename": filename,
        "source_type": baseline_source_type,
        "is_saliency_proxy": is_saliency_proxy,
        "activation_threshold": round(eff_threshold, 4),
        "mask_width": int(baseline_w),
        "mask_height": int(baseline_h),
        "baseline": {
            "label": "Original Baseline",
            "classification": baseline_label,
            "model_score": baseline_score,
            "suitability_score": suit_res["suitability_score"],
            "pixel_area": baseline_area,
            "gradcam_layer_name": baseline_gradcam.layer_name,
            "original_image": baseline_preview,
            "prediction_overlay": baseline_overlay,
            "binary_mask": baseline_mask_url,
        },
        "summary": {
            "total_variations": len(variations),
            "completed_variations": completed_count,
            "mean_dice": round(float(np.mean(valid_dice_scores)), 4)
            if valid_dice_scores
            else None,
            "mean_iou": round(float(np.mean(valid_iou_scores)), 4)
            if valid_iou_scores
            else None,
            "min_dice": round(float(np.min(valid_dice_scores)), 4)
            if valid_dice_scores
            else None,
            "label_consistency_count": consistent_label_count,
        },
        "variations": variation_results,
        "consistency_disclaimer": limitation_note,
    }
