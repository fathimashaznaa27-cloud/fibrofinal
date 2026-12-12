"""Unit tests for FibroLens AI automated PDF report generation."""

from __future__ import annotations

import base64
import io
from datetime import datetime, timezone

import pytest
from PIL import Image

from report_service import REPORT_DISCLAIMER, generate_pdf_report


def _make_data_url(width: int = 80, height: int = 60, color: tuple[int, int, int] = (90, 100, 120)) -> str:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _sample_suitable_record() -> dict:
    thumb = _make_data_url(128, 96, (110, 110, 110))
    return {
        "id": 7,
        "filename": "uterus_sample.png",
        "image_thumbnail": thumb,
        "suitable": True,
        "suitability_score": 0.9412,
        "classification": "Fibroid",
        "model_score": 0.8734,
        "gradcam_heatmap": _make_data_url(128, 96, (180, 70, 50)),
        "gradcam_overlay": _make_data_url(128, 96, (140, 80, 90)),
        "gradcam_layer_name": "conv2d_9",
        "gradcam_available": True,
        "gradcam_error": None,
        "region_analysis": {
            "available": True,
            "source_type": "gradcam_saliency_proxy",
            "is_saliency_proxy": True,
            "activation_threshold": 0.5,
            "min_area_px": 100,
            "image_width": 256,
            "image_height": 256,
            "total_regions": 2,
            "raw_component_count": 3,
            "filtered_out_count": 1,
            "measurement_unit": "pixels",
            "original_mask": _make_data_url(128, 96, (255, 255, 255)),
            "instance_mask": _make_data_url(128, 96, (200, 60, 120)),
            "instance_overlay": _make_data_url(128, 96, (160, 80, 120)),
            "regions": [
                {
                    "id": "Fibroid 1",
                    "index": 1,
                    "pixel_area": 1420,
                    "area_percentage": 2.17,
                    "centroid": {"x": 112.4, "y": 98.2},
                    "bounding_box": {"x": 88, "y": 76, "width": 48, "height": 44},
                    "width": 48,
                    "height": 44,
                    "color_hex": "#E11D48",
                    "binary_mask": _make_data_url(64, 64, (255, 255, 255)),
                },
                {
                    "id": "Fibroid 2",
                    "index": 2,
                    "pixel_area": 610,
                    "area_percentage": 0.93,
                    "centroid": {"x": 180.0, "y": 152.5},
                    "bounding_box": {"x": 165, "y": 140, "width": 30, "height": 25},
                    "width": 30,
                    "height": 25,
                    "color_hex": "#2563EB",
                    "binary_mask": _make_data_url(64, 64, (255, 255, 255)),
                },
            ],
            "message": "Detected 2 connected thresholded regions.",
            "limitation_note": "Connected components represent thresholded regions in pixel units.",
            "error": None,
        },
        "explanation": "Hybrid U-Net + Swin classifier predicted Fibroid with confidence 0.8734.",
        "suitability_model_version": "Ultrasound_Suitability_Checker.keras",
        "hybrid_model_version": "Hybrid_UNet_Swin_Final.keras",
        "created_at": "2026-04-10T10:30:00Z",
    }


def _sample_robustness_result() -> dict:
    thumb = _make_data_url(64, 64, (120, 120, 120))
    return {
        "available": True,
        "filename": "uterus_sample.png",
        "source_type": "gradcam_saliency_proxy",
        "is_saliency_proxy": True,
        "activation_threshold": 0.5,
        "mask_width": 256,
        "mask_height": 256,
        "baseline": {
            "label": "Original Baseline",
            "classification": "Fibroid",
            "model_score": 0.8734,
            "suitability_score": 0.9412,
            "pixel_area": 2030,
            "gradcam_layer_name": "conv2d_9",
            "original_image": thumb,
            "prediction_overlay": thumb,
            "binary_mask": thumb,
        },
        "summary": {
            "total_variations": 5,
            "completed_variations": 5,
            "mean_dice": 0.884,
            "mean_iou": 0.795,
            "min_dice": 0.821,
            "label_consistency_count": 5,
        },
        "variations": [
            {
                "key": "brightness",
                "label": "Brightness (+20)",
                "description": "Mild positive brightness shift (+20 intensity).",
                "available": True,
                "classification": "Fibroid",
                "model_score": 0.869,
                "score_delta": -0.0044,
                "label_consistent": True,
                "dice_score": 0.912,
                "iou_score": 0.838,
                "perturbed_pixel_area": 1990,
                "stability_interpretation": "High Consistency",
                "empty_mask_note": None,
                "perturbed_image": thumb,
                "prediction_overlay": thumb,
                "binary_mask": thumb,
                "error": None,
            },
            {
                "key": "contrast",
                "label": "Contrast (1.20x)",
                "description": "Mild contrast enhancement (alpha=1.20).",
                "available": True,
                "classification": "Fibroid",
                "model_score": 0.861,
                "score_delta": -0.0124,
                "label_consistent": True,
                "dice_score": 0.895,
                "iou_score": 0.81,
                "perturbed_pixel_area": 1950,
                "stability_interpretation": "High Consistency",
                "empty_mask_note": None,
                "perturbed_image": thumb,
                "prediction_overlay": thumb,
                "binary_mask": thumb,
                "error": None,
            },
            {
                "key": "gaussian_noise",
                "label": "Gaussian Noise (sigma=8)",
                "description": "Deterministic zero-mean Gaussian speckle noise.",
                "available": True,
                "classification": "Fibroid",
                "model_score": 0.842,
                "score_delta": -0.0314,
                "label_consistent": True,
                "dice_score": 0.854,
                "iou_score": 0.745,
                "perturbed_pixel_area": 1880,
                "stability_interpretation": "High Consistency",
                "empty_mask_note": None,
                "perturbed_image": thumb,
                "prediction_overlay": thumb,
                "binary_mask": thumb,
                "error": None,
            },
            {
                "key": "gaussian_blur",
                "label": "Gaussian Blur (5x5)",
                "description": "Mild smoothing filter (5x5 kernel, sigma=1.0).",
                "available": True,
                "classification": "Fibroid",
                "model_score": 0.855,
                "score_delta": -0.0184,
                "label_consistent": True,
                "dice_score": 0.881,
                "iou_score": 0.787,
                "perturbed_pixel_area": 1920,
                "stability_interpretation": "High Consistency",
                "empty_mask_note": None,
                "perturbed_image": thumb,
                "prediction_overlay": thumb,
                "binary_mask": thumb,
                "error": None,
            },
            {
                "key": "resolution_restored",
                "label": "Reduced Resolution (0.5x -> 1.0x)",
                "description": "Downsampled to 50% and restored with bilinear interpolation.",
                "available": True,
                "classification": "Fibroid",
                "model_score": 0.831,
                "score_delta": -0.0424,
                "label_consistent": True,
                "dice_score": 0.821,
                "iou_score": 0.696,
                "perturbed_pixel_area": 1840,
                "stability_interpretation": "Moderate Consistency",
                "empty_mask_note": None,
                "perturbed_image": thumb,
                "prediction_overlay": thumb,
                "binary_mask": thumb,
                "error": None,
            },
        ],
        "consistency_disclaimer": (
            "Robustness scores measure prediction consistency under controlled image changes. "
            "They do not establish diagnostic accuracy."
        ),
    }


def test_report_disclaimer_text_is_exact() -> None:
    assert (
        REPORT_DISCLAIMER
        == "This report contains AI-generated image analysis results for academic and research "
        "purposes only. It is not a medical diagnosis and must not replace professional medical "
        "evaluation."
    )


def test_generate_pdf_report_rejects_unsuitable_record() -> None:
    pytest.importorskip("reportlab")
    unsuitable = {
        "id": 1,
        "filename": "non_us.png",
        "suitable": False,
        "classification": None,
    }
    with pytest.raises(ValueError, match="suitable ultrasound analysis"):
        generate_pdf_report(record=unsuitable)


def test_generate_pdf_report_builds_complete_pdf_with_expected_filename() -> None:
    pytest.importorskip("reportlab")
    fixed_dt = datetime(2026, 4, 15, 14, 30, 0, tzinfo=timezone.utc)
    pdf_bytes, filename = generate_pdf_report(
        record=_sample_suitable_record(),
        health={
            "suitability_input_shape": [None, 128, 128, 3],
            "hybrid_input_shape": [None, 256, 256, 3],
        },
        original_image_data_url=_make_data_url(160, 120, (105, 105, 105)),
        robustness_result=_sample_robustness_result(),
        generated_at=fixed_dt,
    )

    assert filename == "FibroLens_Report_2026-04-15.pdf"
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2500
    assert b"%%EOF" in pdf_bytes[-256:]


def test_generate_pdf_report_handles_missing_optional_visuals_and_empty_regions() -> None:
    pytest.importorskip("reportlab")
    minimal_record = {
        "id": 9,
        "filename": "minimal_non_fibroid.png",
        "image_thumbnail": None,
        "suitable": True,
        "suitability_score": 0.91,
        "classification": "Non-Fibroid",
        "model_score": 0.12,
        "gradcam_heatmap": None,
        "gradcam_overlay": None,
        "gradcam_layer_name": None,
        "gradcam_available": False,
        "region_analysis": {
            "available": True,
            "is_saliency_proxy": True,
            "activation_threshold": 0.5,
            "min_area_px": 100,
            "image_width": 256,
            "image_height": 256,
            "total_regions": 0,
            "filtered_out_count": 0,
            "regions": [],
            "message": "No connected regions exceeded the minimum area filter.",
        },
        "explanation": "Non-Fibroid classification with Grad-CAM unavailable.",
        "created_at": "2026-04-15T15:00:00Z",
    }

    pdf_bytes, filename = generate_pdf_report(
        record=minimal_record,
        health=None,
        original_image_data_url=None,
        robustness_result=None,
    )

    assert filename.startswith("FibroLens_Report_")
    assert filename.endswith(".pdf")
    assert pdf_bytes.startswith(b"%PDF-")
