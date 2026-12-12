"""Unit tests for OpenCV connected-component region analysis."""

from __future__ import annotations

import numpy as np

from region_analysis import (
    analyze_connected_regions,
    decode_data_url_to_float_map,
    extract_spatial_mask_from_model_output,
)


def test_multi_region_extraction_geometry_and_noise_filter() -> None:
    mask = np.zeros((120, 140), dtype=np.float32)
    # Region 1: 30x20 rectangle -> 600 px
    mask[10:30, 10:40] = 0.9
    # Region 2: 15x20 rectangle -> 300 px
    mask[60:75, 80:100] = 0.85
    # Noise component: 3x3 -> 9 px (should be filtered when min_area_px=50)
    mask[100:103, 20:23] = 0.95

    original_snapshot = mask.copy()
    base_rgb = np.full((120, 140, 3), 80, dtype=np.uint8)

    result = analyze_connected_regions(
        prediction_map=mask,
        base_rgb=base_rgb,
        source_type="segmentation_mask",
        activation_threshold=0.5,
        min_area_px=50,
    )

    assert np.array_equal(mask, original_snapshot)
    assert result.available is True
    assert result.is_saliency_proxy is False
    assert result.total_regions == 2
    assert result.raw_component_count == 3
    assert result.filtered_out_count == 1
    assert result.measurement_unit == "pixels"
    assert result.original_mask is not None
    assert result.instance_mask is not None
    assert result.instance_overlay is not None

    r1, r2 = result.regions
    assert r1.id == "Fibroid 1"
    assert r1.pixel_area == 600
    assert r1.bounding_box == {"x": 10, "y": 10, "width": 30, "height": 20}
    assert r1.width == 30
    assert r1.height == 20
    assert abs(r1.centroid["x"] - 24.5) < 0.1
    assert abs(r1.centroid["y"] - 19.5) < 0.1
    assert r1.binary_mask.startswith("data:image/png;base64,")

    assert r2.id == "Fibroid 2"
    assert r2.pixel_area == 300
    assert r2.bounding_box == {"x": 80, "y": 60, "width": 20, "height": 15}


def test_touching_regions_are_not_arbitrarily_split() -> None:
    mask = np.zeros((60, 60), dtype=np.float32)
    mask[10:25, 10:25] = 1.0
    mask[20:35, 20:35] = 1.0  # overlaps/touches first block

    result = analyze_connected_regions(
        prediction_map=mask,
        base_rgb=None,
        source_type="segmentation_mask",
        activation_threshold=0.5,
        min_area_px=10,
    )

    assert result.available is True
    assert result.total_regions == 1
    assert result.regions[0].id == "Fibroid 1"


def test_empty_mask_and_invalid_inputs_handled_safely() -> None:
    empty_mask = np.zeros((64, 64), dtype=np.float32)
    res_empty = analyze_connected_regions(
        prediction_map=empty_mask,
        base_rgb=np.zeros((64, 64, 3), dtype=np.uint8),
        source_type="gradcam_saliency_proxy",
        activation_threshold=0.5,
        min_area_px=20,
    )
    assert res_empty.available is True
    assert res_empty.total_regions == 0
    assert res_empty.regions == []
    assert res_empty.is_saliency_proxy is True

    res_none = analyze_connected_regions(prediction_map=None, base_rgb=None)
    assert res_none.available is False
    assert res_none.error is not None

    res_bad_dim = analyze_connected_regions(
        prediction_map=np.ones((10,), dtype=np.float32), base_rgb=None
    )
    assert res_bad_dim.available is False
    assert res_bad_dim.error is not None

    res_nan = analyze_connected_regions(
        prediction_map=np.array([[np.nan, 0.2], [0.3, 0.4]], dtype=np.float32),
        base_rgb=None,
    )
    assert res_nan.available is False
    assert res_nan.error is not None


def test_extract_spatial_mask_from_model_output() -> None:
    scalar_pred = np.array([[0.81]], dtype=np.float32)
    assert extract_spatial_mask_from_model_output(scalar_pred) is None

    seg_pred = np.ones((1, 64, 64, 1), dtype=np.float32)
    extracted = extract_spatial_mask_from_model_output(seg_pred)
    assert extracted is not None
    assert extracted.shape == (64, 64)

    # Round-trip float map encoding
    from region_analysis import encode_float_map_png_data_url

    grad_map = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    decoded = decode_data_url_to_float_map(encode_float_map_png_data_url(grad_map))
    assert decoded.shape == (64, 64)
    assert np.allclose(grad_map, decoded, atol=1.0 / 255.0 + 1e-4)
