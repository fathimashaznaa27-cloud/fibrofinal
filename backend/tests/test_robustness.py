"""Unit tests for AI Segmentation Robustness Testing calculations and perturbations."""

from __future__ import annotations

import numpy as np
from PIL import Image

from robustness_service import (
    compute_dice_and_iou,
    generate_controlled_variations,
    interpret_consistency,
)


def test_compute_dice_and_iou_exact_and_mismatched_dimensions() -> None:
    # A: 4x4 block (16 px), B: shifted 4x4 block overlapping 2x4 (8 px)
    base = np.zeros((20, 20), dtype=np.uint8)
    base[2:6, 2:6] = 255  # 16 px

    pert = np.zeros((20, 20), dtype=np.uint8)
    pert[2:6, 4:8] = 255  # 16 px, intersection=8, union=24

    res = compute_dice_and_iou(base, pert)
    assert res["baseline_pixel_area"] == 16
    assert res["perturbed_pixel_area"] == 16
    assert res["intersection_pixels"] == 8
    assert res["union_pixels"] == 24
    # Dice = 2*8 / (16+16) = 0.5, IoU = 8 / 24 = 0.3333
    assert res["dice_score"] == 0.5
    assert res["iou_score"] == 0.3333
    assert res["both_empty"] is False

    # Mismatched resolution mask aligns cleanly to baseline shape
    upscaled = np.zeros((40, 40), dtype=np.uint8)
    upscaled[4:12, 4:12] = 255
    identical = compute_dice_and_iou(base, upscaled)
    assert identical["dice_score"] == 1.0
    assert identical["iou_score"] == 1.0


def test_compute_dice_and_iou_empty_masks_safe() -> None:
    empty_a = np.zeros((16, 16), dtype=np.uint8)
    empty_b = np.zeros((16, 16), dtype=np.uint8)
    non_empty = np.zeros((16, 16), dtype=np.uint8)
    non_empty[4:8, 4:8] = 255

    both_empty = compute_dice_and_iou(empty_a, empty_b)
    assert both_empty["dice_score"] == 1.0
    assert both_empty["iou_score"] == 1.0
    assert both_empty["both_empty"] is True
    assert both_empty["empty_mask_note"] is not None

    one_empty = compute_dice_and_iou(empty_a, non_empty)
    assert one_empty["dice_score"] == 0.0
    assert one_empty["iou_score"] == 0.0
    assert one_empty["both_empty"] is False
    assert one_empty["empty_mask_note"] is not None


def test_controlled_variations_are_reproducible_and_non_mutating() -> None:
    arr = np.full((48, 64, 3), 100, dtype=np.uint8)
    arr[10:25, 15:40] = 160
    original = Image.fromarray(arr, mode="RGB")
    original_snapshot = np.asarray(original).copy()

    run_1 = generate_controlled_variations(original)
    run_2 = generate_controlled_variations(original)

    assert np.array_equal(np.asarray(original), original_snapshot)
    assert [v.key for v in run_1] == [
        "brightness",
        "contrast",
        "gaussian_noise",
        "gaussian_blur",
        "resolution_restored",
    ]

    for v1, v2 in zip(run_1, run_2):
        assert v1.perturbed_image.size == original.size
        assert np.array_equal(np.asarray(v1.perturbed_image), np.asarray(v2.perturbed_image))


def test_interpret_consistency_labels() -> None:
    assert interpret_consistency(
        dice_score=0.91, iou_score=0.83, label_consistent=True, both_empty=False
    ) == "High Consistency"
    assert interpret_consistency(
        dice_score=0.72, iou_score=0.56, label_consistent=True, both_empty=False
    ) == "Moderate Consistency"
    assert interpret_consistency(
        dice_score=0.91, iou_score=0.83, label_consistent=False, both_empty=False
    ) == "Low Consistency (Label Changed)"
    assert interpret_consistency(
        dice_score=None, iou_score=None, label_consistent=False, both_empty=False
    ) == "Inference Failed"
