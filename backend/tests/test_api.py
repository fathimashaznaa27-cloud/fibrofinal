"""Pytest suite for FibroLens AI FastAPI backend (no-auth research dashboard + Grad-CAM)."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main as backend_main
from config import settings
from database import init_db
from gradcam import GradCamResult
from model_service import UNSUITABLE_REJECTION_MESSAGE, model_service


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_db = tmp_path / "test_fibrolens.db"
    monkeypatch.setattr(settings, "DATABASE_PATH", test_db)
    init_db()

    model_service.suitability_model = None
    model_service.hybrid_model = None
    model_service.suitability_meta.loaded = False
    model_service.hybrid_meta.loaded = False

    with TestClient(backend_main.app) as test_client:
        yield test_client


def _make_png_bytes() -> bytes:
    img = Image.new("RGB", (64, 64), color=(110, 110, 110))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_dashboard_stats_start_empty(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["models_loaded"] is False

    stats = client.get("/api/dashboard/stats")
    assert stats.status_code == 200
    assert stats.json()["total_analyses"] == 0
    assert stats.json()["fibroid_count"] == 0
    assert stats.json()["non_fibroid_count"] == 0


def test_performance_endpoint_returns_real_metrics(client: TestClient) -> None:
    res = client.get("/api/model/performance")
    assert res.status_code == 200
    data = res.json()
    assert data["hybrid"]["accuracy"] == 82.26
    assert data["hybrid"]["auc"] == 92.63
    assert data["hybrid"]["confusion_matrix"] == [[68, 18], [4, 34]]
    assert data["suitability"]["test_split_accuracy"] == 100.0


def test_suitability_gate_skips_hybrid_and_gradcam(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.15]], dtype=np.float32)
    hybrid_mock = MagicMock()

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3

    res = client.post(
        "/api/analyze",
        files={"file": ("reject.png", _make_png_bytes(), "image/png")},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is False
    assert body["message"] == UNSUITABLE_REJECTION_MESSAGE
    assert body["gradcam_available"] is False
    hybrid_mock.predict.assert_not_called()


def test_suitable_scan_runs_hybrid_gradcam_and_updates_stats_and_history(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.92]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.return_value = np.array([[0.81]], dtype=np.float32)

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3

    raw_map = np.zeros((64, 64), dtype=np.float32)
    raw_map[8:24, 8:24] = 0.92   # 16x16 = 256 px (Fibroid 1)
    raw_map[40:44, 40:44] = 0.88 # 4x4 = 16 px (filtered when min_area_px >= 100)
    disp_rgb = np.full((64, 64, 3), 100, dtype=np.uint8)

    fake_gradcam = GradCamResult(
        available=True,
        layer_name="unet_conv_last",
        heatmap_data_url="data:image/png;base64,AAAA",
        overlay_data_url="data:image/png;base64,BBBB",
        raw_heatmap=raw_map,
        display_rgb=disp_rgb,
    )

    with patch("model_service.generate_gradcam", return_value=fake_gradcam):
        res = client.post(
            "/api/analyze",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is True
    assert body["classification"] == "Fibroid"
    assert body["gradcam_available"] is True
    assert body["gradcam_layer_name"] == "unet_conv_last"
    assert body["region_analysis"]["available"] is True
    assert body["region_analysis"]["total_regions"] == 1
    assert body["region_analysis"]["filtered_out_count"] == 1
    assert body["region_analysis"]["regions"][0]["id"] == "Fibroid 1"
    assert body["region_analysis"]["regions"][0]["pixel_area"] == 256

    hist_id = body["analysis"]["id"]
    recompute_res = client.post(
        "/api/analyze/regions",
        json={"analysis_id": hist_id, "min_area_px": 10, "activation_threshold": 0.5},
    )
    assert recompute_res.status_code == 200
    recomputed = recompute_res.json()
    assert recomputed["total_regions"] == 2
    assert recomputed["regions"][1]["id"] == "Fibroid 2"

    stats = client.get("/api/dashboard/stats").json()
    assert stats["total_analyses"] == 1
    assert stats["fibroid_count"] == 1

    del_res = client.delete(f"/api/history/{hist_id}")
    assert del_res.status_code == 200


def test_infer_endpoint_returns_prediction_and_gradcam(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.95]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.return_value = np.array([[0.18]], dtype=np.float32)

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3

    fake_gradcam = GradCamResult(
        available=True,
        layer_name="unet_conv_last",
        heatmap_data_url="data:image/png;base64,AAAA",
        overlay_data_url="data:image/png;base64,BBBB",
    )

    with patch("model_service.generate_gradcam", return_value=fake_gradcam):
        res = client.post(
            "/api/infer",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is True
    assert body["classification"] == "Non-Fibroid"
    assert body["gradcam_available"] is True
    assert body["image_thumbnail"].startswith("data:image/jpeg;base64,")


def test_robustness_test_endpoint_runs_baseline_and_five_variations(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.96]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.side_effect = [
        np.array([[0.82]], dtype=np.float32),  # baseline
        np.array([[0.80]], dtype=np.float32),  # brightness
        np.array([[0.79]], dtype=np.float32),  # contrast
        np.array([[0.76]], dtype=np.float32),  # gaussian_noise
        np.array([[0.75]], dtype=np.float32),  # gaussian_blur
        np.array([[0.77]], dtype=np.float32),  # resolution_restored
    ]

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3

    base_map = np.zeros((64, 64), dtype=np.float32)
    base_map[10:30, 10:30] = 0.90  # 400 px
    pert_map = np.zeros((64, 64), dtype=np.float32)
    pert_map[10:30, 15:35] = 0.90  # overlaps 20x15=300 px -> Dice=0.75, IoU=0.6
    disp_rgb = np.full((64, 64, 3), 100, dtype=np.uint8)

    call_idx = {"count": 0}

    def fake_gradcam(**kwargs):
        idx = call_idx["count"]
        call_idx["count"] += 1
        if idx == 3:
            # Simulate a failed Grad-CAM computation on one perturbation
            return GradCamResult(available=False, error="Simulated Grad-CAM error")
        selected = base_map if idx == 0 else pert_map
        return GradCamResult(
            available=True,
            layer_name="conv2d_9",
            heatmap_data_url="data:image/png;base64,AAAA",
            overlay_data_url="data:image/png;base64,BBBB",
            raw_heatmap=selected,
            display_rgb=disp_rgb,
        )

    with patch("model_service.generate_gradcam", side_effect=fake_gradcam):
        res = client.post(
            "/api/robustness-test",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["available"] is True
    assert body["baseline"]["label"] == "Original Baseline"
    assert body["baseline"]["classification"] == "Fibroid"
    assert body["baseline"]["pixel_area"] == 400
    assert body["summary"]["total_variations"] == 5
    assert body["summary"]["completed_variations"] == 4
    assert body["summary"]["mean_dice"] == 0.75
    assert body["summary"]["mean_iou"] == 0.6
    assert hybrid_mock.predict.call_count == 6
    assert len(body["variations"]) == 5
    assert body["variations"][2]["available"] is False
    assert body["variations"][2]["dice_score"] is None
    assert "consistency" in body["consistency_disclaimer"].lower()


def test_pdf_report_endpoint_returns_404_for_missing_record(client: TestClient) -> None:
    res = client.post("/api/report/pdf", json={"analysis_id": 99999})
    assert res.status_code == 404


def test_pdf_report_endpoint_rejects_unsuitable_scan(client: TestClient) -> None:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.12]], dtype=np.float32)
    hybrid_mock = MagicMock()

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3

    analyze_res = client.post(
        "/api/analyze",
        files={"file": ("reject.png", _make_png_bytes(), "image/png")},
    )
    assert analyze_res.status_code == 200
    hist_id = analyze_res.json()["analysis"]["id"]

    pdf_res = client.post("/api/report/pdf", json={"analysis_id": hist_id})
    assert pdf_res.status_code == 400


def test_pdf_report_endpoint_streams_valid_pdf_download(client: TestClient) -> None:
    pytest.importorskip("reportlab")

    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[0.93]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.return_value = np.array([[0.84]], dtype=np.float32)

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3

    raw_map = np.zeros((64, 64), dtype=np.float32)
    raw_map[10:30, 10:30] = 0.90
    disp_rgb = np.full((64, 64, 3), 100, dtype=np.uint8)

    fake_gradcam = GradCamResult(
        available=True,
        layer_name="conv2d_9",
        heatmap_data_url=None,
        overlay_data_url=None,
        raw_heatmap=raw_map,
        display_rgb=disp_rgb,
    )

    with patch("model_service.generate_gradcam", return_value=fake_gradcam):
        analyze_res = client.post(
            "/api/analyze",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )

    assert analyze_res.status_code == 200
    hist_id = analyze_res.json()["analysis"]["id"]

    pdf_res = client.post(
        "/api/report/pdf",
        json={"analysis_id": hist_id, "robustness_result": None},
    )
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    disposition = pdf_res.headers.get("content-disposition", "")
    assert "attachment;" in disposition
    assert "FibroLens_Report_" in disposition
    assert ".pdf" in disposition
    assert pdf_res.content.startswith(b"%PDF-")


def _configure_loaded_mock_models(suit_score: float = 0.94, hybrid_score: float = 0.85) -> tuple[MagicMock, MagicMock]:
    suit_mock = MagicMock()
    suit_mock.predict.return_value = np.array([[suit_score]], dtype=np.float32)
    hybrid_mock = MagicMock()
    hybrid_mock.predict.return_value = np.array([[hybrid_score]], dtype=np.float32)

    model_service.suitability_model = suit_mock
    model_service.hybrid_model = hybrid_mock
    model_service.suitability_meta.loaded = True
    model_service.suitability_meta.input_height = 64
    model_service.suitability_meta.input_width = 64
    model_service.suitability_meta.input_channels = 3
    model_service.hybrid_meta.loaded = True
    model_service.hybrid_meta.input_height = 64
    model_service.hybrid_meta.input_width = 64
    model_service.hybrid_meta.input_channels = 3
    return suit_mock, hybrid_mock


def test_invalid_image_upload_rejected_across_analyze_and_robustness(client: TestClient) -> None:
    _configure_loaded_mock_models()

    bad_ext = client.post(
        "/api/analyze",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_ext.status_code == 400

    corrupt_png = client.post(
        "/api/analyze",
        files={"file": ("broken.png", b"corrupt-png-bytes", "image/png")},
    )
    assert corrupt_png.status_code == 400

    corrupt_robust = client.post(
        "/api/robustness-test",
        files={"file": ("broken.png", b"corrupt-png-bytes", "image/png")},
    )
    assert corrupt_robust.status_code == 400


def test_empty_spatial_mask_returns_zero_regions_and_valid_pdf(client: TestClient) -> None:
    _configure_loaded_mock_models(suit_score=0.95, hybrid_score=0.22)
    empty_map = np.zeros((64, 64), dtype=np.float32)
    disp_rgb = np.full((64, 64, 3), 90, dtype=np.uint8)

    fake_gradcam = GradCamResult(
        available=True,
        layer_name="conv2d_9",
        heatmap_data_url=None,
        overlay_data_url=None,
        raw_heatmap=empty_map,
        display_rgb=disp_rgb,
    )

    with patch("model_service.generate_gradcam", return_value=fake_gradcam):
        res = client.post(
            "/api/analyze",
            files={"file": ("empty_mask.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["classification"] == "Non-Fibroid"
    assert body["region_analysis"]["available"] is True
    assert body["region_analysis"]["total_regions"] == 0
    assert body["region_analysis"]["regions"] == []

    pytest.importorskip("reportlab")
    pdf_res = client.post("/api/report/pdf", json={"analysis_id": body["analysis"]["id"]})
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF-")


def test_missing_gradcam_preserves_classification_history_and_pdf(client: TestClient) -> None:
    _configure_loaded_mock_models(suit_score=0.95, hybrid_score=0.88)
    missing_gradcam = GradCamResult(
        available=False,
        error="U-Net conv layer unavailable in test graph.",
    )

    with patch("model_service.generate_gradcam", return_value=missing_gradcam):
        res = client.post(
            "/api/analyze",
            files={"file": ("no_gradcam.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["suitable"] is True
    assert body["classification"] == "Fibroid"
    assert body["gradcam_available"] is False
    assert body["region_analysis"]["available"] is False

    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    assert hist_res.json()["total"] == 1

    pytest.importorskip("reportlab")
    pdf_res = client.post("/api/report/pdf", json={"analysis_id": body["analysis"]["id"]})
    assert pdf_res.status_code == 200
    assert pdf_res.content.startswith(b"%PDF-")


def test_robustness_test_handles_variation_exception_and_baseline_failure(client: TestClient) -> None:
    suit_mock, hybrid_mock = _configure_loaded_mock_models()
    hybrid_mock.predict.side_effect = [
        np.array([[0.84]], dtype=np.float32),  # baseline
        np.array([[0.82]], dtype=np.float32),  # brightness
        RuntimeError("Simulated tensor failure"),  # contrast raises
        np.array([[0.80]], dtype=np.float32),  # gaussian_noise
        np.array([[0.79]], dtype=np.float32),  # gaussian_blur
        np.array([[0.81]], dtype=np.float32),  # resolution_restored
    ]

    map_arr = np.zeros((64, 64), dtype=np.float32)
    map_arr[12:28, 12:28] = 0.9
    disp_rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
    ok_gradcam = GradCamResult(
        available=True,
        layer_name="conv2d_9",
        heatmap_data_url="data:image/png;base64,AAAA",
        overlay_data_url="data:image/png;base64,BBBB",
        raw_heatmap=map_arr,
        display_rgb=disp_rgb,
    )

    with patch("model_service.generate_gradcam", return_value=ok_gradcam):
        res = client.post(
            "/api/robustness-test",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["summary"]["completed_variations"] == 4
    assert body["variations"][1]["available"] is False
    assert body["variations"][1]["stability_interpretation"] == "Inference Failed"
    assert body["variations"][1]["dice_score"] is None
    assert "Inference failed safely" in (body["variations"][1]["error"] or "")

    # If baseline spatial map fails, endpoint should return 503 safely
    hybrid_mock.predict.side_effect = None
    hybrid_mock.predict.return_value = np.array([[0.84]], dtype=np.float32)
    with patch(
        "model_service.generate_gradcam",
        return_value=GradCamResult(available=False, error="Baseline spatial failure"),
    ):
        fail_res = client.post(
            "/api/robustness-test",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )
    assert fail_res.status_code == 503


def test_pdf_report_endpoint_handles_runtime_and_unexpected_failures(client: TestClient) -> None:
    _configure_loaded_mock_models(suit_score=0.95, hybrid_score=0.83)
    raw_map = np.zeros((64, 64), dtype=np.float32)
    raw_map[10:26, 10:26] = 0.9
    disp_rgb = np.full((64, 64, 3), 100, dtype=np.uint8)
    fake_gradcam = GradCamResult(
        available=True,
        layer_name="conv2d_9",
        heatmap_data_url=None,
        overlay_data_url=None,
        raw_heatmap=raw_map,
        display_rgb=disp_rgb,
    )

    with patch("model_service.generate_gradcam", return_value=fake_gradcam):
        analyze_res = client.post(
            "/api/analyze",
            files={"file": ("scan.png", _make_png_bytes(), "image/png")},
        )
    hist_id = analyze_res.json()["analysis"]["id"]

    with patch("main.generate_pdf_report", side_effect=RuntimeError("ReportLab missing")):
        res_503 = client.post("/api/report/pdf", json={"analysis_id": hist_id})
    assert res_503.status_code == 503
    assert "ReportLab missing" in res_503.json()["detail"]

    with patch("main.generate_pdf_report", side_effect=OSError("Stream write error")):
        res_500 = client.post("/api/report/pdf", json={"analysis_id": hist_id})
    assert res_500.status_code == 500
    assert "PDF report generation failed safely" in res_500.json()["detail"]



