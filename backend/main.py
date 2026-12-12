"""FastAPI entry point for FibroLens AI backend."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from config import settings
from database import get_db, init_db
from model_service import model_service
from models import (
    create_analysis,
    delete_analysis_by_id,
    get_analysis_by_id,
    get_analysis_spatial_source,
    get_dashboard_stats,
    list_analyses,
    update_analysis_region_result,
)
from performance import get_performance_payload, resolve_evaluation_graph_path
from region_analysis import (
    analyze_connected_regions,
    decode_data_url_to_float_map,
    decode_data_url_to_rgb,
)
from report_service import generate_pdf_report
from robustness_service import run_robustness_test
from schemas import (
    AnalysisRecord,
    AnalyzeResponse,
    DashboardStatsResponse,
    HealthResponse,
    HistoryListResponse,
    InferenceResultResponse,
    PdfReportRequest,
    PerformanceResponse,
    RegionAnalysisResult,
    RegionRecomputeRequest,
    RobustnessTestResponse,
)

RESEARCH_DISCLAIMER = (
    "FibroLens AI is an academic research prototype, not a clinically validated diagnostic "
    "system. Results and Grad-CAM heatmaps are for research and educational purposes only "
    "and must not replace assessment by a qualified healthcare professional."
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    model_service.load_models()
    yield


app = FastAPI(
    title="FibroLens AI Backend",
    description="Hybrid U-Net + Swin-Inspired Deep Learning with Explainable AI API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
    expose_headers=["Content-Disposition"],
)


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(**model_service.health_payload())


@app.get("/api/dashboard/stats", response_model=DashboardStatsResponse)
def dashboard_stats() -> DashboardStatsResponse:
    with get_db() as conn:
        stats = get_dashboard_stats(conn)
    return DashboardStatsResponse(**stats)


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_ultrasound(
    file: UploadFile = File(...),
    min_area_px: int | None = Query(default=None, ge=0),
    activation_threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
) -> AnalyzeResponse:
    if not model_service.models_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Trained Keras models are not loaded on the backend. "
                "Place Ultrasound_Suitability_Checker.keras and Hybrid_UNet_Swin_Final.keras "
                "in backend/deployment_models/ and restart FastAPI."
            ),
        )

    file_bytes = await file.read()
    filename = file.filename or "ultrasound.png"

    try:
        result = model_service.analyze_image(
            file_bytes,
            filename,
            min_region_area_px=min_area_px,
            region_activation_threshold=activation_threshold,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed safely: {exc}",
        ) from exc

    with get_db() as conn:
        record = create_analysis(
            conn,
            filename=filename,
            image_thumbnail=result["image_thumbnail"],
            suitable=result["suitable"],
            suitability_score=result["suitability_score"],
            classification=result["classification"],
            model_score=result["model_score"],
            gradcam_heatmap=result["gradcam_heatmap"],
            gradcam_overlay=result["gradcam_overlay"],
            gradcam_layer_name=result["gradcam_layer_name"],
            gradcam_available=result["gradcam_available"],
            gradcam_error=result["gradcam_error"],
            explanation=result["explanation"],
            suitability_model_version=result["suitability_model_version"],
            hybrid_model_version=result["hybrid_model_version"],
            region_analysis=result.get("region_analysis"),
            activation_map_png=result.get("activation_map_png"),
            activation_source_type=result.get("activation_source_type"),
        )

    return AnalyzeResponse(
        suitable=result["suitable"],
        message=result["message"],
        suitability_score=result["suitability_score"],
        classification=result["classification"],
        model_score=result["model_score"],
        gradcam_heatmap=result["gradcam_heatmap"],
        gradcam_overlay=result["gradcam_overlay"],
        gradcam_layer_name=result["gradcam_layer_name"],
        gradcam_available=result["gradcam_available"],
        gradcam_error=result["gradcam_error"],
        region_analysis=result.get("region_analysis"),
        explanation=result["explanation"],
        disclaimer=RESEARCH_DISCLAIMER,
        analysis=AnalysisRecord(**record),
    )


@app.post("/api/infer", response_model=InferenceResultResponse)
async def infer_ultrasound(
    file: UploadFile = File(...),
    min_area_px: int | None = Query(default=None, ge=0),
    activation_threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
) -> InferenceResultResponse:
    """Stateless inference + Grad-CAM + connected-component endpoint."""
    if not model_service.models_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Trained Keras models are not loaded on the Python AI service. "
                "Place Ultrasound_Suitability_Checker.keras and Hybrid_UNet_Swin_Final.keras "
                "in backend/deployment_models/ and restart FastAPI."
            ),
        )

    file_bytes = await file.read()
    filename = file.filename or "ultrasound.png"

    try:
        result = model_service.analyze_image(
            file_bytes,
            filename,
            min_region_area_px=min_area_px,
            region_activation_threshold=activation_threshold,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed safely: {exc}",
        ) from exc

    return InferenceResultResponse(
        suitable=result["suitable"],
        message=result["message"],
        suitability_score=result["suitability_score"],
        classification=result["classification"],
        model_score=result["model_score"],
        gradcam_heatmap=result["gradcam_heatmap"],
        gradcam_overlay=result["gradcam_overlay"],
        gradcam_layer_name=result["gradcam_layer_name"],
        gradcam_available=result["gradcam_available"],
        gradcam_error=result["gradcam_error"],
        region_analysis=result.get("region_analysis"),
        explanation=result["explanation"],
        disclaimer=RESEARCH_DISCLAIMER,
        image_thumbnail=result["image_thumbnail"],
        suitability_model_version=result["suitability_model_version"],
        hybrid_model_version=result["hybrid_model_version"],
    )


@app.post("/api/analyze/regions", response_model=RegionAnalysisResult)
def recompute_regions(payload: RegionRecomputeRequest) -> RegionAnalysisResult:
    """Recompute connected components with an updated min_area_px or threshold on a saved scan."""
    if payload.min_area_px < 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="min_area_px must be zero or greater.",
        )
    if not (0.0 < payload.activation_threshold < 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="activation_threshold must be strictly between 0.0 and 1.0.",
        )

    with get_db() as conn:
        source = get_analysis_spatial_source(conn, payload.analysis_id)
        if not source:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Analysis record not found.",
            )
        if not source["suitable"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Region analysis is unavailable for scans that failed suitability screening.",
            )
        if not source["activation_map_png"]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "No stored spatial prediction mask or Grad-CAM activation map exists for this "
                    "record. Re-analyze the ultrasound image to compute connected regions."
                ),
            )

        try:
            float_map = decode_data_url_to_float_map(source["activation_map_png"])
            base_rgb = (
                decode_data_url_to_rgb(source["image_thumbnail"])
                if source["image_thumbnail"]
                else None
            )
            if base_rgb is not None and base_rgb.shape[:2] != float_map.shape[:2]:
                import cv2

                base_rgb = cv2.resize(
                    base_rgb,
                    (float_map.shape[1], float_map.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Could not decode stored spatial map: {exc}",
            ) from exc

        region_res = analyze_connected_regions(
            prediction_map=float_map,
            base_rgb=base_rgb,
            source_type=source["activation_source_type"] or "gradcam_saliency_proxy",
            activation_threshold=payload.activation_threshold,
            min_area_px=payload.min_area_px,
        )
        region_dict = region_res.to_dict()
        update_analysis_region_result(conn, payload.analysis_id, region_dict)

    return RegionAnalysisResult(**region_dict)


@app.post("/api/robustness-test", response_model=RobustnessTestResponse)
async def robustness_test(
    file: UploadFile = File(...),
    activation_threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
) -> RobustnessTestResponse:
    """Evaluate model consistency across 5 controlled perturbations against the baseline scan."""
    if not model_service.models_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Trained Keras models are not loaded on the backend. "
                "Place Ultrasound_Suitability_Checker.keras and Hybrid_UNet_Swin_Final.keras "
                "in backend/deployment_models/ and restart FastAPI."
            ),
        )

    file_bytes = await file.read()
    filename = file.filename or "ultrasound.png"

    try:
        result = run_robustness_test(
            file_bytes,
            filename,
            activation_threshold=activation_threshold,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Robustness testing failed safely: {exc}",
        ) from exc

    return RobustnessTestResponse(**result)


@app.post("/api/report/pdf")
def download_pdf_report(payload: PdfReportRequest) -> Response:
    """Generate and stream a downloadable academic PDF report for a successful analysis."""
    with get_db() as conn:
        record = get_analysis_by_id(conn, payload.analysis_id)

    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis record not found.",
        )

    if not record.get("suitable") or not record.get("classification"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PDF reports can only be generated after a successful suitable ultrasound analysis.",
        )

    try:
        pdf_bytes, report_filename = generate_pdf_report(
            record=record,
            health=model_service.health_payload(),
            original_image_data_url=payload.original_image_data_url,
            robustness_result=(
                payload.robustness_result.model_dump()
                if payload.robustness_result is not None
                else None
            ),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"PDF report generation failed safely: {exc}",
        ) from exc

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{report_filename}"',
        },
    )


@app.get("/api/history", response_model=HistoryListResponse)
def get_history() -> HistoryListResponse:
    with get_db() as conn:
        items = list_analyses(conn)
    return HistoryListResponse(
        total=len(items),
        items=[AnalysisRecord(**item) for item in items],
    )


@app.get("/api/history/{analysis_id}", response_model=AnalysisRecord)
def get_history_item(analysis_id: int) -> AnalysisRecord:
    with get_db() as conn:
        record = get_analysis_by_id(conn, analysis_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis record not found.",
        )
    return AnalysisRecord(**record)


@app.delete("/api/history/{analysis_id}")
def delete_history_item(analysis_id: int) -> dict[str, str]:
    with get_db() as conn:
        deleted = delete_analysis_by_id(conn, analysis_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analysis record not found.",
        )
    return {"message": "Analysis record deleted."}


@app.get("/api/model/performance", response_model=PerformanceResponse)
def model_performance() -> PerformanceResponse:
    return PerformanceResponse(**get_performance_payload())


@app.get("/api/model/performance/image/{filename}")
def model_performance_image(filename: str) -> FileResponse:
    resolved = resolve_evaluation_graph_path(filename)
    if not resolved:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation graph file not found.",
        )
    return FileResponse(resolved, media_type="image/png")
