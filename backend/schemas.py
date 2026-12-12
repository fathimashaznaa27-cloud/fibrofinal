"""Pydantic schemas for FibroLens AI FastAPI backend."""

from __future__ import annotations

from pydantic import BaseModel


class RegionCentroid(BaseModel):
    x: float
    y: float


class RegionBoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class DetectedRegion(BaseModel):
    id: str
    index: int
    pixel_area: int
    area_percentage: float
    centroid: RegionCentroid
    bounding_box: RegionBoundingBox
    width: int
    height: int
    color_hex: str
    binary_mask: str


class RegionAnalysisResult(BaseModel):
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
    regions: list[DetectedRegion] = []
    message: str = ""
    limitation_note: str = ""
    error: str | None = None


class RegionRecomputeRequest(BaseModel):
    analysis_id: int
    min_area_px: int = 100
    activation_threshold: float = 0.5


class AnalysisRecord(BaseModel):
    id: int
    filename: str
    image_thumbnail: str | None = None
    suitable: bool
    suitability_score: float | None = None
    classification: str | None = None
    model_score: float | None = None
    gradcam_heatmap: str | None = None
    gradcam_overlay: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_available: bool = False
    gradcam_error: str | None = None
    region_analysis: RegionAnalysisResult | None = None
    explanation: str
    suitability_model_version: str | None = None
    hybrid_model_version: str | None = None
    created_at: str


class AnalyzeResponse(BaseModel):
    suitable: bool
    message: str
    suitability_score: float | None = None
    classification: str | None = None
    model_score: float | None = None
    gradcam_heatmap: str | None = None
    gradcam_overlay: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_available: bool = False
    gradcam_error: str | None = None
    region_analysis: RegionAnalysisResult | None = None
    explanation: str
    disclaimer: str
    analysis: AnalysisRecord | None = None


class InferenceResultResponse(BaseModel):
    suitable: bool
    message: str
    suitability_score: float | None = None
    classification: str | None = None
    model_score: float | None = None
    gradcam_heatmap: str | None = None
    gradcam_overlay: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_available: bool = False
    gradcam_error: str | None = None
    region_analysis: RegionAnalysisResult | None = None
    explanation: str
    disclaimer: str
    image_thumbnail: str | None = None
    suitability_model_version: str | None = None
    hybrid_model_version: str | None = None


class HistoryListResponse(BaseModel):
    total: int
    items: list[AnalysisRecord]


class DashboardStatsResponse(BaseModel):
    total_analyses: int
    suitable_count: int
    unsuitable_count: int
    fibroid_count: int
    non_fibroid_count: int
    recent_analyses: list[AnalysisRecord]
    latest_gradcam: AnalysisRecord | None = None


class HealthResponse(BaseModel):
    status: str
    backend: str
    models_loaded: bool
    suitability_model_loaded: bool
    hybrid_model_loaded: bool
    suitability_model_path: str
    hybrid_model_path: str
    suitability_input_shape: list[int | None] | None = None
    hybrid_input_shape: list[int | None] | None = None
    suitability_preprocess_mode: str | None = None
    hybrid_preprocess_mode: str | None = None
    gradcam_layer_name: str | None = None
    gradcam_ready: bool = False
    error: str | None = None


class EvaluationGraphInfo(BaseModel):
    key: str
    title: str
    filename: str
    available: bool
    url: str | None = None


class PerformanceResponse(BaseModel):
    hybrid: dict
    suitability: dict
    graphs: list[EvaluationGraphInfo]


class RobustnessBaselineResult(BaseModel):
    label: str
    classification: str
    model_score: float
    suitability_score: float
    pixel_area: int
    gradcam_layer_name: str | None = None
    original_image: str
    prediction_overlay: str | None = None
    binary_mask: str


class RobustnessVariationResult(BaseModel):
    key: str
    label: str
    description: str
    available: bool
    classification: str | None = None
    model_score: float | None = None
    score_delta: float | None = None
    label_consistent: bool
    dice_score: float | None = None
    iou_score: float | None = None
    perturbed_pixel_area: int = 0
    stability_interpretation: str
    empty_mask_note: str | None = None
    perturbed_image: str
    prediction_overlay: str | None = None
    binary_mask: str | None = None
    error: str | None = None


class RobustnessSummary(BaseModel):
    total_variations: int
    completed_variations: int
    mean_dice: float | None = None
    mean_iou: float | None = None
    min_dice: float | None = None
    label_consistency_count: int


class RobustnessTestResponse(BaseModel):
    available: bool
    filename: str
    source_type: str
    is_saliency_proxy: bool
    activation_threshold: float
    mask_width: int
    mask_height: int
    baseline: RobustnessBaselineResult
    summary: RobustnessSummary
    variations: list[RobustnessVariationResult]
    consistency_disclaimer: str


class PdfReportRequest(BaseModel):
    analysis_id: int
    original_image_data_url: str | None = None
    robustness_result: RobustnessTestResponse | None = None
