export type AppPage =
  | 'overview'
  | 'new-analysis'
  | 'history'
  | 'performance'
  | 'explainable-ai'
  | 'about'
  | 'results';

export interface RegionCentroid {
  x: number;
  y: number;
}

export interface RegionBoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface DetectedRegion {
  id: string;
  index: number;
  pixel_area: number;
  area_percentage: number;
  centroid: RegionCentroid;
  bounding_box: RegionBoundingBox;
  width: number;
  height: number;
  color_hex: string;
  binary_mask: string;
}

export interface RegionAnalysisResult {
  available: boolean;
  source_type: string;
  is_saliency_proxy: boolean;
  activation_threshold: number;
  min_area_px: number;
  image_width: number;
  image_height: number;
  total_regions: number;
  raw_component_count: number;
  filtered_out_count: number;
  measurement_unit: string;
  original_mask: string | null;
  instance_mask: string | null;
  instance_overlay: string | null;
  regions: DetectedRegion[];
  message: string;
  limitation_note: string;
  error: string | null;
}

export interface RegionRecomputeRequest {
  analysis_id: number;
  min_area_px: number;
  activation_threshold: number;
}

export interface AnalysisRecord {
  id: number;
  filename: string;
  image_thumbnail: string | null;
  suitable: boolean;
  suitability_score: number | null;
  classification: 'Fibroid' | 'Non-Fibroid' | null;
  model_score: number | null;
  gradcam_heatmap: string | null;
  gradcam_overlay: string | null;
  gradcam_layer_name: string | null;
  gradcam_available: boolean;
  gradcam_error: string | null;
  region_analysis?: RegionAnalysisResult | null;
  explanation: string;
  suitability_model_version: string | null;
  hybrid_model_version: string | null;
  created_at: string;
}

export interface AnalyzeResponse {
  suitable: boolean;
  message: string;
  suitability_score: number | null;
  classification: 'Fibroid' | 'Non-Fibroid' | null;
  model_score: number | null;
  gradcam_heatmap: string | null;
  gradcam_overlay: string | null;
  gradcam_layer_name: string | null;
  gradcam_available: boolean;
  gradcam_error: string | null;
  region_analysis?: RegionAnalysisResult | null;
  explanation: string;
  disclaimer: string;
  analysis: AnalysisRecord | null;
}

export interface HistoryListResponse {
  total: number;
  items: AnalysisRecord[];
}

export interface DashboardStats {
  total_analyses: number;
  suitable_count: number;
  unsuitable_count: number;
  fibroid_count: number;
  non_fibroid_count: number;
  recent_analyses: AnalysisRecord[];
  latest_gradcam: AnalysisRecord | null;
}

export interface HealthStatus {
  status: string;
  backend: string;
  fastapi_connected?: boolean;
  models_loaded: boolean;
  suitability_model_loaded: boolean;
  hybrid_model_loaded: boolean;
  suitability_model_file_present?: boolean;
  hybrid_model_file_present?: boolean;
  suitability_model_path: string;
  hybrid_model_path: string;
  suitability_input_shape: Array<number | null> | null;
  hybrid_input_shape: Array<number | null> | null;
  suitability_preprocess_mode: string | null;
  hybrid_preprocess_mode: string | null;
  gradcam_layer_name: string | null;
  gradcam_ready: boolean;
  error: string | null;
}

export interface ClassificationReportRow {
  label: string;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface EvaluationGraphInfo {
  key: string;
  title: string;
  filename: string;
  available: boolean;
  url: string | null;
}

export interface PerformanceData {
  hybrid: {
    model_name: string;
    accuracy: number;
    auc: number;
    total_test_samples: number;
    confusion_matrix: number[][];
    labels: string[];
    classification_report: ClassificationReportRow[];
    roc_summary_points: Array<{ fpr: number; tpr: number }>;
  };
  suitability: {
    model_name: string;
    test_split_accuracy: number;
    limitation_note: string;
  };
  graphs: EvaluationGraphInfo[];
}

export interface RobustnessBaselineResult {
  label: string;
  classification: string;
  model_score: number;
  suitability_score: number;
  pixel_area: number;
  gradcam_layer_name: string | null;
  original_image: string;
  prediction_overlay: string | null;
  binary_mask: string;
}

export interface RobustnessVariationResult {
  key: string;
  label: string;
  description: string;
  available: boolean;
  classification: string | null;
  model_score: number | null;
  score_delta: number | null;
  label_consistent: boolean;
  dice_score: number | null;
  iou_score: number | null;
  perturbed_pixel_area: number;
  stability_interpretation: string;
  empty_mask_note: string | null;
  perturbed_image: string;
  prediction_overlay: string | null;
  binary_mask: string | null;
  error: string | null;
}

export interface RobustnessSummary {
  total_variations: number;
  completed_variations: number;
  mean_dice: number | null;
  mean_iou: number | null;
  min_dice: number | null;
  label_consistency_count: number;
}

export interface RobustnessTestResponse {
  available: boolean;
  filename: string;
  source_type: string;
  is_saliency_proxy: boolean;
  activation_threshold: number;
  mask_width: number;
  mask_height: number;
  baseline: RobustnessBaselineResult;
  summary: RobustnessSummary;
  variations: RobustnessVariationResult[];
  consistency_disclaimer: string;
}

export interface PdfReportRequest {
  analysis_id: number;
  original_image_data_url?: string | null;
  robustness_result?: RobustnessTestResponse | null;
}

