
import {
  AlertCircle,
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Download,
  FileImage,
  FileText,
  Layers,
  Loader2,
  Upload,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { ApiError, fibrolensApi } from '../services/api';
import type {
  AnalysisRecord,
  AppPage,
  RegionAnalysisResult,
  RobustnessTestResponse,
} from '../types/fibrolens';
import {
  buildAnalysisSummaryText,
  formatModelScore,
  formatTimestamp,
  GRADCAM_BOUNDARY_NOTE,
} from '../utils/validation';
import { GradCamComparisonSlider } from './GradCamComparisonSlider';
import { RegionAnalysisSection } from './RegionAnalysisSection';
import { ResearchDisclaimer } from './ResearchDisclaimer';
import { RobustnessTestingSection } from './RobustnessTestingSection';

interface ResultsPageProps {
  record: AnalysisRecord;
  previewUrl: string | null;
  originalFile?: File | null;
  robustnessResult?: RobustnessTestResponse | null;
  onNavigate: (page: AppPage) => void;
  onRegionAnalysisUpdated?: (analysisId: number, updated: RegionAnalysisResult) => void;
  onRobustnessComplete?: (analysisId: number, result: RobustnessTestResponse) => void;
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        resolve(reader.result);
      } else {
        reject(new Error('Could not convert original image for PDF report.'));
      }
    };
    reader.onerror = () => reject(new Error('Failed to read original image file.'));
    reader.readAsDataURL(file);
  });
}

export function ResultsPage({
  record,
  previewUrl,
  originalFile = null,
  robustnessResult = null,
  onNavigate,
  onRegionAnalysisUpdated,
  onRobustnessComplete,
}: ResultsPageProps) {
  const [filePreviewUrl, setFilePreviewUrl] = useState<string | null>(null);

  useEffect(() => {
    if (!originalFile) {
      setFilePreviewUrl(null);
      return;
    }

    const url = URL.createObjectURL(originalFile);
    setFilePreviewUrl(url);

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [originalFile]);

  const safePreviewUrl =
    previewUrl && !previewUrl.startsWith('blob:') ? previewUrl : null;

  const originalImage =
    filePreviewUrl || safePreviewUrl || record.image_thumbnail;

  const isFibroid = record.classification === 'Fibroid';

  const canDownloadPdf = Boolean(
    record.suitable && record.classification && record.id > 0,
  );

  const [pdfLoading, setPdfLoading] = useState(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

  useEffect(() => {
    setPdfLoading(false);
    setPdfError(null);
  }, [record.id]);

  const handleDownloadSummary = () => {
    const content = buildAnalysisSummaryText(record);
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');

    link.href = url;
    link.download = `fibrolens-analysis-${record.id}.txt`;

    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);

    URL.revokeObjectURL(url);
  };

  const handleDownloadPdfReport = async () => {
    if (!canDownloadPdf) {
      setPdfError(
        'PDF reports can only be generated after a successful suitable ultrasound analysis.',
      );
      return;
    }

    setPdfLoading(true);
    setPdfError(null);

    try {
      let originalImageDataUrl: string | null = null;

      if (originalFile) {
        try {
          originalImageDataUrl = await readFileAsDataUrl(originalFile);
        } catch {
          originalImageDataUrl = null;
        }
      } else if (previewUrl?.startsWith('data:image/')) {
        originalImageDataUrl = previewUrl;
      } else if (record.image_thumbnail?.startsWith('data:image/')) {
        originalImageDataUrl = record.image_thumbnail;
      }

      const { blob, filename } = await fibrolensApi.downloadPdfReport({
        analysis_id: record.id,
        original_image_data_url: originalImageDataUrl,
        robustness_result: robustnessResult ?? null,
      });

      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');

      link.href = objectUrl;
      link.download = filename;

      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);

      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch (err) {
      if (err instanceof ApiError) {
        setPdfError(err.message);
      } else {
        setPdfError(
          'Unable to generate or download the PDF report. Verify the FastAPI backend is running and try again.',
        );
      }
    } finally {
      setPdfLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header & Actions */}
      <div className="care-card space-y-4 p-6">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <p className="font-mono text-xs text-charcoal-500">
              Analysis #{record.id} · {record.filename} ·{' '}
              {formatTimestamp(record.created_at)}
            </p>

            <div className="mt-2 flex flex-wrap items-center gap-3">
              <CheckCircle2
                className={`h-6 w-6 shrink-0 ${
                  isFibroid ? 'text-burgundy-700' : 'text-sage-600'
                }`}
                aria-hidden="true"
              />

              <h2 className="font-serif text-2xl font-semibold text-charcoal-900 sm:text-3xl">
                {record.classification || 'Unsuitable Scan'}
              </h2>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={handleDownloadPdfReport}
              disabled={!canDownloadPdf || pdfLoading}
              title={
                canDownloadPdf
                  ? 'Generate and download an academic PDF report for this analysis'
                  : 'Available only after a successful suitable ultrasound analysis'
              }
              className="btn-burgundy text-xs py-2.5 px-4"
            >
              {pdfLoading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  <span>Generating PDF...</span>
                </>
              ) : (
                <>
                  <FileText className="h-4 w-4" aria-hidden="true" />
                  <span>Download PDF Report</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={handleDownloadSummary}
              className="btn-blush text-xs py-2.5 px-4"
            >
              <Download className="h-4 w-4" aria-hidden="true" />
              <span>Download Result Summary</span>
            </button>

            <button
              type="button"
              onClick={() => onNavigate('new-analysis')}
              className="btn-ivory text-xs py-2.5 px-4"
            >
              <Upload className="h-4 w-4" aria-hidden="true" />
              <span>Analyze Another Image</span>
            </button>

            <button
              type="button"
              onClick={() => onNavigate('overview')}
              className="btn-ivory text-xs py-2.5 px-4"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              <span>Overview</span>
            </button>
          </div>
        </div>

        {pdfError && (
          <div
            role="alert"
            className="flex items-start gap-2.5 rounded-xl border border-blush-300 bg-blush-50 px-4 py-3 text-xs text-burgundy-900"
          >
            <AlertCircle
              className="mt-0.5 h-4 w-4 shrink-0 text-burgundy-700"
              aria-hidden="true"
            />
            <span>{pdfError}</span>
          </div>
        )}
      </div>

      {/* Summary Strip */}
      <div
        className={`grid grid-cols-1 gap-4 ${
          isFibroid ? 'md:grid-cols-3' : 'md:grid-cols-2'
        }`}
      >
        <div
          className={`care-card p-5 ${
            isFibroid
              ? 'border-blush-200 bg-blush-50'
              : 'border-sage-200 bg-sage-50'
          }`}
        >
          <p className="text-xs font-medium text-charcoal-600">
            Prediction Label
          </p>

          <p className="mt-1.5 font-serif text-2xl font-semibold text-charcoal-900">
            {record.classification || 'Rejected'}
          </p>

          <p className="mt-1 text-xs text-charcoal-600">
            Suitability Gate: {record.suitable ? 'Passed' : 'Unsuitable'}
          </p>
        </div>

        <div className="care-card p-5 bg-ivory-50">
          <p className="text-xs font-medium text-charcoal-600">
            Model Output Score
          </p>

          <p className="mt-1.5 font-mono text-2xl font-bold text-charcoal-900 tabular-nums">
            {formatModelScore(record.model_score)}
          </p>

          <p className="mt-1 text-xs text-charcoal-500">
            Raw network output score (not a calibrated clinical probability)
          </p>
        </div>

        {/* Grad-CAM Target Layer: Fibroid only */}
        {isFibroid && (
          <div className="care-card p-5 border-lavender-200 bg-lavender-50">
            <p className="text-xs font-medium text-lavender-600">
              Grad-CAM Target Layer
            </p>

            <p className="mt-1.5 truncate font-mono text-sm font-semibold text-charcoal-900">
              {record.gradcam_layer_name ||
                (record.gradcam_available ? 'U-Net Conv2D' : 'Unavailable')}
            </p>

            <p className="mt-1 text-xs text-charcoal-600">
              Computed via TensorFlow GradientTape
            </p>
          </div>
        )}
      </div>

      {/* All advanced analysis features: Fibroid only */}
      {isFibroid && (
        <>
          {/* Grad-CAM Analysis */}
          <section className="care-card p-6 space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 border-b border-ivory-200 pb-4">
              <div className="flex items-center gap-2.5">
                <Layers
                  className="h-5 w-5 text-burgundy-700"
                  aria-hidden="true"
                />

                <div>
                  <h3 className="font-serif text-lg font-semibold text-charcoal-900">
                    Grad-CAM Visual Explanation (U-Net Branch)
                  </h3>

                  <p className="text-xs text-charcoal-500">
                    Original ultrasound scan, GradientTape heatmap, blended
                    overlay, and interactive comparison slider
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2.5 text-xs text-charcoal-600">
                <span>Low Influence</span>

                <div
                  className="h-3 w-28 rounded-full border border-ivory-300"
                  style={{
                    background:
                      'linear-gradient(90deg, #00008B 0%, #0077FF 25%, #00E5A3 50%, #FFD500 75%, #D91E18 100%)',
                  }}
                  aria-label="Grad-CAM color scale from blue low influence to red high influence"
                />

                <span>High Influence</span>
              </div>
            </div>

            {!record.gradcam_available ? (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <div className="overflow-hidden rounded-2xl border border-ivory-200 bg-charcoal-900 p-3 lg:col-span-5">
                  {originalImage ? (
                    <img
                      src={originalImage}
                      alt={`Original ultrasound ${record.filename}`}
                      className="mx-auto max-h-[280px] w-full object-contain"
                    />
                  ) : (
                    <div className="flex h-60 items-center justify-center text-charcoal-400">
                      <FileImage className="h-8 w-8" />
                    </div>
                  )}
                </div>

                <div className="flex items-start gap-3 rounded-2xl border border-blush-200 bg-blush-50/70 p-5 text-charcoal-800 lg:col-span-7">
                  <AlertTriangle
                    className="mt-0.5 h-5 w-5 shrink-0 text-burgundy-700"
                    aria-hidden="true"
                  />

                  <div className="space-y-1.5">
                    <h4 className="font-serif text-sm font-semibold text-charcoal-900">
                      Grad-CAM Heatmap Unavailable
                    </h4>

                    <p className="text-sm leading-relaxed text-charcoal-600">
                      {record.gradcam_error ||
                        'A suitable convolutional layer in the U-Net branch could not be accessed for GradientTape computation. No synthetic heatmap was generated.'}
                    </p>
                  </div>
                </div>
              </div>
            ) : (
              <div className="space-y-8">
                {originalImage && record.gradcam_overlay && (
                  <GradCamComparisonSlider
                    originalSrc={originalImage}
                    overlaySrc={record.gradcam_overlay}
                    filename={record.filename}
                    layerName={record.gradcam_layer_name}
                  />
                )}

                <div className="grid grid-cols-1 gap-5 md:grid-cols-3 border-t border-ivory-200 pt-6">
                  <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                    <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                      {originalImage ? (
                        <img
                          src={originalImage}
                          alt={`Original ultrasound scan ${record.filename}`}
                          className="h-full w-full object-contain"
                        />
                      ) : (
                        <FileImage className="h-8 w-8 text-charcoal-400" />
                      )}
                    </div>

                    <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                      1. Original Ultrasound Image
                    </figcaption>
                  </figure>

                  <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                    <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                      <img
                        src={record.gradcam_heatmap || ''}
                        alt={`Grad-CAM heatmap for ${record.filename}`}
                        className="h-full w-full object-contain"
                      />
                    </div>

                    <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                      2. Grad-CAM Heatmap
                    </figcaption>
                  </figure>

                  <figure className="rounded-xl border border-ivory-200 bg-ivory-50 overflow-hidden">
                    <div className="aspect-square bg-charcoal-900 flex items-center justify-center">
                      <img
                        src={record.gradcam_overlay || ''}
                        alt={`Grad-CAM overlay for ${record.filename}`}
                        className="h-full w-full object-contain"
                      />
                    </div>

                    <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                      3. Heatmap Overlay
                    </figcaption>
                  </figure>
                </div>
              </div>
            )}
          </section>

          {/* Multi-Fibroid Instance Analysis */}
          <RegionAnalysisSection
            analysisId={record.id}
            suitable={record.suitable}
            filename={record.filename}
            originalImage={originalImage}
            regionAnalysis={record.region_analysis}
            onRegionAnalysisUpdated={(updated) =>
              onRegionAnalysisUpdated?.(record.id, updated)
            }
          />

          {/* AI Segmentation Robustness Analysis */}
          <RobustnessTestingSection
            analysisId={record.id}
            suitable={record.suitable}
            filename={record.filename}
            originalImage={originalImage}
            originalFile={originalFile}
            activationThreshold={record.region_analysis?.activation_threshold}
            robustnessResult={robustnessResult}
            onRobustnessComplete={onRobustnessComplete}
          />
        </>
      )}

      {/* Explainable AI Interpretation Notes */}
      <section className="care-card p-6 space-y-4">
        <h3 className="font-serif text-lg font-semibold text-charcoal-900">
          Interpretation Summary &amp; Transparency
        </h3>

        <p className="text-sm leading-relaxed text-charcoal-600">
          {record.explanation}
        </p>

        <p className="rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-3 text-xs leading-relaxed text-charcoal-600">
          {GRADCAM_BOUNDARY_NOTE}
        </p>
      </section>

      <ResearchDisclaimer />
    </div>
  );
}
