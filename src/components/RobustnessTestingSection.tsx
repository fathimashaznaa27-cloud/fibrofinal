import {
  Activity,
  AlertCircle,
  FileImage,
  Info,
  Loader2,
  Play,
  ShieldAlert,
  Upload,
} from 'lucide-react';
import { type ChangeEvent, useEffect, useRef, useState } from 'react';
import { ApiError, fibrolensApi } from '../services/api';
import type { RobustnessTestResponse } from '../types/fibrolens';
import { formatModelScore, validateUltrasoundFile } from '../utils/validation';

interface RobustnessTestingSectionProps {
  analysisId: number;
  suitable: boolean;
  filename: string;
  originalImage: string | null;
  originalFile: File | null;
  activationThreshold?: number;
  robustnessResult: RobustnessTestResponse | null;
  onRobustnessComplete?: (analysisId: number, result: RobustnessTestResponse) => void;
}

function getStabilityBadgeClasses(interpretation: string): string {
  if (interpretation.startsWith('High Consistency')) {
    return 'border-sage-200 bg-sage-50 text-sage-700';
  }
  if (interpretation.startsWith('Moderate Consistency')) {
    return 'border-lavender-200 bg-lavender-50 text-lavender-600';
  }
  return 'border-blush-200 bg-blush-50 text-burgundy-800';
}

export function RobustnessTestingSection({
  analysisId,
  suitable,
  filename,
  originalImage,
  originalFile,
  activationThreshold,
  robustnessResult,
  onRobustnessComplete,
}: RobustnessTestingSectionProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [attachedFile, setAttachedFile] = useState<File | null>(originalFile);
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    setAttachedFile(originalFile);
    setErrorMsg(null);
  }, [analysisId, originalFile]);

  if (!suitable) {
    return null;
  }

  const activeFile = attachedFile || originalFile;

  const handleAttachFile = (e: ChangeEvent<HTMLInputElement>) => {
    setErrorMsg(null);
    const file = e.target.files?.[0];
    if (!file) return;
    const check = validateUltrasoundFile({
      name: file.name,
      type: file.type,
      size: file.size,
    });
    if (!check.valid) {
      setErrorMsg(check.error);
      return;
    }
    setAttachedFile(file);
  };

  const handleRunRobustness = async () => {
    if (!activeFile) {
      setErrorMsg(
        'Please attach the original ultrasound scan file to execute controlled perturbations.',
      );
      return;
    }

    setRunning(true);
    setErrorMsg(null);

    try {
      const result = await fibrolensApi.runRobustnessTest(
        activeFile,
        activationThreshold,
      );
      onRobustnessComplete?.(analysisId, result);
    } catch (err) {
      if (err instanceof ApiError) {
        setErrorMsg(err.message);
      } else {
        setErrorMsg('Unable to reach the Python inference service for robustness testing.');
      }
    } finally {
      setRunning(false);
    }
  };

  const displayOriginal = robustnessResult?.baseline.original_image || originalImage;

  return (
    <section className="care-card p-6 space-y-6" aria-labelledby="robustness-heading">
      {/* Header & Action Trigger */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-ivory-200 pb-4">
        <div className="flex items-start gap-2.5">
          <Activity className="mt-0.5 h-5 w-5 text-burgundy-700 shrink-0" aria-hidden="true" />
          <div>
            <h3
              id="robustness-heading"
              className="font-serif text-lg font-semibold text-charcoal-900"
            >
              AI Segmentation Robustness Analysis
            </h3>
            <p className="text-xs text-charcoal-500">
              Controlled perturbation testing against the original baseline using the existing
              loaded Hybrid model
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {!originalFile && (
            <>
              <input
                ref={fileInputRef}
                type="file"
                accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                onChange={handleAttachFile}
                className="sr-only"
                aria-label="Attach original ultrasound image for robustness testing"
              />
              <button
                type="button"
                disabled={running}
                onClick={() => fileInputRef.current?.click()}
                className="btn-ivory text-xs py-2 px-3.5"
              >
                <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{attachedFile ? attachedFile.name : 'Attach Scan File'}</span>
              </button>
            </>
          )}

          <button
            type="button"
            disabled={running || !activeFile}
            onClick={handleRunRobustness}
            className="btn-burgundy text-xs py-2.5 px-4"
          >
            {running ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                <span>Running 5 Perturbation Tests...</span>
              </>
            ) : (
              <>
                <Play className="h-4 w-4" aria-hidden="true" />
                <span>
                  {robustnessResult ? 'Re-run Robustness Test' : 'Run Robustness Testing'}
                </span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Loading Indicator */}
      {running && (
        <div
          role="status"
          className="flex items-center gap-3 rounded-xl border border-lavender-200 bg-lavender-50 px-4 py-3 text-sm text-charcoal-800"
        >
          <Loader2 className="h-4 w-4 animate-spin text-burgundy-700 shrink-0" aria-hidden="true" />
          <span>
            Running baseline and 5 controlled variations (brightness, contrast, Gaussian noise,
            Gaussian blur, reduced resolution) through the existing model...
          </span>
        </div>
      )}

      {/* Error Message */}
      {errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-blush-200 bg-blush-50 p-4 text-sm text-burgundy-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-burgundy-700" aria-hidden="true" />
          <p>{errorMsg}</p>
        </div>
      )}

      {/* Empty / Pre-Run State */}
      {!robustnessResult ? (
        <div className="rounded-2xl border border-ivory-200 bg-ivory-50 p-5 space-y-2">
          <p className="font-serif text-sm font-semibold text-charcoal-900">
            Ready to Evaluate Prediction Consistency
          </p>
          <p className="text-sm leading-relaxed text-charcoal-600">
            {activeFile
              ? `Click "Run Robustness Testing" to evaluate "${activeFile.name}" under brightness, contrast, mild Gaussian noise, mild Gaussian blur, and reduced-resolution perturbations and compute real Dice and IoU scores against the original baseline.`
              : 'This historical record stores a compressed preview thumbnail only. Attach the original JPG/PNG ultrasound scan above to run controlled perturbations on the full-resolution image.'}
          </p>
        </div>
      ) : (
        <div className="space-y-6">
          {/* Summary Strip */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="care-card p-4 bg-ivory-50">
              <p className="text-xs font-medium text-charcoal-600">Original Baseline</p>
              <p className="mt-1 font-serif text-lg font-semibold text-charcoal-900">
                {robustnessResult.baseline.classification}
              </p>
              <p className="mt-0.5 font-mono text-xs text-charcoal-500 tabular-nums">
                Score {formatModelScore(robustnessResult.baseline.model_score)} ·{' '}
                {robustnessResult.baseline.pixel_area.toLocaleString()} px²
              </p>
            </div>

            <div className="care-card p-4 bg-blush-50/70 border-blush-200">
              <p className="text-xs font-medium text-charcoal-600">Mean Dice Score</p>
              <p className="mt-1 font-mono text-xl font-bold text-burgundy-700 tabular-nums">
                {robustnessResult.summary.mean_dice !== null
                  ? robustnessResult.summary.mean_dice.toFixed(4)
                  : 'Unavailable'}
              </p>
              <p className="mt-0.5 text-xs text-charcoal-500">
                Across {robustnessResult.summary.completed_variations}/
                {robustnessResult.summary.total_variations} variations
              </p>
            </div>

            <div className="care-card p-4 bg-sage-50/80 border-sage-200">
              <p className="text-xs font-medium text-charcoal-600">Mean IoU Score</p>
              <p className="mt-1 font-mono text-xl font-bold text-sage-700 tabular-nums">
                {robustnessResult.summary.mean_iou !== null
                  ? robustnessResult.summary.mean_iou.toFixed(4)
                  : 'Unavailable'}
              </p>
              <p className="mt-0.5 text-xs text-charcoal-500">
                Min Dice:{' '}
                <span className="font-mono">
                  {robustnessResult.summary.min_dice !== null
                    ? robustnessResult.summary.min_dice.toFixed(4)
                    : '—'}
                </span>
              </p>
            </div>

            <div className="care-card p-4 bg-lavender-50 border-lavender-200">
              <p className="text-xs font-medium text-lavender-600">Label Consistency</p>
              <p className="mt-1 font-mono text-xl font-bold text-charcoal-900 tabular-nums">
                {robustnessResult.summary.label_consistency_count}/
                {robustnessResult.summary.total_variations}
              </p>
              <p className="mt-0.5 text-xs text-charcoal-600">
                Variations matching baseline class
              </p>
            </div>
          </div>

          {/* Comparison Table */}
          <div className="overflow-x-auto rounded-xl border border-ivory-200">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-ivory-200 bg-ivory-50 text-xs font-semibold text-charcoal-600">
                <tr>
                  <th className="px-4 py-3">Image Variation</th>
                  <th className="px-4 py-3 text-right">Dice Score</th>
                  <th className="px-4 py-3 text-right">IoU Score</th>
                  <th className="px-4 py-3">Stability Interpretation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-ivory-200 bg-white">
                {/* Explicit Baseline Row */}
                <tr className="bg-ivory-50/80">
                  <td className="px-4 py-3">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-semibold text-charcoal-900">
                        {robustnessResult.baseline.label}
                      </span>
                      <span className="rounded-md border border-ivory-300 bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-charcoal-700">
                        Baseline Reference
                      </span>
                    </div>
                    <p className="mt-0.5 text-xs text-charcoal-500">
                      {robustnessResult.baseline.classification} · Score{' '}
                      <span className="font-mono">
                        {formatModelScore(robustnessResult.baseline.model_score)}
                      </span>{' '}
                      · Mask {robustnessResult.mask_width}×{robustnessResult.mask_height} px
                    </p>
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-xs font-semibold text-charcoal-900 tabular-nums">
                    1.0000
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-xs font-semibold text-charcoal-900 tabular-nums">
                    1.0000
                  </td>
                  <td className="px-4 py-3">
                    <span className="inline-flex rounded-lg border border-ivory-300 bg-white px-2.5 py-1 text-xs font-semibold text-charcoal-800">
                      Reference Baseline
                    </span>
                  </td>
                </tr>

                {/* Controlled Variation Rows */}
                {robustnessResult.variations.map((item) => (
                  <tr key={item.key} className="hover:bg-ivory-50/60">
                    <td className="px-4 py-3">
                      <p className="font-medium text-charcoal-900">{item.label}</p>
                      <p className="mt-0.5 text-xs text-charcoal-500">
                        {item.description}
                        {item.classification && item.model_score !== null && (
                          <>
                            {' '}
                            · <span className="font-mono">{item.classification}</span> (
                            <span className="font-mono">
                              {formatModelScore(item.model_score)}
                            </span>
                            )
                          </>
                        )}
                      </p>
                      {item.empty_mask_note && (
                        <p className="mt-1 text-xs text-burgundy-700">{item.empty_mask_note}</p>
                      )}
                      {item.error && (
                        <p className="mt-1 text-xs text-burgundy-700">{item.error}</p>
                      )}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs font-semibold text-charcoal-900 tabular-nums whitespace-nowrap">
                      {item.dice_score !== null ? item.dice_score.toFixed(4) : '—'}
                    </td>
                    <td className="px-4 py-3 text-right font-mono text-xs font-semibold text-charcoal-900 tabular-nums whitespace-nowrap">
                      {item.iou_score !== null ? item.iou_score.toFixed(4) : '—'}
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap">
                      <span
                        className={`inline-flex rounded-lg border px-2.5 py-1 text-xs font-semibold ${getStabilityBadgeClasses(
                          item.stability_interpretation,
                        )}`}
                      >
                        {item.stability_interpretation}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Visual Comparison Grid: Original, Baseline, and All 5 Variations */}
          <div className="space-y-3">
            <h4 className="font-serif text-base font-semibold text-charcoal-900">
              Visual Output Comparisons (Baseline vs. Perturbations)
            </h4>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              {/* 1. Original Ultrasound Image */}
              <figure className="overflow-hidden rounded-xl border border-ivory-200 bg-ivory-50">
                <div className="flex aspect-square items-center justify-center bg-charcoal-900">
                  {displayOriginal ? (
                    <img
                      src={displayOriginal}
                      alt={`Original ultrasound ${filename}`}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <FileImage className="h-8 w-8 text-charcoal-400" aria-hidden="true" />
                  )}
                </div>
                <figcaption className="px-3 py-2.5 text-xs">
                  <p className="font-semibold text-charcoal-900">1. Original Ultrasound</p>
                  <p className="mt-0.5 text-charcoal-500">Unmodified input scan</p>
                </figcaption>
              </figure>

              {/* 2. Original Baseline Result */}
              <figure className="overflow-hidden rounded-xl border-2 border-burgundy-700/40 bg-blush-50/40">
                <div className="flex aspect-square items-center justify-center bg-charcoal-900">
                  {robustnessResult.baseline.prediction_overlay ? (
                    <img
                      src={robustnessResult.baseline.prediction_overlay}
                      alt={`Baseline model output for ${filename}`}
                      className="h-full w-full object-contain"
                    />
                  ) : (
                    <img
                      src={robustnessResult.baseline.binary_mask}
                      alt={`Baseline binary mask for ${filename}`}
                      className="h-full w-full object-contain"
                    />
                  )}
                </div>
                <figcaption className="px-3 py-2.5 text-xs">
                  <p className="font-semibold text-burgundy-800">2. Baseline Output (Ref)</p>
                  <p className="mt-0.5 font-mono text-charcoal-600">
                    {robustnessResult.baseline.classification} ·{' '}
                    {formatModelScore(robustnessResult.baseline.model_score)}
                  </p>
                </figcaption>
              </figure>

              {/* 3-7. The 5 Controlled Variation Outputs */}
              {robustnessResult.variations.map((item, idx) => (
                <figure
                  key={item.key}
                  className="overflow-hidden rounded-xl border border-ivory-200 bg-ivory-50"
                >
                  <div className="flex aspect-square items-center justify-center bg-charcoal-900">
                    {item.prediction_overlay ? (
                      <img
                        src={item.prediction_overlay}
                        alt={`${item.label} output for ${filename}`}
                        className="h-full w-full object-contain"
                      />
                    ) : (
                      <img
                        src={item.perturbed_image}
                        alt={`${item.label} input preview for ${filename}`}
                        className="h-full w-full object-contain"
                      />
                    )}
                  </div>
                  <figcaption className="px-3 py-2.5 text-xs">
                    <p className="font-semibold text-charcoal-900">
                      {idx + 3}. {item.label}
                    </p>
                    <p className="mt-0.5 font-mono text-charcoal-600">
                      {item.dice_score !== null && item.iou_score !== null
                        ? `Dice ${item.dice_score.toFixed(3)} · IoU ${item.iou_score.toFixed(3)}`
                        : item.error || 'Inference unavailable'}
                    </p>
                  </figcaption>
                </figure>
              ))}
            </div>
          </div>

          {robustnessResult.is_saliency_proxy && (
            <div className="flex items-start gap-2.5 rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-3 text-xs leading-relaxed text-charcoal-600">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-burgundy-700" aria-hidden="true" />
              <p>{robustnessResult.consistency_disclaimer}</p>
            </div>
          )}
        </div>
      )}

      {/* Required Consistency Interpretation Disclaimer */}
      <div className="flex items-start gap-2.5 rounded-xl border border-blush-200 bg-blush-50/70 px-4 py-3 text-xs leading-relaxed text-charcoal-700">
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-burgundy-700" aria-hidden="true" />
        <p className="font-medium">
          Robustness scores measure prediction consistency under controlled image changes. They do
          not establish diagnostic accuracy.
        </p>
      </div>
    </section>
  );
}
