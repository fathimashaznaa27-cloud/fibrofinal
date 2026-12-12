import {
  AlertCircle,
  AlertTriangle,
  Eye,
  FileImage,
  Filter,
  Grid2x2,
  Info,
  Loader2,
  ScanSearch,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { ApiError, fibrolensApi } from '../services/api';
import type { DetectedRegion, RegionAnalysisResult } from '../types/fibrolens';

interface RegionAnalysisSectionProps {
  analysisId: number;
  suitable: boolean;
  filename: string;
  originalImage: string | null;
  regionAnalysis: RegionAnalysisResult | null | undefined;
  onRegionAnalysisUpdated?: (updated: RegionAnalysisResult) => void;
}

export function RegionAnalysisSection({
  analysisId,
  suitable,
  filename,
  originalImage,
  regionAnalysis,
  onRegionAnalysisUpdated,
}: RegionAnalysisSectionProps) {
  const [minAreaInput, setMinAreaInput] = useState<number>(
    regionAnalysis?.min_area_px ?? 100,
  );
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null);
  const [recomputing, setRecomputing] = useState(false);
  const [filterError, setFilterError] = useState<string | null>(null);

  useEffect(() => {
    setMinAreaInput(regionAnalysis?.min_area_px ?? 100);
    setSelectedRegionId(null);
    setFilterError(null);
  }, [analysisId, regionAnalysis?.min_area_px]);

  const handleApplyFilter = async () => {
    if (!suitable || !regionAnalysis) return;
    const sanitizedMinArea = Number.isFinite(minAreaInput)
      ? Math.max(0, Math.round(minAreaInput))
      : 100;
    setMinAreaInput(sanitizedMinArea);
    setRecomputing(true);
    setFilterError(null);

    try {
      const updated = await fibrolensApi.recomputeRegions({
        analysis_id: analysisId,
        min_area_px: sanitizedMinArea,
        activation_threshold: regionAnalysis.activation_threshold || 0.5,
      });
      setSelectedRegionId(null);
      onRegionAnalysisUpdated?.(updated);
    } catch (err) {
      if (err instanceof ApiError) {
        setFilterError(err.message);
      } else {
        setFilterError('Unable to update region filter via the backend service.');
      }
    } finally {
      setRecomputing(false);
    }
  };

  if (!suitable) {
    return null;
  }

  const regions: DetectedRegion[] = regionAnalysis?.regions ?? [];
  const activeRegion =
    regions.find((region) => region.id === selectedRegionId) ?? null;

  return (
    <section className="care-card p-6 space-y-6" aria-labelledby="multi-fibroid-heading">
      {/* Header & Count Summary */}
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-ivory-200 pb-4">
        <div className="flex items-start gap-2.5">
          <Grid2x2 className="mt-0.5 h-5 w-5 text-burgundy-700 shrink-0" aria-hidden="true" />
          <div>
            <h3
              id="multi-fibroid-heading"
              className="font-serif text-lg font-semibold text-charcoal-900"
            >
              Multi-Fibroid Instance Analysis
            </h3>
            <p className="text-xs text-charcoal-500">
              {regionAnalysis?.is_saliency_proxy
                ? 'OpenCV connected-component analysis on thresholded Grad-CAM activation regions (saliency proxy)'
                : 'OpenCV connected-component analysis on predicted foreground mask'}
            </p>
          </div>
        </div>

        {regionAnalysis?.available && (
          <div className="flex flex-wrap items-center gap-3">
            <div className="rounded-xl border border-blush-200 bg-blush-50 px-3.5 py-2 text-right">
              <p className="text-[11px] font-medium text-charcoal-600">
                Detected Connected Regions
              </p>
              <p className="font-mono text-lg font-bold text-burgundy-700 tabular-nums">
                {regionAnalysis.total_regions}
              </p>
            </div>

            <div className="flex items-center gap-2 rounded-xl border border-ivory-200 bg-ivory-50 px-3 py-2">
              <label
                htmlFor="region-min-area-input"
                className="inline-flex items-center gap-1.5 text-xs font-medium text-charcoal-700 whitespace-nowrap"
              >
                <Filter className="h-3.5 w-3.5 text-burgundy-700" aria-hidden="true" />
                <span>Min Area (px²)</span>
              </label>
              <input
                id="region-min-area-input"
                type="number"
                min={0}
                step={25}
                value={minAreaInput}
                disabled={recomputing}
                onChange={(e) => setMinAreaInput(Number(e.target.value))}
                className="w-20 rounded-lg border border-ivory-300 bg-white px-2 py-1 font-mono text-xs text-charcoal-900 tabular-nums"
              />
              <button
                type="button"
                disabled={recomputing}
                onClick={handleApplyFilter}
                className="btn-ivory h-8 px-3 py-1 text-xs"
              >
                {recomputing ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                    <span>Filtering...</span>
                  </>
                ) : (
                  <span>Apply</span>
                )}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Filter / API Error */}
      {filterError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-blush-200 bg-blush-50 p-4 text-sm text-burgundy-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-burgundy-700" aria-hidden="true" />
          <p>{filterError}</p>
        </div>
      )}

      {/* Missing or Unavailable Region Analysis State */}
      {!regionAnalysis ? (
        <div className="flex items-start gap-3 rounded-2xl border border-ivory-200 bg-ivory-50 p-5 text-charcoal-700">
          <Info className="mt-0.5 h-5 w-5 shrink-0 text-charcoal-500" aria-hidden="true" />
          <div className="space-y-1">
            <h4 className="font-serif text-sm font-semibold text-charcoal-900">
              Multi-Fibroid Instance Analysis Not Recorded
            </h4>
            <p className="text-sm leading-relaxed text-charcoal-600">
              This saved record was created before connected-component region analysis was enabled.
              Upload and analyze the ultrasound image again to generate instance overlays and
              per-region pixel measurements.
            </p>
          </div>
        </div>
      ) : !regionAnalysis.available ? (
        <div className="flex items-start gap-3 rounded-2xl border border-blush-200 bg-blush-50/70 p-5 text-charcoal-800">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-burgundy-700" aria-hidden="true" />
          <div className="space-y-1">
            <h4 className="font-serif text-sm font-semibold text-charcoal-900">
              Connected-Component Analysis Unavailable
            </h4>
            <p className="text-sm leading-relaxed text-charcoal-600">
              {regionAnalysis.error ||
                'No spatial prediction mask or Grad-CAM activation map was available for region extraction.'}
            </p>
          </div>
        </div>
      ) : (
        <div className="relative space-y-6">
          {recomputing && (
            <div className="flex items-center gap-2 rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-2.5 text-xs font-medium text-charcoal-700">
              <Loader2 className="h-4 w-4 animate-spin text-burgundy-700" aria-hidden="true" />
              <span>Recomputing connected components with minimum area {minAreaInput} px²...</span>
            </div>
          )}

          {/* Side-by-side Visual Comparison: Original, Colour-Coded Overlay, Instance/Individual Mask */}
          <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
            <figure className="overflow-hidden rounded-xl border border-ivory-200 bg-ivory-50">
              <div className="flex aspect-square items-center justify-center bg-charcoal-900">
                {originalImage ? (
                  <img
                    src={originalImage}
                    alt={`Original ultrasound scan ${filename}`}
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <FileImage className="h-8 w-8 text-charcoal-400" aria-hidden="true" />
                )}
              </div>
              <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                1. Original Ultrasound Image
              </figcaption>
            </figure>

            <figure className="overflow-hidden rounded-xl border border-ivory-200 bg-ivory-50">
              <div className="flex aspect-square items-center justify-center bg-charcoal-900">
                {regionAnalysis.instance_overlay ? (
                  <img
                    src={regionAnalysis.instance_overlay}
                    alt={`Colour-coded multi-fibroid overlay for ${filename}`}
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <FileImage className="h-8 w-8 text-charcoal-400" aria-hidden="true" />
                )}
              </div>
              <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                2. Colour-Coded Instance Overlay
              </figcaption>
            </figure>

            <figure className="overflow-hidden rounded-xl border border-ivory-200 bg-ivory-50">
              <div className="flex aspect-square items-center justify-center bg-charcoal-900">
                {activeRegion ? (
                  <img
                    src={activeRegion.binary_mask}
                    alt={`Individual binary mask for ${activeRegion.id}`}
                    className="h-full w-full object-contain"
                  />
                ) : regionAnalysis.instance_mask ? (
                  <img
                    src={regionAnalysis.instance_mask}
                    alt={`Combined colour-coded instance mask for ${filename}`}
                    className="h-full w-full object-contain"
                  />
                ) : (
                  <FileImage className="h-8 w-8 text-charcoal-400" aria-hidden="true" />
                )}
              </div>
              <figcaption className="px-3 py-2.5 text-center text-xs font-medium text-charcoal-700">
                {activeRegion
                  ? `3. Individual Binary Mask (${activeRegion.id})`
                  : '3. Colour-Coded Instance Mask'}
              </figcaption>
            </figure>
          </div>

          {/* Empty State vs. Detected Regions Legend & Metrics Table */}
          {regions.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-2xl border border-ivory-200 bg-ivory-50 px-6 py-8 text-center">
              <ScanSearch className="h-8 w-8 text-charcoal-400" aria-hidden="true" />
              <h4 className="mt-3 font-serif text-base font-semibold text-charcoal-900">
                0 Connected Regions Detected
              </h4>
              <p className="mt-1.5 max-w-lg text-sm text-charcoal-600">
                {regionAnalysis.message ||
                  'No disconnected foreground regions met the activation threshold and minimum-area filter.'}
              </p>
              {regionAnalysis.filtered_out_count > 0 && (
                <p className="mt-2 font-mono text-xs text-charcoal-500">
                  {regionAnalysis.filtered_out_count} smaller component(s) filtered below{' '}
                  {regionAnalysis.min_area_px} px². Lower the Min Area filter above to inspect them.
                </p>
              )}
            </div>
          ) : (
            <div className="space-y-4">
              {/* Unique Colour + ID Legend & Mask Inspector Controls */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-medium text-charcoal-600 mr-1">
                    Detected Regions:
                  </span>
                  {regions.map((region) => {
                    const isSelected = selectedRegionId === region.id;
                    return (
                      <button
                        key={region.id}
                        type="button"
                        onClick={() =>
                          setSelectedRegionId(isSelected ? null : region.id)
                        }
                        className={`inline-flex items-center gap-2 rounded-lg border px-2.5 py-1 text-xs font-semibold transition-colors ${
                          isSelected
                            ? 'border-burgundy-700 bg-white text-burgundy-800 shadow-xs'
                            : 'border-ivory-300 bg-white text-charcoal-800 hover:bg-blush-50'
                        }`}
                      >
                        <span
                          className="h-2.5 w-2.5 rounded-full shrink-0"
                          style={{ backgroundColor: region.color_hex }}
                          aria-hidden="true"
                        />
                        <span>{region.id}</span>
                      </button>
                    );
                  })}
                </div>

                {selectedRegionId && (
                  <button
                    type="button"
                    onClick={() => setSelectedRegionId(null)}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-burgundy-700 hover:text-burgundy-800"
                  >
                    <Eye className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>Show All Instances</span>
                  </button>
                )}
              </div>

              {/* Individual Region Geometry Table */}
              <div className="overflow-x-auto rounded-xl border border-ivory-200">
                <table className="w-full text-left text-sm">
                  <thead className="bg-ivory-50 text-xs font-semibold text-charcoal-600 border-b border-ivory-200">
                    <tr>
                      <th className="px-4 py-3">Region ID</th>
                      <th className="px-4 py-3 text-right">Pixel Area</th>
                      <th className="px-4 py-3">Centroid (px)</th>
                      <th className="px-4 py-3">Bounding Box (x, y, w, h)</th>
                      <th className="px-4 py-3 text-right">Width</th>
                      <th className="px-4 py-3 text-right">Height</th>
                      <th className="px-4 py-3 text-right">Binary Mask</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-ivory-200 bg-white">
                    {regions.map((region) => {
                      const isSelected = selectedRegionId === region.id;
                      return (
                        <tr
                          key={region.id}
                          className={isSelected ? 'bg-blush-50/60' : 'hover:bg-ivory-50/70'}
                        >
                          <td className="px-4 py-3 font-medium text-charcoal-900 whitespace-nowrap">
                            <span className="inline-flex items-center gap-2">
                              <span
                                className="h-3 w-3 rounded-full shrink-0 border border-black/10"
                                style={{ backgroundColor: region.color_hex }}
                                aria-hidden="true"
                              />
                              <span>{region.id}</span>
                            </span>
                          </td>
                          <td className="px-4 py-3 text-right font-mono text-xs text-charcoal-900 tabular-nums whitespace-nowrap">
                            {region.pixel_area.toLocaleString()} px²{' '}
                            <span className="text-charcoal-500">({region.area_percentage}%)</span>
                          </td>
                          <td className="px-4 py-3 font-mono text-xs text-charcoal-700 tabular-nums whitespace-nowrap">
                            ({region.centroid.x.toFixed(1)}, {region.centroid.y.toFixed(1)})
                          </td>
                          <td className="px-4 py-3 font-mono text-xs text-charcoal-700 tabular-nums whitespace-nowrap">
                            ({region.bounding_box.x}, {region.bounding_box.y},{' '}
                            {region.bounding_box.width}, {region.bounding_box.height})
                          </td>
                          <td className="px-4 py-3 text-right font-mono text-xs text-charcoal-900 tabular-nums whitespace-nowrap">
                            {region.width} px
                          </td>
                          <td className="px-4 py-3 text-right font-mono text-xs text-charcoal-900 tabular-nums whitespace-nowrap">
                            {region.height} px
                          </td>
                          <td className="px-4 py-3 text-right whitespace-nowrap">
                            <button
                              type="button"
                              onClick={() =>
                                setSelectedRegionId(isSelected ? null : region.id)
                              }
                              className="text-xs font-semibold text-burgundy-700 hover:underline"
                            >
                              {isSelected ? 'Viewing' : 'Inspect'}
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-charcoal-500">
                <span>
                  Threshold: <span className="font-mono">{regionAnalysis.activation_threshold}</span>{' '}
                  · Min Area: <span className="font-mono">{regionAnalysis.min_area_px} px²</span> ·
                  Image Space:{' '}
                  <span className="font-mono">
                    {regionAnalysis.image_width}×{regionAnalysis.image_height} px
                  </span>
                </span>
                {regionAnalysis.filtered_out_count > 0 && (
                  <span className="font-mono">
                    Filtered {regionAnalysis.filtered_out_count} noise component(s)
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Explicit Technical Limitations Notice */}
          {regionAnalysis.limitation_note && (
            <div className="flex items-start gap-2.5 rounded-xl border border-ivory-200 bg-ivory-50 px-4 py-3 text-xs leading-relaxed text-charcoal-600">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-burgundy-700" aria-hidden="true" />
              <p>{regionAnalysis.limitation_note}</p>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
