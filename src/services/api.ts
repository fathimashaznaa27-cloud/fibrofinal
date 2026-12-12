import type {
  AnalysisRecord,
  AnalyzeResponse,
  DashboardStats,
  HealthStatus,
  HistoryListResponse,
  PdfReportRequest,
  PerformanceData,
  RegionAnalysisResult,
  RegionRecomputeRequest,
  RobustnessTestResponse,
} from '../types/fibrolens';

const RAW_API_BASE = (import.meta.env?.VITE_API_BASE_URL || '').trim().replace(/\/+$/, '');
const API_BASE =
  RAW_API_BASE.startsWith('http://') ||
  RAW_API_BASE.startsWith('https://') ||
  RAW_API_BASE.startsWith('/')
    ? RAW_API_BASE
    : '';

export class ApiError extends Error {
  status: number;
  code?: string;
  payload?: Record<string, unknown>;

  constructor(
    message: string,
    status: number,
    code?: string,
    payload?: Record<string, unknown>,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.payload = payload;
  }
}

export function extractFilenameFromContentDisposition(
  headerValue: string | null,
  fallbackDate: Date = new Date(),
): string {
  if (headerValue) {
    const utfMatch = headerValue.match(/filename\*=UTF-8''([^;\s]+)/i);
    if (utfMatch?.[1]) {
      try {
        return decodeURIComponent(utfMatch[1].replace(/["']/g, ''));
      } catch {
        // Fall back to standard filename match
      }
    }
    const quotedMatch = headerValue.match(/filename="([^"]+)"/i);
    if (quotedMatch?.[1]) {
      return quotedMatch[1];
    }
    const plainMatch = headerValue.match(/filename=([^;\s]+)/i);
    if (plainMatch?.[1]) {
      return plainMatch[1].replace(/["']/g, '');
    }
  }
  const yyyyMmDd = fallbackDate.toISOString().slice(0, 10);
  return `FibroLens_Report_${yyyyMmDd}.pdf`;
}

async function requestJson<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (options.body && !(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json');
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  const text = await response.text();
  let parsed: Record<string, unknown> = {};
  let jsonValid = false;
  if (text) {
    try {
      parsed = JSON.parse(text) as Record<string, unknown>;
      jsonValid = true;
    } catch {
      parsed = { detail: text };
    }
  }

  if (!response.ok || !jsonValid) {
    const detail =
      typeof parsed.detail === 'string' && jsonValid
        ? parsed.detail
        : typeof parsed.message === 'string' && jsonValid
          ? parsed.message
          : `Request failed (${response.status})`;
    const code = typeof parsed.code === 'string' ? parsed.code : undefined;
    throw new ApiError(detail, response.status, code, parsed);
  }

  return parsed as unknown as T;
}

export const fibrolensApi = {
  getHealth(): Promise<HealthStatus> {
    return requestJson<HealthStatus>('/api/health');
  },

  getDashboardStats(): Promise<DashboardStats> {
    return requestJson<DashboardStats>('/api/dashboard/stats');
  },

  analyzeImage(file: File): Promise<AnalyzeResponse> {
    const formData = new FormData();
    formData.append('file', file);
    return requestJson<AnalyzeResponse>('/api/analyze', {
      method: 'POST',
      body: formData,
    });
  },

  getHistory(): Promise<HistoryListResponse> {
    return requestJson<HistoryListResponse>('/api/history');
  },

  getHistoryItem(id: number): Promise<AnalysisRecord> {
    return requestJson<AnalysisRecord>(`/api/history/${id}`);
  },

  deleteHistoryItem(id: number): Promise<{ message: string }> {
    return requestJson<{ message: string }>(`/api/history/${id}`, {
      method: 'DELETE',
    });
  },

  getModelPerformance(): Promise<PerformanceData> {
    return requestJson<PerformanceData>('/api/model/performance');
  },

  recomputeRegions(payload: RegionRecomputeRequest): Promise<RegionAnalysisResult> {
    return requestJson<RegionAnalysisResult>('/api/analyze/regions', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  runRobustnessTest(
    file: File,
    activationThreshold?: number,
  ): Promise<RobustnessTestResponse> {
    const formData = new FormData();
    formData.append('file', file);
    const query =
      typeof activationThreshold === 'number'
        ? `?activation_threshold=${encodeURIComponent(activationThreshold)}`
        : '';
    return requestJson<RobustnessTestResponse>(`/api/robustness-test${query}`, {
      method: 'POST',
      body: formData,
    });
  },

  async downloadPdfReport(
    payload: PdfReportRequest,
  ): Promise<{ blob: Blob; filename: string }> {
    const response = await fetch(`${API_BASE}/api/report/pdf`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      let detail = `Failed to generate PDF report (${response.status}).`;
      let parsed: Record<string, unknown> | undefined;
      try {
        const text = await response.text();
        if (text) {
          const json = JSON.parse(text) as Record<string, unknown>;
          parsed = json;
          if (typeof json.detail === 'string') {
            detail = json.detail;
          } else if (typeof json.message === 'string') {
            detail = json.message;
          }
        }
      } catch {
        // Keep default status error message
      }
      throw new ApiError(detail, response.status, undefined, parsed);
    }

    const contentType = (response.headers.get('Content-Type') || '').toLowerCase();
    if (contentType && !contentType.includes('application/pdf')) {
      throw new ApiError(
        'Unexpected response format received while generating the PDF report.',
        response.status,
      );
    }

    const blob = await response.blob();
    if (blob.size === 0) {
      throw new ApiError('The generated PDF report file was empty.', response.status);
    }

    const filename = extractFilenameFromContentDisposition(
      response.headers.get('Content-Disposition'),
    );
    return { blob, filename };
  },
};

export function resolveApiUrl(relativePath: string | null): string | null {
  if (!relativePath) return null;
  if (relativePath.startsWith('http://') || relativePath.startsWith('https://')) {
    return relativePath;
  }
  return `${API_BASE}${relativePath}`;
}
