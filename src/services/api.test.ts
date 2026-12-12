import assert from 'node:assert/strict';
import test from 'node:test';
import {
  ApiError,
  extractFilenameFromContentDisposition,
  fibrolensApi,
} from './api';

test('extractFilenameFromContentDisposition parses quoted, unquoted, and fallback filenames', () => {
  assert.equal(
    extractFilenameFromContentDisposition('attachment; filename="FibroLens_Report_2026-04-15.pdf"'),
    'FibroLens_Report_2026-04-15.pdf',
  );
  assert.equal(
    extractFilenameFromContentDisposition('attachment; filename=FibroLens_Report_2026-04-16.pdf'),
    'FibroLens_Report_2026-04-16.pdf',
  );
  assert.equal(
    extractFilenameFromContentDisposition(null, new Date('2026-12-11T12:00:00Z')),
    'FibroLens_Report_2026-12-11.pdf',
  );
});

test('downloadPdfReport posts actual analysis payload and returns PDF blob + filename', async () => {
  const originalFetch = globalThis.fetch;
  let capturedUrl = '';
  let capturedBody = '';

  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    capturedUrl = String(input);
    capturedBody = String(init?.body ?? '');
    return new Response(new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d]), {
      status: 200,
      headers: {
        'Content-Type': 'application/pdf',
        'Content-Disposition': 'attachment; filename="FibroLens_Report_2026-12-11.pdf"',
      },
    });
  }) as typeof fetch;

  try {
    const res = await fibrolensApi.downloadPdfReport({
      analysis_id: 14,
      original_image_data_url: 'data:image/png;base64,AAAA',
      robustness_result: null,
    });
    assert.equal(capturedUrl, '/api/report/pdf');
    assert.deepEqual(JSON.parse(capturedBody), {
      analysis_id: 14,
      original_image_data_url: 'data:image/png;base64,AAAA',
      robustness_result: null,
    });
    assert.equal(res.filename, 'FibroLens_Report_2026-12-11.pdf');
    assert.equal(res.blob.size, 5);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('downloadPdfReport surfaces backend validation errors and rejects empty PDFs', async () => {
  const originalFetch = globalThis.fetch;

  globalThis.fetch = (async () => {
    return new Response(
      JSON.stringify({
        detail: 'PDF reports can only be generated after a successful suitable ultrasound analysis.',
      }),
      {
        status: 400,
        headers: { 'Content-Type': 'application/json' },
      },
    );
  }) as typeof fetch;

  try {
    await assert.rejects(
      () => fibrolensApi.downloadPdfReport({ analysis_id: 9 }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 400 &&
        err.message.includes('suitable ultrasound analysis'),
    );

    globalThis.fetch = (async () => {
      return new Response(new Uint8Array(0), {
        status: 200,
        headers: { 'Content-Type': 'application/pdf' },
      });
    }) as typeof fetch;

    await assert.rejects(
      () => fibrolensApi.downloadPdfReport({ analysis_id: 9 }),
      (err: unknown) => err instanceof ApiError && err.message.includes('empty'),
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});
