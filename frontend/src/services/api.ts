import type { GenerateRequest, GenerateResponse } from '../types/lab';

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, '') ||
  'http://127.0.0.1:8000';

export class ApiError extends Error {
  status?: number;

  constructor(message: string, status?: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export async function checkApiHealth(): Promise<{
  message: string;
  latencyMs: number;
}> {
  const start = performance.now();
  const response = await fetch(`${API_BASE_URL}/`, {
    method: 'GET',
  });

  if (!response.ok) {
    throw new ApiError(`Health check failed (${response.status}).`, response.status);
  }

  const data = (await response.json()) as { message?: string };
  return {
    message: data.message ?? 'MiniGPT API reachable',
    latencyMs: Math.round(performance.now() - start),
  };
}

export async function generateText(
  payload: GenerateRequest
): Promise<{ generatedText: string; latencyMs: number }> {
  const start = performance.now();
  const response = await fetch(`${API_BASE_URL}/generate`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify(payload),
  });

  let data: Partial<GenerateResponse> & { detail?: string } = {};
  try {
    data = (await response.json()) as Partial<GenerateResponse> & {
      detail?: string;
    };
  } catch {
    throw new ApiError(
      `Invalid response from server (HTTP ${response.status}).`,
      response.status
    );
  }

  if (!response.ok) {
    throw new ApiError(
      data.detail || `Request failed (HTTP ${response.status}).`,
      response.status
    );
  }

  if (typeof data.generated_text !== 'string') {
    throw new ApiError('Unexpected API response: missing generated_text.');
  }

  return {
    generatedText: data.generated_text,
    latencyMs: Math.round(performance.now() - start),
  };
}
