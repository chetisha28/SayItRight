import type {
  AnalyzeRequest,
  AnalyzeResponse,
  CustomPronunciationPayload,
  CustomPronunciationResponse,
  ExamplesResponse,
  GlossaryListResponse,
  HealthResponse,
  RunsListResponse,
  SynthesizeRequest,
  SynthesizeResponse,
} from "../types/sayitright";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const errBody = await response.json();
      if (typeof errBody?.detail === "string") {
        detail = errBody.detail;
      } else if (Array.isArray(errBody?.detail)) {
        detail = errBody.detail
          .map((item: { msg?: string }) => item.msg || JSON.stringify(item))
          .join("; ");
      }
    } catch {
      // Fallback to status text
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export const api = {
  health(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/api/health");
  },

  analyze(payload: AnalyzeRequest): Promise<AnalyzeResponse> {
    return requestJson<AnalyzeResponse>("/api/analyze", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  examples(): Promise<ExamplesResponse> {
    return requestJson<ExamplesResponse>("/api/examples");
  },

  glossary(params?: {
    domain?: string;
    source?: string;
    q?: string;
  }): Promise<GlossaryListResponse> {
    const search = new URLSearchParams();
    if (params?.domain) search.set("domain", params.domain);
    if (params?.source) search.set("source", params.source);
    if (params?.q) search.set("q", params.q);
    const qs = search.toString();
    return requestJson<GlossaryListResponse>(`/api/glossary${qs ? `?${qs}` : ""}`);
  },

  createGlossaryEntry(
    payload: CustomPronunciationPayload
  ): Promise<CustomPronunciationResponse> {
    return requestJson<CustomPronunciationResponse>("/api/glossary", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  updateGlossaryEntry(
    entryId: string,
    payload: CustomPronunciationPayload
  ): Promise<CustomPronunciationResponse> {
    return requestJson<CustomPronunciationResponse>(
      `/api/glossary/${encodeURIComponent(entryId)}`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      }
    );
  },

  deleteGlossaryEntry(entryId: string): Promise<{ deleted: boolean; id: string }> {
    return requestJson<{ deleted: boolean; id: string }>(
      `/api/glossary/${encodeURIComponent(entryId)}`,
      {
        method: "DELETE",
      }
    );
  },

  synthesize(payload: SynthesizeRequest): Promise<SynthesizeResponse> {
    return requestJson<SynthesizeResponse>("/api/synthesize", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  runs(limit = 25): Promise<RunsListResponse> {
    return requestJson<RunsListResponse>(`/api/runs?limit=${limit}`);
  },

  history(limit = 50, mode?: string): Promise<RunsListResponse> {
    const query = new URLSearchParams({ limit: String(limit) });
    if (mode && mode !== "all") {
      query.set("mode", mode);
    }
    return requestJson<RunsListResponse>(`/api/history?${query.toString()}`);
  },

  deleteHistory(
    runId: string
  ): Promise<{ deleted: boolean; id: string }> {
    return requestJson<{ deleted: boolean; id: string }>(
      `/api/history/${encodeURIComponent(runId)}`,
      { method: "DELETE" }
    );
  },
};
