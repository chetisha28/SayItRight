import type {
  AnalyzeRequest,
  AnalyzeResponse,
  CustomPronunciationPayload,
  CustomPronunciationResponse,
  DocumentExtractResponse,
  DocumentProcessRequest,
  DocumentProcessResponse,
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

  extractDocuments(
    files: File[],
    onProgress?: (percent: number) => void
  ): Promise<DocumentExtractResponse> {
    return new Promise((resolve, reject) => {
      const formData = new FormData();
      for (const file of files) {
        formData.append("files", file);
      }
      const xhr = new XMLHttpRequest();
      xhr.open("POST", "/api/documents/extract");

      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable && onProgress) {
          onProgress(Math.min(100, Math.round((evt.loaded / evt.total) * 100)));
        }
      };

      xhr.onload = () => {
        let parsed: Record<string, unknown> | null = null;
        try {
          parsed = JSON.parse(xhr.responseText) as Record<string, unknown>;
        } catch {
          parsed = null;
        }
        if (xhr.status >= 200 && xhr.status < 300 && parsed) {
          resolve(parsed as unknown as DocumentExtractResponse);
          return;
        }
        const detail =
          typeof parsed?.detail === "string"
            ? parsed.detail
            : `Upload failed (${xhr.status})`;
        reject(new ApiError(xhr.status, detail));
      };

      xhr.onerror = () => {
        reject(new TypeError("Network error while uploading file."));
      };

      xhr.send(formData);
    });
  },

  processDocument(
    payload: DocumentProcessRequest
  ): Promise<DocumentProcessResponse> {
    return requestJson<DocumentProcessResponse>("/api/documents/process", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  deleteDocument(
    documentId: string
  ): Promise<{ deleted: boolean; document_id: string }> {
    return requestJson<{ deleted: boolean; document_id: string }>(
      `/api/documents/${encodeURIComponent(documentId)}`,
      { method: "DELETE" }
    );
  },
};
