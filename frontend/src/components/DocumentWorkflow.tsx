import { useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Camera,
  Check,
  Download,
  ExternalLink,
  FileText,
  Image as ImageIcon,
  Loader2,
  Pause,
  Play,
  Sparkles,
  Upload,
  Volume2,
} from "lucide-react";
import { api } from "../api/client";
import type {
  DocumentExtractResponse,
  DocumentProcessResponse,
  InputMethod,
  LocaleOption,
  PageId,
  ProcessedSectionResult,
  SynthesizeResponse,
} from "../types/sayitright";
import { computeWordDiff } from "../utils/diff";
import {
  friendlyErrorMessage,
  friendlyTextType,
  summarizeImprovements,
} from "../utils/friendly";
import { AdvancedDetails, type AudioSettingsState } from "./AdvancedDetails";
import { CopyButton, SurfaceCard } from "./ui";

interface DocumentWorkflowProps {
  mode: Exclude<InputMethod, "text">;
  locale: LocaleOption;
  onLocaleChange: (locale: LocaleOption) => void;
  domainOverride: string;
  onDomainOverrideChange: (domain: string) => void;
  availableDomains: string[];
  gradiumConfigured: boolean;
  audioSettings: AudioSettingsState;
  onAudioSettingsChange: (next: AudioSettingsState) => void;
  onSavedToHistory: () => Promise<void>;
  onNavigate: (page: PageId) => void;
}

const MODE_CONFIG: Record<
  Exclude<InputMethod, "text">,
  {
    title: string;
    subtitle: string;
    accept: string;
    multiple: boolean;
    limits: string;
    readingText: string;
  }
> = {
  pdf: {
    title: "Drop a PDF file here, or click to choose",
    subtitle: "Works for both regular PDFs and scanned PDF pages",
    accept: ".pdf,application/pdf",
    multiple: false,
    limits: "Accepted: PDF · Maximum size: 15 MB · Up to 25 pages",
    readingText: "Reading your PDF...",
  },
  image: {
    title: "Drop photos or screenshots here, or click to choose",
    subtitle: "Works with phone photos, screenshots, receipts, and handwritten/printed notes",
    accept: ".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp",
    multiple: true,
    limits: "Accepted: JPG, JPEG, PNG, WEBP · Maximum size: 15 MB · Up to 10 images",
    readingText: "Reading text from your image...",
  },
  document: {
    title: "Drop a Word or Text document here, or click to choose",
    subtitle: "Keeps headings, paragraphs, and tables in natural order",
    accept:
      ".docx,.txt,application/vnd.openxmlformats-officedocument.wordprocessingml.document,text/plain",
    multiple: false,
    limits: "Accepted: DOCX or TXT · Maximum size: 15 MB",
    readingText: "Reading your document...",
  },
};

function InlineAudioBar({
  audioUrl,
  downloadName,
  label,
}: {
  audioUrl: string;
  downloadName: string;
  label?: string;
}) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);

  const togglePlay = async () => {
    const el = audioRef.current;
    if (!el) return;
    if (playing) {
      el.pause();
      setPlaying(false);
    } else {
      try {
        await el.play();
        setPlaying(true);
      } catch {
        setPlaying(false);
      }
    }
  };

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/10 bg-[#0b101b] px-3.5 py-2.5">
      <audio
        ref={audioRef}
        src={audioUrl}
        onEnded={() => setPlaying(false)}
      />
      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={togglePlay}
          className="flex h-9 w-9 items-center justify-center rounded-full bg-indigo-600 text-white transition hover:bg-indigo-500"
          aria-label={playing ? "Pause audio" : "Play audio"}
        >
          {playing ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
        </button>
        <span className="text-sm font-medium text-slate-200">
          {label || "Ready to listen"}
        </span>
      </div>
      <a
        href={audioUrl}
        download={downloadName}
        className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/[0.1]"
      >
        <Download className="h-3.5 w-3.5" />
        Download Audio
      </a>
    </div>
  );
}

export function DocumentWorkflow({
  mode,
  locale,
  onLocaleChange,
  domainOverride,
  onDomainOverrideChange,
  availableDomains,
  gradiumConfigured,
  audioSettings,
  onAudioSettingsChange,
  onSavedToHistory,
  onNavigate,
}: DocumentWorkflowProps) {
  const cfg = MODE_CONFIG[mode];
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);

  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [extractError, setExtractError] = useState<string | null>(null);

  const [extracted, setExtracted] = useState<DocumentExtractResponse | null>(null);
  const [editedTexts, setEditedTexts] = useState<Record<number, string>>({});
  const [selectedIndices, setSelectedIndices] = useState<number[]>([]);
  const [activePreviewIndex, setActivePreviewIndex] = useState<number>(1);
  const [selectionSnippet, setSelectionSnippet] = useState<string>("");

  const [processing, setProcessing] = useState(false);
  const [processError, setProcessError] = useState<string | null>(null);
  const [processed, setProcessed] = useState<DocumentProcessResponse | null>(null);

  // Synthesis cache per target key ("all" or "section_<idx>")
  const [synthMap, setSynthMap] = useState<Record<string, SynthesizeResponse>>({});
  const [synthesizingKey, setSynthesizingKey] = useState<string | null>(null);
  const [audioError, setAudioError] = useState<string | null>(null);

  const resetDocument = async () => {
    const oldId = extracted?.document_id;
    setExtracted(null);
    setEditedTexts({});
    setSelectedIndices([]);
    setSelectionSnippet("");
    setProcessed(null);
    setProcessError(null);
    setExtractError(null);
    setSynthMap({});
    setAudioError(null);
    if (oldId) {
      try {
        await api.deleteDocument(oldId);
      } catch {
        // Temp files also expire automatically
      }
    }
  };

  const handleFilesSelected = async (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);
    setExtractError(null);
    setProcessError(null);
    setProcessed(null);
    setSynthMap({});
    setAudioError(null);
    setSelectionSnippet("");
    setUploading(true);
    setUploadProgress(0);

    try {
      if (extracted?.document_id) {
        void api.deleteDocument(extracted.document_id).catch(() => {});
      }
      const res = await api.extractDocuments(files, (pct) => setUploadProgress(pct));
      setExtracted(res);
      const initialTexts: Record<number, string> = {};
      const validIndices: number[] = [];
      for (const sec of res.sections) {
        initialTexts[sec.index] = sec.text;
        if (sec.text.trim()) {
          validIndices.push(sec.index);
        }
      }
      setEditedTexts(initialTexts);
      setSelectedIndices(
        validIndices.length > 0
          ? validIndices
          : res.sections.map((s) => s.index)
      );
      setActivePreviewIndex(res.sections[0]?.index ?? 1);
    } catch (err) {
      setExtracted(null);
      setExtractError(friendlyErrorMessage(err, "document"));
    } finally {
      setUploading(false);
    }
  };

  const activeSection = useMemo(() => {
    if (!extracted || extracted.sections.length === 0) return null;
    return (
      extracted.sections.find((s) => s.index === activePreviewIndex) ??
      extracted.sections[0]
    );
  }, [extracted, activePreviewIndex]);

  const hasAnyEditableText = useMemo(() => {
    if (!extracted) return false;
    return selectedIndices.some((idx) => (editedTexts[idx] ?? "").trim().length > 0);
  }, [extracted, selectedIndices, editedTexts]);

  const toggleSectionSelected = (idx: number) => {
    setSelectedIndices((prev) =>
      prev.includes(idx) ? prev.filter((item) => item !== idx) : [...prev, idx]
    );
  };

  const handleProcessDocument = async (
    nextLocale: LocaleOption = locale,
    nextDomain: string = domainOverride,
    overrideText?: string
  ) => {
    if (!extracted) return;
    setProcessing(true);
    setProcessError(null);
    setAudioError(null);
    setSynthMap({});

    try {
      const res = await api.processDocument({
        document_id: extracted.document_id,
        sections: extracted.sections.map((sec) => ({
          index: sec.index,
          label: sec.label,
          text: editedTexts[sec.index] ?? sec.text,
        })),
        selected_indices: overrideText ? null : selectedIndices,
        override_text: overrideText || null,
        locale: nextLocale,
        domain_override: nextDomain || null,
        save_history: true,
      });
      setProcessed(res);
      await onSavedToHistory();
    } catch (err) {
      setProcessError(friendlyErrorMessage(err, "document"));
    } finally {
      setProcessing(false);
    }
  };

  const handleSynthesizeTarget = async (key: string, targetText: string) => {
    const trimmed = targetText.trim();
    if (!trimmed) return;
    setSynthesizingKey(key);
    setAudioError(null);
    try {
      const res = await api.synthesize({
        text: trimmed.slice(0, 10000),
        locale,
        domain_override: domainOverride || null,
        include_raw_ab: audioSettings.includeRawAb,
        use_tts_script: audioSettings.useTtsScript,
        enable_retry: audioSettings.enableRetry,
      });
      setSynthMap((prev) => ({ ...prev, [key]: res }));
      await onSavedToHistory();
    } catch (err) {
      setAudioError(friendlyErrorMessage(err, "audio"));
    } finally {
      setSynthesizingKey(null);
    }
  };

  const diff = useMemo(() => {
    if (!processed) return null;
    return computeWordDiff(
      processed.analysis.original_text,
      processed.analysis.spoken_script
    );
  }, [processed]);

  // 1. Upload Screen (when no file extracted yet)
  if (!extracted && !uploading) {
    return (
      <SurfaceCard className="p-5 sm:p-6">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void handleFilesSelected(e.dataTransfer.files);
          }}
          onClick={() => fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 text-center transition ${
            dragging
              ? "border-indigo-400 bg-indigo-500/10"
              : "border-white/15 bg-[#0b101b] hover:border-indigo-400/60"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={cfg.accept}
            multiple={cfg.multiple}
            className="hidden"
            onChange={(e) => {
              void handleFilesSelected(e.target.files);
              e.target.value = "";
            }}
          />

          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-600/20 text-indigo-300">
            {mode === "image" ? (
              <ImageIcon className="h-6 w-6" />
            ) : mode === "pdf" ? (
              <FileText className="h-6 w-6" />
            ) : (
              <Upload className="h-6 w-6" />
            )}
          </div>

          <p className="text-base font-medium text-white">{cfg.title}</p>
          <p className="mt-1 text-sm text-slate-400">{cfg.subtitle}</p>
          <p className="mt-3 text-xs text-slate-400">{cfg.limits}</p>
        </div>

        {mode === "image" && (
          <div className="mt-4 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-medium text-white transition hover:bg-indigo-500"
            >
              <Upload className="h-4 w-4" />
              Choose from Device / Gallery
            </button>

            <input
              ref={cameraInputRef}
              type="file"
              accept="image/*"
              capture="environment"
              className="hidden"
              onChange={(e) => {
                void handleFilesSelected(e.target.files);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={() => cameraInputRef.current?.click()}
              className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-white/[0.05] px-4 py-2.5 text-sm font-medium text-slate-100 transition hover:bg-white/[0.1]"
            >
              <Camera className="h-4 w-4" />
              Take a Photo
            </button>
          </div>
        )}

        {extractError && (
          <p className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {extractError}
          </p>
        )}
      </SurfaceCard>
    );
  }

  // 2. Upload & Extraction Progress Screen
  if (uploading) {
    return (
      <SurfaceCard className="px-6 py-12 text-center">
        <Loader2 className="mx-auto h-7 w-7 animate-spin text-indigo-400" />
        <p className="mt-3 text-base font-medium text-white">
          {uploadProgress < 100
            ? `Uploading file (${uploadProgress}%)...`
            : cfg.readingText}
        </p>
        <div className="mx-auto mt-4 h-2 w-full max-w-xs overflow-hidden rounded-full bg-white/10">
          <div
            className="h-full rounded-full bg-indigo-500 transition-all"
            style={{ width: `${Math.max(12, uploadProgress)}%` }}
          />
        </div>
      </SurfaceCard>
    );
  }

  if (!extracted) return null;

  // 3. Extracted Text Preview + Editable Check + "Make This Easier to Say"
  const isEmptyExtraction = extracted.status === "empty";

  return (
    <div className="space-y-6">
      <SurfaceCard className="p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
          <div>
            <h2 className="text-base font-semibold text-white">
              {extracted.filename}
            </h2>
            <p className="mt-0.5 text-xs text-slate-400">
              {extracted.sections.length}{" "}
              {extracted.file_type === "pdf"
                ? extracted.sections.length === 1
                  ? "page"
                  : "pages"
                : extracted.file_type === "image"
                ? extracted.sections.length === 1
                  ? "image"
                  : "images"
                : extracted.sections.length === 1
                ? "section"
                : "sections"}{" "}
              extracted · Check or fix any text below before continuing
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {extracted.file_url && (
              <a
                href={extracted.file_url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1.5 rounded-xl border border-white/15 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/[0.1]"
              >
                <ExternalLink className="h-3.5 w-3.5" />
                View Original
              </a>
            )}
            <button
              type="button"
              onClick={() => void resetDocument()}
              className="rounded-xl border border-white/15 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/[0.1]"
            >
              Upload another file
            </button>
          </div>
        </div>

        {/* Warnings Banner */}
        {extracted.warnings.length > 0 && (
          <div className="mt-4 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-300" />
              <div className="space-y-1">
                {extracted.warnings.map((w, idx) => (
                  <p key={idx}>{w}</p>
                ))}
              </div>
            </div>
          </div>
        )}

        {isEmptyExtraction ? (
          <div className="mt-5 rounded-xl border border-white/10 bg-[#0b101b] p-6 text-center">
            <p className="text-sm text-slate-300">
              No text could be read from this file automatically, so we paused here instead of guessing.
            </p>
            <button
              type="button"
              onClick={() => void resetDocument()}
              className="mt-4 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500"
            >
              Try Another File
            </button>
          </div>
        ) : (
          <>
            {/* Page / Section selector for multi-part docs */}
            {extracted.sections.length > 1 && (
              <div className="mt-4 flex flex-wrap items-center gap-2">
                <span className="text-xs font-medium text-slate-400">
                  Pages to include:
                </span>
                {extracted.sections.map((sec) => {
                  const checked = selectedIndices.includes(sec.index);
                  const active = activeSection?.index === sec.index;
                  return (
                    <div
                      key={sec.index}
                      className={`inline-flex items-center overflow-hidden rounded-xl border text-xs ${
                        active
                          ? "border-indigo-400 bg-indigo-500/15"
                          : "border-white/10 bg-[#0b101b]"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => toggleSectionSelected(sec.index)}
                        className="px-2 py-1.5 text-slate-300 hover:bg-white/[0.06]"
                        aria-label={`Include ${sec.label}`}
                        title={checked ? "Included (click to skip)" : "Skipped (click to include)"}
                      >
                        <span
                          className={`inline-flex h-4 w-4 items-center justify-center rounded border ${
                            checked
                              ? "border-indigo-400 bg-indigo-600 text-white"
                              : "border-white/25 bg-transparent"
                          }`}
                        >
                          {checked && <Check className="h-3 w-3" />}
                        </span>
                      </button>
                      <button
                        type="button"
                        onClick={() => setActivePreviewIndex(sec.index)}
                        className="px-2.5 py-1.5 font-medium text-slate-100 hover:bg-white/[0.06]"
                      >
                        {sec.label}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Preview + Editable Text Area */}
            {activeSection && (
              <div
                className={`mt-4 grid grid-cols-1 gap-4 ${
                  activeSection.preview_url ? "md:grid-cols-2" : ""
                }`}
              >
                {activeSection.preview_url && (
                  <div className="rounded-xl border border-white/10 bg-[#0b101b] p-3">
                    <div className="mb-2 flex items-center justify-between text-xs text-slate-400">
                      <span>Original ({activeSection.label})</span>
                      {activeSection.extraction_method === "ocr" &&
                        activeSection.confidence !== null && (
                          <span>
                            Scan clarity: {Math.round(activeSection.confidence * 100)}%
                          </span>
                        )}
                    </div>
                    <img
                      src={activeSection.preview_url}
                      alt={`Original ${activeSection.label}`}
                      className="max-h-80 w-full rounded-lg border border-white/[0.06] bg-white object-contain"
                    />
                  </div>
                )}

                <div>
                  <div className="mb-1.5 flex items-center justify-between text-xs text-slate-400">
                    <label htmlFor={`extracted-edit-${activeSection.index}`}>
                      Extracted text ({activeSection.label}) — feel free to fix any typos
                    </label>
                  </div>
                  <textarea
                    id={`extracted-edit-${activeSection.index}`}
                    rows={10}
                    value={editedTexts[activeSection.index] ?? ""}
                    onChange={(e) =>
                      setEditedTexts((prev) => ({
                        ...prev,
                        [activeSection.index]: e.target.value,
                      }))
                    }
                    onSelect={(e) => {
                      const el = e.currentTarget;
                      const sel = el.value
                        .slice(el.selectionStart ?? 0, el.selectionEnd ?? 0)
                        .trim();
                      setSelectionSnippet(sel.length >= 4 ? sel : "");
                    }}
                    className="w-full resize-y rounded-xl border border-white/10 bg-[#0b101b] p-3.5 text-sm leading-relaxed text-slate-100 outline-none focus:border-indigo-500"
                  />
                </div>
              </div>
            )}

            <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs text-slate-400">
                {selectedIndices.length === 0
                  ? "Select at least one page or section above."
                  : selectionSnippet
                  ? "Tip: You selected a portion of text — you can process just your selection or the whole file."
                  : "Everything looks good? Click the button to make it easier to say."}
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                {selectionSnippet && (
                  <button
                    type="button"
                    onClick={() =>
                      void handleProcessDocument(locale, domainOverride, selectionSnippet)
                    }
                    disabled={processing}
                    className="rounded-xl border border-indigo-400/40 bg-indigo-500/15 px-4 py-2.5 text-sm font-medium text-indigo-100 transition hover:bg-indigo-500/25 disabled:opacity-50"
                  >
                    Improve Selected Text Only
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => void handleProcessDocument()}
                  disabled={processing || !hasAnyEditableText}
                  className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-base font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {processing ? (
                    <Loader2 className="h-5 w-5 animate-spin" />
                  ) : (
                    <Sparkles className="h-5 w-5" />
                  )}
                  Make This Easier to Say
                </button>
              </div>
            </div>
          </>
        )}

        {processError && (
          <p className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {processError}
          </p>
        )}
      </SurfaceCard>

      {/* Processing Loading State */}
      {processing && (
        <SurfaceCard className="flex items-center justify-center gap-3 px-6 py-8">
          <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
          <span className="text-base font-medium text-slate-200">
            Making your document easier to pronounce...
          </span>
        </SurfaceCard>
      )}

      {/* Processed Results Experience */}
      {!processing && processed && (
        <div className="space-y-5">
          <SurfaceCard className="p-5 sm:p-6">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
              <p className="text-base font-medium text-slate-100">
                {summarizeImprovements(processed.analysis)}
              </p>
              <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-xs font-medium text-slate-300">
                {friendlyTextType(processed.analysis.resolved_domain)}
              </span>
            </div>

            <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Original extracted text
                </div>
                <p className="max-h-64 overflow-y-auto whitespace-pre-wrap text-sm leading-relaxed text-slate-300">
                  {diff
                    ? diff.originalTokens.map((tok, idx) => (
                        <span key={`${tok.text}-${idx}`}>
                          <span
                            className={
                              tok.changed
                                ? "rounded bg-white/10 px-1 py-0.5 text-slate-100"
                                : ""
                            }
                          >
                            {tok.text}
                          </span>{" "}
                        </span>
                      ))
                    : processed.analysis.original_text}
                </p>
              </div>

              <div className="rounded-xl border border-indigo-400/30 bg-indigo-950/20 p-4">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-indigo-300">
                  Improved spoken text
                </div>
                <p className="max-h-64 overflow-y-auto whitespace-pre-wrap text-sm leading-relaxed text-white">
                  {diff
                    ? diff.normalizedTokens.map((tok, idx) => (
                        <span key={`${tok.text}-${idx}`}>
                          <span
                            className={
                              tok.changed
                                ? "rounded bg-emerald-500/20 px-1 py-0.5 font-medium text-emerald-200"
                                : ""
                            }
                          >
                            {tok.text}
                          </span>{" "}
                        </span>
                      ))
                    : processed.analysis.spoken_script}
                </p>
              </div>
            </div>

            {/* Key Pronunciation Corrections */}
            {Object.keys(processed.analysis.pronunciation_hints).length > 0 && (
              <div className="mt-4 rounded-xl border border-white/10 bg-[#0b101b] p-3.5">
                <div className="mb-2 text-xs font-medium text-slate-400">
                  Important pronunciation guides added
                </div>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(processed.analysis.pronunciation_hints).map(
                    ([term, hint]) => (
                      <span
                        key={term}
                        className="rounded-lg border border-white/10 bg-white/[0.04] px-2.5 py-1 text-xs text-slate-200"
                      >
                        <strong>{term}</strong> → {hint}
                      </span>
                    )
                  )}
                </div>
              </div>
            )}

            {/* Primary Document Actions */}
            <div className="mt-5 flex flex-wrap items-center gap-3">
              {processed.sections.length === 1 && (
                <button
                  type="button"
                  onClick={() =>
                    void handleSynthesizeTarget("all", processed.analysis.original_text)
                  }
                  disabled={synthesizingKey !== null || !gradiumConfigured}
                  className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45"
                >
                  {synthesizingKey === "all" ? (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  ) : (
                    <Volume2 className="h-4 w-4" />
                  )}
                  {synthesizingKey === "all" ? "Creating audio..." : "Listen to It"}
                </button>
              )}

              <CopyButton text={processed.analysis.spoken_script} label="Copy Text" />
            </div>

            {!gradiumConfigured && (
              <p className="mt-3 text-xs text-slate-400">
                Voice playback isn&apos;t turned on yet on this server, so only text reading is active right now.
              </p>
            )}

            {audioError && (
              <p className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200">
                {audioError}
              </p>
            )}

            {synthMap.all?.enhanced_audio_url && (
              <div className="mt-4">
                <InlineAudioBar
                  audioUrl={synthMap.all.enhanced_audio_url}
                  downloadName={`sayitright_${synthMap.all.run_id}.wav`}
                />
              </div>
            )}
          </SurfaceCard>

          {/* Page-wise / Section-wise Results & Audio Playback */}
          {processed.sections.length > 1 && (
            <div className="space-y-3">
              <h3 className="text-sm font-medium text-slate-300">
                Listen page by page ({processed.sections.length} parts)
              </h3>
              {processed.sections.map((sec: ProcessedSectionResult) => {
                const key = `sec_${sec.index}`;
                const secAudio = synthMap[key];
                const isBusy = synthesizingKey === key;

                return (
                  <SurfaceCard key={sec.index} className="p-4 sm:p-5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-sm font-semibold text-white">
                        {sec.label}
                      </span>
                      <div className="flex flex-wrap items-center gap-2">
                        <CopyButton text={sec.spoken_script} label="Copy" />
                        <button
                          type="button"
                          onClick={() =>
                            void handleSynthesizeTarget(key, sec.original_text)
                          }
                          disabled={synthesizingKey !== null || !gradiumConfigured}
                          className="inline-flex items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-45"
                        >
                          {isBusy ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Volume2 className="h-3.5 w-3.5" />
                          )}
                          {isBusy ? "Creating..." : `Listen to ${sec.label}`}
                        </button>
                      </div>
                    </div>

                    <p className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-slate-100">
                      {sec.spoken_script}
                    </p>

                    {secAudio?.enhanced_audio_url && (
                      <div className="mt-3">
                        <InlineAudioBar
                          label={`${sec.label} audio`}
                          audioUrl={secAudio.enhanced_audio_url}
                          downloadName={`sayitright_${sec.label.toLowerCase().replace(/\s+/g, "_")}.wav`}
                        />
                      </div>
                    )}
                  </SurfaceCard>
                );
              })}
            </div>
          )}

          <AdvancedDetails
            analysis={processed.analysis}
            synthResult={
              synthMap.all ?? Object.values(synthMap)[0] ?? null
            }
            locale={locale}
            onLocaleChange={onLocaleChange}
            domainOverride={domainOverride}
            onDomainOverrideChange={onDomainOverrideChange}
            availableDomains={availableDomains}
            audioSettings={audioSettings}
            onAudioSettingsChange={onAudioSettingsChange}
            analyzing={processing}
            onReanalyzeWithSettings={(nextLoc, nextDom) =>
              handleProcessDocument(nextLoc, nextDom)
            }
            onNavigate={onNavigate}
          />
        </div>
      )}
    </div>
  );
}
