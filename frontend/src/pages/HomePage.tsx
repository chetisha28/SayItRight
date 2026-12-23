import { useEffect, useMemo, useRef, useState } from "react";
import {
  Download,
  FileText,
  FileUp,
  Image as ImageIcon,
  Keyboard,
  Loader2,
  Pause,
  Play,
  Sparkles,
  Volume2,
} from "lucide-react";
import type {
  AnalyzeResponse,
  InputMethod,
  LocaleOption,
  PageId,
  SynthesizeResponse,
} from "../types/sayitright";
import { computeWordDiff } from "../utils/diff";
import {
  FRIENDLY_SAMPLES,
  friendlyTextType,
  summarizeImprovements,
} from "../utils/friendly";
import {
  AdvancedDetails,
  type AudioSettingsState,
} from "../components/AdvancedDetails";
import { DocumentWorkflow } from "../components/DocumentWorkflow";
import { CopyButton, SurfaceCard } from "../components/ui";

const INPUT_OPTIONS: {
  id: InputMethod;
  label: string;
  sublabel: string;
  icon: typeof Keyboard;
}[] = [
  {
    id: "text",
    label: "Type or Paste Text",
    sublabel: "Write or paste words",
    icon: Keyboard,
  },
  {
    id: "pdf",
    label: "Upload PDF",
    sublabel: "Regular or scanned PDF",
    icon: FileText,
  },
  {
    id: "image",
    label: "Upload Image",
    sublabel: "Photo or screenshot",
    icon: ImageIcon,
  },
  {
    id: "document",
    label: "Upload Document",
    sublabel: "Word (.docx) or .txt",
    icon: FileUp,
  },
];

interface HomePageProps {
  inputMethod: InputMethod;
  onInputMethodChange: (method: InputMethod) => void;
  text: string;
  onTextChange: (value: string) => void;
  locale: LocaleOption;
  onLocaleChange: (locale: LocaleOption) => void;
  domainOverride: string;
  onDomainOverrideChange: (domain: string) => void;
  availableDomains: string[];
  gradiumConfigured: boolean;
  analyzing: boolean;
  synthesizing: boolean;
  analysis: AnalyzeResponse | null;
  synthResult: SynthesizeResponse | null;
  error: string | null;
  audioError: string | null;
  audioSettings: AudioSettingsState;
  onAudioSettingsChange: (next: AudioSettingsState) => void;
  onImprove: (nextLocale?: LocaleOption, nextDomain?: string) => Promise<void>;
  onListen: () => Promise<void>;
  onClearAll: () => void;
  onSavedToHistory: () => Promise<void>;
  onNavigate: (page: PageId) => void;
}

function formatClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

export function HomePage({
  inputMethod,
  onInputMethodChange,
  text,
  onTextChange,
  locale,
  onLocaleChange,
  domainOverride,
  onDomainOverrideChange,
  availableDomains,
  gradiumConfigured,
  analyzing,
  synthesizing,
  analysis,
  synthResult,
  error,
  audioError,
  audioSettings,
  onAudioSettingsChange,
  onImprove,
  onListen,
  onClearAll,
  onSavedToHistory,
  onNavigate,
}: HomePageProps) {
  const [sampleIndex, setSampleIndex] = useState(0);
  const [emptyHint, setEmptyHint] = useState<string | null>(null);
  const [clipboardHint, setClipboardHint] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);

  useEffect(() => {
    setPlaying(false);
    setCurrentTime(0);
    setDuration(0);
  }, [synthResult?.enhanced_audio_url]);

  const wordCount = useMemo(() => {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }, [text]);

  const diff = useMemo(() => {
    if (!analysis) return null;
    return computeWordDiff(analysis.original_text, analysis.spoken_script);
  }, [analysis]);

  const handleImproveClick = () => {
    if (!text.trim()) {
      setEmptyHint("Please type or paste some text first.");
      return;
    }
    setEmptyHint(null);
    void onImprove();
  };

  const handleTrySample = () => {
    const sample = FRIENDLY_SAMPLES[sampleIndex % FRIENDLY_SAMPLES.length];
    setSampleIndex((i) => i + 1);
    setEmptyHint(null);
    setClipboardHint(null);
    onTextChange(sample.text);
  };

  const handlePaste = async () => {
    setClipboardHint(null);
    setEmptyHint(null);
    try {
      const clip = await navigator.clipboard.readText();
      if (clip) {
        onTextChange(clip);
      } else {
        setClipboardHint("Your clipboard is empty.");
      }
    } catch {
      setClipboardHint("Tip: Click inside the box and press Ctrl+V (or Cmd+V) to paste.");
    }
  };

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
    <div className="mx-auto max-w-3xl">
      {/* Step 1: Simple Friendly Hero */}
      <div className="mb-7 text-center">
        <h1 className="text-3xl font-semibold tracking-tight text-white sm:text-4xl">
          How would you like to share your text?
        </h1>
        <p className="mt-2.5 text-base text-slate-300">
          Pick one option below and we&apos;ll make it easier to pronounce.
        </p>
      </div>

      {/* Four Simple Input Options */}
      <div
        role="tablist"
        aria-label="Choose how to provide your text"
        className="mb-6 grid grid-cols-2 gap-3 sm:grid-cols-4"
      >
        {INPUT_OPTIONS.map(({ id, label, sublabel, icon: Icon }) => {
          const active = inputMethod === id;
          return (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => onInputMethodChange(id)}
              className={`flex flex-col items-start rounded-2xl border p-3.5 text-left transition ${
                active
                  ? "border-indigo-400 bg-indigo-600/15 text-white"
                  : "border-white/10 bg-[#121826] text-slate-300 hover:border-white/25 hover:text-white"
              }`}
            >
              <Icon
                className={`mb-2 h-5 w-5 ${
                  active ? "text-indigo-300" : "text-slate-400"
                }`}
              />
              <span className="text-sm font-semibold leading-snug">{label}</span>
              <span className="mt-0.5 text-xs text-slate-400">{sublabel}</span>
            </button>
          );
        })}
      </div>

      {/* File Upload Modes (PDF / Image / Document) */}
      {inputMethod !== "text" ? (
        <DocumentWorkflow
          key={inputMethod}
          mode={inputMethod}
          locale={locale}
          onLocaleChange={onLocaleChange}
          domainOverride={domainOverride}
          onDomainOverrideChange={onDomainOverrideChange}
          availableDomains={availableDomains}
          gradiumConfigured={gradiumConfigured}
          audioSettings={audioSettings}
          onAudioSettingsChange={onAudioSettingsChange}
          onSavedToHistory={onSavedToHistory}
          onNavigate={onNavigate}
        />
      ) : (
        <>
          {/* Type or Paste Text Card */}
      <SurfaceCard className="p-5 sm:p-6">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <label
            htmlFor="main-text-input"
            className="text-sm font-medium text-slate-200"
          >
            Your text
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={handleTrySample}
              className="rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-white/[0.1]"
            >
              Try a sample
            </button>
            <button
              type="button"
              onClick={handlePaste}
              className="rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-white/[0.1]"
            >
              Paste
            </button>
            <button
              type="button"
              onClick={() => {
                setEmptyHint(null);
                setClipboardHint(null);
                onClearAll();
              }}
              disabled={!text && !analysis}
              className="rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:bg-white/[0.1] disabled:cursor-not-allowed disabled:opacity-40"
            >
              Clear
            </button>
          </div>
        </div>

        <textarea
          id="main-text-input"
          value={text}
          onChange={(e) => {
            setEmptyHint(null);
            onTextChange(e.target.value);
          }}
          rows={5}
          maxLength={10000}
          placeholder="Example: Dr. Mehta | 06/12/2026 | Paid ₹12,500 Dr. | Tab. Azithro 500mg BD"
          className="w-full resize-y rounded-xl border border-white/10 bg-[#0b101b] p-4 text-base leading-relaxed text-slate-100 placeholder-slate-500 outline-none transition focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="text-sm text-slate-400">
            {wordCount} {wordCount === 1 ? "word" : "words"}
            {text.length > 8500 && (
              <span className="ml-2 text-amber-300">
                ({text.length.toLocaleString()} / 10,000 characters max)
              </span>
            )}
          </div>

          <button
            type="button"
            onClick={handleImproveClick}
            disabled={analyzing}
            className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-base font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50 sm:w-auto"
          >
            {analyzing ? (
              <Loader2 className="h-5 w-5 animate-spin" />
            ) : (
              <Sparkles className="h-5 w-5" />
            )}
            Improve My Text
          </button>
        </div>

        {emptyHint && (
          <p className="mt-3 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-sm text-amber-200">
            {emptyHint}
          </p>
        )}

        {clipboardHint && (
          <p className="mt-3 rounded-xl border border-white/10 bg-white/[0.04] px-4 py-2.5 text-sm text-slate-300">
            {clipboardHint}
          </p>
        )}

        {error && (
          <p className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {error}
          </p>
        )}
      </SurfaceCard>

      {/* Step 3: Calm Loading Message */}
      {analyzing && (
        <SurfaceCard className="mt-6 flex items-center justify-center gap-3 px-6 py-8">
          <Loader2 className="h-5 w-5 animate-spin text-indigo-400" />
          <span className="text-base font-medium text-slate-200">
            Making your text easier to pronounce...
          </span>
        </SurfaceCard>
      )}

      {/* Step 4: The Main Result Screen */}
      {!analyzing && analysis && (
        <div className="mt-6 space-y-5">
          <SurfaceCard className="p-5 sm:p-6">
            {/* Simple explanation header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 pb-4">
              <p className="text-base font-medium text-slate-100">
                {summarizeImprovements(analysis)}
              </p>
              <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-xs font-medium text-slate-300">
                {friendlyTextType(analysis.resolved_domain)}
              </span>
            </div>

            {/* Side-by-side comparison */}
            <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                  Your original text
                </div>
                <p className="text-base leading-relaxed text-slate-300">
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
                    : analysis.original_text}
                </p>
              </div>

              <div className="rounded-xl border border-indigo-400/30 bg-indigo-950/20 p-4">
                <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-indigo-300">
                  Easier-to-say version
                </div>
                <p className="text-base leading-relaxed text-white">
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
                    : analysis.spoken_script}
                </p>
              </div>
            </div>

            {/* Two Obvious Primary Actions */}
            <div className="mt-6 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={onListen}
                disabled={synthesizing || !gradiumConfigured}
                title={
                  gradiumConfigured
                    ? "Create audio you can listen to"
                    : "Voice playback needs a voice key configured"
                }
                className="inline-flex flex-1 items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-45 sm:flex-initial"
              >
                {synthesizing ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Volume2 className="h-4 w-4" />
                )}
                {synthesizing ? "Creating audio..." : "Listen to It"}
              </button>

              <CopyButton
                text={analysis.spoken_script}
                label="Copy Text"
                variant="secondary"
                className="flex-1 sm:flex-initial"
              />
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

            {/* Simple Inline Audio Player once generated */}
            {synthResult && synthResult.enhanced_audio_url && (
              <div className="mt-5 rounded-xl border border-white/10 bg-[#0b101b] p-4">
                <audio
                  ref={audioRef}
                  src={synthResult.enhanced_audio_url}
                  onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                  onLoadedMetadata={(e) => setDuration(e.currentTarget.duration)}
                  onEnded={() => setPlaying(false)}
                />
                <div className="flex flex-wrap items-center gap-3">
                  <button
                    type="button"
                    onClick={togglePlay}
                    className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-indigo-600 text-white transition hover:bg-indigo-500"
                    aria-label={playing ? "Pause audio" : "Play audio"}
                  >
                    {playing ? (
                      <Pause className="h-4 w-4" />
                    ) : (
                      <Play className="ml-0.5 h-4 w-4" />
                    )}
                  </button>

                  <div className="min-w-[160px] flex-1">
                    <input
                      type="range"
                      aria-label="Audio playback position"
                      min={0}
                      max={duration || 0}
                      step={0.05}
                      value={currentTime}
                      onChange={(e) => {
                        const t = Number(e.target.value);
                        if (audioRef.current) {
                          audioRef.current.currentTime = t;
                        }
                        setCurrentTime(t);
                      }}
                      className="h-1.5 w-full cursor-pointer accent-indigo-500"
                    />
                    <div className="mt-1 flex justify-between font-mono text-xs text-slate-400">
                      <span>{formatClock(currentTime)}</span>
                      <span>{formatClock(duration)}</span>
                    </div>
                  </div>

                  <a
                    href={synthResult.enhanced_audio_url}
                    download={`sayitright_${synthResult.run_id}.wav`}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2 text-xs font-medium text-slate-200 hover:bg-white/[0.1]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Download Audio
                  </a>
                </div>
              </div>
            )}
          </SurfaceCard>

          {/* Step 5: Collapsed-by-default Advanced Details */}
          <AdvancedDetails
            analysis={analysis}
            synthResult={synthResult}
            locale={locale}
            onLocaleChange={onLocaleChange}
            domainOverride={domainOverride}
            onDomainOverrideChange={onDomainOverrideChange}
            availableDomains={availableDomains}
            audioSettings={audioSettings}
            onAudioSettingsChange={onAudioSettingsChange}
            analyzing={analyzing}
            onReanalyzeWithSettings={onImprove}
            onNavigate={onNavigate}
          />
        </div>
      )}
        </>
      )}
    </div>
  );
}
