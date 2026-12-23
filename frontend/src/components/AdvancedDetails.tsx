import { useState } from "react";
import { ChevronDown, ChevronRight, Download, Play, Pause, SlidersHorizontal } from "lucide-react";
import type {
  AnalyzeResponse,
  LocaleOption,
  PageId,
  SynthesizeResponse,
} from "../types/sayitright";
import {
  friendlyReason,
  friendlyTextType,
} from "../utils/friendly";
import { CopyButton, SurfaceCard } from "./ui";

export interface AudioSettingsState {
  includeRawAb: boolean;
  useTtsScript: boolean;
  enableRetry: boolean;
}

interface AdvancedDetailsProps {
  analysis: AnalyzeResponse;
  synthResult: SynthesizeResponse | null;
  locale: LocaleOption;
  onLocaleChange: (locale: LocaleOption) => void;
  domainOverride: string;
  onDomainOverrideChange: (domain: string) => void;
  availableDomains: string[];
  audioSettings: AudioSettingsState;
  onAudioSettingsChange: (next: AudioSettingsState) => void;
  analyzing: boolean;
  onReanalyzeWithSettings: (nextLocale?: LocaleOption, nextDomain?: string) => Promise<void>;
  onNavigate: (page: PageId) => void;
}

function AccordionRow({
  title,
  hint,
  isOpen,
  onToggle,
  children,
}: {
  title: string;
  hint?: string;
  isOpen: boolean;
  onToggle: () => void;
  children: React.ReactNode;
}) {
  return (
    <div className="border-b border-white/10 last:border-b-0">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={isOpen}
        className="flex w-full items-center justify-between gap-4 px-5 py-4 text-left transition hover:bg-white/[0.03]"
      >
        <div>
          <div className="text-sm font-medium text-slate-100">{title}</div>
          {hint && <div className="mt-0.5 text-xs text-slate-400">{hint}</div>}
        </div>
        {isOpen ? (
          <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />
        ) : (
          <ChevronRight className="h-4 w-4 shrink-0 text-slate-400" />
        )}
      </button>
      {isOpen && <div className="border-t border-white/[0.06] px-5 py-4">{children}</div>}
    </div>
  );
}

function SimpleComparePlayer({
  label,
  audioUrl,
  downloadName,
}: {
  label: string;
  audioUrl: string;
  downloadName: string;
}) {
  const [playing, setPlaying] = useState(false);
  const [audioEl, setAudioEl] = useState<HTMLAudioElement | null>(null);

  const toggle = async () => {
    if (!audioEl) return;
    if (playing) {
      audioEl.pause();
      setPlaying(false);
    } else {
      try {
        await audioEl.play();
        setPlaying(true);
      } catch {
        setPlaying(false);
      }
    }
  };

  return (
    <div className="flex items-center justify-between gap-3 rounded-xl border border-white/10 bg-[#0b101b] px-3.5 py-2.5">
      <audio
        ref={setAudioEl}
        src={audioUrl}
        onEnded={() => setPlaying(false)}
      />
      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={toggle}
          className="flex h-8 w-8 items-center justify-center rounded-full bg-white/10 text-slate-100 transition hover:bg-white/20"
          aria-label={playing ? `Pause ${label}` : `Play ${label}`}
        >
          {playing ? <Pause className="h-3.5 w-3.5" /> : <Play className="ml-0.5 h-3.5 w-3.5" />}
        </button>
        <span className="text-sm text-slate-200">{label}</span>
      </div>
      <a
        href={audioUrl}
        download={downloadName}
        className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 px-2.5 py-1 text-xs text-slate-300 hover:bg-white/[0.06]"
      >
        <Download className="h-3.5 w-3.5" />
        Save
      </a>
    </div>
  );
}

export function AdvancedDetails({
  analysis,
  synthResult,
  locale,
  onLocaleChange,
  domainOverride,
  onDomainOverrideChange,
  availableDomains,
  audioSettings,
  onAudioSettingsChange,
  analyzing,
  onReanalyzeWithSettings,
  onNavigate,
}: AdvancedDetailsProps) {
  const [openSection, setOpenSection] = useState<string | null>(null);
  const [showTechnicalFormats, setShowTechnicalFormats] = useState(false);
  const [showTechnicalMetrics, setShowTechnicalMetrics] = useState(false);

  const toggle = (key: string) =>
    setOpenSection((prev) => (prev === key ? null : key));

  const hintsEntries = Object.entries(analysis.pronunciation_hints);
  const trickyWords = [
    ...analysis.high_risk_tokens,
    ...analysis.medium_risk_tokens,
  ];

  const accuracyPct = synthResult
    ? Math.max(0, Math.round((1 - synthResult.enhanced_eval.normalized_wer) * 100))
    : null;
  const keptPct = synthResult
    ? Math.round(synthResult.enhanced_eval.entity_preservation * 100)
    : null;

  return (
    <section aria-label="Optional details" className="mt-8">
      <div className="mb-3 flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-400">
        <SlidersHorizontal className="h-3.5 w-3.5" />
        <span>More options &amp; details</span>
      </div>

      <SurfaceCard className="overflow-hidden">
        {/* 1. See what changed */}
        <AccordionRow
          title="See what changed"
          hint={
            analysis.tagged_spans.length > 0
              ? `${analysis.tagged_spans.length} numbers, dates, or short forms expanded`
              : "Review phrase-by-phrase updates"
          }
          isOpen={openSection === "changes"}
          onToggle={() => toggle("changes")}
        >
          {analysis.tagged_spans.length === 0 ? (
            <p className="text-sm text-slate-400">
              No special numbers or abbreviations needed to be rewritten in this text.
            </p>
          ) : (
            <div className="space-y-2">
              {analysis.tagged_spans.map((span, idx) => (
                <div
                  key={`${span.raw}-${idx}`}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-[#0b101b] px-4 py-2.5 text-sm"
                >
                  <span className="font-mono text-slate-300">{span.raw}</span>
                  <span className="font-medium text-emerald-300">→ {span.spoken}</span>
                </div>
              ))}
            </div>
          )}
        </AccordionRow>

        {/* 2. See pronunciation details */}
        <AccordionRow
          title="See pronunciation details"
          hint="Difficult words, how to say them, and type of text"
          isOpen={openSection === "pronunciation"}
          onToggle={() => toggle("pronunciation")}
        >
          <div className="space-y-5 text-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-[#0b101b] px-4 py-3">
              <span className="text-slate-400">Type of text</span>
              <span className="font-medium text-slate-100">
                {friendlyTextType(analysis.resolved_domain)}
              </span>
            </div>

            <div>
              <h4 className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                How to say tricky words
              </h4>
              {hintsEntries.length === 0 ? (
                <p className="text-sm text-slate-400">
                  All words use standard pronunciation.
                </p>
              ) : (
                <div className="space-y-2">
                  {hintsEntries.map(([term, hint]) => (
                    <div
                      key={term}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.08] bg-[#0b101b] px-4 py-2.5"
                    >
                      <span className="font-medium text-slate-100">{term}</span>
                      <span className="text-indigo-300">Say: &ldquo;{hint}&rdquo;</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div>
              <h4 className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                Difficult words we checked ({trickyWords.length})
              </h4>
              {trickyWords.length === 0 ? (
                <p className="text-sm text-slate-400">
                  No difficult words spotted.
                </p>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {trickyWords.map((tok, idx) => (
                    <div
                      key={`${tok.token}-${idx}`}
                      className="rounded-xl border border-white/10 bg-[#0b101b] px-3 py-2 text-xs"
                    >
                      <span className="font-mono font-medium text-slate-100">
                        {tok.token}
                      </span>
                      {tok.reasons.length > 0 && (
                        <span className="ml-2 text-slate-400">
                          · {tok.reasons.map(friendlyReason).join(", ")}
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {analysis.critical_entities.length > 0 && (
              <div>
                <h4 className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                  Important numbers &amp; details protected
                </h4>
                <div className="flex flex-wrap gap-2">
                  {analysis.critical_entities.map((ent, idx) => (
                    <span
                      key={`${ent}-${idx}`}
                      className="rounded-lg border border-white/10 bg-[#0b101b] px-2.5 py-1 font-mono text-xs text-slate-200"
                    >
                      {ent}
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div className="pt-1">
              <button
                type="button"
                onClick={() => setShowTechnicalFormats((v) => !v)}
                className="text-xs font-medium text-indigo-300 hover:text-indigo-200"
              >
                {showTechnicalFormats
                  ? "Hide advanced speech formats"
                  : "Show advanced speech formats (for developers)"}
              </button>

              {showTechnicalFormats && (
                <div className="mt-3 space-y-3">
                  <div className="rounded-xl border border-white/10 bg-[#0b101b] p-3.5">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-medium text-slate-300">
                        Speech-ready guide script
                      </span>
                      <CopyButton text={analysis.tts_script} label="Copy" />
                    </div>
                    <pre className="max-h-40 overflow-auto whitespace-pre-wrap font-mono text-xs text-slate-300">
                      {analysis.tts_script}
                    </pre>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-[#0b101b] p-3.5">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-medium text-slate-300">
                        Advanced speech format (SSML)
                      </span>
                      <CopyButton text={analysis.ssml_script} label="Copy" />
                    </div>
                    <pre className="max-h-40 overflow-auto whitespace-pre-wrap font-mono text-xs text-slate-300">
                      {analysis.ssml_script}
                    </pre>
                  </div>
                </div>
              )}
            </div>
          </div>
        </AccordionRow>

        {/* 3. Advanced audio settings */}
        <AccordionRow
          title="Advanced audio settings"
          hint="Date style, text category, and voice playback choices"
          isOpen={openSection === "settings"}
          onToggle={() => toggle("settings")}
        >
          <div className="space-y-4 text-sm">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-1.5 block text-xs font-medium text-slate-300">
                  Date format style
                </label>
                <div className="grid grid-cols-2 gap-1 rounded-xl border border-white/10 bg-[#0b101b] p-1">
                  {(["en-IN", "en-US"] as const).map((loc) => (
                    <button
                      key={loc}
                      type="button"
                      onClick={() => {
                        onLocaleChange(loc);
                        void onReanalyzeWithSettings(loc, domainOverride);
                      }}
                      disabled={analyzing}
                      className={`rounded-lg px-3 py-2 text-xs font-medium transition ${
                        locale === loc
                          ? "bg-indigo-600 text-white"
                          : "text-slate-300 hover:bg-white/[0.05]"
                      }`}
                    >
                      {loc === "en-IN" ? "Day / Month (en-IN)" : "Month / Day (en-US)"}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label
                  htmlFor="advanced-domain"
                  className="mb-1.5 block text-xs font-medium text-slate-300"
                >
                  Type of text
                </label>
                <select
                  id="advanced-domain"
                  value={domainOverride}
                  onChange={(e) => {
                    const nextDom = e.target.value;
                    onDomainOverrideChange(nextDom);
                    void onReanalyzeWithSettings(locale, nextDom);
                  }}
                  disabled={analyzing}
                  className="w-full rounded-xl border border-white/10 bg-[#0b101b] px-3 py-2 text-sm text-slate-100 outline-none focus:border-indigo-500"
                >
                  <option value="">Detect automatically (Recommended)</option>
                  {availableDomains.map((dom) => (
                    <option key={dom} value={dom}>
                      {friendlyTextType(dom)}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="space-y-2.5 border-t border-white/[0.08] pt-3">
              <label className="flex cursor-pointer items-center gap-2.5 text-sm text-slate-200">
                <input
                  type="checkbox"
                  checked={audioSettings.useTtsScript}
                  onChange={(e) =>
                    onAudioSettingsChange({
                      ...audioSettings,
                      useTtsScript: e.target.checked,
                    })
                  }
                  className="h-4 w-4 rounded border-white/20 bg-slate-900 accent-indigo-500"
                />
                Use pronunciation guide for clearer audio
              </label>

              <label className="flex cursor-pointer items-center gap-2.5 text-sm text-slate-200">
                <input
                  type="checkbox"
                  checked={audioSettings.enableRetry}
                  onChange={(e) =>
                    onAudioSettingsChange({
                      ...audioSettings,
                      enableRetry: e.target.checked,
                    })
                  }
                  className="h-4 w-4 rounded border-white/20 bg-slate-900 accent-indigo-500"
                />
                Automatically double-check &amp; retry if details sound unclear
              </label>

              <label className="flex cursor-pointer items-center gap-2.5 text-sm text-slate-200">
                <input
                  type="checkbox"
                  checked={audioSettings.includeRawAb}
                  onChange={(e) =>
                    onAudioSettingsChange({
                      ...audioSettings,
                      includeRawAb: e.target.checked,
                    })
                  }
                  className="h-4 w-4 rounded border-white/20 bg-slate-900 accent-indigo-500"
                />
                Also create original before/after comparison audio
              </label>
            </div>
          </div>
        </AccordionRow>

        {/* 4. Speech accuracy report */}
        <AccordionRow
          title="Speech accuracy report"
          hint={
            synthResult
              ? `${keptPct}% of important details kept correct`
              : "Available after you click Listen to It"
          }
          isOpen={openSection === "report"}
          onToggle={() => toggle("report")}
        >
          {!synthResult ? (
            <p className="text-sm text-slate-400">
              Click <strong>Listen to It</strong> above to generate audio and verify how accurately it sounds.
            </p>
          ) : (
            <div className="space-y-4 text-sm">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
                  <div className="text-xs text-slate-400">
                    Important details kept correct
                  </div>
                  <div className="mt-1 text-2xl font-semibold text-emerald-300">
                    {keptPct}%
                  </div>
                </div>
                <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
                  <div className="text-xs text-slate-400">Speech accuracy</div>
                  <div className="mt-1 text-2xl font-semibold text-slate-100">
                    {accuracyPct}%
                  </div>
                </div>
              </div>

              {synthResult.retry_triggered && (
                <div className="rounded-xl border border-indigo-400/30 bg-indigo-500/10 px-4 py-3 text-sm text-indigo-100">
                  {synthResult.selected_attempt === "retry"
                    ? "We automatically generated a second, clearer version because a detail sounded ambiguous on the first try."
                    : "We checked a second reading and kept the clearer first version."}
                </div>
              )}

              {synthResult.enhanced_eval.failed_entities.length > 0 && (
                <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
                  Details to double-check:{" "}
                  {synthResult.enhanced_eval.failed_entities.join(", ")}
                </div>
              )}

              <div className="rounded-xl border border-white/10 bg-[#0b101b] p-4">
                <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
                  What the computer heard back
                </div>
                <p className="mt-1.5 text-sm leading-relaxed text-slate-200">
                  {synthResult.enhanced_stt || "No speech transcript returned."}
                </p>
              </div>

              {synthResult.raw_audio_url && (
                <div className="space-y-2">
                  <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
                    Compare before &amp; after audio
                  </div>
                  <SimpleComparePlayer
                    label="Before (Original text read directly)"
                    audioUrl={synthResult.raw_audio_url}
                    downloadName={`sayitright_${synthResult.run_id}_original.wav`}
                  />
                  {synthResult.raw_eval && (
                    <p className="text-xs text-slate-400">
                      Original reading kept{" "}
                      {Math.round(synthResult.raw_eval.entity_preservation * 100)}% of
                      important details vs. {keptPct}% with SayItRight.
                    </p>
                  )}
                </div>
              )}

              <div>
                <button
                  type="button"
                  onClick={() => setShowTechnicalMetrics((v) => !v)}
                  className="text-xs font-medium text-indigo-300 hover:text-indigo-200"
                >
                  {showTechnicalMetrics
                    ? "Hide detailed technical scores"
                    : "Show detailed technical scores (WER / CER / IDs)"}
                </button>
                {showTechnicalMetrics && (
                  <div className="mt-2 rounded-xl border border-white/10 bg-[#0b101b] p-3 font-mono text-xs text-slate-400">
                    <div>
                      NormWER: {(synthResult.enhanced_eval.normalized_wer * 100).toFixed(1)}% ·
                      RawWER: {(synthResult.enhanced_eval.wer * 100).toFixed(1)}% ·
                      CER: {(synthResult.enhanced_eval.cer * 100).toFixed(1)}%
                    </div>
                    <div className="mt-1">
                      Session ID: {synthResult.enhanced_session_id}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </AccordionRow>

        {/* 5. Manage my pronunciation dictionary */}
        <AccordionRow
          title="Manage my pronunciation dictionary"
          hint="Teach SayItRight how to say special names, brands, or words"
          isOpen={openSection === "dictionary"}
          onToggle={() => toggle("dictionary")}
        >
          <div className="flex flex-wrap items-center justify-between gap-4">
            <p className="max-w-lg text-sm text-slate-300">
              Add your own custom words or names once, and SayItRight will always pronounce them your way.
            </p>
            <button
              type="button"
              onClick={() => onNavigate("pronunciations")}
              className="rounded-xl border border-white/15 bg-white/[0.06] px-4 py-2 text-sm font-medium text-slate-100 transition hover:bg-white/[0.12]"
            >
              Open My Pronunciations
            </button>
          </div>
        </AccordionRow>
      </SurfaceCard>
    </section>
  );
}
