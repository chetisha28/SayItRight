import { useCallback, useEffect, useState } from "react";
import { AudioLines } from "lucide-react";
import { api } from "./api/client";
import type { AudioSettingsState } from "./components/AdvancedDetails";
import { HelpPage } from "./pages/HelpPage";
import { HistoryPage } from "./pages/HistoryPage";
import { HomePage } from "./pages/HomePage";
import { PronunciationsPage } from "./pages/PronunciationsPage";
import type {
  AnalyzeResponse,
  CustomPronunciationPayload,
  GlossaryEntry,
  HealthResponse,
  InputMethod,
  LocaleOption,
  PageId,
  RunSummary,
  SynthesizeResponse,
} from "./types/sayitright";
import { friendlyErrorMessage } from "./utils/friendly";

const NAV_ITEMS: { id: PageId; label: string }[] = [
  { id: "home", label: "Home" },
  { id: "pronunciations", label: "My Pronunciations" },
  { id: "history", label: "History" },
  { id: "help", label: "Help" },
];

export function App() {
  const [activePage, setActivePage] = useState<PageId>("home");
  const [inputMethod, setInputMethod] = useState<InputMethod>("text");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connectionWarning, setConnectionWarning] = useState<string | null>(null);

  const [text, setText] = useState("");
  const [locale, setLocale] = useState<LocaleOption>("en-IN");
  const [domainOverride, setDomainOverride] = useState("");
  const [audioSettings, setAudioSettings] = useState<AudioSettingsState>({
    includeRawAb: true,
    useTtsScript: true,
    enableRetry: true,
  });

  const [analysis, setAnalysis] = useState<AnalyzeResponse | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);

  const [synthResult, setSynthResult] = useState<SynthesizeResponse | null>(null);
  const [synthesizing, setSynthesizing] = useState(false);
  const [audioError, setAudioError] = useState<string | null>(null);

  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [runsLoading, setRunsLoading] = useState(false);
  const [deletingRunId, setDeletingRunId] = useState<string | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);

  const [glossary, setGlossary] = useState<GlossaryEntry[]>([]);
  const [glossaryLoading, setGlossaryLoading] = useState(false);
  const [glossaryError, setGlossaryError] = useState<string | null>(null);

  const loadRuns = useCallback(async () => {
    setRunsLoading(true);
    setHistoryError(null);
    try {
      const res = await api.history(50);
      setRuns(res.runs);
    } catch (err) {
      setHistoryError(friendlyErrorMessage(err, "history"));
    } finally {
      setRunsLoading(false);
    }
  }, []);

  const loadGlossary = useCallback(async () => {
    setGlossaryLoading(true);
    setGlossaryError(null);
    try {
      const res = await api.glossary();
      setGlossary(res.entries);
    } catch (err) {
      setGlossaryError(friendlyErrorMessage(err, "glossary"));
    } finally {
      setGlossaryLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    async function bootstrap() {
      try {
        const h = await api.health();
        if (!active) return;
        setHealth(h);
        setConnectionWarning(null);
      } catch (err) {
        if (!active) return;
        setConnectionWarning(friendlyErrorMessage(err, "general"));
      }
      await Promise.all([loadGlossary(), loadRuns()]);
    }
    void bootstrap();
    return () => {
      active = false;
    };
  }, [loadGlossary, loadRuns]);

  const handleImprove = async (
    nextLocale: LocaleOption = locale,
    nextDomain: string = domainOverride
  ) => {
    if (!text.trim()) return;
    setAnalyzing(true);
    setAnalyzeError(null);
    setAudioError(null);
    setSynthResult(null);
    try {
      const res = await api.analyze({
        text,
        locale: nextLocale,
        domain_override: nextDomain || null,
      });
      setAnalysis(res);
      await loadRuns();
    } catch (err) {
      setAnalyzeError(friendlyErrorMessage(err, "analyze"));
    } finally {
      setAnalyzing(false);
    }
  };

  const handleListen = async () => {
    if (!text.trim()) return;
    setSynthesizing(true);
    setAudioError(null);
    try {
      const res = await api.synthesize({
        text,
        locale,
        domain_override: domainOverride || null,
        include_raw_ab: audioSettings.includeRawAb,
        use_tts_script: audioSettings.useTtsScript,
        enable_retry: audioSettings.enableRetry,
      });
      setSynthResult(res);
      setAnalysis(res.analysis);
      await loadRuns();
    } catch (err) {
      setAudioError(friendlyErrorMessage(err, "audio"));
    } finally {
      setSynthesizing(false);
    }
  };

  const handleClearAll = () => {
    setText("");
    setAnalysis(null);
    setSynthResult(null);
    setAnalyzeError(null);
    setAudioError(null);
  };

  const handleOpenSavedSession = async (run: RunSummary) => {
    setInputMethod("text");
    setText(run.input_text);
    const savedLocale: LocaleOption = run.locale === "en-US" ? "en-US" : "en-IN";
    setLocale(savedLocale);
    setDomainOverride("");
    setAnalyzeError(null);
    setAudioError(null);
    setActivePage("home");
    setAnalyzing(true);
    try {
      const freshAnalysis = await api.analyze({
        text: run.input_text,
        locale: savedLocale,
        domain_override: run.domain,
        save_history: false,
      });
      setAnalysis(freshAnalysis);
      if (run.enhanced_audio_url || run.enhanced_session_id) {
        setSynthResult({
          run_id: run.id,
          created_at: run.created_at,
          analysis: freshAnalysis,
          enhanced_session_id: run.enhanced_session_id ?? "",
          enhanced_stt: run.enhanced_stt ?? "",
          enhanced_eval: run.enhanced_eval ?? {
            wer: 0,
            normalized_wer: 0,
            cer: 0,
            entity_preservation: 1,
            failed_entities: [],
            needs_retry: false,
          },
          enhanced_audio_url: run.enhanced_audio_url ?? "",
          retry_triggered: run.retry_triggered,
          selected_attempt: run.selected_attempt ?? "initial",
          initial_eval: run.initial_eval ?? null,
          retry_eval: run.retry_eval ?? null,
          raw_session_id: run.raw_session_id,
          raw_stt: run.raw_stt,
          raw_eval: run.raw_eval,
          raw_audio_url: run.raw_audio_url,
          finding: run.finding,
        });
      } else {
        setSynthResult(null);
      }
    } catch (err) {
      setAnalyzeError(friendlyErrorMessage(err, "analyze"));
    } finally {
      setAnalyzing(false);
    }
  };

  const handleDeleteSession = async (runId: string) => {
    setDeletingRunId(runId);
    setHistoryError(null);
    try {
      await api.deleteHistory(runId);
      setRuns((prev) => prev.filter((item) => item.id !== runId));
    } catch (err) {
      setHistoryError(friendlyErrorMessage(err, "history"));
    } finally {
      setDeletingRunId(null);
    }
  };

  const handleAddGlossary = async (payload: CustomPronunciationPayload) => {
    await api.createGlossaryEntry(payload);
    await loadGlossary();
  };

  const handleUpdateGlossary = async (
    entryId: string,
    payload: CustomPronunciationPayload
  ) => {
    await api.updateGlossaryEntry(entryId, payload);
    await loadGlossary();
  };

  const handleDeleteGlossary = async (entryId: string) => {
    await api.deleteGlossaryEntry(entryId);
    await loadGlossary();
  };

  const handleUseHelpSample = (sampleText: string) => {
    setInputMethod("text");
    setText(sampleText);
    setAnalysis(null);
    setSynthResult(null);
    setAnalyzeError(null);
    setAudioError(null);
    setActivePage("home");
  };

  const availableDomains = health?.available_domains ?? [
    "finance_bank",
    "medical_rx",
    "travel_booking",
    "names_places",
    "math_ml_paper",
    "code_cli_api",
    "general_mixed",
  ];

  return (
    <div className="min-h-screen text-slate-100">
      {/* Minimal Header */}
      <header className="sticky top-0 z-30 border-b border-white/10 bg-[#0b101b]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <button
            type="button"
            onClick={() => setActivePage("home")}
            className="flex items-center gap-2.5 text-left"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white">
              <AudioLines className="h-5 w-5" />
            </div>
            <span className="text-lg font-semibold tracking-tight text-white">
              SayItRight
            </span>
          </button>

          <nav
            aria-label="Main navigation"
            className="flex items-center gap-1 overflow-x-auto"
          >
            {NAV_ITEMS.map(({ id, label }) => {
              const active = activePage === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActivePage(id)}
                  className={`shrink-0 rounded-xl px-3.5 py-2 text-sm font-medium transition ${
                    active
                      ? "bg-white/10 text-white"
                      : "text-slate-300 hover:bg-white/[0.05] hover:text-white"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-5xl px-4 py-8 sm:px-6 sm:py-12">
        {connectionWarning && (
          <div className="mx-auto mb-6 max-w-3xl rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
            {connectionWarning}
          </div>
        )}

        {activePage === "home" && (
          <HomePage
            inputMethod={inputMethod}
            onInputMethodChange={setInputMethod}
            text={text}
            onTextChange={setText}
            locale={locale}
            onLocaleChange={setLocale}
            domainOverride={domainOverride}
            onDomainOverrideChange={setDomainOverride}
            availableDomains={availableDomains}
            gradiumConfigured={Boolean(health?.gradium_configured)}
            analyzing={analyzing}
            synthesizing={synthesizing}
            analysis={analysis}
            synthResult={synthResult}
            error={analyzeError}
            audioError={audioError}
            audioSettings={audioSettings}
            onAudioSettingsChange={setAudioSettings}
            onImprove={handleImprove}
            onListen={handleListen}
            onClearAll={handleClearAll}
            onSavedToHistory={loadRuns}
            onNavigate={setActivePage}
          />
        )}

        {activePage === "pronunciations" && (
          <PronunciationsPage
            entries={glossary}
            loading={glossaryLoading}
            availableDomains={availableDomains}
            error={glossaryError}
            onAddEntry={handleAddGlossary}
            onUpdateEntry={handleUpdateGlossary}
            onDeleteEntry={handleDeleteGlossary}
          />
        )}

        {activePage === "history" && (
          <HistoryPage
            runs={runs}
            loading={runsLoading}
            deletingId={deletingRunId}
            error={historyError}
            onRefresh={() => void loadRuns()}
            onOpenSession={(run) => void handleOpenSavedSession(run)}
            onDeleteSession={handleDeleteSession}
            onNavigate={setActivePage}
          />
        )}

        {activePage === "help" && <HelpPage onUseSample={handleUseHelpSample} />}
      </main>
    </div>
  );
}

export default App;
