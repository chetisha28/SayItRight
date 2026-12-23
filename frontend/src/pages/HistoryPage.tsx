import { useMemo, useState } from "react";
import { Download, Loader2, RefreshCw, Search, Trash2 } from "lucide-react";
import type { PageId, RunSummary } from "../types/sayitright";
import { friendlyDate, friendlyTextType } from "../utils/friendly";
import { CopyButton, EmptyNotice, SurfaceCard } from "../components/ui";

interface HistoryPageProps {
  runs: RunSummary[];
  loading: boolean;
  deletingId: string | null;
  error: string | null;
  onRefresh: () => void;
  onOpenSession: (run: RunSummary) => void;
  onDeleteSession: (runId: string) => Promise<void>;
  onNavigate: (page: PageId) => void;
}

export function HistoryPage({
  runs,
  loading,
  deletingId,
  error,
  onRefresh,
  onOpenSession,
  onDeleteSession,
  onNavigate,
}: HistoryPageProps) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<"all" | "text" | "audio">("all");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return runs.filter((run) => {
      const hasAudio = Boolean(run.enhanced_audio_url || run.raw_audio_url);
      if (filter === "text" && hasAudio) return false;
      if (filter === "audio" && !hasAudio) return false;
      if (!q) return true;
      return (
        run.input_text.toLowerCase().includes(q) ||
        run.spoken_script.toLowerCase().includes(q) ||
        friendlyTextType(run.domain).toLowerCase().includes(q)
      );
    });
  }, [runs, search, filter]);

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            History
          </h1>
          <p className="mt-1 text-sm text-slate-300">
            Your past text improvements and audio clips are saved here automatically.
          </p>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-2 rounded-xl border border-white/15 bg-white/[0.04] px-3.5 py-2 text-sm font-medium text-slate-200 transition hover:bg-white/[0.1] disabled:opacity-50"
        >
          {loading ? (
            <Loader2 className="h-4 w-4 animate-spin" />
          ) : (
            <RefreshCw className="h-4 w-4" />
          )}
          Refresh
        </button>
      </div>

      {error && (
        <p className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </p>
      )}

      {/* Search & Simple Filter */}
      <SurfaceCard className="p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative min-w-[200px] flex-1">
            <Search className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-slate-500" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search your past texts..."
              className="w-full rounded-xl border border-white/10 bg-[#0b101b] py-2.5 pl-10 pr-3.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-indigo-500"
            />
          </div>

          <div className="grid grid-cols-3 gap-1 rounded-xl border border-white/10 bg-[#0b101b] p-1 text-xs">
            {(
              [
                ["all", "All"],
                ["text", "Text"],
                ["audio", "With Audio"],
              ] as const
            ).map(([val, label]) => (
              <button
                key={val}
                type="button"
                onClick={() => setFilter(val)}
                className={`rounded-lg px-3 py-1.5 font-medium transition ${
                  filter === val
                    ? "bg-indigo-600 text-white"
                    : "text-slate-300 hover:bg-white/[0.05]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </SurfaceCard>

      {loading && runs.length === 0 ? (
        <SurfaceCard className="flex items-center justify-center py-12 text-sm text-slate-400">
          <Loader2 className="mr-2 h-4 w-4 animate-spin" />
          Loading your history...
        </SurfaceCard>
      ) : filtered.length === 0 ? (
        <EmptyNotice
          title={runs.length === 0 ? "No history yet" : "Nothing matched your search"}
          description={
            runs.length === 0
              ? "When you improve a piece of text on Home, it will show up here so you can revisit or copy it anytime."
              : "Try clearing the search box or showing all items."
          }
          action={
            <button
              type="button"
              onClick={() => onNavigate("home")}
              className="rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500"
            >
              Go to Home
            </button>
          }
        />
      ) : (
        <div className="space-y-4">
          {filtered.map((run) => {
            const hasAudio = Boolean(run.enhanced_audio_url || run.raw_audio_url);
            const isDeleting = deletingId === run.id;
            const confirming = confirmDeleteId === run.id;

            return (
              <SurfaceCard key={run.id} className="p-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-slate-300">
                    <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1 font-medium">
                      {hasAudio ? "Text + Audio" : "Text only"}
                    </span>
                    <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1">
                      {friendlyTextType(run.domain)}
                    </span>
                    <span className="text-slate-400">
                      {friendlyDate(run.created_at)}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      onClick={() => onOpenSession(run)}
                      className="rounded-xl border border-white/15 bg-white/[0.05] px-3.5 py-1.5 text-xs font-medium text-slate-100 transition hover:bg-white/[0.1]"
                    >
                      Open
                    </button>

                    {confirming ? (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={async () => {
                            await onDeleteSession(run.id);
                            setConfirmDeleteId(null);
                          }}
                          disabled={isDeleting}
                          className="rounded-xl bg-rose-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-rose-500 disabled:opacity-50"
                        >
                          {isDeleting ? "Removing..." : "Confirm Remove"}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(null)}
                          className="rounded-xl border border-white/10 px-3 py-1.5 text-xs text-slate-300 hover:bg-white/[0.06]"
                        >
                          Keep
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(run.id)}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 px-3 py-1.5 text-xs font-medium text-rose-300 transition hover:bg-rose-500/15"
                        aria-label="Delete saved item"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        Delete
                      </button>
                    )}
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
                  <div className="rounded-xl border border-white/10 bg-[#0b101b] p-3.5">
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="text-xs font-medium text-slate-400">
                        Your original text
                      </span>
                      <CopyButton text={run.input_text} label="Copy" />
                    </div>
                    <p className="text-sm leading-relaxed text-slate-300">
                      {run.input_text}
                    </p>
                  </div>

                  <div className="rounded-xl border border-indigo-400/25 bg-indigo-950/15 p-3.5">
                    <div className="mb-1.5 flex items-center justify-between">
                      <span className="text-xs font-medium text-indigo-300">
                        Easier-to-say version
                      </span>
                      <CopyButton text={run.spoken_script} label="Copy" />
                    </div>
                    <p className="text-sm leading-relaxed text-white">
                      {run.spoken_script}
                    </p>
                  </div>
                </div>

                {run.enhanced_audio_url && (
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/10 bg-[#0b101b] px-4 py-2.5">
                    <audio
                      controls
                      preload="none"
                      src={run.enhanced_audio_url}
                      className="h-8 max-w-full flex-1"
                    />
                    <a
                      href={run.enhanced_audio_url}
                      download={`sayitright_${run.id}.wav`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/[0.08]"
                    >
                      <Download className="h-3.5 w-3.5" />
                      Download Audio
                    </a>
                  </div>
                )}
              </SurfaceCard>
            );
          })}
        </div>
      )}
    </div>
  );
}
