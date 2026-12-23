import React, { useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Loader2,
  Pencil,
  Plus,
  Search,
  Trash2,
  X,
} from "lucide-react";
import type {
  CustomPronunciationPayload,
  GlossaryEntry,
} from "../types/sayitright";
import {
  friendlyDate,
  friendlyErrorMessage,
  friendlyTextType,
} from "../utils/friendly";
import { SurfaceCard } from "../components/ui";

interface PronunciationsPageProps {
  entries: GlossaryEntry[];
  loading: boolean;
  availableDomains: string[];
  error: string | null;
  onAddEntry: (payload: CustomPronunciationPayload) => Promise<void>;
  onUpdateEntry: (
    entryId: string,
    payload: CustomPronunciationPayload
  ) => Promise<void>;
  onDeleteEntry: (entryId: string) => Promise<void>;
}

const EMPTY_FORM: CustomPronunciationPayload = {
  term: "",
  spoken_form: "",
  phonetic_hint: "",
  domain: "names_places",
  usage_context: "user custom pronunciation override",
  aliases: [],
  case_sensitive: false,
};

export function PronunciationsPage({
  entries,
  loading,
  availableDomains,
  error,
  onAddEntry,
  onUpdateEntry,
  onDeleteEntry,
}: PronunciationsPageProps) {
  const [search, setSearch] = useState("");
  const [showBuiltIn, setShowBuiltIn] = useState(false);
  const [showMoreOptions, setShowMoreOptions] = useState(false);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [form, setForm] = useState<CustomPronunciationPayload>(EMPTY_FORM);
  const [aliasesText, setAliasesText] = useState("");

  const [submitting, setSubmitting] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [successNotice, setSuccessNotice] = useState<string | null>(null);

  const customEntries = useMemo(
    () => entries.filter((e) => e.source === "user_custom"),
    [entries]
  );

  const builtInCount = entries.length - customEntries.length;

  const visibleEntries = useMemo(() => {
    const q = search.trim().toLowerCase();
    return entries.filter((entry) => {
      if (!showBuiltIn && entry.source !== "user_custom") return false;
      if (!q) return true;
      return [
        entry.term,
        ...entry.aliases,
        entry.spoken_form,
        entry.phonetic_hint,
      ]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [entries, showBuiltIn, search]);

  const resetForm = () => {
    setEditingId(null);
    setForm(EMPTY_FORM);
    setAliasesText("");
    setFormError(null);
  };

  const startEdit = (entry: GlossaryEntry) => {
    setEditingId(entry.id);
    setForm({
      term: entry.term,
      spoken_form: entry.spoken_form,
      phonetic_hint: entry.phonetic_hint,
      domain: entry.domain,
      usage_context: entry.usage_context,
      aliases: entry.aliases,
      case_sensitive: entry.case_sensitive,
    });
    setAliasesText(entry.aliases.join(", "));
    setFormError(null);
    setSuccessNotice(null);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSuccessNotice(null);
    if (!form.term.trim() || !form.spoken_form.trim()) {
      setFormError("Please enter both the word and how it should sound.");
      return;
    }

    setSubmitting(true);
    setFormError(null);
    try {
      const payload: CustomPronunciationPayload = {
        ...form,
        term: form.term.trim(),
        spoken_form: form.spoken_form.trim(),
        phonetic_hint: form.phonetic_hint.trim(),
        usage_context: "user custom pronunciation override",
        aliases: aliasesText
          .split(",")
          .map((a) => a.trim())
          .filter(Boolean),
      };
      if (editingId) {
        await onUpdateEntry(editingId, payload);
        setSuccessNotice(`Updated pronunciation for "${payload.term}".`);
      } else {
        await onAddEntry(payload);
        setSuccessNotice(`Saved pronunciation for "${payload.term}".`);
      }
      resetForm();
    } catch (err) {
      setFormError(friendlyErrorMessage(err, "glossary"));
    } finally {
      setSubmitting(false);
    }
  };

  const handleConfirmDelete = async (entryId: string) => {
    setDeletingId(entryId);
    setFormError(null);
    setSuccessNotice(null);
    try {
      await onDeleteEntry(entryId);
      setConfirmDeleteId(null);
      if (editingId === entryId) {
        resetForm();
      }
    } catch (err) {
      setFormError(friendlyErrorMessage(err, "glossary"));
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          My Pronunciations
        </h1>
        <p className="mt-1 text-sm text-slate-300">
          Teach SayItRight how to read names, abbreviations, or special words your way.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Add / Edit Form */}
        <div className="lg:col-span-5">
          <SurfaceCard className="p-5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-white">
                {editingId ? "Edit Word" : "Add a Word"}
              </h2>
              {editingId && (
                <button
                  type="button"
                  onClick={resetForm}
                  className="inline-flex items-center gap-1 rounded-lg border border-white/10 px-2.5 py-1 text-xs text-slate-300 hover:bg-white/[0.06]"
                >
                  <X className="h-3.5 w-3.5" />
                  Cancel
                </button>
              )}
            </div>

            <form onSubmit={handleSubmit} className="mt-4 space-y-4">
              <div>
                <label
                  htmlFor="pron-term"
                  className="mb-1.5 block text-sm font-medium text-slate-200"
                >
                  Word or phrase
                </label>
                <input
                  id="pron-term"
                  type="text"
                  value={form.term}
                  onChange={(e) => setForm({ ...form, term: e.target.value })}
                  placeholder="e.g., SayItRight or Siobhan"
                  className="w-full rounded-xl border border-white/10 bg-[#0b101b] px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-indigo-500"
                />
              </div>

              <div>
                <label
                  htmlFor="pron-spoken"
                  className="mb-1.5 block text-sm font-medium text-slate-200"
                >
                  How it should sound
                </label>
                <input
                  id="pron-spoken"
                  type="text"
                  value={form.spoken_form}
                  onChange={(e) =>
                    setForm({ ...form, spoken_form: e.target.value })
                  }
                  placeholder="e.g., Say It Right or shiv-awn"
                  className="w-full rounded-xl border border-white/10 bg-[#0b101b] px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-indigo-500"
                />
              </div>

              <div>
                <label
                  htmlFor="pron-tip"
                  className="mb-1.5 block text-sm font-medium text-slate-200"
                >
                  Optional pronunciation tip
                </label>
                <input
                  id="pron-tip"
                  type="text"
                  value={form.phonetic_hint}
                  onChange={(e) =>
                    setForm({ ...form, phonetic_hint: e.target.value })
                  }
                  placeholder="e.g., say it right"
                  className="w-full rounded-xl border border-white/10 bg-[#0b101b] px-3.5 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-indigo-500"
                />
              </div>

              {/* Optional collapsed settings */}
              <div>
                <button
                  type="button"
                  onClick={() => setShowMoreOptions((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-slate-200"
                >
                  {showMoreOptions ? (
                    <ChevronDown className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" />
                  )}
                  More options
                </button>

                {showMoreOptions && (
                  <div className="mt-3 space-y-3 rounded-xl border border-white/10 bg-[#0b101b] p-3.5">
                    <div>
                      <label
                        htmlFor="pron-aliases"
                        className="mb-1 block text-xs font-medium text-slate-300"
                      >
                        Other spellings (comma separated)
                      </label>
                      <input
                        id="pron-aliases"
                        type="text"
                        value={aliasesText}
                        onChange={(e) => setAliasesText(e.target.value)}
                        placeholder="e.g., SIR, sayitright"
                        className="w-full rounded-lg border border-white/10 bg-[#121826] px-3 py-2 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-indigo-500"
                      />
                    </div>

                    <div>
                      <label
                        htmlFor="pron-domain"
                        className="mb-1 block text-xs font-medium text-slate-300"
                      >
                        Category
                      </label>
                      <select
                        id="pron-domain"
                        value={form.domain}
                        onChange={(e) =>
                          setForm({ ...form, domain: e.target.value })
                        }
                        className="w-full rounded-lg border border-white/10 bg-[#121826] px-3 py-2 text-xs text-slate-100 outline-none focus:border-indigo-500"
                      >
                        {availableDomains.map((dom) => (
                          <option key={dom} value={dom}>
                            {friendlyTextType(dom)}
                          </option>
                        ))}
                      </select>
                    </div>

                    <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={form.case_sensitive}
                        onChange={(e) =>
                          setForm({ ...form, case_sensitive: e.target.checked })
                        }
                        className="h-4 w-4 rounded border-white/20 bg-slate-900 accent-indigo-500"
                      />
                      Match exact uppercase/lowercase
                    </label>
                  </div>
                )}
              </div>

              {formError && (
                <p className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-sm text-rose-200">
                  {formError}
                </p>
              )}

              {successNotice && (
                <p className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-sm text-emerald-200">
                  {successNotice}
                </p>
              )}

              <button
                type="submit"
                disabled={submitting}
                className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
              >
                {submitting ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Plus className="h-4 w-4" />
                )}
                {editingId ? "Save Changes" : "Save Word"}
              </button>
            </form>
          </SurfaceCard>
        </div>

        {/* Saved List */}
        <div className="lg:col-span-7">
          <SurfaceCard className="p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-white">
                Your Saved Words ({customEntries.length})
              </h2>
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={showBuiltIn}
                  onChange={(e) => setShowBuiltIn(e.target.checked)}
                  className="h-4 w-4 rounded border-white/20 bg-slate-900 accent-indigo-500"
                />
                Show built-in words ({builtInCount})
              </label>
            </div>

            {error && (
              <p className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-sm text-rose-200">
                {error}
              </p>
            )}

            <div className="relative mt-4">
              <Search className="pointer-events-none absolute left-3.5 top-3 h-4 w-4 text-slate-500" />
              <input
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search saved words..."
                className="w-full rounded-xl border border-white/10 bg-[#0b101b] py-2.5 pl-10 pr-3.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-indigo-500"
              />
            </div>

            <div className="mt-4 max-h-[540px] space-y-2.5 overflow-y-auto pr-1">
              {loading ? (
                <div className="flex items-center justify-center py-12 text-sm text-slate-400">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  Loading your words...
                </div>
              ) : visibleEntries.length === 0 ? (
                <div className="rounded-xl border border-white/[0.08] bg-[#0b101b] px-4 py-10 text-center text-sm text-slate-400">
                  {customEntries.length === 0 && !showBuiltIn
                    ? "You haven't added any custom words yet. Use the form on the left to add one."
                    : "No words match your search."}
                </div>
              ) : (
                visibleEntries.map((entry) => {
                  const isCustom = entry.source === "user_custom";
                  const confirming = confirmDeleteId === entry.id;
                  return (
                    <div
                      key={entry.id}
                      className="rounded-xl border border-white/10 bg-[#0b101b] p-4"
                    >
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-base font-semibold text-white">
                              {entry.term}
                            </span>
                            <span className="text-slate-500">→</span>
                            <span className="text-sm font-medium text-emerald-300">
                              {entry.spoken_form}
                            </span>
                          </div>

                          {entry.phonetic_hint && (
                            <div className="mt-1 text-xs text-indigo-300">
                              Tip: &ldquo;{entry.phonetic_hint}&rdquo;
                            </div>
                          )}

                          {entry.aliases.length > 0 && (
                            <div className="mt-1 text-xs text-slate-400">
                              Also matches: {entry.aliases.join(", ")}
                            </div>
                          )}

                          <div className="mt-1.5 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                            <span>{friendlyTextType(entry.domain)}</span>
                            {isCustom && entry.created_at && (
                              <>
                                <span>·</span>
                                <span>Saved {friendlyDate(entry.created_at)}</span>
                              </>
                            )}
                            {!isCustom && (
                              <>
                                <span>·</span>
                                <span>Built-in</span>
                              </>
                            )}
                          </div>
                        </div>

                        {isCustom && (
                          <div className="flex items-center gap-2">
                            {confirming ? (
                              <div className="flex items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={() => handleConfirmDelete(entry.id)}
                                  disabled={deletingId === entry.id}
                                  className="rounded-lg bg-rose-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-rose-500 disabled:opacity-50"
                                >
                                  {deletingId === entry.id
                                    ? "Removing..."
                                    : "Remove"}
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setConfirmDeleteId(null)}
                                  className="rounded-lg border border-white/10 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-white/[0.06]"
                                >
                                  Keep
                                </button>
                              </div>
                            ) : (
                              <>
                                <button
                                  type="button"
                                  onClick={() => startEdit(entry)}
                                  className="rounded-lg border border-white/10 bg-white/[0.04] p-2 text-slate-300 hover:bg-white/[0.1] hover:text-white"
                                  aria-label={`Edit ${entry.term}`}
                                >
                                  <Pencil className="h-4 w-4" />
                                </button>
                                <button
                                  type="button"
                                  onClick={() => setConfirmDeleteId(entry.id)}
                                  className="rounded-lg border border-white/10 bg-white/[0.04] p-2 text-rose-300 hover:bg-rose-500/15"
                                  aria-label={`Delete ${entry.term}`}
                                >
                                  <Trash2 className="h-4 w-4" />
                                </button>
                              </>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </SurfaceCard>
        </div>
      </div>
    </div>
  );
}
