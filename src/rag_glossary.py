"""Hybrid RAG Glossary & Custom Pronunciation Memory for SayItRight (Track A - Layer 3).

Combines:
1. Okapi BM25 lexical retrieval (strong for exact abbreviations like HSN, TDS, BID, DR)
2. Vector cosine similarity over word + subword TF-IDF embeddings (semantic context match)
3. Domain-aware & context-window disambiguation (prevents false find-and-replace)
4. User custom pronunciation registry (persistent or in-memory overrides)
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

_DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parent.parent / "data" / "glossaries.json"
_SIMPLE_TOK_RE = re.compile(r"[A-Za-z0-9_./*+-]+|[^\s\w]", re.UNICODE)
_STREET_BEFORE_DR_RE = re.compile(
    r"(?:\b(?:Oak|Elm|Pine|Maple|Main|Market|Park|Cedar|Lake|Hill|Sunset|Broadway)\s+Dr\.?(?:\s|$|,)|\b\d+\s+[A-Z][a-z]+\s+Dr\.?(?:\s|$|,))"
)
_AMOUNT_BEFORE_DR_RE = re.compile(
    r"(?:[$₹€£]?\d[\d,]*(?:\.\d+)?|\b(?:rupees?|dollars?|euros?|pounds?|paise|cents?))\s+DR\.?(?:\s|$|,)",
    re.IGNORECASE,
)
_NAME_AFTER_DR_RE = re.compile(r"\bDr\.?\s+[A-Z]\.?\s*[A-Z]?[A-Za-zÀ-ÖØ-öø-ÿ'-]*", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _SIMPLE_TOK_RE.findall(text)]


@dataclass(frozen=True)
class GlossaryEntry:
    """One verified spoken-form / phonetic-hint entry in the RAG knowledge base."""

    id: str
    term: str
    aliases: tuple[str, ...]
    domain: str
    spoken_form: str
    phonetic_hint: str
    usage_context: str
    case_sensitive: bool = False
    source: str = "built_in"

    def document_text(self) -> str:
        alias_str = " ".join(self.aliases)
        return f"{self.term} {alias_str} {self.domain} {self.spoken_form} {self.usage_context}".strip()

    def matches_token(self, token: str) -> bool:
        """Check whether token matches term or any alias (ignoring wrapping/trailing punct)."""
        candidates = (self.term, *self.aliases)
        stripped = token.rstrip(",;:!?").strip(",;\"'()[]{}")
        stripped_no_dot = token.rstrip(".,;:!?").strip(",;\"'()[]{}")
        for cand in candidates:
            if self.case_sensitive:
                if token == cand or stripped == cand or stripped_no_dot == cand:
                    return True
            else:
                low_cand = cand.lower()
                if (
                    token.lower() == low_cand
                    or stripped.lower() == low_cand
                    or stripped_no_dot.lower() == low_cand
                ):
                    return True
        return False


@dataclass(frozen=True)
class GlossaryMatch:
    """Scored hybrid retrieval result from HybridGlossaryRAG."""

    entry: GlossaryEntry
    score: float
    bm25_score: float
    vector_score: float
    exact_match: bool
    domain_match: bool


class BM25Index:
    """Lightweight Okapi BM25 retriever over glossary documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avg_dl: float = 1.0
        self._idf: dict[str, float] = {}
        self._n_docs: int = 0

    def fit(self, documents: Sequence[str]) -> "BM25Index":
        self._doc_freqs = []
        self._doc_lens = []
        df_counts: Counter[str] = Counter()

        for doc in documents:
            tokens = _tokenize(doc)
            counts = Counter(tokens)
            self._doc_freqs.append(counts)
            self._doc_lens.append(len(tokens))
            for tok in counts:
                df_counts[tok] += 1

        self._n_docs = len(documents)
        self._avg_dl = (sum(self._doc_lens) / self._n_docs) if self._n_docs else 1.0
        self._idf = {
            tok: math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
            for tok, df in df_counts.items()
        }
        return self

    def score_all(self, query: str) -> np.ndarray:
        if self._n_docs == 0:
            return np.zeros(0, dtype=np.float64)

        q_tokens = _tokenize(query)
        scores = np.zeros(self._n_docs, dtype=np.float64)
        for idx, (tf_map, doc_len) in enumerate(zip(self._doc_freqs, self._doc_lens)):
            total = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (doc_len / max(self._avg_dl, 1e-9)))
            for tok in q_tokens:
                tf = tf_map.get(tok, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(tok, 0.0)
                total += idf * ((tf * (self.k1 + 1.0)) / (tf + norm))
            scores[idx] = total
        return scores


class HybridGlossaryRAG:
    """Hybrid BM25 + Vector Cosine Similarity retriever over verified domain glossaries."""

    def __init__(
        self,
        glossary_path: str | Path | None = None,
        custom_path: str | Path | None = None,
    ) -> None:
        self.glossary_path = Path(glossary_path) if glossary_path else _DEFAULT_GLOSSARY_PATH
        self.custom_path = Path(custom_path) if custom_path else None
        self.entries: list[GlossaryEntry] = []
        self._bm25 = BM25Index()
        self._vectorizer = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=False)),
            ]
        )
        self._doc_matrix = None
        self._load_initial_entries()
        self._rebuild_indexes()

    def _load_initial_entries(self) -> None:
        if self.glossary_path.exists():
            raw = json.loads(self.glossary_path.read_text(encoding="utf-8"))
            for row in raw.get("entries", []):
                self.entries.append(
                    GlossaryEntry(
                        id=row["id"],
                        term=row["term"],
                        aliases=tuple(row.get("aliases", ())),
                        domain=row["domain"],
                        spoken_form=row["spoken_form"],
                        phonetic_hint=row.get("phonetic_hint", ""),
                        usage_context=row.get("usage_context", ""),
                        case_sensitive=bool(row.get("case_sensitive", False)),
                        source="built_in",
                    )
                )

        if self.custom_path and self.custom_path.exists():
            custom_raw = json.loads(self.custom_path.read_text(encoding="utf-8"))
            for row in custom_raw.get("entries", []):
                self.entries.append(
                    GlossaryEntry(
                        id=row["id"],
                        term=row["term"],
                        aliases=tuple(row.get("aliases", ())),
                        domain=row.get("domain", "names_places"),
                        spoken_form=row["spoken_form"],
                        phonetic_hint=row.get("phonetic_hint", ""),
                        usage_context=row.get("usage_context", "user custom pronunciation"),
                        case_sensitive=bool(row.get("case_sensitive", False)),
                        source="user_custom",
                    )
                )

    def _rebuild_indexes(self) -> None:
        docs = [entry.document_text() for entry in self.entries]
        if not docs:
            self._doc_matrix = None
            return
        self._bm25.fit(docs)
        self._doc_matrix = self._vectorizer.fit_transform(docs)

    def add_custom_pronunciation(
        self,
        term: str,
        spoken_form: str,
        phonetic_hint: str = "",
        domain: str = "names_places",
        usage_context: str = "user custom pronunciation override",
        aliases: Sequence[str] = (),
        case_sensitive: bool = False,
        persist: bool = True,
    ) -> GlossaryEntry:
        """Register or update a user-supplied custom pronunciation and re-index."""
        entry_id = f"custom_{re.sub(r'[^a-z0-9]+', '_', term.lower()).strip('_')}"
        new_entry = GlossaryEntry(
            id=entry_id,
            term=term,
            aliases=tuple(aliases),
            domain=domain,
            spoken_form=spoken_form,
            phonetic_hint=phonetic_hint,
            usage_context=usage_context,
            case_sensitive=case_sensitive,
            source="user_custom",
        )
        # Replace any existing custom entry for the same term
        self.entries = [
            e for e in self.entries if not (e.source == "user_custom" and e.term.lower() == term.lower())
        ]
        self.entries.append(new_entry)
        self._rebuild_indexes()

        if persist and self.custom_path is not None:
            self.custom_path.parent.mkdir(parents=True, exist_ok=True)
            custom_rows = [
                {
                    "id": e.id,
                    "term": e.term,
                    "aliases": list(e.aliases),
                    "domain": e.domain,
                    "spoken_form": e.spoken_form,
                    "phonetic_hint": e.phonetic_hint,
                    "usage_context": e.usage_context,
                    "case_sensitive": e.case_sensitive,
                }
                for e in self.entries
                if e.source == "user_custom"
            ]
            self.custom_path.write_text(json.dumps({"entries": custom_rows}, indent=2), encoding="utf-8")

        return new_entry

    @staticmethod
    def _homograph_context_adjustment(entry: GlossaryEntry, query_term: str, context_window: str) -> float:
        """Resolve known homographs (Dr./DR, PO, INR) using surrounding context tokens."""
        clean_term = query_term.rstrip(",;:!?")
        ctx = context_window.strip()
        if clean_term.lower() in {"dr", "dr."}:
            if _AMOUNT_BEFORE_DR_RE.search(ctx):
                return 0.45 if entry.id == "fin_dr" else -0.35
            if _STREET_BEFORE_DR_RE.search(ctx):
                return 0.45 if entry.id == "fin_dr_street" else -0.35
            if _NAME_AFTER_DR_RE.search(ctx) or clean_term == "Dr.":
                return 0.40 if entry.id == "med_dr_title" else -0.25

        if clean_term.upper() == "PO":
            if any(w in ctx.lower() for w in ("mg", "mcg", "bid", "tid", "od", "rx", "tablet")):
                return 0.35 if entry.id == "med_po" else -0.30
            if any(w in ctx.lower() for w in ("order", "ach", "invoice", "subtotal", "freight")):
                return 0.35 if entry.id == "fin_po" else -0.30

        if clean_term.upper() == "BD":
            low_ctx = ctx.lower()
            if any(w in low_ctx for w in ("tablet", "tab", "mg", "milligram", "milligrams", "capsule", "rx", "azithro", "azithromycin", "dose", "syrup")):
                return 0.45 if entry.id == "med_bd" else -0.35
            if any(w in low_ctx for w in ("bank", "draft", "cheque", "payment", "neft", "rtgs", "account")):
                return 0.45 if entry.id == "fin_bd" else -0.35

        if clean_term.upper() == "INR":
            if any(w in ctx.lower() for w in ("check", "apixaban", "warfarin", "tablet", "clinic")):
                return 0.40 if entry.id == "med_inr_lab" else -0.20

        return 0.0

    def retrieve(
        self,
        query_term: str,
        context_window: str = "",
        predicted_domain: str | None = None,
        domain_scores: dict[str, float] | None = None,
        top_k: int = 5,
    ) -> list[GlossaryMatch]:
        """Run hybrid BM25 + vector retrieval with domain and context disambiguation."""
        if not self.entries or self._doc_matrix is None:
            return []

        combined_query = f"{query_term} {context_window}".strip()
        bm25_raw = self._bm25.score_all(combined_query)
        max_bm25 = float(np.max(bm25_raw)) if len(bm25_raw) and np.max(bm25_raw) > 0 else 1.0
        bm25_norm = bm25_raw / max_bm25

        q_vec = self._vectorizer.transform([combined_query])
        vec_scores = cosine_similarity(q_vec, self._doc_matrix)[0]

        results: list[GlossaryMatch] = []
        for idx, entry in enumerate(self.entries):
            exact = entry.matches_token(query_term)
            domain_match = predicted_domain is not None and entry.domain == predicted_domain
            domain_prob = (domain_scores or {}).get(entry.domain, 0.0)

            base_hybrid = 0.45 * float(bm25_norm[idx]) + 0.55 * float(vec_scores[idx])
            exact_bonus = 0.50 if exact else 0.0
            domain_bonus = 0.25 if domain_match else (0.15 * domain_prob)
            custom_bonus = 0.35 if (entry.source == "user_custom" and exact) else 0.0
            context_adj = self._homograph_context_adjustment(entry, query_term, context_window)

            final_score = base_hybrid + exact_bonus + domain_bonus + custom_bonus + context_adj
            results.append(
                GlossaryMatch(
                    entry=entry,
                    score=float(final_score),
                    bm25_score=float(bm25_norm[idx]),
                    vector_score=float(vec_scores[idx]),
                    exact_match=exact,
                    domain_match=domain_match,
                )
            )

        results.sort(key=lambda m: (m.score, m.exact_match, m.domain_match), reverse=True)
        return results[:top_k]

    def lookup_token(
        self,
        token: str,
        context_window: str = "",
        predicted_domain: str | None = None,
        domain_scores: dict[str, float] | None = None,
        min_score: float = 0.45,
        require_exact: bool = True,
    ) -> GlossaryMatch | None:
        """Return the highest-ranked grounded glossary match, or None to avoid hallucination."""
        matches = self.retrieve(
            query_term=token,
            context_window=context_window,
            predicted_domain=predicted_domain,
            domain_scores=domain_scores,
            top_k=5,
        )
        for match in matches:
            if require_exact and not match.exact_match:
                continue
            if match.score >= min_score:
                return match
        return None

    def collect_phonetic_hints(
        self,
        tokens: Iterable[str],
        predicted_domain: str | None = None,
        context_windows: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Collect {original_token: phonetic_hint} for Gradium pronunciation dictionaries."""
        hints: dict[str, str] = {}
        for tok in tokens:
            ctx = (context_windows or {}).get(tok, tok)
            match = self.lookup_token(
                tok,
                context_window=ctx,
                predicted_domain=predicted_domain,
                min_score=0.40,
                require_exact=True,
            )
            if match and match.entry.phonetic_hint:
                clean = tok.rstrip(".,;:!?").strip(",;\"'()[]{}")
                hints[clean] = match.entry.phonetic_hint
        return hints
