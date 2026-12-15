"""NLP Language Surgeon for SayItRight (Track A - Layer 2).

Implements:
1. Smart Sentence Boundary Detection (avoids breaking on Dr., 1,250.50, AMAZON.COM, .py)
2. NER & Span Parsing (CURRENCY Indian/Western, DATE locale-aware, TIME, PHONE, ID_CODE,
   DOSE/UNIT, MATH, CODE identifiers/paths)
3. Context-aware Disambiguation backed by Track B ML signals + Layer 3 HybridGlossaryRAG
4. Prosody & Pause Tagging (<break time="..."/>) + Critical Entity extraction for Part 3
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from src.ml_risk_scorer import MLAnalysisResult
from src.rag_glossary import HybridGlossaryRAG

_MONTHS = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}
_MONTH_ABBREV = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "may": "May", "jun": "June", "jul": "July", "aug": "August",
    "sep": "September", "sept": "September", "oct": "October",
    "nov": "November", "dec": "December",
}
_CURRENCY_NAMES = {
    "$": ("dollar", "dollars", "cent", "cents", False),
    "USD": ("dollar", "dollars", "cent", "cents", False),
    "₹": ("rupee", "rupees", "paisa", "paise", True),
    "INR": ("rupee", "rupees", "paisa", "paise", True),
    "Rs.": ("rupee", "rupees", "paisa", "paise", True),
    "Rs": ("rupee", "rupees", "paisa", "paise", True),
    "€": ("euro", "euros", "cent", "cents", False),
    "EUR": ("euro", "euros", "cent", "cents", False),
    "£": ("pound", "pounds", "penny", "pence", False),
    "GBP": ("pound", "pounds", "penny", "pence", False),
    "NOK": ("krone", "kroner", "ore", "ore", False),
}
_SCALE_WORDS = {"M": "million", "B": "billion", "T": "trillion", "K": "thousand"}

_ONES_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS_WORDS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
]
_DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

_GREEK_AND_MATH = {
    "θ": "theta", "β": "beta", "ε": "epsilon", "λ": "lambda", "η": "eta",
    "μ": "mu", "γ": "gamma", "τ": "tau", "α": "alpha", "δ": "delta",
    "Δ": "delta", "ℝ": "real numbers", "∈": " in ", "≪": " much less than ",
    "±": " plus or minus ", "→": " to ", "√": " square root of ",
    "∑": " sum ", "≤": " less than or equal to ", "≥": " greater than or equal to ",
    "≈": " approximately ", "≠": " not equal to ", "×": " times ", "÷": " divided by ",
    "∞": " infinity ", "−": " minus ", "★": " stars",
}
_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_FRACTION_CHARS = {
    "½": "one half", "⅓": "one third", "⅔": "two thirds",
    "¼": "one quarter", "¾": "three quarters",
}
_DATA_UNITS = {"GB": "gigabytes", "MB": "megabytes", "TB": "terabytes", "KB": "kilobytes"}
_US_STATES = {"CA": "California", "NY": "New York", "TX": "Texas", "WA": "Washington", "MA": "Massachusetts"}

_NON_BREAKING_ABBREVS = (
    "Dr", "Mr", "Mrs", "Ms", "Prof", "St", "ph", "vs", "al", "ibid",
    "Ref", "no", "Dept", "govt", "Intl", "Tab", "incl", "Apt", "Rs", "approx",
    "e.g", "i.e", "Col", "Thu", "Fri", "Mon", "Tue", "Wed", "Sat", "Sun",
)

_SBD_PROTECT_RE = re.compile(
    r"(?:\b(?:" + "|".join(_NON_BREAKING_ABBREVS) + r")\.|\b[A-Z]\.|\d\.\d|\.[A-Za-z]{2,4}\b)"
)


def _under_thousand_to_words(n: int) -> str:
    parts: list[str] = []
    if n >= 100:
        parts.append(_ONES_WORDS[n // 100] + " hundred")
        n %= 100
    if n >= 20:
        tens = _TENS_WORDS[n // 10]
        rem = n % 10
        parts.append(f"{tens}-{_ONES_WORDS[rem]}" if rem else tens)
    elif n > 0 or not parts:
        parts.append(_ONES_WORDS[n])
    return " ".join(parts)


def int_to_words_western(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words_western(-n)
    if n == 0:
        return "zero"
    scales = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (10**3, "thousand")]
    parts: list[str] = []
    for factor, name in scales:
        if n >= factor:
            chunk, n = divmod(n, factor)
            parts.append(f"{_under_thousand_to_words(chunk)} {name}")
    if n > 0:
        parts.append(_under_thousand_to_words(n))
    return " ".join(parts)


def int_to_words_indian(n: int) -> str:
    if n < 0:
        return "minus " + int_to_words_indian(-n)
    if n == 0:
        return "zero"
    scales = [(10**7, "crore"), (10**5, "lakh"), (10**3, "thousand")]
    parts: list[str] = []
    for factor, name in scales:
        if n >= factor:
            chunk, n = divmod(n, factor)
            # Support numbers above 99 crore recursively
            chunk_words = int_to_words_indian(chunk) if chunk >= 100 else _under_thousand_to_words(chunk)
            parts.append(f"{chunk_words} {name}")
    if n > 0:
        parts.append(_under_thousand_to_words(n))
    return " ".join(parts)


def digits_to_words(digits: str) -> str:
    clean = [ch for ch in digits if ch.isdigit()]
    words = [_DIGIT_WORDS.get(ch, ch) for ch in clean]
    if len(words) > 6:
        # Group long IDs/accounts in chunks of 4 with commas so TTS pauses naturally
        groups = [" ".join(words[i : i + 4]) for i in range(0, len(words), 4)]
        return ", ".join(groups)
    return " ".join(words)


def decimal_to_words(num_str: str, indian: bool = False) -> str:
    clean = num_str.replace(",", "")
    if "." not in clean:
        val = int(clean)
        return int_to_words_indian(val) if indian else int_to_words_western(val)
    whole_str, frac_str = clean.split(".", 1)
    whole = int(whole_str) if whole_str else 0
    whole_words = int_to_words_indian(whole) if indian else int_to_words_western(whole)
    return f"{whole_words} point {digits_to_words(frac_str)}"


def _ordinal(day: int) -> str:
    if 11 <= (day % 100) <= 13:
        return f"{day}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
    return f"{day}{suffix}"


def split_sentences(text: str) -> list[str]:
    """Smart Sentence Boundary Detection preserving abbreviations, decimals, and code."""
    if not text or not text.strip():
        return []

    # Split newlines and spaced table pipes (avoid splitting math `p(y|x)` or JSON `"a" | "b"`)
    lines = [seg.strip() for seg in re.split(r"\n+|\s+\|\s+(?![\"'])", text) if seg.strip()]
    sentences: list[str] = []

    for line in lines:
        # Temporarily protect non-breaking dots (Dr., 1,250.50, AMAZON.COM, .py)
        protected = list(line)
        for match in _SBD_PROTECT_RE.finditer(line):
            for idx in range(match.start(), match.end()):
                if protected[idx] == ".":
                    protected[idx] = "\u0000"
        masked = "".join(protected)

        # Split on sentence-ending punctuation followed by whitespace + start of next sentence
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(₹$€£#/@]|def\b|async\b)", masked)
        for part in parts:
            restored = part.replace("\u0000", ".").strip()
            if restored:
                sentences.append(restored)

    return sentences


def _split_identifier(ident: str) -> str:
    """Convert snake_case or camelCase into naturally spoken words."""
    # Split underscores first, then camelCase boundaries
    chunks = ident.split("_")
    words: list[str] = []
    for chunk in chunks:
        if not chunk:
            continue
        sub = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", chunk)
        sub = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", sub)
        for piece in sub.split():
            if len(piece) == 2 and piece.isalpha() and piece.islower() and not any(c in "aeiouy" for c in piece):
                words.append(f"{piece[0]} {piece[1]}")
            else:
                words.append(piece)
    return " ".join(words)


def _spell_alnum_code(code: str) -> str:
    """Spell out IDs/codes like INV-2026-00417 or 6XK9QZ cleanly."""
    parts: list[str] = []
    for idx, ch in enumerate(code):
        if ch == "-":
            parts.append("dash")
        elif ch == "/":
            parts.append("slash")
        elif ch == ":":
            parts.append("colon")
        elif ch == ".":
            parts.append("dot")
        elif ch.isdigit():
            parts.append(_DIGIT_WORDS[ch])
        elif ch.isalpha():
            # Disambiguate uppercase 'O' immediately before digits (e.g., FO1234563)
            if ch == "O" and idx + 1 < len(code) and code[idx + 1].isdigit():
                parts.append("letter O,")
            else:
                parts.append(ch.upper())
    return " ".join(parts)


@dataclass(frozen=True)
class TaggedSpan:
    """One entity or tricky token normalized by the NLP layer."""

    raw: str
    entity_type: str
    spoken: str


@dataclass(frozen=True)
class NormalizedResult:
    """Structured output of Layer 2 (NLP) + Layer 3 (RAG)."""

    original_text: str
    domain: str
    sentences: list[str]
    normalized_sentences: list[str]
    spoken_script: str
    ssml_script: str
    tts_script: str
    tagged_spans: list[TaggedSpan]
    pronunciation_hints: dict[str, str]
    critical_entities: list[str]


class NLPNormalizer:
    """Context-aware NLP text normalizer & prosody tagger for SayItRight."""

    def __init__(self, rag: HybridGlossaryRAG | None = None, default_locale: str = "en-IN") -> None:
        self.rag = rag or HybridGlossaryRAG()
        self.default_locale = default_locale

    @staticmethod
    def _format_currency(symbol: str, num_str: str, scale: str = "") -> str:
        singular, plural, sub_singular, sub_plural, use_indian = _CURRENCY_NAMES.get(
            symbol, ("dollar", "dollars", "cent", "cents", False)
        )
        clean = num_str.replace(",", "")
        if scale:
            scale_word = _SCALE_WORDS.get(scale.upper(), "")
            return f"{decimal_to_words(clean, indian=False)} {scale_word} {plural}".strip()

        if "." in clean:
            whole_str, frac_str = clean.split(".", 1)
            whole = int(whole_str) if whole_str else 0
            # Treat 2-digit decimals as cents/paise
            if len(frac_str) == 2:
                cents = int(frac_str)
                whole_words = int_to_words_indian(whole) if use_indian else int_to_words_western(whole)
                unit = singular if whole == 1 else plural
                if cents == 0:
                    return f"{whole_words} {unit}"
                sub_unit = sub_singular if cents == 1 else sub_plural
                cent_words = int_to_words_western(cents)
                return f"{whole_words} {unit} and {cent_words} {sub_unit}"
            return f"{decimal_to_words(clean, indian=use_indian)} {plural}"

        whole = int(clean)
        whole_words = int_to_words_indian(whole) if use_indian else int_to_words_western(whole)
        unit = singular if whole == 1 else plural
        return f"{whole_words} {unit}"

    def _format_date(self, d1: int, d2: int, year: int | None = None, locale: str | None = None) -> str:
        loc = locale or self.default_locale
        # Disambiguate automatically when one value exceeds 12
        if d1 > 12:
            day, month = d1, d2
        elif d2 > 12:
            month, day = d1, d2
        elif loc.lower().endswith("us"):
            month, day = d1, d2
        else:
            day, month = d1, d2

        month_name = _MONTHS.get(month, str(month))
        if year is not None:
            return f"{_ordinal(day)} {month_name} {year}"
        return f"{_ordinal(day)} {month_name}"

    def _normalize_sentence(
        self,
        sentence: str,
        domain: str,
        domain_scores: dict[str, float] | None,
        risk_context_map: dict[str, str],
        locale: str,
        tagged: list[TaggedSpan],
        entities: list[str],
    ) -> str:
        s = sentence
        # Pre-clean range dashes, union pipes, and shorthand markers (@, w/, ~, #, vs.)
        s = re.sub(r"([0-9A-Za-z])\s*[–—]\s*([$₹€£]?\d)", r"\1 to \2", s)
        s = re.sub(r'(["\'])\s+\|\s+(["\'])', r"\1 or \2", s)
        s = re.sub(r"\bw/", "with ", s, flags=re.IGNORECASE)
        s = re.sub(r"(?:^|\s)@\s*", " at ", s)
        s = re.sub(r"~\s*([$₹€£]?\d)", r"approximately \1", s)
        s = re.sub(r"\b([A-Za-z]+)\s+#\s*(?=[A-Za-z0-9])", r"\1 number ", s)
        s = re.sub(r"\bvs\.", "versus", s, flags=re.IGNORECASE)
        if domain == "medical_rx":
            s = re.sub(
                r"×\s*(\d+)\s*(days?|weeks?|hrs?|hours?)",
                lambda m: f"for {int_to_words_western(int(m.group(1)))} {m.group(2)}",
                s,
                flags=re.IGNORECASE,
            )
        if domain == "finance_bank":
            # Smooth slash-joined bank merchant tags containing letters (never touch dates like 06/12/2026)
            s = re.sub(
                r"\b(?=[A-Z0-9/]*[A-Z])[A-Z0-9]{2,}(?:/[A-Z0-9]{2,})+\b",
                lambda m: (
                    m.group(0)
                    if m.group(0).isdigit() or not all(any(c.isalpha() for c in seg) for seg in m.group(0).split("/"))
                    else ", ".join(part if part == "P2P" else part.title() for part in m.group(0).split("/"))
                ),
                s,
            )
            s = re.sub(
                r"\bPAYROLL\s+(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b",
                lambda m: f"payroll {_MONTH_ABBREV[m.group(1).lower()]}",
                s,
            )

        # 1. Currency ranges or scaled amounts like $1.95B–$2.05B or $1.84B
        def _repl_scaled_currency(m: re.Match[str]) -> str:
            sym, num, scale = m.group(1), m.group(2), m.group(3)
            entities.append(m.group(0))
            spoken = self._format_currency(sym, num, scale=scale)
            tagged.append(TaggedSpan(m.group(0), "CURRENCY", spoken))
            return spoken

        s = re.sub(r"([$₹€£])\s*(\d[\d,]*(?:\.\d+)?)\s*([MBTK])\b", _repl_scaled_currency, s)

        # 2. Standard currencies: ₹1,45,250.75, $40.70, USD 436.20, INR 48,500.00, Rs. 1,200.50
        def _repl_currency(m: re.Match[str]) -> str:
            sym = m.group(1).strip()
            num = m.group(2)
            entities.append(num.replace(",", ""))
            spoken = self._format_currency(sym, num)
            tagged.append(TaggedSpan(m.group(0), "CURRENCY", spoken))
            return spoken

        s = re.sub(
            r"([$₹€£]\s*|\b(?:USD|INR|EUR|GBP|NOK|Rs\.?)\s+)(\d[\d,]*(?:\.\d+)?)",
            _repl_currency,
            s,
        )

        # 3. Phone numbers: +1 (415) 555-0132, +44 20 7946 0958, (415) 555-0142
        def _repl_phone(m: re.Match[str]) -> str:
            raw = m.group(0)
            groups = re.findall(r"\d+", raw)
            spoken_groups = [digits_to_words(g) for g in groups]
            prefix = "plus " if raw.lstrip().startswith("+") else ""
            spoken = prefix + ", ".join(spoken_groups)
            entities.append("".join(groups))
            tagged.append(TaggedSpan(raw, "PHONE", spoken))
            return spoken

        s = re.sub(r"(?:\+\d{1,3}\s*)?(?:\(\d{3}\)\s*\d{3}[-\s]\d{4}|\+\d{1,3}(?:\s+\d{2,4}){2,4})", _repl_phone, s)

        # 4. Dates: DD/MM/YYYY or DD/MM (avoid matching math/fractions like 1/3 cup)
        def _repl_date(m: re.Match[str]) -> str:
            p1, p2 = int(m.group(1)), int(m.group(2))
            yr = int(m.group(3)) if m.group(3) else None
            if yr is not None and yr < 100:
                yr += 2000
            # Only treat 2-part slash as date if paired with time/calendar or value > 12
            if yr is None and p1 <= 12 and p2 <= 12:
                return m.group(0)
            spoken = self._format_date(p1, p2, yr, locale=locale)
            entities.append(spoken)
            tagged.append(TaggedSpan(m.group(0), "DATE", spoken))
            return spoken

        s = re.sub(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", _repl_date, s)

        # 5. Month-Day or Day-Month: Nov 03, Fri 27 Nov, Oct 12 (never match 'APR 36.99%' or 'OCT 4,850')
        def _repl_month_day(m: re.Match[str]) -> str:
            mon_raw, day_str = m.group(1), m.group(2)
            day_val = int(day_str)
            if mon_raw == "APR" or not (1 <= day_val <= 31):
                return m.group(0)
            mon = _MONTH_ABBREV.get(mon_raw.lower(), mon_raw)
            spoken = f"{mon} {_ordinal(day_val)}"
            entities.append(spoken)
            tagged.append(TaggedSpan(m.group(0), "DATE", spoken))
            return spoken

        s = re.sub(
            r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2})(?![,\.\d])\b",
            _repl_month_day,
            s,
            flags=re.IGNORECASE,
        )

        def _repl_day_month(m: re.Match[str]) -> str:
            day_str, mon_raw = m.group(1), m.group(2)
            day_val = int(day_str)
            if not (1 <= day_val <= 31):
                return m.group(0)
            mon = _MONTH_ABBREV.get(mon_raw.lower(), mon_raw)
            spoken = f"{_ordinal(day_val)} {mon}"
            entities.append(spoken)
            tagged.append(TaggedSpan(m.group(0), "DATE", spoken))
            return spoken

        s = re.sub(
            r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\b",
            _repl_day_month,
            s,
            flags=re.IGNORECASE,
        )

        # 6. Times: 08:30, 19:20, 3:45pm
        def _repl_time(m: re.Match[str]) -> str:
            hh, mm, ampm = m.group(1), m.group(2), (m.group(3) or "").lower()
            h_int = int(hh)
            h_words = int_to_words_western(h_int)
            m_words = "o'clock" if mm == "00" else (
                f"oh {digits_to_words(mm[1])}" if mm.startswith("0") else int_to_words_western(int(mm))
            )
            suffix = " P M" if ampm == "pm" else (" A M" if ampm == "am" else "")
            spoken = f"{h_words} {m_words}{suffix}".strip()
            entities.append(f"{hh}:{mm}")
            tagged.append(TaggedSpan(m.group(0), "TIME", spoken))
            return spoken

        s = re.sub(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?\b", _repl_time, s, flags=re.IGNORECASE)

        # 7. Account numbers, PINs, OTPs, Ticket IDs, Confirmation codes
        def _repl_account(m: re.Match[str]) -> str:
            prefix, code = m.group(1), m.group(2)
            digits_only = "".join(ch for ch in code if ch.isdigit())
            entities.append(digits_only or code)
            spoken_digits = digits_to_words(digits_only)
            spoken = f"{prefix.strip()} {spoken_digits}".strip()
            tagged.append(TaggedSpan(m.group(0), "ID_CODE", spoken))
            return spoken

        s = re.sub(
            r"\b(account ending(?:\s+in)?|account|A/C|PIN|OTP|Ticket ID|PNR)\s+(?:X+|\*+)?(\d[\d\s]{2,14}\d)\b",
            _repl_account,
            s,
            flags=re.IGNORECASE,
        )

        # 7b. Hardware models & Suite/Apt/Seat/Car codes (H100, A100, Apt 2B, Suite 12B, seat 14C, car B4)
        s = re.sub(r"\b([HA])(100|800)\b", lambda m: f"{m.group(1)} {int_to_words_western(int(m.group(2)))},", s)
        s = re.sub(
            r"\b(Apt|Suite|seat|car)\s+(\d+)([A-Z])\b",
            lambda m: f"{'Apartment' if m.group(1).lower() == 'apt' else m.group(1)} {int_to_words_western(int(m.group(2)))} {m.group(3)}",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            r"\b(car)\s+([A-Z])(\d+)\b",
            lambda m: f"{m.group(1)} {m.group(2)} {int_to_words_western(int(m.group(3)))}",
            s,
            flags=re.IGNORECASE,
        )

        # 8. Alphanumeric / Hex / Invoice / Group IDs (e.g., INV-2026-00417, 0x7F3A-2026, 6XK9QZ, FO1234563)
        def _repl_id_code(m: re.Match[str]) -> str:
            raw = m.group(0).lstrip("#")
            # Avoid spelling regular hyphenated words without digits or common models like Llama-3.1-8B
            if not any(ch.isdigit() for ch in raw):
                return m.group(0)
            entities.append(raw)
            spoken = _spell_alnum_code(raw)
            tagged.append(TaggedSpan(m.group(0), "ID_CODE", spoken))
            return spoken

        s = re.sub(
            r"(?:#?[A-Z0-9]{2,}(?:-[A-Z0-9]{1,})+|0x[0-9A-Fa-f]+(?:-[0-9A-Za-z]+)?|\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{5,}\b|\b[A-Z]{1,3}\d{1,3}\b)",
            _repl_id_code,
            s,
        )

        # 9. Flight/airport route arrows like SFO→JFK or JFK->LHR
        def _repl_route(m: re.Match[str]) -> str:
            left, right = m.group(1), m.group(2)
            spoken = f"{' '.join(left)} to {' '.join(right)}"
            tagged.append(TaggedSpan(m.group(0), "CODE", spoken))
            return spoken

        s = re.sub(r"\b([A-Z]{3})\s*(?:→|->)\s*([A-Z]{3})\b", _repl_route, s)

        # 9b. US State + 5-digit ZIP (e.g., CA 94103 -> California, nine four one zero three)
        s = re.sub(
            r"\b(" + "|".join(_US_STATES.keys()) + r")\s+(\d{5})\b",
            lambda m: f"{_US_STATES[m.group(1)]}, {digits_to_words(m.group(2))}",
            s,
        )

        # 9d. Unit rates (/hr, /yr, /mo, req/min) & Medical dosage ratios (mg/125 mg)
        s = re.sub(r"\breq/min\b", "requests per minute", s, flags=re.IGNORECASE)
        s = re.sub(r"/hr\b", " per hour", s, flags=re.IGNORECASE)
        s = re.sub(r"/yr\b", " per year", s, flags=re.IGNORECASE)
        s = re.sub(r"/mo\b", " per month", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|ml)\s*/\s*(\d+(?:\.\d+)?)\s*(mg|mcg|ml)\b", r"\1 \2 over \3 \4", s, flags=re.IGNORECASE)

        # 10. URLs, API paths, and pytest node IDs (/v1/tts/stream, tests/test_rope.py::test_rotary_half)
        def _repl_path(m: re.Match[str]) -> str:
            raw = m.group(0)
            suffix_dot = "." if raw.endswith(".") else ""
            core = raw[:-1] if suffix_dot else raw
            cleaned = core.replace("::", " double colon ").replace("/", " slash ").replace(".", " dot ")
            cleaned = re.sub(r"\b([A-Za-z0-9_]+)\b", lambda im: _split_identifier(im.group(1)) if "_" in im.group(1) else im.group(1), cleaned)
            cleaned = " ".join(cleaned.split()) + suffix_dot
            tagged.append(TaggedSpan(raw, "CODE", cleaned))
            return cleaned

        s = re.sub(r"(?:[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+(?:::[A-Za-z0-9_]+)?|/[A-Za-z0-9_./-]+)", _repl_path, s)

        # 11. Domain names like AMAZON.COM
        def _repl_domain(m: re.Match[str]) -> str:
            host, tld = m.group(1), m.group(2)
            spoken = f"{host.title()} dot {tld.lower()}"
            tagged.append(TaggedSpan(m.group(0), "CODE", spoken))
            return spoken

        s = re.sub(r"\b([A-Z]{2,})\.(COM|ORG|NET|IO|AI)\b", _repl_domain, s)

        # 12. Percentages & scientific notation (8.625%, 2.1 × 10²⁵, 3e-4)
        s = re.sub(
            r"(\d+(?:\.\d+)?)\s*×\s*10([⁰¹²³⁴⁵⁶⁷⁸⁹]+|\^\d+)",
            lambda m: f"{decimal_to_words(m.group(1))} times ten to the power {int_to_words_western(int(m.group(2).lstrip('^').translate(_SUPERSCRIPT_MAP)))}",
            s,
        )
        s = re.sub(
            r"\b(\d+(?:\.\d+)?)e([+-]?)(\d+)\b",
            lambda m: f"{decimal_to_words(m.group(1))} times ten to the {'minus ' if m.group(2) == '-' else ''}{int_to_words_western(int(m.group(3)))}",
            s,
        )
        def _repl_percent(m: re.Match[str]) -> str:
            entities.append(m.group(0))
            spoken = f"{decimal_to_words(m.group(1))} percent"
            tagged.append(TaggedSpan(m.group(0), "PERCENT", spoken))
            return spoken

        s = re.sub(r"\b(\d[\d,]*(?:\.\d+)?)\s*%", _repl_percent, s)

        # 13. Fractions & Temperatures & Common Units
        for frac_ch, frac_words in _FRACTION_CHARS.items():
            s = re.sub(rf"(\d+)\s*{frac_ch}", lambda m: f"{int_to_words_western(int(m.group(1)))} and {frac_words}", s)
            s = s.replace(frac_ch, f" {frac_words}")

        s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*F\b", lambda m: f"{decimal_to_words(m.group(1))} degrees Fahrenheit", s)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", lambda m: f"{decimal_to_words(m.group(1))} degrees Celsius", s)
        s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*([NSEW])\b", lambda m: f"{decimal_to_words(m.group(1))} degrees { {'N':'North','S':'South','E':'East','W':'West'}[m.group(2)] }", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*mg\b", lambda m: f"{decimal_to_words(m.group(1))} milligrams", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*mcg\b", lambda m: f"{decimal_to_words(m.group(1))} micrograms", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*ml\b", lambda m: f"{decimal_to_words(m.group(1))} milliliters", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*mm\b", lambda m: f"{decimal_to_words(m.group(1))} millimeters", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*kg\b", lambda m: f"{decimal_to_words(m.group(1))} kilograms", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*lb\b", lambda m: f"{decimal_to_words(m.group(1))} pounds", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*hrs?\b", lambda m: f"{decimal_to_words(m.group(1))} hours", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*ms\b", lambda m: f"{decimal_to_words(m.group(1))} milliseconds", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s*min\b", lambda m: f"{decimal_to_words(m.group(1))} minutes", s)
        s = re.sub(r"\b(\d+(?:\.\d+)?)\s+m(?=[,.;:\s]|$)", lambda m: f"{decimal_to_words(m.group(1))} meters", s)
        s = re.sub(
            r"\b(\d+(?:\.\d+)?)\s*(GB|MB|TB|KB)\b",
            lambda m: f"{decimal_to_words(m.group(1))} {_DATA_UNITS[m.group(2)]}",
            s,
        )

        # Standalone non-currency scaled numbers (e.g., 1.2M, 15.2T, 1,019.4M, 100k)
        def _repl_scaled_num(m: re.Match[str]) -> str:
            num_part = m.group(1) or m.group(3)
            scale_ch = m.group(2) or m.group(4)
            entities.append(m.group(0))
            return f"{decimal_to_words(num_part)} {_SCALE_WORDS[scale_ch.upper()]}"

        s = re.sub(r"\b(\d[\d,]*\.\d+)\s*([MBTK])\b|\b(\d[\d,]*)(k)\b", _repl_scaled_num, s)

        # Multi-dot version numbers (e.g., 550.54.15, 9.1.0)
        s = re.sub(
            r"\b\d+(?:\.\d+){2,}\b",
            lambda m: " dot ".join(int_to_words_western(int(p)) for p in m.group(0).split(".")),
            s,
        )

        # 14. Math & Greek symbols + ML/Transpose notation
        s = s.replace("QKᵀ", "Q K transpose").replace("ᵀ", " transpose")
        s = re.sub(r"\bseq len\b", "sequence length", s, flags=re.IGNORECASE)
        s = re.sub(r"\bsoftmax\(", "softmax of (", s)
        if domain == "math_ml_paper":
            s = re.sub(r"\s*/\s*", " over ", s)
            s = re.sub(r"\)\s*([A-Z])\b", r"), times \1", s)
        s = s.translate(_SUBSCRIPT_MAP).translate(_SUPERSCRIPT_MAP)
        for sym, spoken_sym in _GREEK_AND_MATH.items():
            if sym in s:
                s = s.replace(sym, spoken_sym)

        # 15. Code identifiers: snake_case & camelCase (skip inside already-expanded words)
        s = re.sub(
            r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b",
            lambda m: _split_identifier(m.group(0)),
            s,
        )
        s = re.sub(
            r"\b[a-z]+[A-Z][A-Za-z0-9]*\b",
            lambda m: m.group(0) if m.group(0) in {"qHS", "qAM", "SpO2", "HbA1c"} else _split_identifier(m.group(0)),
            s,
        )
        s = re.sub(r"\)\s*->", ") returns", s)
        s = re.sub(r"\(\)", "", s)

        # 16. Grounded RAG glossary lookup per token (disambiguates DR./Dr./BD/PO/etc.)
        raw_tokens = s.split()
        expanded_tokens: list[str] = []
        for idx, tok in enumerate(raw_tokens):
            local_ctx = " ".join(
                raw_tokens[max(0, idx - 3) : min(len(raw_tokens), idx + 4)]
            )
            match = self.rag.lookup_token(
                tok,
                context_window=local_ctx,
                predicted_domain=domain,
                domain_scores=domain_scores,
                min_score=0.45,
                require_exact=True,
            )
            if match:
                trailing = tok[len(tok.rstrip(",;:!?")) :]
                # Keep trailing sentence period when an abbreviation ends a clause (e.g., '23.49 DR. Nov 04')
                if not trailing and tok.endswith(".") and match.entry.id not in {"med_dr_title", "med_tab"}:
                    if idx == len(raw_tokens) - 1 or raw_tokens[idx + 1][:1].isupper():
                        trailing = "."
                spoken_tok = match.entry.spoken_form + trailing
                if match.entry.spoken_form.lower() != tok.rstrip(".,;:!?").lower():
                    tagged.append(TaggedSpan(tok, "RAG_EXPANSION", match.entry.spoken_form))
                if match.entry.id in {"fin_dr", "fin_cr", "med_bd", "med_tds", "med_od"}:
                    entities.append(match.entry.spoken_form)
                expanded_tokens.append(spoken_tok)
            else:
                expanded_tokens.append(tok)

        s = " ".join(expanded_tokens)

        # 17. Remaining standalone large/decimal numbers (e.g., 70,553,706,496 or 23.49)
        def _repl_plain_num(m: re.Match[str]) -> str:
            raw = m.group(0)
            entities.append(raw.replace(",", ""))
            return decimal_to_words(raw, indian=(domain == "finance_bank" and "lakh" in sentence.lower()))

        s = re.sub(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+\.\d+\b", _repl_plain_num, s)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    def normalize(
        self,
        text: str,
        ml_analysis: MLAnalysisResult | None = None,
        domain: str | None = None,
        locale: str | None = None,
        pause_ms: int = 350,
        sentence_domains: Sequence[str] | None = None,
    ) -> NormalizedResult:
        """Run full NLP + RAG normalization and insert prosody break tags."""
        resolved_domain = domain or (ml_analysis.domain_prediction.domain if ml_analysis else "general_mixed")
        domain_scores = dict(ml_analysis.domain_prediction.top_k) if ml_analysis else None
        risk_context_map = {t.token: t.context_window for t in ml_analysis.token_risks} if ml_analysis else {}
        resolved_locale = locale or self.default_locale

        sentences = split_sentences(text)
        tagged: list[TaggedSpan] = []
        entities: list[str] = []
        normalized_sentences = [
            self._normalize_sentence(
                sent,
                domain=(sentence_domains[idx] if sentence_domains and idx < len(sentence_domains) else resolved_domain),
                domain_scores=domain_scores,
                risk_context_map=risk_context_map,
                locale=resolved_locale,
                tagged=tagged,
                entities=entities,
            )
            for idx, sent in enumerate(sentences)
        ]

        spoken_script = " ".join(normalized_sentences)
        break_tag = f' <break time="{pause_ms}ms"/> '
        ssml_script = break_tag.join(normalized_sentences)

        # Collect phonetic hints from RAG for original tokens
        orig_tokens = [tok for sent in sentences for tok in sent.split()]
        pronunciation_hints = self.rag.collect_phonetic_hints(
            orig_tokens,
            predicted_domain=resolved_domain,
            context_windows=risk_context_map,
        )

        # Build REST-safe TTS script: natural punctuation pauses (no <break> tags that REST reads literally)
        # plus RAG phonetic respellings for hard names/acronyms
        tts_clauses = [
            sent if sent.endswith((".", "!", "?", ";", ":")) else f"{sent}."
            for sent in normalized_sentences
        ]
        tts_script = " ".join(tts_clauses)
        for term, hint in sorted(pronunciation_hints.items(), key=lambda kv: len(kv[0]), reverse=True):
            if term and hint:
                tts_script = re.sub(rf"(?<!\w){re.escape(term)}(?!\w)", hint, tts_script)

        # Deduplicate critical entities while preserving order
        seen: set[str] = set()
        unique_entities: list[str] = []
        for ent in entities:
            if ent and ent not in seen:
                seen.add(ent)
                unique_entities.append(ent)

        return NormalizedResult(
            original_text=text,
            domain=resolved_domain,
            sentences=sentences,
            normalized_sentences=normalized_sentences,
            spoken_script=spoken_script,
            ssml_script=ssml_script,
            tts_script=tts_script,
            tagged_spans=tagged,
            pronunciation_hints=pronunciation_hints,
            critical_entities=unique_entities,
        )
