import { ApiError } from "../api/client";
import type { AnalyzeResponse } from "../types/sayitright";

const FRIENDLY_TYPES: Record<string, string> = {
  finance_bank: "Money & Banking",
  medical_rx: "Health & Prescriptions",
  travel_booking: "Travel & Bookings",
  names_places: "Names & Places",
  math_ml_paper: "Math & Research",
  code_cli_api: "Tech & Code",
  general_mixed: "Everyday Text",
};

const FRIENDLY_REASONS: Record<string, string> = {
  abbreviation: "Shortened word",
  short_abbrev: "Shortened word",
  all_caps: "All-caps acronym",
  digits: "Contains numbers",
  currency: "Money amount",
  date_pattern: "Date format",
  alphanumeric_code: "Letters and numbers mixed",
  punctuation_symbol: "Special symbol",
  math_symbol: "Math symbol",
  code_token: "Technical syntax",
  hyphenated: "Joined words",
  mixed_case: "Mixed uppercase and lowercase",
  unusual_chars: "Special characters",
  low_vowel_ratio: "Hard-to-read spelling",
  oov_like: "Uncommon word",
};

export const FRIENDLY_SAMPLES: { label: string; text: string }[] = [
  {
    label: "Doctor's note",
    text: "Dr. Mehta | 06/12/2026 | Paid ₹12,500 Dr. | Tab. Azithro 500mg BD",
  },
  {
    label: "Flight booking",
    text: "Flight AI-302 departs BOM at 06:45 on 14/08/2026. Seat 14A confirmed for ₹8,450.",
  },
  {
    label: "Bank message",
    text: "Your A/C ending 4471 was debited by ₹24,990.50 on 03/11/2026 via UPI Ref #918273.",
  },
  {
    label: "Tech update",
    text: "Run `pip install -r requirements.txt` and check https://localhost:8000/api/health (v2.1.0).",
  },
];

export function friendlyTextType(domain: string): string {
  return FRIENDLY_TYPES[domain] ?? "Everyday Text";
}

export function friendlyReason(reason: string): string {
  return (
    FRIENDLY_REASONS[reason] ??
    reason
      .replace(/_/g, " ")
      .replace(/^\w/, (c) => c.toUpperCase())
  );
}

export function friendlyDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function summarizeImprovements(analysis: AnalyzeResponse): string {
  const spanCount = analysis.tagged_spans.length;
  const hintCount = Object.keys(analysis.pronunciation_hints).length;
  const changedText =
    analysis.original_text.trim().toLowerCase() !==
    analysis.spoken_script.trim().toLowerCase();

  if (!changedText && spanCount === 0 && hintCount === 0) {
    return "Your text is already clear and easy to say out loud.";
  }

  const parts: string[] = [];
  if (spanCount === 1) {
    parts.push("1 number, date, or abbreviation");
  } else if (spanCount > 1) {
    parts.push(`${spanCount} numbers, dates, or short forms`);
  }

  if (hintCount === 1) {
    parts.push("1 pronunciation tip");
  } else if (hintCount > 1) {
    parts.push(`${hintCount} pronunciation tips`);
  }

  if (parts.length > 0) {
    return `We simplified ${parts.join(" and ")} so it reads smoothly out loud.`;
  }

  return "We adjusted the wording so it flows naturally when read aloud.";
}

export function friendlyErrorMessage(
  err: unknown,
  context: "analyze" | "audio" | "glossary" | "history" | "document" | "general" = "general"
): string {
  if (err instanceof ApiError) {
    if (err.status === 400 && context === "document") {
      return err.detail;
    }
    if (err.status === 409) {
      return "You already have a saved pronunciation for that word.";
    }
    if (err.status === 403) {
      return "Built-in words can't be edited or removed.";
    }
    if (err.status === 422) {
      if (context === "document" && err.detail && !err.detail.includes("Field")) {
        return err.detail;
      }
      return "Please check what you typed and try again.";
    }
    if (err.status === 503) {
      return "Voice playback isn't set up yet. You can still copy and read your improved text right now.";
    }
    if (err.status === 504) {
      return "Creating audio took a bit too long. Please try again.";
    }
    if (err.status === 502) {
      return "We couldn't create the audio right now. Please try again in a moment.";
    }
    if (err.status >= 500) {
      if (context === "document") {
        return "We couldn't read that file right now. Please check the file or try another one.";
      }
      return context === "audio"
        ? "We couldn't create audio right now. Please try again."
        : "We couldn't process your text right now. Please try again.";
    }
    if (err.status === 404) {
      if (context === "document") {
        return "That uploaded file timed out. Please upload it again.";
      }
      return "That item could not be found. It may have already been removed.";
    }
  }

  if (err instanceof TypeError) {
    return "We couldn't reach SayItRight right now. Please make sure the app is running and try again.";
  }

  if (context === "document") {
    return "We couldn't read that file cleanly. Please try another file or type your text.";
  }
  if (context === "audio") {
    return "We couldn't create audio right now. Please try again.";
  }
  if (context === "glossary") {
    return "We couldn't update your pronunciations right now. Please try again.";
  }
  if (context === "history") {
    return "We couldn't update your history right now. Please try again.";
  }
  return "We couldn't process your text right now. Please try again.";
}
