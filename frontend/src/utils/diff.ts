export interface DiffToken {
  text: string;
  changed: boolean;
}

const DOMAIN_META: Record<string, { label: string; badgeClass: string }> = {
  finance_bank: {
    label: "Finance & Banking",
    badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  },
  medical_rx: {
    label: "Medical & Rx",
    badgeClass: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  },
  travel_booking: {
    label: "Travel & Logistics",
    badgeClass: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  names_places: {
    label: "Names & Places",
    badgeClass: "bg-violet-500/15 text-violet-300 border-violet-500/30",
  },
  math_ml_paper: {
    label: "Math & ML Papers",
    badgeClass: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
  },
  code_cli_api: {
    label: "Code, CLI & API",
    badgeClass: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30",
  },
  general_mixed: {
    label: "General & Mixed",
    badgeClass: "bg-slate-500/15 text-slate-300 border-slate-500/30",
  },
};

export function formatDomainLabel(domain: string): string {
  return DOMAIN_META[domain]?.label ?? domain.replace(/_/g, " ");
}

export function domainBadgeClass(domain: string): string {
  return (
    DOMAIN_META[domain]?.badgeClass ??
    "bg-slate-500/15 text-slate-300 border-slate-500/30"
  );
}

export function formatReasonLabel(reason: string): string {
  return reason.replace(/_/g, " ");
}

/**
 * Word-level LCS diff to highlight tokens added/modified between original
 * text and normalized spoken script without needing external dependencies.
 */
export function computeWordDiff(
  original: string,
  normalized: string
): { originalTokens: DiffToken[]; normalizedTokens: DiffToken[] } {
  const a = original.trim().split(/\s+/).filter(Boolean);
  const b = normalized.trim().split(/\s+/).filter(Boolean);
  const n = a.length;
  const m = b.length;

  // Guard huge inputs against O(n*m) memory spikes
  if (n * m > 40000) {
    const aSet = new Set(a.map((w) => w.toLowerCase()));
    const bSet = new Set(b.map((w) => w.toLowerCase()));
    return {
      originalTokens: a.map((w) => ({ text: w, changed: !bSet.has(w.toLowerCase()) })),
      normalizedTokens: b.map((w) => ({ text: w, changed: !aSet.has(w.toLowerCase()) })),
    };
  }

  const dp: number[][] = Array.from({ length: n + 1 }, () =>
    new Array<number>(m + 1).fill(0)
  );
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      if (a[i].toLowerCase() === b[j].toLowerCase()) {
        dp[i][j] = 1 + dp[i + 1][j + 1];
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const origOut: DiffToken[] = [];
  const normOut: DiffToken[] = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i].toLowerCase() === b[j].toLowerCase()) {
      origOut.push({ text: a[i], changed: false });
      normOut.push({ text: b[j], changed: false });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      origOut.push({ text: a[i], changed: true });
      i++;
    } else {
      normOut.push({ text: b[j], changed: true });
      j++;
    }
  }
  while (i < n) {
    origOut.push({ text: a[i++], changed: true });
  }
  while (j < m) {
    normOut.push({ text: b[j++], changed: true });
  }

  return { originalTokens: origOut, normalizedTokens: normOut };
}
