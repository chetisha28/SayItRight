import { ArrowRight } from "lucide-react";
import { FRIENDLY_SAMPLES } from "../utils/friendly";
import { SurfaceCard } from "../components/ui";

interface HelpPageProps {
  onUseSample: (text: string) => void;
}

export function HelpPage({ onUseSample }: HelpPageProps) {
  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          How SayItRight Works
        </h1>
        <p className="mt-1 text-sm text-slate-300">
          Turn confusing numbers, short forms, and tricky spellings into clear spoken English in three simple steps.
        </p>
      </div>

      {/* 3 Clear Steps */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        {[
          {
            step: "1",
            title: "Paste your text",
            body: "Add any message, receipt, doctor's note, or technical snippet on Home.",
          },
          {
            step: "2",
            title: "Click Improve My Text",
            body: "SayItRight automatically expands dates, currency, and abbreviations.",
          },
          {
            step: "3",
            title: "Copy or listen",
            body: "Copy the easier-to-say version right away, or click Listen to It to hear it aloud.",
          },
        ].map((item) => (
          <SurfaceCard key={item.step} className="p-5">
            <div className="mb-3 inline-flex h-8 w-8 items-center justify-center rounded-full bg-indigo-600 text-sm font-semibold text-white">
              {item.step}
            </div>
            <h2 className="text-base font-semibold text-white">{item.title}</h2>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-300">
              {item.body}
            </p>
          </SurfaceCard>
        ))}
      </div>

      {/* Try Examples */}
      <SurfaceCard className="p-5 sm:p-6">
        <h2 className="text-base font-semibold text-white">
          Try a ready-made example
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Click any example below to test it right away on Home.
        </p>
        <div className="mt-4 space-y-2.5">
          {FRIENDLY_SAMPLES.map((sample) => (
            <button
              key={sample.label}
              type="button"
              onClick={() => onUseSample(sample.text)}
              className="flex w-full items-center justify-between gap-4 rounded-xl border border-white/10 bg-[#0b101b] p-4 text-left transition hover:border-indigo-500/50 hover:bg-white/[0.03]"
            >
              <div className="min-w-0 flex-1">
                <div className="text-xs font-semibold text-indigo-300">
                  {sample.label}
                </div>
                <div className="mt-1 text-sm text-slate-200">{sample.text}</div>
              </div>
              <ArrowRight className="h-4 w-4 shrink-0 text-slate-400" />
            </button>
          ))}
        </div>
      </SurfaceCard>

      {/* Plain Language FAQ */}
      <SurfaceCard className="p-5 sm:p-6">
        <h2 className="text-base font-semibold text-white">Common questions</h2>
        <div className="mt-4 space-y-4 text-sm">
          <div>
            <h3 className="font-medium text-slate-100">
              What kinds of text does SayItRight improve?
            </h3>
            <p className="mt-1 text-slate-300">
              It works well on money amounts (like ₹12,500), dates (06/12/2026), medical instructions (Tab. Azithro 500mg BD), flight numbers, web links, names, and equations.
            </p>
          </div>

          <div className="border-t border-white/10 pt-4">
            <h3 className="font-medium text-slate-100">
              How do I change Day/Month vs. Month/Day dates?
            </h3>
            <p className="mt-1 text-slate-300">
              After clicking <strong>Improve My Text</strong>, open{" "}
              <strong>Advanced audio settings</strong> below your result and switch between{" "}
              <strong>Day / Month</strong> and <strong>Month / Day</strong>.
            </p>
          </div>

          <div className="border-t border-white/10 pt-4">
            <h3 className="font-medium text-slate-100">
              How do I teach SayItRight a name or brand word?
            </h3>
            <p className="mt-1 text-slate-300">
              Open <strong>My Pronunciations</strong> in the top menu, enter the word and how it should sound, and click <strong>Save Word</strong>. It will be remembered every time you use SayItRight.
            </p>
          </div>
        </div>
      </SurfaceCard>
    </div>
  );
}
