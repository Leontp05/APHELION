"use client";

import { useState } from "react";
import type { Registry } from "@/lib/types";
import { fmt, pct } from "@/lib/data";
import { Note, SectionHead } from "./ui";

function rateColor(rate: number): string {
  if (rate >= 0.85) return "rgba(61,220,151,0.20)";
  if (rate >= 0.65) return "rgba(61,220,151,0.10)";
  if (rate >= 0.45) return "rgba(255,180,84,0.12)";
  return "rgba(255,92,114,0.14)";
}

function rateText(rate: number): string {
  if (rate >= 0.85) return "var(--green)";
  if (rate >= 0.65) return "#a5e6c8";
  if (rate >= 0.45) return "var(--amber)";
  return "var(--red)";
}

export default function Compare({ registry }: { registry: Registry }) {
  const [sortBy, setSortBy] = useState<string | null>("standard");
  const conds = registry.conditions;
  const policies = [...registry.policies].sort((a, b) => {
    if (!sortBy) return 0;
    return (b.eval[sortBy]?.on_pad_rate ?? 0) - (a.eval[sortBy]?.on_pad_rate ?? 0);
  });

  return (
    <div>
      <SectionHead index="04" kicker="Compare" title="Four rewards, seven worlds">
        <Note className="max-w-[400px]">
          On-pad rate per policy and condition, 100 held-out episodes each (seeds 10000–10099).
          Click a column to sort. Single training seed — an anecdote, not a claim.
        </Note>
      </SectionHead>

      <div className="panel overflow-x-auto">
        <table className="w-full min-w-[760px] border-collapse text-left">
          <thead>
            <tr>
              <th className="border-b border-[var(--line)] px-4 py-3">
                <span className="mono-label">policy</span>
              </th>
              {conds.map((c) => (
                <th
                  key={c.id}
                  className="cursor-pointer select-none border-b border-[var(--line)] px-2 py-3 text-center"
                  onClick={() => setSortBy(sortBy === c.id ? null : c.id)}
                  title="click to sort"
                >
                  <div
                    className="mono-label !text-[9px] transition"
                    style={{ color: sortBy === c.id ? "var(--amber)" : undefined }}
                  >
                    {c.tag}
                    {sortBy === c.id ? " ↓" : ""}
                  </div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {policies.map((p) => (
              <tr key={p.id} className="group transition hover:bg-white/[0.03]">
                <td className="border-b border-[var(--line)] px-4 py-3.5">
                  <div className="text-[13.5px] text-[var(--text)]">{p.label}</div>
                  <div className="text-[11px] text-[var(--faint)]">{p.note}</div>
                </td>
                {conds.map((c) => {
                  const e = p.eval[c.id];
                  if (!e) {
                    return (
                      <td key={c.id} className="border-b border-[var(--line)] px-2 py-3 text-center text-[var(--faint)]">
                        —
                      </td>
                    );
                  }
                  const title = `${p.label} · ${c.tag}\non-pad ${pct(e.on_pad_rate, 1)} (CI ${pct(e.ci95[0], 1)}–${pct(e.ci95[1], 1)})\ncrash ${pct(e.crash_rate, 1)} · timeout ${pct(e.timeout_rate, 1)}\nfuel ${fmt(e.mean_fuel, 1)} · steps ${fmt(e.mean_steps, 0)}\ntouchdown ${fmt(e.mean_touchdown_speed, 3)}`;
                  return (
                    <td
                      key={c.id}
                      className="border-b border-[var(--line)] px-2 py-3 text-center"
                      style={{ background: rateColor(e.on_pad_rate) }}
                      title={title}
                    >
                      <div className="mono text-[15px] font-semibold" style={{ color: rateText(e.on_pad_rate) }}>
                        {pct(e.on_pad_rate, 0)}
                      </div>
                      <div className="mono text-[9.5px] text-[var(--faint)]">
                        crash {pct(e.crash_rate, 0)}
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-5 text-[11px] text-[var(--faint)]">
        <span className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-sm" style={{ background: "rgba(61,220,151,0.35)" }} /> ≥ 85%
        </span>
        <span className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-sm" style={{ background: "rgba(255,180,84,0.3)" }} /> 45–85%
        </span>
        <span className="flex items-center gap-2">
          <span className="h-2.5 w-2.5 rounded-sm" style={{ background: "rgba(255,92,114,0.3)" }} /> &lt; 45%
        </span>
        <span className="ml-auto">hover a cell for confidence intervals, fuel and touchdown speed</span>
      </div>

      <div className="mt-6 grid gap-4 md:grid-cols-3">
        {[
          ["The wind gap", "The reference policy lands 99/100 on the standard world but only 37/100 with wind. It never trained on wind — the domain-randomization experiment exists to close exactly this gap."],
          ["Moon is out of range", "At 16% of Earth gravity the policy is extrapolating far outside its training range: 55/100 land, 22 crash. Only the windy condition is harder for it."],
          ["Rewards change behavior", "Hover farm is paid for staying near the pad and never lands: 100/100 episodes time out. Suicide crashes every single time. Same physics, different objective, different failure."],
        ].map(([t, d]) => (
          <div key={t} className="panel p-4">
            <div className="display text-[16px] text-[var(--text)]">{t}</div>
            <p className="mt-2 text-[12px] leading-relaxed text-[var(--muted)]">{d}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
