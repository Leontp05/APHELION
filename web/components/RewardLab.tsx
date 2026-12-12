"use client";

import { useMemo, useState } from "react";
import type { Episode, Term } from "@/lib/types";
import { TERM_COLORS, TERM_ORDER } from "@/lib/types";
import { fmt } from "@/lib/data";
import type { FetchError } from "@/lib/data";
import { DEFAULT_CFG, recomputeTerms } from "@/lib/flight";
import { usePlayback } from "./usePlayback";
import { FlightView, Transport } from "./Player";
import { Note, SectionHead, Spinner } from "./ui";

const SLIDERS: { key: keyof typeof DEFAULT_CFG; label: string; max: number; step: number }[] = [
  { key: "w_distance", label: "distance weight", max: 3, step: 0.05 },
  { key: "w_velocity", label: "velocity weight", max: 3, step: 0.05 },
  { key: "w_tilt", label: "tilt weight", max: 3, step: 0.05 },
  { key: "w_legs", label: "legs bonus", max: 30, step: 0.5 },
  { key: "fuel_main", label: "fuel price", max: 3, step: 0.05 },
  { key: "time_penalty", label: "time penalty", max: 1, step: 0.01 },
  { key: "landing_bonus", label: "landing bonus", max: 300, step: 5 },
  { key: "crash_penalty", label: "crash penalty", max: 300, step: 5 },
];

export default function RewardLab({
  episode,
  loading,
  error,
  bundleOk,
}: {
  episode: Episode | null;
  loading: boolean;
  error: FetchError | null;
  /** null while the bundle probe is in flight; false = data bundle missing. */
  bundleOk: boolean | null;
}) {
  const total = episode?.frames.length ?? 0;
  const pb = usePlayback(total, { fps: 30, autoplay: true, loop: true });
  const [custom, setCustom] = useState(false);
  const [cfg, setCfg] = useState({ ...DEFAULT_CFG });

  const customTerms = useMemo(
    () => (episode && custom ? recomputeTerms(episode, cfg) : null),
    [episode, custom, cfg],
  );

  const terms = customTerms ?? episode?.terms ?? null;
  const cum = useMemo(() => {
    if (!episode) return [];
    if (!customTerms) return episode.cum;
    let acc = 0;
    return customTerms.distance.map((_, i) => {
      acc += TERM_ORDER.reduce((s, t) => s + customTerms[t][i], 0);
      return acc;
    });
  }, [episode, customTerms]);

  const scale = useMemo(() => {
    if (!terms) return 1;
    let m = 0.001;
    for (const t of TERM_ORDER) {
      if (t === "terminal") continue;
      for (const v of terms[t]) m = Math.max(m, Math.abs(v));
    }
    return m;
  }, [terms]);

  const i = Math.min(pb.index, Math.max(0, total - 1));

  return (
    <div>
      <SectionHead index="02" kicker="Reward lab" title="Why did it get this score?">
        <Note className="max-w-[380px]">
          Scrub through a flight and see exactly what each reward term paid at that frame. Then
          drag the weights: the bars and totals recompute for the same recorded flight, instantly.
        </Note>
      </SectionHead>

      <div className="grid gap-5 lg:grid-cols-[1fr,330px]">
        <div className="space-y-5">
          <div className="panel corner-brackets overflow-hidden">
            <div className="relative aspect-[3/2] w-full">
              {error && (
                <div className="flex h-full flex-col items-center justify-center gap-2 px-8 text-center font-mono text-[12px] leading-relaxed text-[var(--red)]">
                  {bundleOk === false
                    ? "flight data not deployed"
                    : error.status === 404
                      ? "no recording available"
                      : `could not load flight (${error.message})`}
                  {bundleOk === false ? (
                    <span className="text-[10.5px] text-[var(--faint)]">
                      the web/public/data bundle is missing — push it once (README: Deploy on
                      Vercel, step 1), then redeploy
                    </span>
                  ) : error.status === 404 ? (
                    <span className="text-[10.5px] text-[var(--faint)]">
                      recorded seeds are 42, 7 and 1234 — for every policy and world
                    </span>
                  ) : null}
                </div>
              )}
              {loading && !episode && <Spinner label="loading flight" />}
              {episode && <FlightView episode={episode} index={pb.index} playing={pb.playing} />}
            </div>
            {episode && (
              <div className="border-t border-[var(--line)]">
                <Transport
                  index={pb.index}
                  total={total}
                  playing={pb.playing}
                  onToggle={pb.toggle}
                  onSeek={pb.setIndex}
                  onRestart={pb.restart}
                  speed={pb.speed}
                  onSpeed={pb.setSpeed}
                />
              </div>
            )}
          </div>

          {/* per-term bars */}
          <div className="panel p-4">
            <div className="mb-4 flex items-center justify-between">
              <div className="mono-label">Per-term reward · frame {i + 1}</div>
              {custom && (
                <span className="rounded-full border border-[var(--amber)] px-2 py-0.5 font-mono text-[9.5px] tracking-[0.14em] text-[var(--amber)]">
                  CUSTOM REWARD
                </span>
              )}
            </div>
            {terms ? (
              <div className="space-y-2.5">
                {TERM_ORDER.map((t) => {
                  const v = terms[t][i] ?? 0;
                  const w = Math.min(1, Math.abs(v) / scale);
                  return (
                    <div key={t} className="flex items-center gap-3">
                      <span className="w-20 shrink-0 font-mono text-[10px] tracking-[0.14em] text-[var(--muted)]">
                        {t}
                      </span>
                      <div className="relative h-4 flex-1">
                        <div className="absolute left-1/2 top-0 h-full w-px bg-white/12" />
                        <div
                          className="absolute top-0.5 h-3 transition-all duration-150"
                          style={{
                            left: v >= 0 ? "50%" : `${50 - w * 50}%`,
                            width: `${w * 50}%`,
                            background: TERM_COLORS[t],
                            opacity: v >= 0 ? 0.95 : 0.45,
                            borderRadius: 3,
                          }}
                        />
                      </div>
                      <span
                        className="w-16 shrink-0 text-right font-mono text-[11px]"
                        style={{ color: v >= 0 ? TERM_COLORS[t] : "var(--muted)" }}
                      >
                        {v >= 0 ? "+" : "−"}
                        {fmt(Math.abs(v), 2)}
                      </span>
                    </div>
                  );
                })}
              </div>
            ) : (
              <Spinner label="terms" />
            )}
            <p className="mt-4 text-[11px] leading-relaxed text-[var(--faint)]">
              Bars are the reward contribution of the frame you are looking at, not a running total.
              The terminal term fires once, on the last frame.
            </p>
          </div>

          {/* cumulative chart */}
          <div className="panel p-4">
            <div className="mb-3 flex items-center justify-between">
              <div className="mono-label">Cumulative reward</div>
              <div className="mono text-[11px] text-[var(--muted)]">
                {fmt(cum[i] ?? 0, 1)}
                <span className="text-[var(--faint)]"> / {fmt(cum[cum.length - 1] ?? 0, 1)}</span>
              </div>
            </div>
            {cum.length > 1 && <CumChart cum={cum} index={i} onSeek={pb.setIndex} />}
          </div>
        </div>

        {/* sliders */}
        <div className="panel h-fit p-4">
          <div className="mb-1 flex items-center justify-between">
            <div className="mono-label">Reward weights</div>
            <button
              onClick={() => setCustom(!custom)}
              className="rounded-full border px-2.5 py-1 font-mono text-[9.5px] tracking-[0.14em] transition"
              style={{
                borderColor: custom ? "var(--amber)" : "var(--line-strong)",
                color: custom ? "var(--amber)" : "var(--muted)",
                background: custom ? "rgba(255,180,84,0.08)" : "transparent",
              }}
            >
              {custom ? "CUSTOM" : "TRAINED"}
            </button>
          </div>
          <p className="mb-4 text-[11px] leading-relaxed text-[var(--faint)]">
            Flip to custom, then drag. The flight is already recorded — only the scoring changes.
          </p>
          <div className="space-y-3.5">
            {SLIDERS.map((s) => (
              <div key={s.key}>
                <div className="mb-1.5 flex items-baseline justify-between">
                  <span className="font-mono text-[10.5px] tracking-[0.08em] text-[var(--muted)]">
                    {s.label}
                  </span>
                  <span className="mono text-[11px] text-[var(--amber)]">{fmt(cfg[s.key], 2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={s.max}
                  step={s.step}
                  value={cfg[s.key]}
                  disabled={!custom}
                  onChange={(e) => setCfg({ ...cfg, [s.key]: Number(e.target.value) })}
                  className="w-full disabled:opacity-40"
                  aria-label={s.label}
                />
              </div>
            ))}
          </div>
          <button
            onClick={() => setCfg({ ...DEFAULT_CFG })}
            disabled={!custom}
            className="btn-ghost mt-4 w-full !justify-center !py-2 !text-[10.5px]"
          >
            Reset to trained weights
          </button>
          {custom && customTerms && (
            <div className="mt-4 border-t border-[var(--line)] pt-3">
              <div className="mono-label !text-[8.5px]">Total under custom reward</div>
              <div className="mono mt-1 text-[18px] text-[var(--amber)]">
                {fmt(cum[cum.length - 1] ?? 0, 1)}
              </div>
              <div className="mono mt-0.5 text-[10.5px] text-[var(--faint)]">
                trained reward: {fmt(episode?.cum[episode.cum.length - 1] ?? 0, 1)}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

function CumChart({
  cum,
  index,
  onSeek,
}: {
  cum: number[];
  index: number;
  onSeek: (i: number) => void;
}) {
  const W = 600;
  const H = 150;
  const min = Math.min(...cum, 0);
  const max = Math.max(...cum, 1);
  const x = (i: number) => (i / Math.max(1, cum.length - 1)) * W;
  const y = (v: number) => H - ((v - min) / (max - min || 1)) * (H - 14) - 7;

  const path = cum.map((v, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const area = `${path} L${W},${H} L0,${H} Z`;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="w-full cursor-crosshair"
      onClick={(e) => {
        const rect = (e.target as SVGSVGElement).getBoundingClientRect();
        const frac = (e.clientX - rect.left) / rect.width;
        onSeek(Math.round(frac * (cum.length - 1)));
      }}
    >
      <defs>
        <linearGradient id="cumFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#ffb454" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#ffb454" stopOpacity="0" />
        </linearGradient>
      </defs>
      {[0.25, 0.5, 0.75].map((f) => (
        <line key={f} x1={0} x2={W} y1={H * f} y2={H * f} stroke="rgba(255,255,255,0.05)" />
      ))}
      <path d={area} fill="url(#cumFill)" />
      <path d={path} fill="none" stroke="#ffb454" strokeWidth="1.6" />
      <line x1={x(index)} x2={x(index)} y1={4} y2={H - 4} stroke="rgba(255,255,255,0.25)" strokeDasharray="3 3" />
      <circle cx={x(index)} cy={y(cum[index] ?? 0)} r={3.5} fill="#ffb454" stroke="#05070d" strokeWidth="1.5" />
    </svg>
  );
}
