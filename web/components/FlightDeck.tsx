"use client";

import { useEffect, useMemo, useState } from "react";
import type { Registry } from "@/lib/types";
import { useEpisode, fmt } from "@/lib/data";
import { usePlayback } from "./usePlayback";
import { FlightView, Transport } from "./Player";
import { Note, SectionHead, Spinner } from "./ui";

export default function FlightDeck({
  registry,
  sel,
  setSel,
  bundleOk,
}: {
  registry: Registry;
  sel: { policy: string; condition: string; seed: number };
  setSel: (s: { policy: string; condition: string; seed: number }) => void;
  /** null while the bundle probe is in flight; false = data bundle missing. */
  bundleOk: boolean | null;
}) {
  const { episode, error } = useEpisode(sel.policy, sel.condition, sel.seed);
  const total = episode?.frames.length ?? 0;
  const pb = usePlayback(total, { fps: 30, autoplay: true, loop: true });
  const [seedInput, setSeedInput] = useState(String(sel.seed));

  useEffect(() => setSeedInput(String(sel.seed)), [sel.seed]);

  const policy = registry.policies.find((p) => p.id === sel.policy);
  const condition = registry.conditions.find((c) => c.id === sel.condition);

  const summary = useMemo(() => {
    if (!episode) return null;
    const m = episode.metrics;
    return [
      ["outcome", episode.outcome === "on_pad" ? "LANDED" : episode.outcome.replace("_", " ").toUpperCase(), "var(--green)"],
      ["steps", String(episode.steps), "var(--text)"],
      ["fuel used", fmt(m.fuel_used ?? 0, 1), "var(--text)"],
      ["touchdown", fmt(m.touchdown_speed ?? 0, 3), "var(--text)"],
      ["final x", fmt(m.final_x ?? 0, 3), "var(--text)"],
      ["reward", fmt(episode.cum[episode.cum.length - 1] ?? 0, 1), "var(--amber)"],
    ] as const;
  }, [episode]);

  return (
    <div>
      <SectionHead index="01" kicker="Flight deck" title="Watch a trained policy fly">
        <Note className="max-w-[380px]">
          Every flight below is a real recorded evaluation episode: Box2D physics driven by the
          trained network, 30 frames per second. Pick a policy, a world, a seed.
        </Note>
      </SectionHead>

      <div className="grid gap-5 lg:grid-cols-[1fr,330px]">
        {/* player */}
        <div className="panel corner-brackets overflow-hidden">
          <div className="relative aspect-[3/2] w-full">
            {error && (
              <div className="flex h-full flex-col items-center justify-center gap-2 px-8 text-center font-mono text-[12px] leading-relaxed text-[var(--red)]">
                {bundleOk === false
                  ? "flight data not deployed"
                  : error.status === 404
                    ? "no recording for this combination"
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
            {!episode && !error && <Spinner label="loading flight" />}
            {episode && <FlightView episode={episode} index={pb.index} playing={pb.playing} />}
          </div>
          {episode && (
            <>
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
              <div className="grid grid-cols-3 gap-px border-t border-[var(--line)] bg-[var(--line)] sm:grid-cols-6">
                {summary!.map(([k, v, c]) => (
                  <div key={k} className="bg-[var(--bg)] px-3 py-2.5">
                    <div className="mono-label !text-[8.5px]">{k}</div>
                    <div className="mono mt-0.5 text-[13px]" style={{ color: c }}>
                      {v}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        {/* control rail */}
        <div className="space-y-4">
          <div className="panel p-4">
            <div className="mono-label mb-3">Policy</div>
            <div className="space-y-2">
              {registry.policies.map((p) => (
                <button
                  key={p.id}
                  onClick={() => setSel({ ...sel, policy: p.id })}
                  className="w-full rounded-lg border px-3 py-2.5 text-left transition"
                  style={{
                    borderColor: sel.policy === p.id ? "var(--amber)" : "var(--line)",
                    background: sel.policy === p.id ? "rgba(255,180,84,0.07)" : "transparent",
                  }}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-[13px] text-[var(--text)]">{p.label}</span>
                    <span className="mono text-[10px] text-[var(--muted)]">
                      {Math.round((p.eval.standard?.on_pad_rate ?? 0) * 100)}%
                    </span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-[var(--faint)]">{p.note}</div>
                </button>
              ))}
            </div>
          </div>

          <div className="panel p-4">
            <div className="mono-label mb-3">World</div>
            <div className="grid grid-cols-2 gap-1.5">
              {registry.conditions.map((c) => (
                <button
                  key={c.id}
                  className="chip !justify-center !px-2"
                  data-active={sel.condition === c.id}
                  title={`${c.blurb} · gravity ${c.gravity}`}
                  onClick={() => setSel({ ...sel, condition: c.id })}
                >
                  {c.tag}
                </button>
              ))}
            </div>
            {condition && (
              <div className="mt-3 border-t border-[var(--line)] pt-3 text-[11.5px] leading-relaxed text-[var(--faint)]">
                {condition.blurb}. <span className="text-[var(--muted)]">gravity {condition.gravity}</span>
              </div>
            )}
          </div>

          <div className="panel p-4">
            <div className="mono-label mb-3">Seed</div>
            <div className="flex gap-2">
              <input
                value={seedInput}
                onChange={(e) => setSeedInput(e.target.value)}
                onBlur={() => {
                  const n = parseInt(seedInput, 10);
                  if (Number.isFinite(n)) setSel({ ...sel, seed: n });
                }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    const n = parseInt(seedInput, 10);
                    if (Number.isFinite(n)) setSel({ ...sel, seed: n });
                  }
                }}
                className="w-full rounded-lg border border-[var(--line-strong)] bg-white/5 px-3 py-2 font-mono text-[12px] text-[var(--text)] outline-none focus:border-[var(--amber)]"
                aria-label="Episode seed"
              />
              <button
                className="btn-ghost !px-3"
                onClick={() => setSel({ ...sel, seed: Math.floor(Math.random() * 9000) + 100 })}
                title="Random seed"
              >
                <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.3">
                  <rect x="2" y="2" width="12" height="12" rx="2.5" />
                  <circle cx="5.5" cy="5.5" r="1" fill="currentColor" stroke="none" />
                  <circle cx="10.5" cy="10.5" r="1" fill="currentColor" stroke="none" />
                  <circle cx="10.5" cy="5.5" r="1" fill="currentColor" stroke="none" />
                </svg>
              </button>
            </div>
            <div className="mt-2 flex gap-1.5">
              {[42, 7, 1234].map((s) => (
                <button
                  key={s}
                  className="chip !px-2.5 !py-1 !text-[10.5px]"
                  data-active={sel.seed === s}
                  onClick={() => setSel({ ...sel, seed: s })}
                >
                  {s}
                </button>
              ))}
            </div>
            <p className="mt-3 text-[11px] leading-relaxed text-[var(--faint)]">
              Same seed, same terrain and start state. {policy ? `${policy.label} was trained on ` : ""}
              {policy?.id === "full" ? "the full shaped reward." : "a modified reward."}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
