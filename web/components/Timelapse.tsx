"use client";

import { useEffect, useState } from "react";
import type { Timelapse } from "@/lib/types";
import { outcomeColor, outcomeLabel } from "@/lib/types";
import { fmt } from "@/lib/data";
import type { FetchError } from "@/lib/data";
import { usePlayback } from "./usePlayback";
import { FlightView } from "./Player";
import { DataMissing, Note, SectionHead, Spinner } from "./ui";

export default function Timelapse({
  data,
  error,
}: {
  data: Timelapse | null;
  error: FetchError | null;
}) {
  const [idx, setIdx] = useState(0);
  const [playAll, setPlayAll] = useState(true);
  const ep = data?.episodes[idx] ?? null;
  const total = ep?.frames.length ?? 0;
  const pb = usePlayback(total, { fps: 30, autoplay: true, loop: false });

  useEffect(() => {
    setIdx(0);
  }, [data]);

  // auto-advance through checkpoints
  useEffect(() => {
    if (!playAll || !ep || !data) return;
    if (pb.index >= total - 1 && total > 0) {
      const t = setTimeout(() => setIdx((i) => (i + 1) % data.episodes.length), 900);
      return () => clearTimeout(t);
    }
  }, [pb.index, total, playAll, ep, data]);

  // restart playback when the checkpoint changes
  useEffect(() => {
    pb.restart();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [idx]);

  if (!data) {
    return (
      <div>
        <SectionHead index="03" kicker="Time-lapse" title="One million steps, one seed" />
        {error?.status === 404 ? (
          <DataMissing label="Time-lapse data" />
        ) : (
          <Spinner label="loading checkpoints" />
        )}
      </div>
    );
  }

  const firstLanding = data.episodes.findIndex((e) => e.outcome === "on_pad");
  const landedCount = data.episodes.filter((e) => e.outcome === "on_pad").length;

  return (
    <div>
      <SectionHead index="03" kicker="Time-lapse" title="One million steps, one seed">
        <Note className="max-w-[380px]">
          The same start state, flown by 21 checkpoints saved during training. Early policies
          hover and crash; the first landing appears around step 700k.
        </Note>
      </SectionHead>

      <div className="grid gap-5 lg:grid-cols-[1fr,320px]">
        <div>
          <div className="panel corner-brackets relative aspect-[3/2] overflow-hidden">
            {ep && (
              <>
                <FlightView
                  episode={{
                    terrain: ep.terrain,
                    frames: ep.frames,
                    actions: ep.actions,
                    outcome: ep.outcome,
                    seed: data.seed,
                  }}
                  index={pb.index}
                  playing={pb.playing}
                  hud={false}
                />
                {/* labels */}
                <div className="pointer-events-none absolute inset-0 z-10 font-mono">
                  <div className="absolute left-4 top-4">
                    <div className="mono-label !text-[var(--amber)]">checkpoint</div>
                    <div className="display mt-1 text-[26px] text-[var(--text)]">
                      {Math.round(ep.step / 1000)}k
                      <span className="ml-2 text-[13px] text-[var(--muted)]">steps</span>
                    </div>
                  </div>
                  <div className="absolute right-4 top-4 text-right">
                    <div
                      className="rounded border bg-black/40 px-2.5 py-1 text-[11px] font-bold tracking-[0.2em]"
                      style={{ borderColor: outcomeColor(ep.outcome), color: outcomeColor(ep.outcome) }}
                    >
                      {outcomeLabel(ep.outcome)}
                    </div>
                    <div className="mt-1 text-[10px] text-[var(--faint)]">{ep.steps} sim steps</div>
                  </div>
                  {idx === firstLanding && (
                    <div className="absolute bottom-4 left-4 rounded border border-[var(--green)] bg-black/40 px-2.5 py-1 text-[10px] tracking-[0.18em] text-[var(--green)]">
                      FIRST LANDING
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <button className="btn-ghost !py-2 !text-[10.5px]" onClick={() => setPlayAll(!playAll)}>
                {playAll ? "Pause tour" : "Play tour"}
              </button>
              <span className="mono text-[11px] text-[var(--faint)]">
                {idx + 1} / {data.episodes.length} checkpoints · {landedCount} landed
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                className="chip !px-3"
                onClick={() => setIdx((i) => Math.max(0, i - 1))}
                disabled={idx === 0}
              >
                ← prev
              </button>
              <button
                className="chip !px-3"
                onClick={() => setIdx((i) => Math.min(data.episodes.length - 1, i + 1))}
                disabled={idx >= data.episodes.length - 1}
              >
                next →
              </button>
            </div>
          </div>
        </div>

        {/* checkpoint list */}
        <div className="panel max-h-[560px] overflow-y-auto p-2">
          <div className="mono-label sticky top-0 bg-[var(--bg)] px-2 py-2">Checkpoints</div>
          {data.episodes.map((e, i) => (
            <button
              key={e.step}
              onClick={() => {
                setIdx(i);
                setPlayAll(false);
              }}
              className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left transition"
              style={{
                background: i === idx ? "rgba(255,180,84,0.08)" : "transparent",
                borderLeft: i === idx ? "2px solid var(--amber)" : "2px solid transparent",
              }}
            >
              <span className="mono text-[12px]" style={{ color: i === idx ? "var(--amber)" : "var(--text)" }}>
                {Math.round(e.step / 1000)}k
              </span>
              <span className="flex items-center gap-2">
                <span
                  className="h-1.5 w-1.5 rounded-full"
                  style={{ background: outcomeColor(e.outcome) }}
                />
                <span className="mono text-[10px] text-[var(--faint)]">{e.steps}</span>
              </span>
            </button>
          ))}
        </div>
      </div>

      <p className="mt-4 max-w-[760px] text-[12px] leading-relaxed text-[var(--faint)]">
        Episodes are recorded from the actual checkpoint files in <span className="mono">runs/full_s0/ckpt</span>,
        flown on the standard condition with seed {data.seed}. Timeouts are real: mid-training the
        policy discovers it can hover and farm the proximity bonus instead of landing. Steps per
        episode: {fmt(landedCount / data.episodes.length, 2)} landing rate across checkpoints.
      </p>
    </div>
  );
}
