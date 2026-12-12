"use client";

import { useEffect, useRef } from "react";
import type { Maps } from "@/lib/types";
import type { FetchError } from "@/lib/data";
import { DataMissing, SectionHead, Spinner, Note } from "./ui";

const CARDS: {
  key: keyof Maps;
  title: string;
  blurb: string;
  xlabel: string;
  ylabel: string;
  mode: "prob" | "diverge";
  legend: [string, string];
}[] = [
  {
    key: "burn",
    title: "Burn timing",
    blurb: "When does the policy fire the main engine? Height against vertical speed, over the pad, upright.",
    xlabel: "vertical velocity →",
    ylabel: "height ↑",
    mode: "prob",
    legend: ["never fires", "always fires"],
  },
  {
    key: "steer",
    title: "Steering",
    blurb: "Tilt against angular velocity. Amber means fire the left engine, cyan the right one.",
    xlabel: "angular velocity →",
    ylabel: "tilt ↑",
    mode: "diverge",
    legend: ["fire right", "fire left"],
  },
  {
    key: "horizontal",
    title: "Drift control",
    blurb: "Horizontal position against horizontal velocity while descending at a fixed rate.",
    xlabel: "horizontal velocity →",
    ylabel: "position ↑",
    mode: "diverge",
    legend: ["fire right", "fire left"],
  },
];

function Heatmap({
  map,
  mode,
}: {
  map: { probs: number[][]; ax1: number[]; ax2: number[] };
  mode: "prob" | "diverge";
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const n = map.ax1.length;

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const cw = w / n;
    const ch = h / n;
    for (let r = 0; r < n; r++) {
      const y = (n - 1 - r) * ch; // ax1 increases upward
      for (let c = 0; c < n; c++) {
        const p = map.probs[r * n + c];
        let color: string;
        if (mode === "prob") {
          const v = Math.max(0, Math.min(1, p[2]));
          const rr = Math.round(10 + v * 255);
          const gg = Math.round(14 + v * 165);
          const bb = Math.round(26 + v * 60);
          color = `rgb(${rr},${gg},${bb})`;
        } else {
          const v = Math.max(-1, Math.min(1, p[1] - p[3]));
          if (v >= 0) {
            color = `rgba(255,180,84,${(v * 0.92).toFixed(3)})`;
          } else {
            color = `rgba(111,211,255,${(-v * 0.85).toFixed(3)})`;
          }
        }
        ctx.fillStyle = color;
        ctx.fillRect(c * cw, y, cw + 0.6, ch + 0.6);
      }
    }
  }, [map, mode, n]);

  return <canvas ref={ref} className="h-full w-full" style={{ imageRendering: "auto" }} />;
}

function MiniLegend({ mode, legend }: { mode: "prob" | "diverge"; legend: [string, string] }) {
  return (
    <div className="mt-2 flex items-center justify-between font-mono text-[9.5px] tracking-[0.12em] text-[var(--faint)]">
      <span>{legend[0]}</span>
      <span
        className="h-1.5 w-24 rounded-full"
        style={{
          background:
            mode === "prob"
              ? "linear-gradient(90deg, rgb(10,14,26), rgb(255,180,84))"
              : "linear-gradient(90deg, rgba(111,211,255,0.85), rgb(8,11,19), rgba(255,180,84,0.92))",
        }}
      />
      <span>{legend[1]}</span>
    </div>
  );
}

export default function PolicyMap({
  maps,
  error,
}: {
  maps: Maps | null;
  error: FetchError | null;
}) {
  if (!maps) {
    return (
      <div>
        <SectionHead index="05" kicker="Policy map" title="What the network wants to do" />
        {error?.status === 404 ? (
          <DataMissing label="Policy-map data" />
        ) : (
          <Spinner label="computing maps" />
        )}
      </div>
    );
  }

  return (
    <div>
      <SectionHead index="05" kicker="Policy map" title="What the network wants to do">
        <Note className="max-w-[400px]">
          Action probabilities straight from the trained network, swept over a grid of synthetic
          observations. This is the policy&apos;s reflexes, not a flight.
        </Note>
      </SectionHead>

      <div className="grid gap-5 lg:grid-cols-3">
        {CARDS.map((c) => {
          const m = maps[c.key];
          return (
            <div key={c.key} className="panel p-4">
              <div className="mono-label !text-[var(--amber)]">{c.title}</div>
              <p className="mt-1.5 min-h-[54px] text-[12px] leading-relaxed text-[var(--muted)]">{c.blurb}</p>
              <div className="relative mt-3 aspect-[4/3] overflow-hidden rounded-lg border border-[var(--line)]">
                <Heatmap map={m} mode={c.mode} />
                {/* axis labels */}
                <div className="pointer-events-none absolute inset-x-0 bottom-0 flex justify-between px-1.5 pb-1 font-mono text-[9px] text-white/45">
                  <span>{m.ax2[0].toFixed(1)}</span>
                  <span className="text-white/70">{c.xlabel}</span>
                  <span>{m.ax2[m.ax2.length - 1].toFixed(1)}</span>
                </div>
                <div className="pointer-events-none absolute left-1 top-1 font-mono text-[9px] text-white/45">
                  {m.ax1[m.ax1.length - 1].toFixed(1)}
                </div>
                <div className="pointer-events-none absolute bottom-4 left-1 font-mono text-[9px] text-white/45">
                  {m.ax1[0].toFixed(1)}
                </div>
              </div>
              <MiniLegend mode={c.mode} legend={c.legend} />
            </div>
          );
        })}
      </div>

      <p className="mt-4 max-w-[760px] text-[12px] leading-relaxed text-[var(--faint)]">
        The maps come from <span className="mono">policy.get_distribution(...).probs</span> on 33 × 33
        observation grids: the first fixes everything except height and vertical speed, the second
        sweeps tilt and angular velocity, the third horizontal position and speed. Read them as
        reflexes of a network trained on one reward, in one simulator.
      </p>
    </div>
  );
}
