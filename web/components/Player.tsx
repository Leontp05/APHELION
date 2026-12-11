"use client";

import { useEffect, useRef, useState } from "react";
import { outcomeColor, outcomeLabel } from "@/lib/types";
import { fmt } from "@/lib/data";
import { fuelAt, OBS_TO_WORLD_Y, terrainYAt } from "@/lib/flight";
import { sound } from "@/lib/audio";
import FlightScene3D, { type CameraView } from "./three/FlightScene3D";

export interface FlightViewData {
  terrain: { points: number[][]; pad: number[] };
  frames: number[][];
  actions: number[];
  outcome: string;
  seed: number;
  condition?: string;
  category?: string;
  physics?: { gravity?: number; eng?: number; wind?: number; turb?: number; level?: number };
}

export function FlightView({
  episode,
  index,
  playing = true,
  hud = true,
  className,
}: {
  episode: FlightViewData;
  index: number;
  playing?: boolean;
  hud?: boolean;
  className?: string;
}) {
  const f = episode.frames[Math.min(index, episode.frames.length - 1)] ?? episode.frames[0];
  const [x, y, vx, vy, ang, l1, l2] = f;
  const speed = Math.hypot(vx, vy);
  const fuel = fuelAt(episode, index);
  const last = index >= episode.frames.length - 1;
  const action = episode.actions[Math.min(index, episode.actions.length - 1)] ?? 0;
  const physics = episode.physics ?? {};
  const cond = (episode.condition ?? "").toUpperCase();

  // altitude above the terrain, in world units, from the verified mapping
  const wx = x * 10 + 10;
  const wy = OBS_TO_WORLD_Y(y);
  const padY = episode.terrain.pad[2] ?? 3.3333;
  const alt = wy - (episode.terrain.points.length > 1 ? terrainYAt(episode.terrain.points, wx) : padY);

  const [view, setView] = useState<CameraView>("chase");
  const idxRef = useRef(0);
  const playRef = useRef(playing);
  useEffect(() => {
    idxRef.current = index;
    playRef.current = playing;
  }, [index, playing]);

  // silence engines when not playing (paused / tab switch)
  useEffect(() => {
    if (!playing) sound.silenceEngines();
  }, [playing]);

  // outcome sound once when reaching the final frame
  const endRef = useRef(-1);
  useEffect(() => {
    const total = episode.frames.length;
    if (total > 0 && index >= total - 1 && endRef.current !== total) {
      endRef.current = total;
      if (episode.outcome === "on_pad") {
        sound.thud();
        sound.chime();
      } else if (episode.outcome === "crashed") {
        sound.crash();
      }
    }
    if (index < total - 3) endRef.current = -1;
  }, [index, episode]);

  const views: { id: CameraView; label: string }[] = [
    { id: "chase", label: "CHASE" },
    { id: "pad", label: "PAD" },
    { id: "orbit", label: "ORBIT" },
  ];

  return (
    <div className={`relative h-full w-full ${className ?? ""}`}>
      <FlightScene3D episode={episode} indexRef={idxRef} playingRef={playRef} view={view} />

      {/* vignette */}
      <div
        className="pointer-events-none absolute inset-0 z-[5]"
        style={{ background: "radial-gradient(ellipse at center, transparent 55%, rgba(0,0,0,0.38) 100%)" }}
      />

      {/* HUD */}
      {hud && (
      <div className="pointer-events-none absolute inset-0 z-10 font-mono">
        {/* telemetry, top left */}
        <div className="absolute left-4 top-4 space-y-1.5">
          <Telemetry label="ALT" value={fmt(Math.max(0, alt), 2)} />
          <Telemetry label="VEL" value={fmt(speed, 2)} />
          <Telemetry label="TILT" value={`${fmt((ang * 180) / Math.PI, 1)}°`} />
        </div>

        {/* condition, top right */}
        <div className="absolute right-4 top-4 text-right">
          <div className="text-[10px] tracking-[0.22em] text-[var(--muted)]">{cond}</div>
          <div className="mt-0.5 text-[10px] text-[var(--faint)]">
            g {fmt(physics.gravity ?? -10, 1)} · wind {fmt(physics.wind ?? 0, 0)}
          </div>
        </div>

        {/* camera view chips */}
        <div className="pointer-events-auto absolute right-4 top-14 flex gap-1">
          {views.map((v) => (
            <button
              key={v.id}
              onClick={() => {
                setView(v.id);
                sound.tick();
              }}
              className="rounded-full border px-2.5 py-1 text-[9px] tracking-[0.16em] backdrop-blur transition"
              style={{
                borderColor: view === v.id ? "var(--amber)" : "rgba(255,255,255,0.18)",
                color: view === v.id ? "var(--amber)" : "rgba(255,255,255,0.55)",
                background: view === v.id ? "rgba(255,180,84,0.1)" : "rgba(0,0,0,0.35)",
              }}
            >
              {v.label}
            </button>
          ))}
        </div>

        {/* fuel, bottom left */}
        <div className="absolute bottom-4 left-4 w-36">
          <div className="flex items-baseline justify-between text-[10px] tracking-[0.18em] text-[var(--muted)]">
            <span>FUEL</span>
            <span className="text-[var(--text)]">{fmt(fuel, 1)}</span>
          </div>
          <div className="mt-1 h-1 overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full rounded-full bg-[var(--amber)] transition-[width] duration-100"
              style={{ width: `${Math.min(100, (fuel / 45) * 100)}%` }}
            />
          </div>
        </div>

        {/* legs + action, bottom right */}
        <div className="absolute bottom-4 right-4 flex items-center gap-3 text-[10px] tracking-[0.16em]">
          <span className="flex items-center gap-1.5 text-[var(--muted)]">
            <Dot on={l1 > 0.5} /> L
          </span>
          <span className="flex items-center gap-1.5 text-[var(--muted)]">
            <Dot on={l2 > 0.5} /> R
          </span>
          <span className="rounded border border-white/10 bg-black/30 px-1.5 py-0.5 text-[var(--amber)]">
            {["IDLE", "LEFT", "MAIN", "RIGHT"][action] ?? "—"}
          </span>
        </div>

        {/* step counter, top center */}
        <div className="absolute left-1/2 top-4 -translate-x-1/2 text-[10px] tracking-[0.2em] text-[var(--faint)]">
          T+{String(index + 1).padStart(3, "0")} / {episode.frames.length}
        </div>

        {/* outcome stamp */}
        {last && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div
              className="rise border bg-black/55 px-5 py-2 text-center backdrop-blur-sm"
              style={{ borderColor: outcomeColor(episode.outcome), color: outcomeColor(episode.outcome) }}
            >
              <div className="text-[15px] font-bold tracking-[0.35em]">{outcomeLabel(episode.outcome)}</div>
              <div className="mt-0.5 text-[9px] tracking-[0.22em] text-[var(--muted)]">
                {episode.category === "success" ? "on the pad" : episode.category}
              </div>
            </div>
          </div>
        )}
      </div>
      )}
    </div>
  );
}

function Telemetry({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline gap-2">
      <span className="w-8 text-[9px] tracking-[0.2em] text-[var(--faint)]">{label}</span>
      <span className="text-[13px] text-[var(--text)]">{value}</span>
    </div>
  );
}

function Dot({ on }: { on: boolean }) {
  return (
    <span
      className="inline-block h-1.5 w-1.5 rounded-full"
      style={{
        background: on ? "var(--green)" : "rgba(255,255,255,0.18)",
        boxShadow: on ? "0 0 8px rgba(61,220,151,0.8)" : "none",
      }}
    />
  );
}

export function Transport({
  index,
  total,
  playing,
  onToggle,
  onSeek,
  onRestart,
  speed,
  onSpeed,
}: {
  index: number;
  total: number;
  playing: boolean;
  onToggle: () => void;
  onSeek: (i: number) => void;
  onRestart: () => void;
  speed: number;
  onSpeed: (s: number) => void;
}) {
  return (
    <div className="flex flex-wrap items-center gap-3 px-4 py-3">
      <button
        onClick={() => {
          onToggle();
          sound.tick();
        }}
        className="flex h-9 w-9 items-center justify-center rounded-full border border-[var(--line-strong)] bg-white/5 text-[var(--text)] transition hover:border-[var(--amber)] hover:text-[var(--amber)]"
        aria-label={playing ? "Pause" : "Play"}
      >
        {playing ? (
          <svg width="11" height="11" viewBox="0 0 12 12" fill="currentColor">
            <rect x="1.5" y="1" width="3" height="10" rx="0.8" />
            <rect x="7.5" y="1" width="3" height="10" rx="0.8" />
          </svg>
        ) : (
          <svg width="11" height="11" viewBox="0 0 12 12" fill="currentColor">
            <path d="M2.5 1.2v9.6l8-4.8-8-4.8Z" />
          </svg>
        )}
      </button>
      <button
        onClick={() => {
          onRestart();
          sound.scrub();
        }}
        className="flex h-9 w-9 items-center justify-center rounded-full border border-[var(--line)] bg-white/5 text-[var(--muted)] transition hover:border-[var(--line-strong)] hover:text-[var(--text)]"
        aria-label="Restart"
      >
        <svg width="12" height="12" viewBox="0 0 14 14" fill="none" stroke="currentColor" strokeWidth="1.4">
          <path d="M2.5 7a4.5 4.5 0 1 1 1.3 3.2" />
          <path d="M2.2 6.2 2.5 9l2.6-.6" fill="none" />
        </svg>
      </button>
      <input
        type="range"
        min={0}
        max={Math.max(0, total - 1)}
        value={index}
        onChange={(e) => onSeek(Number(e.target.value))}
        onInput={() => sound.scrub()}
        className="min-w-[120px] flex-1"
        aria-label="Scrub through the episode"
      />
      <span className="mono text-[11px] text-[var(--muted)]">
        {String(index + 1).padStart(3, "0")}
        <span className="text-[var(--faint)]">/{total}</span>
      </span>
      <div className="flex overflow-hidden rounded-full border border-[var(--line)]">
        {[1, 2, 4].map((s) => (
          <button
            key={s}
            onClick={() => {
              onSpeed(s);
              sound.tick();
            }}
            data-active={speed === s}
            className="px-2.5 py-1.5 font-mono text-[10px] tracking-wider text-[var(--muted)] transition data-[active=true]:bg-[var(--amber)] data-[active=true]:font-bold data-[active=true]:text-[#140b02]"
          >
            {s}x
          </button>
        ))}
      </div>
    </div>
  );
}
