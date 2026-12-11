"use client";

import dynamic from "next/dynamic";
import { OrbitMark } from "./ui";

const LanderScene = dynamic(() => import("./three/LanderScene"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full items-center justify-center">
      <div className="h-28 w-28 animate-pulse rounded-full bg-[rgba(255,180,84,0.06)]" />
    </div>
  ),
});

export default function Hero({ onFly, onLapse }: { onFly: () => void; onLapse: () => void }) {
  return (
    <section className="relative overflow-hidden pt-16">
      {/* backdrop glows */}
      <div
        className="pointer-events-none absolute -left-40 top-10 h-[520px] w-[520px] rounded-full opacity-60"
        style={{ background: "radial-gradient(circle, rgba(255,150,60,0.10) 0%, rgba(255,150,60,0) 65%)" }}
      />
      <div
        className="pointer-events-none absolute -right-32 top-40 h-[560px] w-[560px] rounded-full opacity-70"
        style={{ background: "radial-gradient(circle, rgba(90,140,220,0.10) 0%, rgba(90,140,220,0) 65%)" }}
      />

      <div className="mx-auto grid max-w-[1280px] items-center gap-8 px-5 pb-16 pt-14 md:px-8 lg:min-h-[82vh] lg:grid-cols-[1.05fr,0.95fr] lg:pb-10">
        {/* copy */}
        <div className="relative z-10">
          <div className="rise flex items-center gap-3" style={{ animationDelay: "0ms" }}>
            <OrbitMark size={22} />
            <span className="mono-label !text-[var(--amber)]">Flight research · LunarLander-v3</span>
          </div>

          <h1 className="display rise mt-6 text-[52px] leading-[0.98] text-[var(--text)] sm:text-[68px] lg:text-[82px]" style={{ animationDelay: "80ms" }}>
            Teach a rocket
            <br />
            to <span className="text-[var(--amber)]">land.</span>
          </h1>

          <p className="rise mt-6 max-w-[520px] text-[16px] leading-relaxed text-[var(--muted)]" style={{ animationDelay: "160ms" }}>
            One PPO policy. One million steps of trial and error. Seven worlds — from Earth to Moon
            gravity. Watch it learn, break it with wind, and read its reward frame by frame.
          </p>

          <div className="rise mt-8 flex flex-wrap items-center gap-3" style={{ animationDelay: "240ms" }}>
            <button className="btn-primary" onClick={onFly}>
              Fly the AI
              <svg width="12" height="12" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.6">
                <path d="M2 6h8M7 3l3 3-3 3" />
              </svg>
            </button>
            <button className="btn-ghost" onClick={onLapse}>
              Watch it learn
            </button>
          </div>

          <div className="rise mt-12 grid max-w-[520px] grid-cols-2 gap-x-8 gap-y-6 border-t border-[var(--line)] pt-6 sm:grid-cols-4" style={{ animationDelay: "320ms" }}>
            {[
              ["0.99", "on-pad · standard", "var(--green)"],
              ["0.37", "on-pad · windy", "var(--red)"],
              ["21", "checkpoints", "var(--text)"],
              ["4", "reward presets", "var(--text)"],
            ].map(([v, l, c]) => (
              <div key={l}>
                <div className="display text-[26px] leading-none" style={{ color: c }}>
                  {v}
                </div>
                <div className="mono-label mt-1.5 !text-[9.5px]">{l}</div>
              </div>
            ))}
          </div>
        </div>

        {/* 3D lander */}
        <div className="relative h-[380px] sm:h-[440px] lg:h-[560px]">
          <div className="absolute inset-0">
            <LanderScene />
          </div>

          {/* floating telemetry chips */}
          <div className="pointer-events-none absolute right-2 top-10 hidden font-mono text-[10px] tracking-[0.18em] text-[var(--muted)] sm:block">
            <div className="rounded-full border border-[var(--line)] bg-[rgba(6,9,16,0.6)] px-3 py-1.5 backdrop-blur">
              PPO · 1M STEPS · CPU
            </div>
          </div>
          <div className="pointer-events-none absolute bottom-16 left-0 hidden font-mono text-[10px] tracking-[0.18em] text-[var(--muted)] sm:block">
            <div className="rounded-full border border-[var(--line)] bg-[rgba(6,9,16,0.6)] px-3 py-1.5 backdrop-blur">
              OBS 8-D · ACTIONS 4
            </div>
          </div>
          <div className="pointer-events-none absolute bottom-2 right-4 font-mono text-[10px] tracking-[0.18em] text-[var(--faint)]">
            POLICY MAPS · REWARD BREAKDOWNS · FAILURE FORENSICS
          </div>
        </div>
      </div>

      {/* ticker */}
      <div className="relative border-y border-[var(--line)] bg-[rgba(255,255,255,0.015)] py-3 overflow-hidden">
        <div className="marquee flex w-max items-center gap-10 whitespace-nowrap font-mono text-[10.5px] tracking-[0.26em] text-[var(--muted)]">
          {Array.from({ length: 2 }).map((_, k) => (
            <div key={k} className="flex items-center gap-10 pr-10">
              {[
                "REINFORCEMENT LEARNING",
                "REWARD SHAPING",
                "DOMAIN RANDOMIZATION",
                "CURRICULUM",
                "WILSON CONFIDENCE INTERVALS",
                "HONEST BASELINES",
                "APHELION · THE FARTHEST POINT",
              ].map((t) => (
                <span key={t} className="flex items-center gap-10">
                  {t}
                  <span className="text-[var(--amber)]">✦</span>
                </span>
              ))}
            </div>
          ))}
        </div>
      </div>

      <style jsx>{`
        .marquee {
          animation: marquee 38s linear infinite;
        }
        @keyframes marquee {
          from { transform: translateX(0); }
          to { transform: translateX(-50%); }
        }
      `}</style>
    </section>
  );
}
