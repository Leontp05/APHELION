"use client";

import { useEffect, useState } from "react";
import { OrbitMark } from "./ui";
import { sound } from "@/lib/audio";

export type Tab = "fly" | "lab" | "lapse" | "compare" | "map" | "gallery";

export const TABS: { id: Tab; label: string }[] = [
  { id: "fly", label: "Flight deck" },
  { id: "lab", label: "Reward lab" },
  { id: "lapse", label: "Time-lapse" },
  { id: "compare", label: "Compare" },
  { id: "map", label: "Policy map" },
  { id: "gallery", label: "Gallery" },
];

export default function TopNav({
  tab,
  onTab,
  onFly,
  dataReady,
}: {
  tab: Tab;
  onTab: (t: Tab) => void;
  onFly: () => void;
  /** Bundle probe: null = checking, false = web/public/data missing on this deployment. */
  dataReady?: boolean | null;
}) {
  const [muted, setMuted] = useState(false);

  useEffect(() => {
    sound.attachUnlock();
    setMuted(sound.muted);
  }, []);

  return (
    <header className="fixed inset-x-0 top-0 z-50 border-b border-[var(--line)] bg-[rgba(5,7,13,0.72)] backdrop-blur-xl">
      <div className="mx-auto flex h-16 max-w-[1280px] items-center gap-6 px-5 md:px-8">
        <button onClick={onFly} className="flex items-center gap-2.5">
          <OrbitMark size={26} />
          <span className="display text-[17px] tracking-[0.18em] text-[var(--text)]">APHELION</span>
        </button>

        <nav className="scrollbar-none mx-auto hidden items-center gap-7 overflow-x-auto md:flex">
          {TABS.map((t) => (
            <button
              key={t.id}
              className="tab-btn"
              data-active={tab === t.id}
              onClick={() => {
                sound.beep(t.id === "gallery" ? 660 : 880, 0.05, 0.07);
                onTab(t.id);
              }}
            >
              {t.label}
            </button>
          ))}
        </nav>

        <div className="ml-auto flex items-center gap-3 md:ml-0">
          <button
            onClick={() => {
              sound.unlock();
              setMuted(sound.toggleMute());
            }}
            className="flex items-center gap-2 rounded-full border px-3 py-1.5 font-mono text-[10px] tracking-[0.2em] text-[var(--muted)] transition hover:border-[var(--amber)] hover:text-[var(--amber)]"
            title="Toggle sound"
          >
            {muted ? (
              <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4">
                <path d="M2 6v4h3l4 3V3L5 6H2Z" fill="currentColor" stroke="none" />
                <path d="M11.5 6l3 4M14.5 6l-3 4" />
              </svg>
            ) : (
              <svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.4">
                <path d="M2 6v4h3l4 3V3L5 6H2Z" fill="currentColor" stroke="none" />
                <path d="M11.5 5.5a3.5 3.5 0 0 1 0 5M13.5 3.5a6 6 0 0 1 0 9" />
              </svg>
            )}
            <span className="hidden sm:inline">{muted ? "MUTED" : "SOUND"}</span>
          </button>
          <span
            className="hidden items-center gap-2 rounded-full border px-3 py-1.5 font-mono text-[10px] tracking-[0.2em] text-[var(--muted)] sm:flex"
            style={{ borderColor: dataReady === false ? "rgba(255,92,114,0.4)" : "var(--line)" }}
            title={
              dataReady === false
                ? "web/public/data bundle is not deployed — see README: Deploy on Vercel, step 1"
                : "Recorded-flight data available"
            }
          >
            <span
              className="pulse-soft h-1.5 w-1.5 rounded-full"
              style={{ background: dataReady === false ? "var(--red)" : "var(--green)" }}
            />
            {dataReady === false ? "DATA MISSING" : "SIM READY"}
          </span>
          <a
            href="https://github.com/Leontp05/APHELION"
            target="_blank"
            rel="noreferrer"
            className="hidden items-center gap-2 rounded-full border border-[var(--line-strong)] px-4 py-1.5 font-mono text-[10px] tracking-[0.18em] text-[var(--text)] transition hover:border-[var(--amber)] hover:text-[var(--amber)] lg:flex"
          >
            <svg width="13" height="13" viewBox="0 0 16 16" fill="currentColor" aria-hidden>
              <path d="M8 .2a8 8 0 0 0-2.53 15.59c.4.07.55-.17.55-.38l-.01-1.49c-2.23.48-2.7-1.07-2.7-1.07-.36-.92-.89-1.17-.89-1.17-.72-.5.06-.49.06-.49.8.06 1.23.83 1.23.83.71 1.21 1.87.86 2.33.66.07-.52.28-.86.5-1.06-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.6 7.6 0 0 1 4 0c1.53-1.03 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.28.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48l-.01 2.19c0 .21.15.46.55.38A8 8 0 0 0 8 .2Z" />
            </svg>
            GITHUB
          </a>
        </div>
      </div>

      {/* mobile tabs */}
      <nav className="scrollbar-none flex items-center gap-5 overflow-x-auto border-t border-[var(--line)] px-5 py-2 md:hidden">
        {TABS.map((t) => (
          <button key={t.id} className="tab-btn" data-active={tab === t.id} onClick={() => onTab(t.id)}>
            {t.label}
          </button>
        ))}
      </nav>
    </header>
  );
}
