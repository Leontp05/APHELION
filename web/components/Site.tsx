"use client";

import { useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import TopNav, { type Tab } from "./TopNav";
import Hero from "./Hero";
import FlightDeck from "./FlightDeck";
import RewardLab from "./RewardLab";
import Timelapse from "./Timelapse";
import Compare from "./Compare";
import PolicyMap from "./PolicyMap";
import Gallery from "./Gallery";
import { OrbitMark, Spinner } from "./ui";
import { useBundleAvailable, useEpisode, useMaps, useRegistry, useTimelapse } from "@/lib/data";

export default function Site() {
  const [tab, setTab] = useState<Tab>("fly");
  const { data: registry, error: registryError } = useRegistry();
  const { data: timelapse, error: timelapseError } = useTimelapse();
  const { data: maps, error: mapsError } = useMaps();
  const bundleOk = useBundleAvailable();
  const [sel, setSel] = useState({ policy: "full", condition: "standard", seed: 42 });
  const lab = useEpisode(sel.policy, sel.condition, sel.seed);
  const consoleRef = useRef<HTMLDivElement>(null);

  const go = (t: Tab) => {
    setTab(t);
    setTimeout(() => consoleRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 60);
  };

  return (
    <>
      <TopNav tab={tab} onTab={go} onFly={() => go("fly")} dataReady={bundleOk} />
      <main>
        <Hero onFly={() => go("fly")} onLapse={() => go("lapse")} />

        <div ref={consoleRef} className="scroll-mt-24">
          <div className="mx-auto max-w-[1280px] px-5 py-14 md:px-8 md:py-16">
            {!registry && !registryError && <Spinner label="loading registry" />}
            {registryError && (
              <div className="panel p-10 text-center font-mono text-[12px] leading-relaxed text-[var(--red)]">
                registry.json failed to load ({registryError.message}) — this deployment is
                misconfigured. It is committed at web/public/data/registry.json; check the build.
              </div>
            )}
            {registry && (
              <AnimatePresence mode="wait">
                <motion.div
                  key={tab}
                  initial={{ opacity: 0, y: 14 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  transition={{ duration: 0.32, ease: [0.22, 1, 0.36, 1] }}
                >
                  {tab === "fly" && (
                    <FlightDeck registry={registry} sel={sel} setSel={setSel} bundleOk={bundleOk} />
                  )}
                  {tab === "lab" && (
                    <RewardLab
                      episode={lab.episode}
                      loading={!lab.episode && !lab.error}
                      error={lab.error}
                      bundleOk={bundleOk}
                    />
                  )}
                  {tab === "lapse" && <Timelapse data={timelapse} error={timelapseError} />}
                  {tab === "compare" && <Compare registry={registry} />}
                  {tab === "map" && <PolicyMap maps={maps} error={mapsError} />}
                  {tab === "gallery" && <Gallery />}
                </motion.div>
              </AnimatePresence>
            )}
          </div>
        </div>
      </main>

      <footer className="border-t border-[var(--line)]">
        <div className="mx-auto grid max-w-[1280px] gap-8 px-5 py-12 md:grid-cols-[1.2fr,1fr] md:px-8">
          <div>
            <div className="flex items-center gap-2.5">
              <OrbitMark size={22} />
              <span className="display text-[15px] tracking-[0.18em]">APHELION</span>
            </div>
            <p className="mt-3 max-w-[440px] text-[12px] leading-relaxed text-[var(--faint)]">
              Named for the point where a spacecraft is farthest from the sun. This project is about
              closing that gap — deliberately, with a rocket engine. Built on Gymnasium&apos;s
              LunarLander-v3, stable-baselines3 PPO, and one very patient CPU.
            </p>
          </div>
          <div className="text-[11.5px] leading-relaxed text-[var(--faint)]">
            <p>
              <span className="text-[var(--muted)]">Data honesty:</span> every flight, checkpoint and
              number here comes from the trained policies in the repository — no mock data. Single
              training seed, 100 held-out evaluation episodes per condition. Anecdotes, not claims.
            </p>
            <p className="mt-2">
              <a
                href="https://github.com/Leontp05/APHELION"
                target="_blank"
                rel="noreferrer"
                className="text-[var(--muted)] underline decoration-white/20 underline-offset-4 transition hover:text-[var(--amber)]"
              >
                Source and training logs on GitHub →
              </a>
            </p>
          </div>
        </div>
      </footer>
    </>
  );
}
