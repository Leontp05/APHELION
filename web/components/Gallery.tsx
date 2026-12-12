"use client";

import { useEffect, useRef, useState } from "react";
import type { GalleryItem } from "@/lib/types";
import { outcomeColor, outcomeLabel } from "@/lib/types";
import { useGallery } from "@/lib/data";
import { usePlayback } from "./usePlayback";
import FlightCanvas from "./FlightCanvas";
import { FlightView, Transport } from "./Player";
import { DataMissing, SectionHead, Spinner, Note } from "./ui";

const CAT_COLORS: Record<string, string> = {
  "too fast": "#ff5c72",
  "tipped over": "#ffb454",
  "timed out": "#6fd3ff",
  "landed off pad": "#ffd479",
  "out of bounds": "#c9a6ff",
  oscillating: "#ff8f5e",
  "other crash": "#8b95a7",
  success: "#3ddc97",
};

function MiniFlight({ item }: { item: GalleryItem }) {
  const wrap = useRef<HTMLDivElement>(null);
  const total = item.frames.length;
  const pb = usePlayback(total, { fps: 30, autoplay: false, loop: true });

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const io = new IntersectionObserver(
      ([e]) => pb.setPlaying(e.isIntersecting),
      { threshold: 0.15 },
    );
    io.observe(el);
    return () => io.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [total]);

  return (
    <div ref={wrap} className="relative aspect-[3/2] w-full overflow-hidden">
      <FlightCanvas
        episode={{
          terrain: item.terrain,
          frames: item.frames,
          actions: item.actions,
          outcome: item.outcome,
          seed: item.seed,
        }}
        index={pb.index}
        ghost
      />
      <div
        className="absolute right-2 top-2 rounded border bg-black/50 px-1.5 py-0.5 font-mono text-[8.5px] tracking-[0.16em] backdrop-blur"
        style={{ borderColor: CAT_COLORS[item.category] ?? "var(--muted)", color: CAT_COLORS[item.category] ?? "var(--muted)" }}
      >
        {outcomeLabel(item.outcome)}
      </div>
    </div>
  );
}

export default function Gallery() {
  const { data: items, error } = useGallery();
  const [filter, setFilter] = useState<string>("all");
  const [open, setOpen] = useState<GalleryItem | null>(null);

  if (!items) {
    return (
      <div>
        <SectionHead index="06" kicker="Failure gallery" title="When it goes wrong" />
        {error?.status === 404 ? (
          <DataMissing label="Gallery data" />
        ) : (
          <Spinner label="mining failures" />
        )}
      </div>
    );
  }

  const cats = Array.from(new Set(items.map((i) => i.category)));
  const shown = filter === "all" ? items : items.filter((i) => i.category === filter);

  return (
    <div>
      <SectionHead index="06" kicker="Failure gallery" title="When it goes wrong">
        <Note className="max-w-[400px]">
          Real failures, re-recorded from the evaluation seeds that produced them. Click a clip to
          scrub it frame by frame.
        </Note>
      </SectionHead>

      <div className="mb-5 flex flex-wrap gap-2">
        <button className="chip" data-active={filter === "all"} onClick={() => setFilter("all")}>
          all · {items.length}
        </button>
        {cats.map((c) => (
          <button key={c} className="chip" data-active={filter === c} onClick={() => setFilter(c)}>
            <span className="h-1.5 w-1.5 rounded-full" style={{ background: CAT_COLORS[c] ?? "var(--muted)" }} />
            {c} · {items.filter((i) => i.category === c).length}
          </button>
        ))}
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {shown.map((it, k) => (
          <button
            key={`${it.policy}-${it.condition}-${it.seed}-${k}`}
            onClick={() => setOpen(it)}
            className="panel group overflow-hidden text-left transition hover:border-[var(--line-strong)]"
          >
            <MiniFlight item={it} />
            <div className="border-t border-[var(--line)] px-3.5 py-3">
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] tracking-[0.14em]" style={{ color: CAT_COLORS[it.category] }}>
                  {it.category}
                </span>
                <span className="mono text-[10px] text-[var(--faint)]">{it.steps} steps</span>
              </div>
              <div className="mt-1 text-[12px] text-[var(--muted)]">
                {it.policy} · {it.condition} · seed {it.seed}
              </div>
            </div>
          </button>
        ))}
      </div>

      {open && <GalleryModal item={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

function GalleryModal({ item, onClose }: { item: GalleryItem; onClose: () => void }) {
  const total = item.frames.length;
  const pb = usePlayback(total, { fps: 30, autoplay: true, loop: true });

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-[60] flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div className="panel-strong w-full max-w-[860px] overflow-hidden" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between border-b border-[var(--line)] px-4 py-3">
          <div className="flex items-center gap-3">
            <span
              className="rounded border px-2 py-0.5 font-mono text-[10px] tracking-[0.16em]"
              style={{ borderColor: CAT_COLORS[item.category], color: CAT_COLORS[item.category] }}
            >
              {item.category}
            </span>
            <span className="mono text-[11px] text-[var(--muted)]">
              {item.policy} · {item.condition} · seed {it... wait, item.seed}  // NO — careful: this is item.seed
            </span>
          </div>
          <button
            onClick={onClose}
            className="flex h-8 w-8 items-center justify-center rounded-full border border-[var(--line)] text-[var(--muted)] transition hover:border-[var(--amber)] hover:text-[var(--amber)]"
            aria-label="Close"
          >
            <svg width="12" height="12" viewBox="0 0 12 12" stroke="currentColor" strokeWidth="1.4">
              <path d="M2 2l8 8M10 2l-8 8" />
            </svg>
          </button>
        </div>
        <div className="relative aspect-[3/2] w-full">
          <FlightView
            episode={{
              terrain: item.terrain,
              frames: item.frames,
              actions: item.actions,
              outcome: item.outcome,
              seed: item.seed,
              condition: item.condition,
              category: item.category,
            }}
            index={pb.index}
            playing={pb.playing}
          />
        </div>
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
    </div>
  );
}
