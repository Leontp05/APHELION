"use client";

import { useEffect, useRef } from "react";
import { drawFlight } from "@/lib/flight";

interface Props {
  episode: {
    terrain: { points: number[][]; pad: number[] };
    frames: number[][];
    actions: number[];
    outcome: string;
    seed: number;
  };
  index: number;
  className?: string;
  trail?: boolean;
  ghost?: boolean;
}

export default function FlightCanvas({ episode, index, className, trail, ghost }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);

    const render = () => {
      const w = wrap.clientWidth;
      const h = wrap.clientHeight;
      if (!w || !h) return;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawFlight(ctx, w, h, episode, index, { trail, ghost });
    };

    render();
    const ro = new ResizeObserver(render);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [episode, index, trail, ghost]);

  return (
    <div ref={wrapRef} className={`relative h-full w-full overflow-hidden ${className ?? ""}`}>
      <canvas ref={ref} className="block h-full w-full" />
    </div>
  );
}
