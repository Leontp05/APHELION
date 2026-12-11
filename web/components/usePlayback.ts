"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export interface Playback {
  index: number;
  playing: boolean;
  setIndex: (i: number) => void;
  setPlaying: (p: boolean) => void;
  toggle: () => void;
  restart: () => void;
  speed: number;
  setSpeed: (s: number) => void;
}

/** Frame-accurate playback clock for a recorded episode. */
export function usePlayback(total: number, opts: { fps?: number; autoplay?: boolean; loop?: boolean } = {}): Playback {
  const { fps = 30, autoplay = true, loop = true } = opts;
  const [index, setIndexState] = useState(0);
  const [playing, setPlaying] = useState(autoplay);
  const [speed, setSpeed] = useState(1);
  const indexRef = useRef(0);
  const playingRef = useRef(autoplay);
  const holdRef = useRef(0);

  useEffect(() => {
    playingRef.current = playing;
  }, [playing]);

  const setIndex = useCallback(
    (i: number) => {
      const clamped = Math.max(0, Math.min(total - 1, i));
      indexRef.current = clamped;
      setIndexState(clamped);
    },
    [total],
  );

  useEffect(() => {
    setIndex(0);
    holdRef.current = 0;
  }, [total, setIndex]);

  useEffect(() => {
    if (total <= 1) return;
    let raf = 0;
    let last = performance.now();
    let acc = 0;
    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (playingRef.current) {
        if (holdRef.current > 0) {
          holdRef.current -= dt;
          if (holdRef.current <= 0 && loop) {
            indexRef.current = 0;
            setIndexState(0);
          }
        } else {
          acc += dt * fps * speed;
          const advance = Math.floor(acc);
          if (advance > 0) {
            acc -= advance;
            const next = indexRef.current + advance;
            if (next >= total - 1) {
              indexRef.current = total - 1;
              setIndexState(total - 1);
              if (loop) holdRef.current = 1.1;
              else setPlaying(false);
            } else {
              indexRef.current = next;
              setIndexState(next);
            }
          }
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [total, fps, speed, loop]);

  const toggle = useCallback(() => setPlaying((p) => !p), []);
  const restart = useCallback(() => {
    indexRef.current = 0;
    setIndexState(0);
    holdRef.current = 0;
    setPlaying(true);
  }, []);

  return { index, playing, setIndex, setPlaying, toggle, restart, speed, setSpeed };
}
