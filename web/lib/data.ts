"use client";

import { useEffect, useState } from "react";
import type { Episode, GalleryItem, Maps, Registry, Timelapse } from "./types";

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  return res.json() as Promise<T>;
}

export function useRegistry(): Registry | null {
  const [reg, setReg] = useState<Registry | null>(null);
  useEffect(() => {
    getJson<Registry>("/data/registry.json").then(setReg).catch(console.error);
  }, []);
  return reg;
}

const episodeCache = new Map<string, Promise<Episode>>();

export function useEpisode(policy: string, condition: string, seed: number): {
  episode: Episode | null;
  error: string | null;
} {
  const [episode, setEpisode] = useState<Episode | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = `${policy}__${condition}__${seed}`;

  useEffect(() => {
    let alive = true;
    setEpisode(null);
    setError(null);
    let p = episodeCache.get(key);
    if (!p) {
      p = getJson<Episode>(`/data/episodes/${key}.json`);
      episodeCache.set(key, p);
    }
    p.then((e) => alive && setEpisode(e)).catch((e) => alive && setError(String(e)));
    return () => {
      alive = false;
    };
  }, [key]);

  return { episode, error };
}

export function useTimelapse(): Timelapse | null {
  const [data, setData] = useState<Timelapse | null>(null);
  useEffect(() => {
    getJson<Timelapse>("/data/timelapse.json").then(setData).catch(console.error);
  }, []);
  return data;
}

export function useMaps(): Maps | null {
  const [data, setData] = useState<Maps | null>(null);
  useEffect(() => {
    getJson<Maps>("/data/maps.json").then(setData).catch(console.error);
  }, []);
  return data;
}

export function useGallery(): GalleryItem[] | null {
  const [data, setData] = useState<GalleryItem[] | null>(null);
  useEffect(() => {
    getJson<GalleryItem[]>("/data/gallery.json").then(setData).catch(console.error);
  }, []);
  return data;
}

/** World constants of the LunarLander viewport (20 x 13.33 world units). */
export const WORLD_W = 20;
export const WORLD_H = 13.3333;

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const fmt = (v: number, d = 2) =>
  (Number.isFinite(v) ? v : 0).toFixed(d);

export const pct = (v: number, d = 0) => `${(v * 100).toFixed(d)}%`;
