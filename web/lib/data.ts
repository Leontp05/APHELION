"use client";

import { useEffect, useState } from "react";
import type { Episode, GalleryItem, Maps, Registry, Timelapse } from "./types";

/** A static-data fetch failed; `status` is the HTTP code (0 = network error). */
export class FetchError extends Error {
  constructor(
    public url: string,
    public status: number,
  ) {
    super(`${url}: ${status}`);
    this.name = "FetchError";
  }
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new FetchError(url, res.status);
  return res.json() as Promise<T>;
}

function useJson<T>(url: string): { data: T | null; error: FetchError | null } {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<FetchError | null>(null);
  useEffect(() => {
    let alive = true;
    getJson<T>(url)
      .then((d) => {
        if (alive) setData(d);
      })
      .catch((e) => {
        if (alive) setError(e instanceof FetchError ? e : new FetchError(url, 0));
      });
    return () => {
      alive = false;
    };
  }, [url]);
  return { data, error };
}

export const useRegistry = () => useJson<Registry>("/data/registry.json");
export const useTimelapse = () => useJson<Timelapse>("/data/timelapse.json");
export const useMaps = () => useJson<Maps>("/data/maps.json");
export const useGallery = () => useJson<GalleryItem[]>("/data/gallery.json");

/**
 * Cheap probe for the committed data bundle: HEAD a file that always ships with
 * it (maps.json). An episode 404 alone is ambiguous — an unrecorded seed 404s
 * too — so the flight deck uses this probe to tell the two apart.
 * Returns `null` while checking.
 */
export function useBundleAvailable(): boolean | null {
  const [ok, setOk] = useState<boolean | null>(null);
  useEffect(() => {
    let alive = true;
    fetch("/data/maps.json", { method: "HEAD" })
      .then((res) => {
        if (alive) setOk(res.ok);
      })
      .catch(() => {
        if (alive) setOk(false);
      });
    return () => {
      alive = false;
    };
  }, []);
  return ok;
}

const episodeCache = new Map<string, Promise<Episode>>();

export function useEpisode(policy: string, condition: string, seed: number): {
  episode: Episode | null;
  error: FetchError | null;
} {
  const [episode, setEpisode] = useState<Episode | null>(null);
  const [error, setError] = useState<FetchError | null>(null);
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
    p.then((e) => alive && setEpisode(e)).catch((e) =>
      alive && setError(e instanceof FetchError ? e : new FetchError(`/data/episodes/${key}.json`, 0)),
    );
    return () => {
      alive = false;
    };
  }, [key]);

  return { episode, error };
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
