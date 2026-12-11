# APHELION — mission control

A dark "mission control" front end for the APHELION rocket-landing RL project. It replays
**real recorded episodes** (Box2D + trained PPO policies) in a 3D WebGL flight deck, plus a
reward lab, a training time-lapse, policy heatmaps, a policy comparison table and a failure
gallery. See the repo root README for background, training and the numbers.

## Run

```bash
npm install
npm run dev        # http://localhost:3000
```

The app reads `public/data/` (registry, episodes, timelapse, maps, gallery). That bundle is
**generated, not committed**: from the repo root, run

```bash
python scripts/record_episodes.py     # needs trained runs/ → writes web/public/data/
```

## Stack

Next.js 16 (App Router) · React 19 · TypeScript · Tailwind CSS v4 · three.js via
@react-three/fiber + drei · framer-motion. All sound is synthesized in WebAudio at
runtime (filtered-noise engine rumble, RCS hiss, UI ticks, ambient drone) — no audio assets,
unlocked on the first user gesture, mute state persisted.
