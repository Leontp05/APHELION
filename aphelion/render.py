"""GIF recording for checkpoints, the time-lapse and later failure mining."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def record_episode(agent, cfg, conditions: dict, seed: int, n_stack: int = 1,
                   levels=None, deterministic: bool = True):
    """Roll one episode in an rgb_array env; returns (frames, terms_list, metrics|None)."""
    from aphelion.config import LEVELS
    from aphelion.envs import build_env

    env = build_env(cfg, fixed=conditions, render_mode="rgb_array", n_stack=n_stack,
                    levels=levels or LEVELS)
    frames, terms, metrics = [], [], None
    obs, info = env.reset(seed=seed)
    agent.reset()
    frames.append(env.render())
    for _ in range(1000):
        a = agent.act(obs, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(int(a))
        frames.append(env.render())
        if "terms" in info:
            terms.append(dict(info["terms"]))
        if term or trunc:
            metrics = dict(info.get("episode_metrics", {}))
            break
    env.close()
    return frames, terms, metrics


def save_gif(frames, path, fps: int = 25, scale: float = 0.5) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    imgs = []
    for f in frames:
        img = Image.fromarray(f)
        if scale != 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)))
        imgs.append(img)
    # keep the file small: drop every other frame if needed
    while len(imgs) > 2 and len(imgs) * imgs[0].width * imgs[0].height > 1_500_000:
        imgs = imgs[::2]
    imgs[0].save(path, save_all=True, append_images=imgs[1:],
                 duration=int(1000 / fps), loop=0)
    return path


def _caption(draw, text, y=4):
    draw.text((6, y), text, fill=(255, 255, 255))


def gif_grid(gif_paths, out_path, captions=None) -> Path:
    """Stitch several GIFs of equal height side by side on their first frames (a static preview grid)."""
    outs = []
    for p in gif_paths:
        img = Image.open(p)
        img.seek(0)
        outs.append(img.convert("RGB"))
    h = min(im.height for im in outs)
    w = sum(im.width for im in outs)
    canvas = Image.new("RGB", (w, h))
    x = 0
    for im in outs:
        canvas.paste(im.resize((im.width, h)), (x, 0))
        x += im.width
    d = ImageDraw.Draw(canvas)
    for i, cap in enumerate(captions or []):
        _caption(d, cap, y=4 + i * 0)  # simple left-to-right labels on one line
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def make_timelapse(ckpt_paths, agent_factory, cfg, conditions, seed, out_path) -> Path:
    """Record each checkpoint on the same seed and stitch them (pad short episodes by holding the last frame)."""
    runs = [record_episode(agent_factory(p), cfg, conditions, seed) for p in ckpt_paths]
    n = max(len(f) for f, _, _ in runs)
    frames = []
    for t in range(n):
        row = []
        for f, _, _ in runs:
            row.append(f[min(t, len(f) - 1)])
        h = min(im.shape[0] for im in row)
        row = [im[:h] for im in row]
        frames.append(np.concatenate(row, axis=1))
    return save_gif(frames, out_path, fps=25, scale=0.5)
