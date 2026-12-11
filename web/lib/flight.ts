import { TERM_ORDER, type Episode, type Term } from "./types";
import { WORLD_H, WORLD_W, mulberry32 } from "./data";

/** LANDER_POLY from the sim, scaled to world units (SCALE = 30). */
const BODY = [
  [-14, 17],
  [-17, 0],
  [-17, -10],
  [17, -10],
  [17, 0],
  [14, 17],
].map(([x, y]) => [x / 30, y / 30]);

const LEG_AWAY = 20 / 30;
const LEG_DOWN = 18 / 30;

/** Observation-space -> world-space mapping, verified against the gymnasium source:
 *  obs_x = (pos.x - W/2) / (W/2)                -> pos.x = ox*10 + 10
 *  obs_y = (pos.y - (helipad_y + LEG_DOWN/SCALE)) / (H/2)  -> pos.y = oy*6.6667 + 3.9333
 *  Note obs_y = 0 is exactly the resting position on the pad. */
export const OBS_TO_WORLD_X = (ox: number) => ox * 10 + 10;
export const OBS_TO_WORLD_Y = (oy: number) => oy * 6.6667 + 3.9333;

/** Linear interpolation of the terrain height at world x. */
export function terrainYAt(pts: number[][], x: number): number {
  if (pts.length === 0) return 3.3333;
  if (x <= pts[0][0]) return pts[0][1];
  for (let i = 1; i < pts.length; i++) {
    if (x <= pts[i][0]) {
      const [x0, y0] = pts[i - 1];
      const [x1, y1] = pts[i];
      const t = (x - x0) / ((x1 - x0) || 1);
      return y0 + (y1 - y0) * t;
    }
  }
  return pts[pts.length - 1][1];
}

export interface DrawOptions {
  trail?: boolean;
  ghost?: boolean; // dimmed, used for gallery thumbnails
}

export function drawFlight(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  ep: {
    terrain: { points: number[][]; pad: number[] };
    frames: number[][];
    actions: number[];
    outcome: string;
    seed: number;
  },
  index: number,
  opts: DrawOptions = {},
) {
  const i = Math.max(0, Math.min(index, ep.frames.length - 1));
  const f = ep.frames[i];
  if (!f) return;
  const [x, y, , , ang, l1, l2] = f;
  const action = ep.actions[i] ?? 0;

  const sx = (wx: number) => (wx / WORLD_W) * width;
  const sy = (wy: number) => (1 - wy / WORLD_H) * height;
  const u = width / WORLD_W; // pixels per world unit
  const lx = sx(OBS_TO_WORLD_X(x));
  const ly = sy(OBS_TO_WORLD_Y(y));

  // ---------- sky ----------
  const sky = ctx.createLinearGradient(0, 0, 0, height);
  sky.addColorStop(0, "#04060c");
  sky.addColorStop(0.55, "#070b14");
  sky.addColorStop(1, "#0b101c");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, width, height);

  // stars
  const rand = mulberry32(ep.seed * 7919 + 13);
  ctx.save();
  for (let s = 0; s < 130; s++) {
    const sxp = rand() * width;
    const syp = rand() * height * 0.82;
    const r = rand() < 0.85 ? 0.7 : 1.4;
    const tw = 0.25 + 0.55 * Math.abs(Math.sin(s * 1.7 + index * 0.06));
    ctx.globalAlpha = tw * (0.35 + rand() * 0.65);
    ctx.fillStyle = rand() < 0.88 ? "#cfd8e6" : rand() < 0.5 ? "#ffd9a0" : "#a8e4ff";
    ctx.beginPath();
    ctx.arc(sxp, syp, r, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // faint survey grid
  ctx.save();
  ctx.strokeStyle = "rgba(255,255,255,0.028)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx <= WORLD_W; gx += 2) {
    ctx.beginPath();
    ctx.moveTo(sx(gx), 0);
    ctx.lineTo(sx(gx), height);
    ctx.stroke();
  }
  for (let gy = 0; gy <= WORLD_H; gy += 2) {
    ctx.beginPath();
    ctx.moveTo(0, sy(gy));
    ctx.lineTo(width, sy(gy));
    ctx.stroke();
  }
  ctx.restore();

  // ---------- terrain ----------
  const pts = ep.terrain.points;
  if (pts.length > 1) {
    ctx.beginPath();
    ctx.moveTo(sx(pts[0][0]), sy(pts[0][1]));
    for (let p = 1; p < pts.length; p++) ctx.lineTo(sx(pts[p][0]), sy(pts[p][1]));
    ctx.lineTo(sx(pts[pts.length - 1][0]), height);
    ctx.lineTo(sx(pts[0][0]), height);
    ctx.closePath();
    const ground = ctx.createLinearGradient(0, sy(2), 0, height);
    ground.addColorStop(0, "#0e1523");
    ground.addColorStop(1, "#070b13");
    ctx.fillStyle = ground;
    ctx.fill();

    ctx.beginPath();
    ctx.moveTo(sx(pts[0][0]), sy(pts[0][1]));
    for (let p = 1; p < pts.length; p++) ctx.lineTo(sx(pts[p][0]), sy(pts[p][1]));
    ctx.strokeStyle = "rgba(170,190,220,0.3)";
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }

  // ---------- landing pad ----------
  const [px1, px2, py] = ep.terrain.pad;
  if (px1 !== undefined) {
    const padTop = sy(py);
    const padH = Math.max(3, 0.1 * u);
    ctx.fillStyle = "#1a2333";
    ctx.fillRect(sx(px1), padTop, sx(px2) - sx(px1), padH);
    ctx.fillStyle = "rgba(255,180,84,0.85)";
    ctx.fillRect(sx(px1), padTop - 1, sx(px2) - sx(px1), 2);
    // beacons
    const pulse = 0.5 + 0.5 * Math.sin(index * 0.18);
    for (const bx of [px1, px2]) {
      const g = ctx.createRadialGradient(sx(bx), padTop - 2, 0, sx(bx), padTop - 2, 12 + 6 * pulse);
      g.addColorStop(0, "rgba(255,190,100,0.9)");
      g.addColorStop(1, "rgba(255,190,100,0)");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(sx(bx), padTop - 2, 12 + 6 * pulse, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#ffd9a0";
      ctx.beginPath();
      ctx.arc(sx(bx), padTop - 2, 2.2, 0, Math.PI * 2);
      ctx.fill();
    }
    // helipad markings
    ctx.strokeStyle = "rgba(255,255,255,0.22)";
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 5]);
    ctx.beginPath();
    ctx.moveTo(sx((px1 + px2) / 2), padTop + padH);
    ctx.lineTo(sx((px1 + px2) / 2), padTop + padH + 0.5 * u);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // ---------- trail ----------
  if (opts.trail !== false && i > 2) {
    const from = Math.max(0, i - 80);
    ctx.save();
    ctx.lineCap = "round";
    for (let j = from; j < i; j++) {
      const a = (j - from) / Math.max(1, i - from);
      const f0 = ep.frames[j];
      const f1 = ep.frames[j + 1];
      if (!f0 || !f1) continue;
      ctx.globalAlpha = a * 0.32;
      ctx.strokeStyle = "#ffb454";
      ctx.lineWidth = 1 + a * 1.2;
      ctx.beginPath();
      ctx.moveTo(sx(OBS_TO_WORLD_X(f0[0])), sy(OBS_TO_WORLD_Y(f0[1])));
      ctx.lineTo(sx(OBS_TO_WORLD_X(f1[0])), sy(OBS_TO_WORLD_Y(f1[1])));
      ctx.stroke();
    }
    ctx.restore();
  }

  // ---------- lander ----------
  ctx.save();
  ctx.translate(lx, ly);
  ctx.rotate(-ang);

  // main engine flame (action 2)
  if (action === 2) {
    const flick = 0.72 + 0.28 * Math.abs(Math.sin(index * 2.3) * Math.cos(index * 0.7));
    const flameLen = (0.62 + 0.25 * flick) * u;
    const fw = 0.19 * u;
    const g = ctx.createLinearGradient(0, 0.3 * u, 0, 0.3 * u + flameLen);
    g.addColorStop(0, "rgba(255,240,200,0.95)");
    g.addColorStop(0.35, "rgba(255,170,70,0.85)");
    g.addColorStop(1, "rgba(255,90,30,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(-fw, 0.3 * u);
    ctx.quadraticCurveTo(-fw * 0.5, 0.3 * u + flameLen * 0.6, 0, 0.3 * u + flameLen);
    ctx.quadraticCurveTo(fw * 0.5, 0.3 * u + flameLen * 0.6, fw, 0.3 * u);
    ctx.closePath();
    ctx.fill();
    // glow
    const rg = ctx.createRadialGradient(0, 0.35 * u, 0, 0, 0.35 * u, 0.55 * u);
    rg.addColorStop(0, "rgba(255,170,80,0.30)");
    rg.addColorStop(1, "rgba(255,170,80,0)");
    ctx.fillStyle = rg;
    ctx.beginPath();
    ctx.arc(0, 0.35 * u, 0.55 * u, 0, Math.PI * 2);
    ctx.fill();
  }
  // side thrusters (actions 1 / 3) — big visible flame cones on the firing side
  if (action === 1 || action === 3) {
    const dir = action === 1 ? -1 : 1;
    const flick = 0.75 + 0.25 * Math.abs(Math.sin(index * 3.1));
    const len = (0.5 + 0.18 * flick) * u;
    const y0 = 0.08 * u;
    const fw = 0.11 * u;
    const g = ctx.createLinearGradient(dir * 0.45 * u, y0, dir * (0.45 * u + len), y0);
    g.addColorStop(0, "rgba(255,245,220,0.95)");
    g.addColorStop(0.4, "rgba(255,190,110,0.8)");
    g.addColorStop(1, "rgba(255,120,50,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.moveTo(dir * 0.45 * u, y0 - fw);
    ctx.quadraticCurveTo(dir * (0.45 * u + len * 0.55), y0 - fw * 0.7, dir * (0.45 * u + len), y0);
    ctx.quadraticCurveTo(dir * (0.45 * u + len * 0.55), y0 + fw * 0.7, dir * 0.45 * u, y0 + fw);
    ctx.closePath();
    ctx.fill();
    // hot core
    ctx.fillStyle = "rgba(255,250,235,0.9)";
    ctx.beginPath();
    ctx.moveTo(dir * 0.45 * u, y0 - fw * 0.4);
    ctx.lineTo(dir * (0.45 * u + len * 0.5), y0);
    ctx.lineTo(dir * 0.45 * u, y0 + fw * 0.4);
    ctx.closePath();
    ctx.fill();
    // glow
    const rg = ctx.createRadialGradient(dir * 0.55 * u, y0, 0, dir * 0.55 * u, y0, 0.5 * u * flick);
    rg.addColorStop(0, "rgba(255,200,120,0.28)");
    rg.addColorStop(1, "rgba(255,200,120,0)");
    ctx.fillStyle = rg;
    ctx.beginPath();
    ctx.arc(dir * 0.55 * u, y0, 0.5 * u * flick, 0, Math.PI * 2);
    ctx.fill();
    // nozzle marks (always visible hardware)
    ctx.fillStyle = "rgba(200,215,235,0.75)";
    for (const s of [-1, 1]) {
      ctx.fillRect(s * 0.42 * u - (s < 0 ? 0.1 * u : 0), y0 - 0.05 * u, 0.1 * u, 0.1 * u);
    }
  }

  // legs
  for (const side of [-1, 1]) {
    const contact = side < 0 ? l1 > 0.5 : l2 > 0.5;
    ctx.strokeStyle = contact ? "#ffb454" : "#93a1b5";
    ctx.lineWidth = Math.max(1.5, 0.045 * u);
    ctx.lineCap = "round";
    if (contact) {
      ctx.shadowColor = "rgba(255,180,84,0.8)";
      ctx.shadowBlur = 10;
    }
    ctx.beginPath();
    ctx.moveTo(side * 0.33 * u, -0.22 * u);
    ctx.lineTo(side * LEG_AWAY * u, -LEG_DOWN * u);
    ctx.stroke();
    // foot
    ctx.beginPath();
    ctx.moveTo(side * (LEG_AWAY - 0.09) * u, -LEG_DOWN * u);
    ctx.lineTo(side * (LEG_AWAY + 0.09) * u, -LEG_DOWN * u);
    ctx.stroke();
    ctx.shadowBlur = 0;
  }

  // body
  ctx.beginPath();
  ctx.moveTo(BODY[0][0] * u, -BODY[0][1] * u);
  for (let b = 1; b < BODY.length; b++) ctx.lineTo(BODY[b][0] * u, -BODY[b][1] * u);
  ctx.closePath();
  const bodyGrad = ctx.createLinearGradient(0, -0.5 * u, 0, 0.4 * u);
  bodyGrad.addColorStop(0, "#2b3549");
  bodyGrad.addColorStop(0.55, "#161e2e");
  bodyGrad.addColorStop(1, "#0e1420");
  ctx.fillStyle = bodyGrad;
  ctx.fill();
  ctx.strokeStyle = "rgba(222,232,248,0.85)";
  ctx.lineWidth = Math.max(1, 0.022 * u);
  ctx.stroke();

  // amber band
  ctx.fillStyle = "rgba(255,180,84,0.9)";
  ctx.fillRect(-0.5 * u, -0.05 * u, 1.0 * u, 0.05 * u);

  // window
  const wg = ctx.createRadialGradient(0, -0.16 * u, 0, 0, -0.16 * u, 0.16 * u);
  wg.addColorStop(0, "#bfeaff");
  wg.addColorStop(0.6, "#59c4f0");
  wg.addColorStop(1, "rgba(89,196,240,0.15)");
  ctx.fillStyle = wg;
  ctx.beginPath();
  ctx.arc(0, -0.16 * u, 0.13 * u, 0, Math.PI * 2);
  ctx.fill();

  ctx.restore();

  // ---------- end-of-episode markers ----------
  const last = i >= ep.frames.length - 1;
  if (last) {
    if (ep.outcome === "on_pad") {
      const r = (0.5 + 0.1 * Math.sin(index * 0.2)) * u;
      ctx.strokeStyle = "rgba(61,220,151,0.85)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(lx, ly, r, 0, Math.PI * 2);
      ctx.stroke();
      const g2 = ctx.createRadialGradient(lx, ly, 0, lx, ly, r * 1.9);
      g2.addColorStop(0, "rgba(61,220,151,0.14)");
      g2.addColorStop(1, "rgba(61,220,151,0)");
      ctx.fillStyle = g2;
      ctx.beginPath();
      ctx.arc(lx, ly, r * 1.9, 0, Math.PI * 2);
      ctx.fill();
    } else if (ep.outcome === "crashed") {
      const rnd = mulberry32(ep.seed + 99);
      ctx.save();
      for (let d = 0; d < 14; d++) {
        const a = rnd() * Math.PI * 2;
        const dist = (0.2 + rnd() * 0.8) * u;
        ctx.globalAlpha = 0.5 + rnd() * 0.4;
        ctx.fillStyle = d % 3 === 0 ? "#ff5c72" : d % 3 === 1 ? "#ffb454" : "#8b95a7";
        ctx.beginPath();
        ctx.arc(lx + Math.cos(a) * dist, ly + Math.sin(a) * dist, 1 + rnd() * 2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  }

  if (opts.ghost) {
    ctx.fillStyle = "rgba(5,7,13,0.25)";
    ctx.fillRect(0, 0, width, height);
  }
}

/** Cumulative fuel burned up to frame i (same accounting as the training metric). */
export function fuelAt(ep: { actions: number[] }, i: number): number {
  let fuel = 0;
  for (let j = 0; j <= i && j < ep.actions.length; j++) {
    const a = ep.actions[j];
    fuel += 0.3 * (a === 2 ? 1 : 0) + 0.03 * (a === 1 || a === 3 ? 1 : 0);
  }
  return fuel;
}

/** Reward terms under a custom reward config, mirroring ShapedLander exactly. */
export function recomputeTerms(
  ep: Episode,
  cfg: {
    w_distance: number;
    w_velocity: number;
    w_tilt: number;
    w_legs: number;
    fuel_main: number;
    time_penalty: number;
    landing_bonus: number;
    crash_penalty: number;
  },
): Record<Term, number[]> {
  const s = 100;
  const phi = (o: number[]) => ({
    distance: -s * cfg.w_distance * Math.hypot(o[0], o[1]),
    velocity: -s * cfg.w_velocity * Math.hypot(o[2], o[3]),
    tilt: -s * cfg.w_tilt * Math.abs(o[4]),
    legs: cfg.w_legs * (o[6] + o[7]),
  });
  const out = {} as Record<Term, number[]>;
  for (const t of TERM_ORDER) out[t] = [];
  let prev = phi(ep.obs0 ?? ep.frames[0]);
  const crashed = !!ep.metrics.crashed;
  const landed = !!ep.metrics.landed;
  for (let i = 0; i < ep.frames.length; i++) {
    const o = ep.frames[i];
    const parts = phi(o);
    const a = ep.actions[i] ?? 0;
    out.distance.push(parts.distance - prev.distance);
    out.velocity.push(parts.velocity - prev.velocity);
    out.tilt.push(parts.tilt - prev.tilt);
    out.legs.push(parts.legs - prev.legs);
    out.fuel.push(-(cfg.fuel_main * (a === 2 ? 1 : 0) + 0.03 * (a === 1 || a === 3 ? 1 : 0)));
    out.time.push(-cfg.time_penalty);
    out.proximity.push(0);
    out.terminal.push(
      i === ep.frames.length - 1 && (landed || crashed) ? (crashed ? -cfg.crash_penalty : cfg.landing_bonus) : 0,
    );
    prev = parts;
  }
  return out;
}

export const DEFAULT_CFG = {
  w_distance: 1,
  w_velocity: 1,
  w_tilt: 1,
  w_legs: 10,
  fuel_main: 0.3,
  time_penalty: 0.1,
  landing_bonus: 100,
  crash_penalty: 100,
};
