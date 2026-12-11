"use client";

import { useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import { OBS_TO_WORLD_X, OBS_TO_WORLD_Y, terrainYAt } from "@/lib/flight";
import { sound } from "@/lib/audio";

export interface FlightSceneEpisode {
  terrain: { points: number[][]; pad: number[] };
  frames: number[][];
  actions: number[];
  outcome: string;
  seed: number;
}

export type CameraView = "chase" | "pad" | "orbit";

interface Props {
  episode: FlightSceneEpisode;
  indexRef: React.MutableRefObject<number>;
  playingRef: React.MutableRefObject<boolean>;
  view: CameraView;
}

/** Shared mutable flight state — written by the logic rig, read by all scene parts. */
interface FlightState {
  wx: number;
  wy: number;
  ang: number;
  action: number;
  groundY: number;
  alt: number;
  legL: boolean;
  legR: boolean;
  t: number;
  endFired: boolean;
  shake: number;
}

// ---------------------------------------------------------------- terrain ----
function TerrainMesh({ episode }: { episode: FlightSceneEpisode }) {
  const { geo, edgeGeo } = useMemo(() => {
    const pts = episode.terrain.points;
    const shape = new THREE.Shape();
    shape.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) shape.lineTo(pts[i][0], pts[i][1]);
    shape.lineTo(pts[pts.length - 1][0], -3.5);
    shape.lineTo(pts[0][0], -3.5);
    shape.closePath();
    const geo = new THREE.ExtrudeGeometry(shape, { depth: 7, bevelEnabled: false });
    geo.translate(0, 0, -3.5);
    const edgeGeo = new THREE.BufferGeometry().setFromPoints(
      pts.map((p) => new THREE.Vector3(p[0], p[1], 3.51)),
    );
    return { geo, edgeGeo };
  }, [episode]);

  return (
    <group>
      <mesh geometry={geo}>
        <meshStandardMaterial color="#0f1725" roughness={0.92} metalness={0.08} flatShading />
      </mesh>
      <lineSegments geometry={edgeGeo}>
        <lineBasicMaterial color="#6fd3ff" transparent opacity={0.4} />
      </lineSegments>
    </group>
  );
}

function PadMesh({ pad }: { pad: number[] }) {
  const beacons = useRef<THREE.Mesh[]>([]);
  const [x1, x2, py] = pad;
  const cx = (x1 + x2) / 2;

  useFrame(({ clock }) => {
    const p = 0.5 + 0.5 * Math.sin(clock.elapsedTime * 2.4);
    for (const b of beacons.current) {
      const m = b.material as THREE.MeshStandardMaterial;
      m.emissiveIntensity = 1.2 + p * 2.2;
      b.scale.setScalar(0.9 + p * 0.25);
    }
  });

  const cornerPos: [number, number, number][] = [
    [x1, py + 0.12, 2.7],
    [x2, py + 0.12, 2.7],
    [x1, py + 0.12, -2.7],
    [x2, py + 0.12, -2.7],
  ];

  return (
    <group>
      <mesh position={[cx, py + 0.03, 0]}>
        <boxGeometry args={[x2 - x1, 0.14, 6]} />
        <meshStandardMaterial color="#1a2436" metalness={0.6} roughness={0.4} />
      </mesh>
      {/* pad edge glow */}
      <mesh position={[cx, py + 0.11, 0]}>
        <boxGeometry args={[x2 - x1, 0.02, 6]} />
        <meshBasicMaterial color="#ffb454" transparent opacity={0.55} />
      </mesh>
      {/* H marking */}
      {[[-0.55, 0], [0.55, 0]].map(([dx], i) => (
        <mesh key={i} position={[cx + dx, py + 0.105, 0]}>
          <boxGeometry args={[0.1, 0.012, 3.2]} />
          <meshBasicMaterial color="#e9edf5" transparent opacity={0.5} />
        </mesh>
      ))}
      <mesh position={[cx, py + 0.105, 0]}>
        <boxGeometry args={[1.2, 0.012, 0.1]} />
        <meshBasicMaterial color="#e9edf5" transparent opacity={0.5} />
      </mesh>
      {/* beacons */}
      {cornerPos.map((p, i) => (
        <mesh
          key={i}
          position={p}
          ref={(m: THREE.Mesh) => {
            if (m) beacons.current[i] = m;
          }}
        >
          <sphereGeometry args={[0.09, 12, 12]} />
          <meshStandardMaterial color="#ffd9a0" emissive="#ff9a3d" emissiveIntensity={2} />
        </mesh>
      ))}
    </group>
  );
}

// ---------------------------------------------------------------- lander ----
function LanderRig({ episode, fs, indexRef, playingRef }: { episode: FlightSceneEpisode; fs: FlightState; indexRef: React.MutableRefObject<number>; playingRef: React.MutableRefObject<boolean> }) {
  const group = useRef<THREE.Group>(null);
  const mainFlame = useRef<THREE.Group>(null);
  const mainCore = useRef<THREE.Mesh>(null);
  const sideL = useRef<THREE.Group>(null);
  const sideR = useRef<THREE.Group>(null);
  const engineLight = useRef<THREE.PointLight>(null);
  const sideLightL = useRef<THREE.PointLight>(null);
  const sideLightR = useRef<THREE.PointLight>(null);
  const legMatL = useRef<THREE.MeshStandardMaterial>(null);
  const legMatR = useRef<THREE.MeshStandardMaterial>(null);

  const legs = useMemo(() => {
    const up = new THREE.Vector3(0, 1, 0);
    const out: { mid: THREE.Vector3; q: THREE.Quaternion; len: number; foot: THREE.Vector3; side: number; z: number }[] = [];
    for (const side of [-1, 1]) {
      for (const z of [-0.26, 0.26]) {
        const hip = new THREE.Vector3(side * 0.3, -0.14, z);
        const foot = new THREE.Vector3(side * 0.62, -0.6, z * 1.4);
        const mid = hip.clone().add(foot).multiplyScalar(0.5);
        const dir = foot.clone().sub(hip).normalize();
        out.push({ mid, q: new THREE.Quaternion().setFromUnitVectors(up, dir), len: hip.distanceTo(foot), foot, side, z });
      }
    }
    return out;
  }, []);

  useFrame(({ clock }) => {
    const i = Math.max(0, Math.min(indexRef.current, episode.frames.length - 1));
    const f = episode.frames[i];
    if (!f || !group.current) return;
    const [ox, oy, , , ang, l1, l2] = f;
    const action = episode.actions[i] ?? 0;
    fs.wx = OBS_TO_WORLD_X(ox);
    fs.wy = OBS_TO_WORLD_Y(oy);
    fs.ang = ang;
    fs.action = action;
    fs.legL = l1 > 0.5;
    fs.legR = l2 > 0.5;
    fs.groundY = terrainYAt(episode.terrain.points, fs.wx);
    fs.alt = fs.wy - fs.groundY;
    fs.t = i;

    group.current.position.set(fs.wx, fs.wy, 0);
    group.current.rotation.z = -ang;

    // flames
    const t = clock.elapsedTime;
    const flick = 0.78 + 0.22 * Math.abs(Math.sin(t * 9.3) * Math.cos(t * 3.7));
    const main = action === 2;
    if (mainFlame.current) {
      mainFlame.current.visible = main;
      mainFlame.current.scale.set(1, main ? 0.8 + 0.45 * flick : 1, 1);
    }
    if (mainCore.current) mainCore.current.visible = main;
    if (sideL.current) sideL.current.visible = action === 1;
    if (sideR.current) sideR.current.visible = action === 3;
    const sflick = 0.8 + 0.25 * Math.abs(Math.sin(t * 12.7));
    if (sideL.current) sideL.current.scale.set(0.85 + 0.65 * sflick, 1, 1);
    if (sideR.current) sideR.current.scale.set(0.85 + 0.65 * sflick, 1, 1);
    if (engineLight.current) engineLight.current.intensity = main ? 2.6 * flick : 0;
    if (sideLightL.current) sideLightL.current.intensity = action === 1 ? 1.6 : 0;
    if (sideLightR.current) sideLightR.current.intensity = action === 3 ? 1.6 : 0;
    if (legMatL.current) legMatL.current.emissiveIntensity = fs.legL ? 0.9 : 0;
    if (legMatR.current) legMatR.current.emissiveIntensity = fs.legR ? 0.9 : 0;

    // engine sounds follow the executed action (throttled inside the sound engine)
    if (playingRef.current) {
      sound.setMain(main);
      sound.setSide(action === 1 ? -1 : action === 3 ? 1 : 0);
    }
  });

  return (
    <group ref={group}>
      {/* hull */}
      <mesh castShadow>
        <cylinderGeometry args={[0.44, 0.55, 0.62, 8]} />
        <meshStandardMaterial color="#2a3346" metalness={0.85} roughness={0.34} flatShading />
      </mesh>
      {/* nose */}
      <mesh position={[0, 0.48, 0]}>
        <cylinderGeometry args={[0.26, 0.44, 0.34, 8]} />
        <meshStandardMaterial color="#c7d0de" metalness={0.9} roughness={0.28} flatShading />
      </mesh>
      {/* amber band */}
      <mesh position={[0, -0.05, 0]}>
        <cylinderGeometry args={[0.552, 0.552, 0.06, 8]} />
        <meshStandardMaterial color="#ffb454" emissive="#ff8a2a" emissiveIntensity={0.6} />
      </mesh>
      {/* window */}
      <mesh position={[0, 0.12, 0.48]}>
        <sphereGeometry args={[0.11, 20, 20]} />
        <meshStandardMaterial color="#9fe6ff" emissive="#3db9ee" emissiveIntensity={1.6} roughness={0.1} />
      </mesh>
      {/* nozzle */}
      <mesh position={[0, -0.46, 0]}>
        <cylinderGeometry args={[0.2, 0.1, 0.3, 14, 1, true]} />
        <meshStandardMaterial color="#161e2e" metalness={0.95} roughness={0.3} side={THREE.DoubleSide} />
      </mesh>

      {/* legs */}
      {legs.map((l, i) => (
        <group key={i}>
          <mesh position={l.mid} quaternion={l.q}>
            <cylinderGeometry args={[0.02, 0.02, l.len, 8]} />
            {l.side < 0 ? (
              <meshStandardMaterial ref={legMatL} color="#9aa7bb" emissive="#ffb454" emissiveIntensity={0} metalness={0.8} roughness={0.4} />
            ) : (
              <meshStandardMaterial ref={legMatR} color="#9aa7bb" emissive="#ffb454" emissiveIntensity={0} metalness={0.8} roughness={0.4} />
            )}
          </mesh>
          <mesh position={l.foot}>
            <boxGeometry args={[0.14, 0.045, 0.14]} />
            <meshStandardMaterial color="#ffb454" emissive="#ff8a2a" emissiveIntensity={0.35} />
          </mesh>
        </group>
      ))}

      {/* main flame */}
      <group ref={mainFlame} position={[0, -0.58, 0]} rotation={[Math.PI, 0, 0]}>
        <mesh>
          <coneGeometry args={[0.17, 1.0, 14, 1, true]} />
          <meshBasicMaterial color="#ff9a3d" transparent opacity={0.5} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
        <mesh ref={mainCore} position={[0, -0.12, 0]}>
          <coneGeometry args={[0.09, 0.6, 12, 1, true]} />
          <meshBasicMaterial color="#fff3d6" transparent opacity={0.85} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      </group>
      <pointLight ref={engineLight} position={[0, -0.75, 0]} color="#ff9a3d" intensity={0} distance={5} decay={2} />

      {/* side thrusters: prominent flame cones at the top corners */}
      <group ref={sideL} position={[-0.52, 0.18, 0]} rotation={[0, 0, Math.PI / 2]}>
        <mesh rotation={[0, 0, Math.PI]}>
          <coneGeometry args={[0.15, 0.9, 12, 1, true]} />
          <meshBasicMaterial color="#ffcf8a" transparent opacity={0.85} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
        <mesh position={[0, 0.1, 0]} rotation={[0, 0, Math.PI]}>
          <coneGeometry args={[0.07, 0.52, 10, 1, true]} />
          <meshBasicMaterial color="#ffffff" transparent opacity={0.95} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      </group>
      <group ref={sideR} position={[0.52, 0.18, 0]} rotation={[0, 0, -Math.PI / 2]}>
        <mesh rotation={[0, 0, Math.PI]}>
          <coneGeometry args={[0.15, 0.9, 12, 1, true]} />
          <meshBasicMaterial color="#ffcf8a" transparent opacity={0.85} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
        <mesh position={[0, 0.1, 0]} rotation={[0, 0, Math.PI]}>
          <coneGeometry args={[0.07, 0.52, 10, 1, true]} />
          <meshBasicMaterial color="#ffffff" transparent opacity={0.95} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
        </mesh>
      </group>
      {/* visible side-thruster nozzles (hardware, always shown) */}
      {[-1, 1].map((s) => (
        <mesh key={s} position={[s * 0.5, 0.18, 0]} rotation={[0, 0, (s * Math.PI) / 2]}>
          <cylinderGeometry args={[0.08, 0.06, 0.18, 10]} />
          <meshStandardMaterial color="#39435a" metalness={0.9} roughness={0.35} />
        </mesh>
      ))}
      <pointLight ref={sideLightL} position={[-0.72, 0.18, 0]} color="#ffd9a0" intensity={0} distance={3.5} decay={2} />
      <pointLight ref={sideLightR} position={[0.72, 0.18, 0]} color="#ffd9a0" intensity={0} distance={3.5} decay={2} />
    </group>
  );
}

// ------------------------------------------------------------- particles ----
class Pool {
  pos: Float32Array;
  col: Float32Array;
  vel: Float32Array;
  life: Float32Array;
  maxLife: Float32Array;
  N: number;
  cursor = 0;

  constructor(N: number) {
    this.N = N;
    this.pos = new Float32Array(N * 3);
    this.col = new Float32Array(N * 3);
    this.vel = new Float32Array(N * 3);
    this.life = new Float32Array(N);
    this.maxLife = new Float32Array(N);
  }

  spawn(x: number, y: number, z: number, vx: number, vy: number, vz: number, r: number, g: number, b: number, life: number) {
    const i = this.cursor;
    this.cursor = (this.cursor + 1) % this.N;
    this.pos[i * 3] = x;
    this.pos[i * 3 + 1] = y;
    this.pos[i * 3 + 2] = z;
    this.vel[i * 3] = vx;
    this.vel[i * 3 + 1] = vy;
    this.vel[i * 3 + 2] = vz;
    this.col[i * 3] = r;
    this.col[i * 3 + 1] = g;
    this.col[i * 3 + 2] = b;
    this.life[i] = life;
    this.maxLife[i] = life;
  }

  step(dt: number, gravity: number) {
    for (let i = 0; i < this.N; i++) {
      if (this.life[i] <= 0) continue;
      this.life[i] -= dt;
      const k = Math.max(0, this.life[i] / this.maxLife[i]);
      this.vel[i * 3 + 1] += gravity * dt;
      this.pos[i * 3] += this.vel[i * 3] * dt;
      this.pos[i * 3 + 1] += this.vel[i * 3 + 1] * dt;
      this.pos[i * 3 + 2] += this.vel[i * 3 + 2] * dt;
      this.col[i * 3] *= 0.985;
      this.col[i * 3 + 1] *= 0.985;
      this.col[i * 3 + 2] *= 0.985;
      if (this.life[i] <= 0) {
        this.pos[i * 3 + 1] = -100; // hide
      }
    }
  }
}

function spriteTexture(): THREE.CanvasTexture | null {
  if (typeof document === "undefined") return null;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  if (!g) return null;
  const grad = g.createRadialGradient(32, 32, 0, 32, 32, 30);
  grad.addColorStop(0, "rgba(255,255,255,1)");
  grad.addColorStop(0.4, "rgba(255,255,255,0.5)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 64, 64);
  return new THREE.CanvasTexture(c);
}

function Particles({
  episode,
  fs,
  indexRef,
  playingRef,
}: {
  episode: FlightSceneEpisode;
  fs: FlightState;
  indexRef: React.MutableRefObject<number>;
  playingRef: React.MutableRefObject<boolean>;
}) {
  const sparks = useMemo(() => new Pool(260), []);
  const dust = useMemo(() => new Pool(160), []);
  const sparkGeo = useMemo(() => new THREE.BufferGeometry(), []);
  const dustGeo = useMemo(() => new THREE.BufferGeometry(), []);
  const tex = useMemo(spriteTexture, []);
  const ring = useRef<THREE.Mesh>(null);
  const ringT = useRef(-1);
  const debris = useRef<THREE.Group>(null);
  const debrisData = useRef<{ v: THREE.Vector3; av: THREE.Vector3 }[]>([]);

  useEffect(() => {
    for (const geo of [sparkGeo, dustGeo]) {
      geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(260 * 3), 3));
      geo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(260 * 3), 3));
    }
    // hide all initially
    const posAttr = sparkGeo.getAttribute("position") as THREE.BufferAttribute;
    for (let i = 0; i < posAttr.count; i++) posAttr.setXYZ(i, 0, -100, 0);
    posAttr.needsUpdate = true;
    const dustPos = dustGeo.getAttribute("position") as THREE.BufferAttribute;
    for (let i = 0; i < dustPos.count; i++) dustPos.setXYZ(i, 0, -100, 0);
    dustPos.needsUpdate = true;
  }, [sparkGeo, dustGeo]);

  useFrame((state, dt) => {
    const d = Math.min(0.05, dt);
    const playing = playingRef.current;

    // spawn while engines fire near the current frame
    if (playing && fs.action !== undefined) {
      const a = fs.action;
      if (a === 2) {
        for (let k = 0; k < 2; k++) {
          sparks.spawn(
            fs.wx + (Math.random() - 0.5) * 0.1,
            fs.wy - 0.62,
            (Math.random() - 0.5) * 0.1,
            (Math.random() - 0.5) * 0.5,
            -2.4 - Math.random() * 1.2,
            (Math.random() - 0.5) * 0.4,
            1.0, 0.72, 0.3,
            0.3 + Math.random() * 0.25,
          );
        }
      }
      if (a === 1 || a === 3) {
        const dir = a === 1 ? -1 : 1;
        sparks.spawn(
          fs.wx + dir * 0.72, fs.wy + 0.16, (Math.random() - 0.5) * 0.06,
          dir * (1.4 + Math.random()), 0.2 + Math.random() * 0.3, (Math.random() - 0.5) * 0.3,
          1.0, 0.85, 0.55, 0.18 + Math.random() * 0.12,
        );
      }
      // dust when close to the ground and any engine on
      if (fs.alt < 1.6 && a > 0) {
        const gy = fs.groundY + 0.05;
        for (let k = 0; k < 3; k++) {
          const ang = Math.random() * Math.PI * 2;
          const spd = 0.9 + Math.random() * 1.6;
          dust.spawn(
            fs.wx + (Math.random() - 0.5) * 0.3, gy, (Math.random() - 0.5) * 0.8,
            Math.cos(ang) * spd * (Math.random() < 0.5 ? 1 : -1) * 0.6, 0.12 + Math.random() * 0.3, Math.sin(ang) * spd * 0.4,
            0.42, 0.46, 0.5, 0.6 + Math.random() * 0.5,
          );
        }
      }
    }

    sparks.step(d, -1.2);
    dust.step(d, 0.25);

    const sp = sparkGeo.getAttribute("position") as THREE.BufferAttribute;
    const sc = sparkGeo.getAttribute("color") as THREE.BufferAttribute;
    const dp = dustGeo.getAttribute("position") as THREE.BufferAttribute;
    const dc = dustGeo.getAttribute("color") as THREE.BufferAttribute;
    for (let i = 0; i < sparks.N; i++) {
      sp.setXYZ(i, sparks.pos[i * 3], sparks.pos[i * 3 + 1], sparks.pos[i * 3 + 2]);
      sc.setXYZ(i, sparks.col[i * 3], sparks.col[i * 3 + 1], sparks.col[i * 3 + 2]);
    }
    for (let i = 0; i < dust.N; i++) {
      dp.setXYZ(i, dust.pos[i * 3], dust.pos[i * 3 + 1], dust.pos[i * 3 + 2]);
      dc.setXYZ(i, dust.col[i * 3], dust.col[i * 3 + 1], dust.col[i * 3 + 2]);
    }
    sp.needsUpdate = sc.needsUpdate = true;
    dp.needsUpdate = dc.needsUpdate = true;

    // ---- end-of-episode effects ----
    const total = episode.frames.length;
    const atEnd = indexRef.current >= total - 1;
    if (atEnd && !fs.endFired) {
      fs.endFired = true;
      if (episode.outcome === "crashed") {
        fs.shake = 1;
        for (let k = 0; k < 70; k++) {
          const a = Math.random() * Math.PI * 2;
          const spd = 1.2 + Math.random() * 4.2;
          const hot = Math.random();
          sparks.spawn(
            fs.wx, fs.wy, (Math.random() - 0.5) * 0.4,
            Math.cos(a) * spd, Math.abs(Math.sin(a)) * spd * 0.9, (Math.random() - 0.5) * 1.6,
            hot > 0.5 ? 1 : 0.8, hot > 0.5 ? 0.6 : 0.3, hot > 0.5 ? 0.25 : 0.15,
            0.5 + Math.random() * 0.6,
          );
        }
        if (debris.current) {
          debris.current.visible = true;
          debris.current.children.forEach((m, k) => {
            const mesh = m as THREE.Mesh;
            mesh.position.set(fs.wx, fs.wy, 0);
            mesh.rotation.set(Math.random() * 3, Math.random() * 3, Math.random() * 3);
            const dd = debrisData.current[k] ?? { v: new THREE.Vector3(), av: new THREE.Vector3() };
            dd.v.set((Math.random() - 0.5) * 5, Math.random() * 4.5, (Math.random() - 0.5) * 3);
            dd.av.set((Math.random() - 0.5) * 9, (Math.random() - 0.5) * 9, (Math.random() - 0.5) * 9);
            debrisData.current[k] = dd;
          });
        }
      } else if (episode.outcome === "on_pad") {
        ringT.current = 0;
        for (let k = 0; k < 24; k++) {
          const a = Math.random() * Math.PI * 2;
          dust.spawn(
            fs.wx + Math.cos(a) * 0.7, fs.groundY + 0.06, Math.sin(a) * 0.7,
            Math.cos(a) * 1.4, 0.15, Math.sin(a) * 0.9,
            0.42, 0.46, 0.5, 0.7,
          );
        }
      }
    }
    if (!atEnd && fs.endFired && indexRef.current < total - 3) {
      fs.endFired = false;
      ringT.current = -1;
      if (debris.current) debris.current.visible = false;
    }

    // landing ring animation
    if (ring.current && ringT.current >= 0) {
      ringT.current += d;
      const t = ringT.current;
      if (t < 1.4) {
        ring.current.visible = true;
        const s = 0.3 + t * 2.6;
        ring.current.scale.set(s, s, s);
        (ring.current.material as THREE.MeshBasicMaterial).opacity = Math.max(0, 0.65 * (1 - t / 1.4));
      } else {
        ring.current.visible = false;
      }
    }

    // debris physics
    if (debris.current?.visible) {
      debris.current.children.forEach((m, k) => {
        const dd = debrisData.current[k];
        if (!dd) return;
        const mesh = m as THREE.Mesh;
        dd.v.y -= 6.5 * d;
        mesh.position.addScaledVector(dd.v, d);
        mesh.rotation.x += dd.av.x * d;
        mesh.rotation.y += dd.av.y * d;
        mesh.rotation.z += dd.av.z * d;
        if (mesh.position.y < fs.groundY + 0.06) {
          mesh.position.y = fs.groundY + 0.06;
          dd.v.multiplyScalar(0.35);
          dd.v.y = Math.abs(dd.v.y) * 0.3;
        }
      });
    }

    fs.shake *= 0.88;
  });

  const padY = episode.terrain.pad[2] ?? 3.33;

  return (
    <group>
      <points geometry={sparkGeo}>
        <pointsMaterial size={0.075} map={tex ?? undefined} vertexColors transparent depthWrite={false} blending={THREE.AdditiveBlending} sizeAttenuation />
      </points>
      <points geometry={dustGeo}>
        <pointsMaterial size={0.16} map={tex ?? undefined} vertexColors transparent opacity={0.5} depthWrite={false} sizeAttenuation />
      </points>
      {/* touchdown ring */}
      <mesh ref={ring} position={[episode.terrain.pad[0] + 2, padY + 0.13, 0]} rotation={[-Math.PI / 2, 0, 0]} visible={false}>
        <ringGeometry args={[0.8, 1.0, 40]} />
        <meshBasicMaterial color="#3ddc97" transparent opacity={0.65} side={THREE.DoubleSide} />
      </mesh>
      {/* crash debris */}
      <group ref={debris} visible={false}>
        {Array.from({ length: 8 }).map((_, i) => (
          <mesh key={i}>
            <boxGeometry args={[0.09 + (i % 3) * 0.05, 0.06 + (i % 2) * 0.05, 0.09 + (i % 4) * 0.03]} />
            <meshStandardMaterial color={i % 3 === 0 ? "#2a3346" : i % 3 === 1 ? "#9aa7bb" : "#ffb454"} metalness={0.7} roughness={0.5} flatShading />
          </mesh>
        ))}
      </group>
    </group>
  );
}

// ---------------------------------------------------------------- camera ----
function CameraRig({ fs, view, controlsRef }: { fs: FlightState; view: CameraView; controlsRef: React.MutableRefObject<any> }) {
  const { camera } = useThree();
  const look = useRef(new THREE.Vector3(10, 5, 0));

  useFrame((_, dt) => {
    if (view === "orbit") {
      const c = controlsRef.current;
      if (c) {
        c.target.set(fs.wx, Math.min(fs.wy + 0.2, 6.5), 0);
        c.update();
      }
      return;
    }
    const d = Math.min(0.09, dt * 3.2);
    // Center the view between the lander and the pad, and pull the camera back
    // while the lander is high so both the lander and the ground stay in frame.
    const wyClamped = THREE.MathUtils.clamp(fs.wy, 3.5, 13.0);
    const lookY = (wyClamped + fs.groundY) / 2 + 0.4;
    const camY = THREE.MathUtils.clamp(2 + fs.wy * 0.32, 2.4, 6.4);
    const camZ = 7.4 + Math.max(0, fs.wy - 6.5) * 0.85;
    const desired =
      view === "pad"
        ? new THREE.Vector3(10, 3.6, 11 + Math.max(0, fs.wy - 6.5) * 0.6)
        : new THREE.Vector3(fs.wx * 0.75 + 2.5, camY, camZ);
    camera.position.lerp(desired, d);
    look.current.lerp(new THREE.Vector3(fs.wx, lookY, 0), d);
    if (fs.shake > 0.02) {
      camera.position.x += (Math.random() - 0.5) * fs.shake * 0.14;
      camera.position.y += (Math.random() - 0.5) * fs.shake * 0.1;
    }
    camera.lookAt(look.current);
  });
  return null;
}

// ---------------------------------------------------------------- planet ----
function Backdrop() {
  return (
    <group>
      <mesh position={[17, 7, -34]}>
        <sphereGeometry args={[9, 40, 40]} />
        <meshStandardMaterial color="#0d1524" roughness={0.95} metalness={0.05} />
      </mesh>
      <mesh position={[17, 7, -34]}>
        <sphereGeometry args={[9.35, 40, 40]} />
        <meshBasicMaterial color="#3f6f9e" transparent opacity={0.06} side={THREE.BackSide} />
      </mesh>
    </group>
  );
}

// ----------------------------------------------------------------- scene ----
function SceneContent({ episode, indexRef, playingRef, view }: Props) {
  const fs = useMemo<FlightState>(
    () => ({ wx: 10, wy: 10, ang: 0, action: 0, groundY: 3.33, alt: 10, legL: false, legR: false, t: 0, endFired: false, shake: 0 }),
    [],
  );
  const controlsRef = useRef(null);

  return (
    <>
      <color attach="background" args={["#05070d"]} />
      <fog attach="fog" args={["#05070d", 26, 70]} />
      <ambientLight intensity={0.5} color="#8fa4c4" />
      <directionalLight position={[7, 12, 8]} intensity={1.4} color="#dfe8ff" />
      <directionalLight position={[-8, 5, -6]} intensity={0.4} color="#5f86c9" />
      <Stars radius={70} depth={40} count={1600} factor={3} saturation={0} fade speed={0.5} />
      <Backdrop />
      <TerrainMesh episode={episode} />
      <PadMesh pad={episode.terrain.pad} />
      <LanderRig episode={episode} fs={fs} indexRef={indexRef} playingRef={playingRef} />
      <Particles episode={episode} fs={fs} indexRef={indexRef} playingRef={playingRef} />
      <CameraRig fs={fs} view={view} controlsRef={controlsRef} />
      {view === "orbit" && (
        <OrbitControls ref={controlsRef} makeDefault enableDamping dampingFactor={0.08} minDistance={3} maxDistance={25} />
      )}
    </>
  );
}

export default function FlightScene3D({ episode, indexRef, playingRef, view = "chase" }: Props) {
  return (
    <Canvas
      dpr={[1, 1.6]}
      camera={{ fov: 42, position: [10, 5, 9], near: 0.1, far: 200 }}
      gl={{ antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: true }}
    >
      <SceneContent episode={episode} indexRef={indexRef} playingRef={playingRef} view={view} />
    </Canvas>
  );
}
