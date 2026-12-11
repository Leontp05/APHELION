"use client";

import { useMemo, useRef } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Stars } from "@react-three/drei";
import * as THREE from "three";

const AMBER = new THREE.Color("#ffb454");

function Lander() {
  const group = useRef<THREE.Group>(null);
  const plume = useRef<THREE.Mesh>(null);
  const plumeCore = useRef<THREE.Mesh>(null);
  const engineLight = useRef<THREE.PointLight>(null);

  const legs = useMemo(() => {
    const up = new THREE.Vector3(0, 1, 0);
    return [45, 135, 225, 315].map((deg) => {
      const a = (deg * Math.PI) / 180;
      const hip = new THREE.Vector3(Math.cos(a) * 0.36, -0.3, Math.sin(a) * 0.36);
      const foot = new THREE.Vector3(Math.cos(a) * 0.72, -0.82, Math.sin(a) * 0.72);
      const mid = hip.clone().add(foot).multiplyScalar(0.5);
      const dir = foot.clone().sub(hip).normalize();
      const q = new THREE.Quaternion().setFromUnitVectors(up, dir);
      return { mid, q, foot, len: hip.distanceTo(foot) };
    });
  }, []);

  useFrame((state) => {
    const t = state.clock.elapsedTime;
    if (group.current) {
      group.current.position.y = Math.sin(t * 0.8) * 0.12;
      group.current.rotation.y = t * 0.14 + state.pointer.x * 0.3;
      group.current.rotation.x = state.pointer.y * 0.12 + Math.sin(t * 0.5) * 0.02;
      group.current.rotation.z = Math.sin(t * 0.42) * 0.025;
    }
    const flick = 0.82 + 0.18 * Math.abs(Math.sin(t * 9.3) * Math.cos(t * 3.7));
    if (plume.current) plume.current.scale.set(1, flick, 1);
    if (plumeCore.current) plumeCore.current.scale.set(1, flick * 1.06, 1);
    if (engineLight.current) engineLight.current.intensity = 2.4 * flick;
  });

  return (
    <group ref={group} scale={1.15}>
      {/* body */}
      <mesh castShadow>
        <cylinderGeometry args={[0.52, 0.68, 1.02, 8]} />
        <meshStandardMaterial color="#2a3346" metalness={0.85} roughness={0.34} flatShading />
      </mesh>
      {/* nose */}
      <mesh position={[0, 0.76, 0]} castShadow>
        <cylinderGeometry args={[0.3, 0.52, 0.5, 8]} />
        <meshStandardMaterial color="#c7d0de" metalness={0.9} roughness={0.28} flatShading />
      </mesh>
      {/* amber band */}
      <mesh position={[0, -0.08, 0]}>
        <cylinderGeometry args={[0.685, 0.685, 0.07, 8]} />
        <meshStandardMaterial color="#ffb454" emissive="#ff8a2a" emissiveIntensity={0.55} metalness={0.4} roughness={0.4} />
      </mesh>
      {/* window */}
      <mesh position={[0, 0.2, 0.56]}>
        <sphereGeometry args={[0.135, 24, 24]} />
        <meshStandardMaterial color="#9fe6ff" emissive="#3db9ee" emissiveIntensity={1.4} roughness={0.15} metalness={0.1} />
      </mesh>
      {/* engine bell */}
      <mesh position={[0, -0.72, 0]} castShadow>
        <cylinderGeometry args={[0.3, 0.13, 0.44, 16, 1, true]} />
        <meshStandardMaterial color="#1a2231" metalness={0.95} roughness={0.3} side={THREE.DoubleSide} />
      </mesh>

      {/* legs */}
      {legs.map((l, i) => (
        <group key={i}>
          <mesh position={l.mid} quaternion={l.q} castShadow>
            <cylinderGeometry args={[0.028, 0.028, l.len, 8]} />
            <meshStandardMaterial color="#9aa7bb" metalness={0.8} roughness={0.4} />
          </mesh>
          <mesh position={l.foot}>
            <cylinderGeometry args={[0.09, 0.11, 0.05, 12]} />
            <meshStandardMaterial color="#ffb454" emissive="#ff8a2a" emissiveIntensity={0.5} metalness={0.5} roughness={0.4} />
          </mesh>
        </group>
      ))}

      {/* engine plume */}
      <mesh ref={plume} position={[0, -1.28, 0]}>
        <coneGeometry args={[0.24, 0.95, 20, 1, true]} />
        <meshBasicMaterial color="#ff9a3d" transparent opacity={0.5} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      <mesh ref={plumeCore} position={[0, -1.18, 0]}>
        <coneGeometry args={[0.13, 0.62, 16, 1, true]} />
        <meshBasicMaterial color="#fff3d6" transparent opacity={0.85} blending={THREE.AdditiveBlending} depthWrite={false} side={THREE.DoubleSide} />
      </mesh>
      <pointLight ref={engineLight} position={[0, -1.1, 0]} color="#ff9a3d" intensity={2.4} distance={6} decay={2} />
    </group>
  );
}

function Planet() {
  return (
    <group position={[-5.4, -2.6, -9]}>
      <mesh>
        <sphereGeometry args={[3.1, 48, 48]} />
        <meshStandardMaterial color="#131a29" roughness={0.95} metalness={0.05} />
      </mesh>
      <mesh>
        <sphereGeometry args={[3.22, 48, 48]} />
        <meshBasicMaterial color="#3f6f9e" transparent opacity={0.07} side={THREE.BackSide} />
      </mesh>
    </group>
  );
}

export default function LanderScene() {
  return (
    <Canvas camera={{ position: [0.4, 0.5, 4.4], fov: 38 }} dpr={[1, 1.75]} gl={{ antialias: true, alpha: true }}>
      <ambientLight intensity={0.45} />
      <directionalLight position={[4, 5, 3]} intensity={1.5} color="#dfe8ff" castShadow />
      <directionalLight position={[-5, 2, -2]} intensity={0.5} color="#5f86c9" />
      <pointLight position={[0, -2, 2]} intensity={0.9} color="#ff9a3d" distance={8} decay={2} />
      <Stars radius={38} depth={18} count={2200} factor={2.6} saturation={0} fade speed={0.6} />
      <Planet />
      <Lander />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.65, 0]}>
        <ringGeometry args={[1.6, 2.6, 64]} />
        <meshBasicMaterial color="#ffb454" transparent opacity={0.05} side={THREE.DoubleSide} />
      </mesh>
    </Canvas>
  );
}
