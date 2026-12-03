// A d20 in WebGL (React Three Fiber). It moves only when that means something: it tumbles while
// `rolling` is true, then settles with `result` facing the viewer, number upright. At rest it leans a
// little toward the pointer. With reduced motion it shows the result without tumbling.

import { Canvas, useFrame } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

type Props = {
  rolling: boolean;
  result: number;
  className?: string;
};

const COLS = 5;
const ROWS = 4;
const CELL_W = 400;
const CELL_H = Math.round(CELL_W * 0.866);
const PAD = 6;
const BODY = "#7a1a12";
const EDGE = "#9b3022";
const NUMERAL = "#ecdcb4";
const FONT = '"Cormorant Garamond Variable", "Cormorant Garamond", Georgia, serif';

type Face = { normal: THREE.Vector3; up: THREE.Vector3; number: number };

/** Corners of face cell i in the texture atlas: top, bottom-left, bottom-right (pixels). */
function cellTriangle(i: number): [number, number][] {
  const x = (i % COLS) * CELL_W;
  const y = Math.floor(i / COLS) * CELL_H;
  return [
    [x + CELL_W / 2, y + PAD],
    [x + PAD, y + CELL_H - PAD],
    [x + CELL_W - PAD, y + CELL_H - PAD],
  ];
}

function drawAtlas(canvas: HTMLCanvasElement, numbers: number[]) {
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = BODY;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  numbers.forEach((n, i) => {
    const [top, left, right] = cellTriangle(i);
    ctx.beginPath();
    ctx.moveTo(...top);
    ctx.lineTo(...left);
    ctx.lineTo(...right);
    ctx.closePath();
    ctx.fillStyle = BODY;
    ctx.fill();
    ctx.lineWidth = 10;
    ctx.strokeStyle = EDGE;
    ctx.stroke();

    const cx = top[0];
    const cy = top[1] + (left[1] - top[1]) * 0.64;
    const size = n >= 10 ? CELL_H * 0.34 : CELL_H * 0.38;
    ctx.fillStyle = NUMERAL;
    ctx.font = `650 ${size}px ${FONT}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(String(n), cx, cy);
    if (n === 6 || n === 9) {
      ctx.fillRect(cx - size * 0.18, cy + size * 0.42, size * 0.36, size * 0.06); // tell 6 from 9
    }
  });
}

/** Icosahedron with one atlas cell per face, numbered so opposite faces add up to 21. */
function buildDie() {
  const geometry = new THREE.IcosahedronGeometry(1, 0);
  const pos = geometry.getAttribute("position");
  const count = pos.count / 3;

  const v = (i: number) => new THREE.Vector3().fromBufferAttribute(pos, i);
  const raw = Array.from({ length: count }, (_, f) => {
    const [a, b, c] = [v(3 * f), v(3 * f + 1), v(3 * f + 2)];
    const centroid = a.clone().add(b).add(c).divideScalar(3);
    const normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize();
    const outward = normal.dot(centroid) > 0;
    return { a, centroid, normal: outward ? normal : normal.negate(), outward };
  });

  const numbers = new Array<number>(count).fill(0);
  let next = 1;
  raw.forEach((face, f) => {
    if (numbers[f]) return;
    const opposite = raw.findIndex((g, j) => j !== f && !numbers[j] && g.normal.dot(face.normal) < -0.99);
    numbers[f] = next;
    if (opposite >= 0) numbers[opposite] = 21 - next;
    next += 1;
  });

  const W = COLS * CELL_W;
  const H = ROWS * CELL_H;
  const uv = new Float32Array(pos.count * 2);
  raw.forEach((face, f) => {
    const [top, left, right] = cellTriangle(f);
    // Keep the numeral readable (not mirrored) whatever the face winding is.
    const corners = face.outward ? [top, left, right] : [top, right, left];
    corners.forEach(([x, y], k) => {
      uv[(3 * f + k) * 2] = x / W;
      uv[(3 * f + k) * 2 + 1] = 1 - y / H;
    });
  });
  geometry.setAttribute("uv", new THREE.BufferAttribute(uv, 2));

  const faces: Face[] = raw.map((face, f) => ({
    normal: face.normal,
    up: face.a.clone().sub(face.centroid).normalize(), // vertex a carries the top of the numeral
    number: numbers[f],
  }));

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  drawAtlas(canvas, numbers);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 8;

  return { geometry, faces, texture, redraw: () => drawAtlas(canvas, numbers) };
}

/** Rotation that turns `face` toward the camera with its numeral upright. */
function restingQuaternion(face: Face): THREE.Quaternion {
  const toCamera = new THREE.Quaternion().setFromUnitVectors(face.normal, new THREE.Vector3(0, 0, 1));
  const up = face.up.clone().applyQuaternion(toCamera);
  const twist = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.atan2(up.x, up.y));
  // A slight tilt shows that it is a solid, not a flat triangle.
  const tilt = new THREE.Quaternion().setFromEuler(new THREE.Euler(-0.16, 0.2, 0));
  return tilt.multiply(twist).multiply(toCamera);
}

const easeOut = (t: number) => 1 - Math.pow(1 - t, 3);

function D20({ rolling, result }: { rolling: boolean; result: number }) {
  const die = useMemo(buildDie, []);
  const group = useRef<THREE.Group>(null);
  const mesh = useRef<THREE.Mesh>(null);
  const reduced = useMemo(() => window.matchMedia("(prefers-reduced-motion: reduce)").matches, []);

  const state = useRef({
    phase: "rest" as "spin" | "settle" | "rest",
    spin: new THREE.Quaternion(),
    omega: new THREE.Vector3(),
    from: new THREE.Quaternion(),
    target: new THREE.Quaternion(),
    t: 0,
  });

  const faceFor = (n: number) => die.faces.find((f) => f.number === n) ?? die.faces[0];

  useEffect(() => {
    document.fonts.ready.then(() => {
      die.redraw();
      die.texture.needsUpdate = true;
    });
    return () => {
      die.geometry.dispose();
      die.texture.dispose();
    };
  }, [die]);

  useEffect(() => {
    const s = state.current;
    const target = restingQuaternion(faceFor(result));
    if (rolling && !reduced) {
      s.phase = "spin";
      s.spin.copy(mesh.current?.quaternion ?? new THREE.Quaternion());
      s.omega.set(Math.random() - 0.5, Math.random() - 0.5, Math.random() - 0.5).normalize().multiplyScalar(13);
    } else if (s.phase === "spin") {
      s.phase = "settle";
      s.t = 0;
      s.target.copy(target);
    } else {
      s.phase = "rest";
      mesh.current?.quaternion.copy(target);
    }
  }, [rolling, result]);

  useFrame(({ pointer }, dt) => {
    const s = state.current;
    const m = mesh.current;
    const g = group.current;
    if (!m || !g) return;
    dt = Math.min(dt, 1 / 30);

    if (s.phase === "spin" || s.phase === "settle") {
      if (s.phase === "settle") s.omega.multiplyScalar(Math.exp(-3.5 * dt));
      const angle = s.omega.length() * dt;
      if (angle > 0) {
        s.spin.premultiply(new THREE.Quaternion().setFromAxisAngle(s.omega.clone().normalize(), angle));
      }
      s.omega.applyAxisAngle(new THREE.Vector3(0.3, 1, 0.2).normalize(), dt * 1.6); // tumble, don't twirl
      if (s.phase === "spin") {
        m.quaternion.copy(s.spin);
        m.position.y = Math.abs(Math.sin(performance.now() / 160)) * 0.08;
      } else {
        s.t = Math.min(1, s.t + dt / 0.95);
        m.quaternion.slerpQuaternions(s.spin, s.target, easeOut(s.t));
        m.position.y *= 1 - easeOut(s.t);
        if (s.t >= 1) s.phase = "rest";
      }
    }

    // Lean toward the pointer, a few degrees at most.
    const lean = reduced ? 0 : 0.12;
    const px = THREE.MathUtils.clamp(pointer.x, -1, 1);
    const py = THREE.MathUtils.clamp(pointer.y, -1, 1);
    g.rotation.y += (px * lean - g.rotation.y) * Math.min(1, dt * 4);
    g.rotation.x += (-py * lean - g.rotation.x) * Math.min(1, dt * 4);
  });

  return (
    <group ref={group}>
      <mesh ref={mesh} geometry={die.geometry}>
        <meshPhysicalMaterial
          map={die.texture}
          roughness={0.32}
          metalness={0}
          clearcoat={1}
          clearcoatRoughness={0.18}
          flatShading
        />
      </mesh>
    </group>
  );
}

export default function Die({ rolling, result, className }: Props) {
  return (
    <div className={className} aria-hidden="true">
      <Canvas
        dpr={[1, 2]}
        camera={{ position: [0, 0, 4.1], fov: 34 }}
        gl={{ antialias: true, alpha: true, powerPreference: "low-power" }}
        eventSource={document.body}
        eventPrefix="client"
      >
        <ambientLight intensity={0.55} color="#fff1dc" />
        <directionalLight position={[3, 4, 5]} intensity={2.6} color="#ffe2b8" />
        <pointLight position={[-3, -2, 2.5]} intensity={9} color="#ff9a52" />
        <directionalLight position={[-2, 3, -4]} intensity={1.4} color="#ffe9cf" />
        <D20 rolling={rolling} result={result} />
      </Canvas>
    </div>
  );
}
